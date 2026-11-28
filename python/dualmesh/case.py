"""The input of a simulation, built in Python as a YAML or TOML file builds it, and its solve.

The Python calls, a dict, a YAML file and a TOML file all build one input tree. A Problem holds
that tree as the user wrote it, with units in text. `Problem.solve` validates the tree, lowers
it onto the engine, `dualmesh.engine.Problem`, solves it and returns the results.
"""

import copy
import os
from pathlib import Path
from typing import NamedTuple

import numpy

from dualmesh import _core
from dualmesh.adaptivity import (
    mark_by_error_fraction,
    solve_transient_with_adaptive_refinement,
    solve_with_adaptive_refinement,
)
from dualmesh.console import input_report
from dualmesh.input import schema
from dualmesh.input.build import (
    add_postprocessors,
    build_mesh,
    build_problem,
    line_samplers,
    objective_variable,
    transient_options,
)
from dualmesh.input.read import read as read_file
from dualmesh.input.read import write_TOML, write_YAML
from dualmesh.input.user_model import parameter_names
from dualmesh.output import Output, Series
from dualmesh.parameters import suggestion
from dualmesh.solution import results

# The sections whose checks read the boundaries, the blocks or the coordinates of the mesh, which
# a problem takes after its mesh. The others read no mesh.
sections_after_mesh = frozenset(schema.sections) - {
    "mesh",
    "method",
    "time",
    "eigenvalues",
    "buckling",
    "sensitivities",
    "solver",
}


def table(file: str | None = None, **columns) -> dict:
    """A table value of a property, linear between its rows.

    table("zircaloy_conductivity.csv") reads a CSV file whose header names each column with
    its unit. table(temperature=("K", [300, 600]), Young_modulus=("GPa", [96, 83])) gives the
    columns inline, each as (unit, values). The column named after the property holds its
    values, and the other column is its input: a field, the time or a coordinate.
    """
    if (file is None) == (not columns):
        raise _core.InputError("table: give either a file or the columns, exactly one of the two.")
    if file is not None:
        return {"table": {"file": str(file)}}
    entries = {}
    for name, column in columns.items():
        if not isinstance(column, (tuple, list)) or len(column) != 2:
            raise _core.InputError(
                f"table: the column {name} takes (unit, values), got {column!r}."
            )
        unit, values = column
        entries[name] = {"unit": unit, "values": list(values)}
    return {"table": entries}


class Problem:
    """One simulation: a mesh, physics, properties, conditions and an analysis.

    Problem() starts from nothing, and each call sets the section of its name. Problem(tree)
    takes the tree as a dict with the sections as keys, such as {"mesh": {...}, "method":
    "FEM"}, and further calls add to it. Problem(path) reads a YAML or TOML file, whose
    relative paths resolve against its folder, and checks the whole tree at once. Relative
    paths of a tree or of the calls resolve against the working directory.
    """

    def __init__(self, source: dict | str | os.PathLike | None = None):
        if isinstance(source, (str, os.PathLike)):
            self._start(read_file(source), str(Path(source).resolve().parent))
            self._valid()  # A file holds the whole problem, so it is refused at once when invalid
            return
        self._start({}, os.getcwd())
        if isinstance(source, dict):
            self._set(**copy.deepcopy(source))
        elif source is not None:
            raise _core.InputError(
                "Problem takes a tree, a dict with the sections as keys, the path of a YAML or "
                f"TOML file, or nothing, and got {type(source).__name__}."
            )

    # Building the tree

    def mesh(self, **entry) -> None:
        """Sets the mesh: one of segment, rectangle, box, or file with its length_unit, and
        optionally coordinate_system, for example mesh(rectangle={"size": ["1 m", "0.5 m"],
        "cells": [20, 10]}). A generated mesh takes order 2 for quadratic cells. It comes before the calls whose checks read the boundaries, the
        blocks or the coordinates of the mesh."""
        self._set(mesh=copy.deepcopy(entry))

    def method(self, name: str) -> None:
        """Sets the discretisation of the problem: FEM, the finite element method, or DMCDM, the
        dual mesh control domain method. Without it, a problem with a fluid_dynamics of the
        equal_order formulation takes DMCDM, and every other problem takes FEM."""
        self._set(method=name)

    def physics(self, name: str, **options) -> None:
        """Adds a physics, such as heat_conduction, with its own options and an optional method."""
        self._merge("physics", {name: options})

    def models(self, name: str, **entry) -> None:
        """Adds a model of your own: unknown, states, storage, flux, source, expressions, flux_name
        and method, the keys of the models section. Give the model before the properties whose
        formulas read its unknown or its states. In an eigenvalue study the source may read the
        symbol eigenvalue, such as the 1/k of a fission source."""
        self._merge("models", {name: entry})

    def functions(self, head: str, formula, unit: str) -> None:
        """Defines a function of your own by its head, its name and its arguments, such as
        functions("k(T)", formula="15 + 0.01*T", unit="W/(m*K)"). The formula reads the arguments,
        the position, the time and the physical constants, and a formula of the problem calls the
        function by its name, such as thermal_conductivity="k(temperature)". Give a function before
        the formulas that call it."""
        self._merge("functions", {head: {"formula": formula, "unit": unit}})

    def properties(self, **values) -> None:
        """Sets properties by standard name: a constant, a formula, a table, or a mapping of blocks."""
        self._merge("properties", values)

    def initial_conditions(self, **values) -> None:
        """The value of each field at the start, by standard name, for example temperature="293 K"."""
        self._merge("initial_conditions", values)

    def boundary_conditions(self, boundary: str, condition: str | None = None, **values) -> None:
        """The conditions on one named boundary, keyed by the quantity each one sets, or the word
        "symmetry" alone, which makes the boundary a plane of symmetry, for example
        boundary_conditions("left", "symmetry"). A name that is not a boundary, with point,
        holds the values of fields at a point, for example
        boundary_conditions("reference_pressure", point=["0.5 m", "0 m"], pressure="0 Pa")."""
        given = self._tree.get("boundary_conditions", {}).get(boundary, {})
        where = f"boundary_conditions.{boundary}"
        if condition is not None:
            if condition != schema.symmetry:
                raise _core.InputError(
                    f"{where}: a boundary takes a mapping of its conditions or the word "
                    f"{schema.symmetry}, got '{condition}'."
                    + suggestion(str(condition), [schema.symmetry])
                )
            if values:
                raise _core.InputError(
                    f"{where}: the word {condition} takes the place of the conditions of a "
                    "boundary, so it takes no other condition."
                )
            if isinstance(given, dict) and given:
                raise _core.InputError(
                    f"{where}: the boundary has the conditions {', '.join(given)}, and the word "
                    f"{condition} takes the place of all of them. Give the boundary one or the "
                    "other."
                )
            self._merge("boundary_conditions", {boundary: condition})
            return
        if isinstance(given, str) and values:
            raise _core.InputError(
                f"{where}: the boundary is a plane of {given}, which takes the place of its "
                "conditions, so it takes no other condition."
            )
        if values:
            self._merge("boundary_conditions", {boundary: {**given, **values}})

    def interfaces(self, name: str, **entry) -> None:
        """Adds an interface between two boundaries, named by you: one kind with the mapping of
        its parameters, contact, cohesive_zone, gap_heat_transfer or periodic, and the boundaries
        primary and secondary, for example interfaces("joint", contact={"friction_coefficient":
        0.3}, primary="top_of_base", secondary="bottom_of_block")."""
        self._merge("interfaces", {name: entry})

    def loads(self, **values) -> None:
        """Sets the distributed loads of a structure by standard name, each a constant or a
        formula: line_load and axial_line_load of a beam, surface_load and in_plane_load of a
        plate or a circular plate, and axial_force of a generalized_plane_strain body, for
        example loads(line_load="-10 kN/m"). point_loads is a list of loads at points, each a
        point and its quantities, for example loads(point_loads=[{"point": ["2 m"],
        "force": ["0 N", "-10 kN"]}])."""
        self._merge("loads", values)

    def gravity(self, components: list) -> None:
        """The gravitational acceleration, one quantity per direction of space, for example
        ["0 m/s^2", "-9.81 m/s^2"]. Solids and flows take its force rho g."""
        self._set(gravity=list(components))

    def time(self, **values) -> None:
        """Makes the analysis transient: end_time, time_step (the first step), step_control,
        time_scheme, spectral_radius (the damping of generalized_alpha) and maximum_steps.
        Without step_control the step follows the estimated error of each step, with the error
        tolerance 1e-3."""
        self._set(time=dict(values))

    def eigenvalues(self, **values) -> None:
        """Makes the problem an eigenvalue study: count, the number of eigenvalues, default 1,
        near, the value that they are closest to, default 0, and relative_tolerance, that of the
        Arnoldi iteration. Every field varies in time as u e^(-lambda t), so the eigenvalue
        lambda is in 1/s when the problem has a time derivative, such as near="0 1/s". A problem
        without one takes lambda from the symbol eigenvalue in the source of a model, and lambda
        is a number, such as 1/k of a reactor."""
        self._set(eigenvalues=dict(values))

    def buckling(self, **values) -> None:
        """Makes the problem a linear buckling study about its steady solve: count, the number of
        load factors, default 1. A load factor is the multiple of the loads of the problem at
        which the solid buckles. The solid takes kinematics finite, or von_Karman for a beam, a
        plate or a circular plate."""
        self._set(buckling=dict(values))

    def sensitivities(self, objective: str, parameters: list[str]) -> None:
        """Adds the derivatives of an objective after the steady solve, by one adjoint solve:
        objective names a postprocessor of the integral of a field, and parameters the
        properties of one constant value that the derivatives are taken with respect to, for
        example sensitivities(objective="stored", parameters=["thermal_conductivity"])."""
        self._set(sensitivities={"objective": objective, "parameters": list(parameters)})

    def mesh_adaptivity(self, **values) -> None:
        """Adapts the mesh to the error indicator of a field: field, refine_fraction,
        coarsen_fraction, maximum_refinement_level, and in a transient run step_interval, the
        number of accepted steps between two adaptations."""
        self._set(mesh_adaptivity=dict(values))

    def postprocessors(self, name: str, **definition) -> None:
        """Adds a named postprocessor, one reduction of a quantity with its place: the integral,
        average, maximum or minimum over the whole domain, a block or a boundary, for example
        maximum="temperature" or average="temperature" with block="fuel", the value at a point,
        value="von_Mises_stress" with point=["60 mm", "6 mm", "0 mm"], the values at the points
        of a line, value="velocity_x" with line={"from": ["0.5 m", "0 m"], "to": ["0.5 m",
        "1 m"], "count": 101}, or the flow of a flux through a boundary, flow="traction_y" with
        boundary="jaws" or boundary=["left", "top"]."""
        self._merge("postprocessors", {name: definition})

    def output(self, file: str, fields: list[str], step_interval: int | None = None) -> None:
        """Writes the fields: once in a steady run, and at the start, every step_interval-th
        accepted time step and the end of a transient run, with step_interval 1 when it is left
        out. A steady run takes no step_interval.

        A steady run writes <file>.vtu, and a transient run <file>_<index>.vtu with a <file>.pvd
        collection, which ParaView opens as one time series. Both write <file>.csv with the
        postprocessors, a unit in each header, and <file>_<name>.csv for each postprocessor of
        the values along a line. An eigenvalue study writes each mode as <file>_mode_<number>.vtu.
        """
        values = {"file": file, "fields": list(fields)}
        if step_interval is not None:
            values["step_interval"] = step_interval
        self._set(output=values)

    def solver(self, **values) -> None:
        """The options of the nonlinear solve: nonlinear_solver, relative_tolerance,
        maximum_iterations, line_search, maximum_line_search_steps, relaxation,
        linear_tolerance, error_on_divergence, and PETSc_options without the leading dash."""
        self._merge("solver", values)

    def _start(self, tree: dict, directory: str) -> None:
        """Holds a tree and the folder that its relative paths resolve against."""
        self._tree = tree
        self._validated: dict | None = None  # The validated tree, kept until a section changes
        self._directory = directory  # Relative mesh and table paths resolve against it

    def _merge(self, section: str, values: dict) -> None:
        self._set(**{section: {**self._tree.get(section, {}), **copy.deepcopy(values)}})

    def _set(self, **sections) -> None:
        """Sets sections after each validates, so a wrong call fails at its own line and changes nothing."""
        candidate = {**self._tree, **sections}
        for key in sections:
            if key in sections_after_mesh and "mesh" not in candidate:
                raise _core.InputError(
                    f"{key}: the mesh comes first, since the check of {key} reads the "
                    "boundaries, the blocks or the coordinates of the mesh. Give it with "
                    "mesh(...) or the mesh key of the tree."
                )
            schema.validate_section(candidate, key, self._directory)
        self._tree = candidate
        self._validated = None

    def _valid(self) -> dict:
        """The validated tree, which the schema makes once for each state of the tree."""
        if self._validated is None:
            self._validated = schema.validate(self._tree, self._directory)
        return self._validated

    # The tree and its files

    def to_tree(self) -> dict:
        """The input tree, with values as the user wrote them, in the order of the sections."""
        return {
            key: copy.deepcopy(self._tree[key]) for key in schema.section_order if key in self._tree
        }

    def to_YAML(self, path: str) -> None:
        """Writes the input to a YAML file, with relative paths that resolve against its folder."""
        write_YAML(self._tree_for_file(path), path)

    def to_TOML(self, path: str) -> None:
        """Writes the input to a TOML file, with relative paths that resolve against its folder."""
        write_TOML(self._tree_for_file(path), path)

    def _tree_for_file(self, path: str) -> dict:
        """The validated input tree, with each relative path rewritten relative to the folder of path."""
        self._valid()  # Refuses an invalid tree before it is written
        tree = self.to_tree()
        folder = Path(path).resolve().parent

        def relative(file: str) -> str:
            if os.path.isabs(file):
                return file
            return os.path.relpath(os.path.join(self._directory, file), folder)

        return with_paths(tree, relative)

    # Solving

    def solve(self, report: str = "summary") -> results:
        """Solves the problem: steady without a study section, transient with the time section,
        an eigenvalue study with the eigenvalues section, and a steady solve followed by its
        buckling study or its sensitivities with the buckling or the sensitivities section."""
        validated = self._valid()
        mesh = build_mesh(validated["mesh"])
        engine, _, variables = build_problem(validated, mesh)
        # A full report shows the input as the user wrote it, in place of the engine's objects.
        # The method the input leaves out is the one the build took, which the echo marks a default.
        taken = {**validated, "method": engine.method}
        engine._input_report = input_report(self.to_tree(), taken) if report == "full" else None
        add_postprocessors(engine, validated, variables)
        _check_adaptivity_field(validated, variables)
        output = _engine_output(validated, variables, self._directory)
        lines = line_samplers(engine, validated, variables)
        write_lines = _line_writer(lines, output)
        if "eigenvalues" in validated:
            run = _solve_eigenvalue(validated, engine, variables, output, report)
        elif "time" not in validated:
            run = _solve_steady(validated, mesh, engine, variables, output, write_lines, report)
        else:
            run = _solve_transient(validated, mesh, engine, variables, output, write_lines, report)
        engine, variables, history = run.engine, run.variables, run.history
        if "buckling" in validated:
            run = run._replace(study=_solve_buckling(validated, engine, output, report))
        if "sensitivities" in validated:
            run = run._replace(study=_solve_sensitivities(validated, engine, variables, report))
        # One table for the whole run: the first process writes it.
        if output is not None and len(history.names) > 1 and _core.mpi_rank() == 0:
            history.write_csv(output.path(".csv"))
        # The fields of the whole mesh, on every process of a distributed run.
        fields = {
            name: numpy.column_stack([engine.gathered_values(variable) for variable in names])
            for name, names in variables.items()
        }
        coordinates = engine.gathered_node_coordinates()[:, : engine.mesh.space_dimension]
        studies = [key for key in study_results if key in validated]
        kind = study_results[studies[0]] if studies else results
        return kind(
            run.times,
            fields,
            dict.fromkeys(fields, coordinates),
            history,
            lines={line.name: line.table() for line in lines},
            study=run.study,
            solve=run.solve,
        )


class buckling_results(results):
    """The results of a buckling study: the load factors, and the fields of the steady solve
    about which the solid buckles."""

    @property
    def eigenvalues(self) -> numpy.ndarray:
        raise _core.InputError(
            "a buckling study holds load factors, the multiples of the loads at which the solid "
            "buckles, in load_factors."
        )

    @property
    def load_factors(self) -> numpy.ndarray:
        """The load factors, smallest first: the multiples of the loads of the steady solve at
        which the solid buckles, one per buckling mode."""
        return numpy.asarray(self._study.load_factors)


class sensitivity_results(results):
    """The results of a sensitivity study: the derivatives of its objective, and the fields and
    the postprocessors of the steady solve."""

    @property
    def eigenvalues(self) -> numpy.ndarray:
        raise _core.InputError("a sensitivity study holds derivatives, in sensitivities.")

    @property
    def sensitivities(self) -> dict:
        """The derivative of the objective with respect to each parameter, by the name of its
        property, in SI: the unit of the objective over the unit of the property."""
        return dict(self._study)


# The results of each study that holds more than the fields and the postprocessors of a run.
study_results = {"buckling": buckling_results, "sensitivities": sensitivity_results}


class _run(NamedTuple):
    """What a solve of the input leaves: the problem on the last mesh, its fields by name, the
    postprocessor table, the times of the solution, the eigenvalue study, or None, and the
    engine's result of the steady or transient solve, or None."""

    engine: object
    variables: dict
    history: object
    times: list
    study: object = None
    solve: object = None


def _check_adaptivity_field(validated: dict, variables: dict) -> None:
    """Stops the run when mesh_adaptivity names a field that no physics solves for."""
    adaptivity = validated.get("mesh_adaptivity")
    if adaptivity is not None and adaptivity["field"] not in variables:
        raise _core.InputError(
            f"mesh_adaptivity.field: '{adaptivity['field']}' is not a field of the physics, "
            f"which solve for {', '.join(sorted(variables))}."
        )


def _solve_eigenvalue(validated: dict, engine, variables: dict, output, report: str) -> _run:
    """The eigenvalue study of the input, which writes each mode when the input has an output."""
    # The keys of the section (count, near and relative_tolerance when given) are the engine's.
    study = engine.solve_eigenvalue(**validated["eigenvalues"], report=report)
    if output is not None:
        _write_modes(engine, study, output)
    return _run(engine, variables, engine.postprocessor_table(), [], study)


def _solve_buckling(validated: dict, engine, output, report: str):
    """The buckling study about the steady solve, which writes each mode as <output
    file>_mode_<number>.vtu when the input has an output and leaves the steady solution."""
    study = engine.solve_buckling(count=validated["buckling"]["count"], report=report)
    if output is not None:
        steady = {
            variable: numpy.array(engine.gathered_values(variable)) for variable in study.modes[0]
        }
        _write_modes(engine, study, output)
        for variable, values in steady.items():
            engine.set_gathered_values(variable, values)
    return study


def _solve_sensitivities(validated: dict, engine, variables: dict, report: str) -> dict:
    """The derivatives of the objective of the sensitivities section after the steady solve, by
    the names of the properties of its parameters."""
    settings = validated["sensitivities"]
    names = parameter_names(validated)
    result = engine.sensitivities(
        objective_variable(engine, validated, variables),
        [names[name] for name in settings["parameters"]],
        report=report,
        **validated.get("solver", {}),
    )
    return {name: float(result.values[names[name]]) for name in settings["parameters"]}


def _solve_steady(validated: dict, mesh, engine, variables: dict, output, write_lines, report):
    """The steady solve of the input, on an adapted mesh when the input has mesh_adaptivity."""
    options = validated.get("solver", {})
    if validated.get("mesh_adaptivity") is not None:
        engine, variables = _adapt(validated, mesh, engine, variables, report, options)
        if output is not None:
            engine._write_fields(output)
        solve = None
    else:
        solve = engine.solve(report=report, output=output, **options)
    write_lines(engine, 0.0)
    return _run(engine, variables, engine.postprocessor_table(), [0.0], solve=solve)


def _solve_transient(validated: dict, mesh, engine, variables: dict, output, write_lines, report):
    """The transient run of the input, on a mesh adapted in time when the input has
    mesh_adaptivity."""
    options = validated.get("solver", {})
    series = None if output is None else Series(output, [write_lines])
    if validated.get("mesh_adaptivity") is not None:
        return _adapt_in_time(validated, mesh, engine, variables, series, report, options)
    result = engine.solve_transient(
        **transient_options(validated["time"]), output=series, report=report, **options
    )
    times = [time for time, _ in result.step_history]
    return _run(engine, variables, engine.postprocessor_table(), times, solve=result)


def _line_writer(lines: list, output):
    """The writer of the postprocessors along lines at an output time: it samples each line on the
    problem of that time, and the first process writes <output file>_<name>.csv with every row
    so far. It returns the paths of the files."""

    def write(engine, time: float) -> list[str]:
        paths = []
        for line in lines:
            line.sample(engine, time)
            path = output.path(f"_{line.name}.csv")
            if _core.mpi_rank() == 0:
                line.table().write_csv(path)
            paths.append(path)
        return paths

    return write


def _write_modes(engine, study, output: Output) -> None:
    """Writes each mode of an eigenvalue study, the real part of its fields, as
    <output file>_mode_<number>.vtu, and leaves the first mode in the solution."""
    for number, mode in reversed(list(enumerate(study.modes, start=1))):
        for variable, values in mode.items():
            engine.set_gathered_values(variable, numpy.real(values))
        engine.write_vtu(output.path(f"_mode_{number}.vtu"), fields=list(output.fields or ()))


def _engine_output(validated: dict, variables: dict, directory: str) -> Output | None:
    """The engine's Output group of the output section: the fields every step_interval-th
    accepted step of a transient run, or once in a steady run."""
    output = validated.get("output")
    if output is None:
        return None
    for index, name in enumerate(output["fields"]):
        if name not in variables:
            raise _core.InputError(
                f"output.fields[{index}]: the files hold the fields that the physics and the "
                f"models solve for, here {', '.join(variables)}."
            )
    return Output(
        file=os.path.join(directory, output["file"]),
        step_interval=output["step_interval"] if "time" in validated else None,
        fields=[variable for name in output["fields"] for variable in variables[name]],
    )


def _marker(settings: dict):
    """The bulk marking of mesh_adaptivity, of its refine_fraction of the squared error."""
    return lambda indicators: mark_by_error_fraction(indicators, settings["refine_fraction"])


class _rebuilder:
    """Builds the problem of the input on each mesh of an adaptive loop, and holds the last
    problem built and its fields. The problem of the first mesh is built already."""

    def __init__(self, validated: dict, mesh, engine, variables: dict):
        self._validated = validated
        self._mesh = mesh
        self.engine = engine
        self.variables = variables

    def __call__(self, adapted):
        if adapted is not self._mesh:
            self.engine, _, self.variables = build_problem(self._validated, adapted)
            add_postprocessors(self.engine, self._validated, self.variables)
        return self.engine


def _adaptive_options(settings: dict) -> dict:
    """The keywords that both adaptive loops take from the mesh_adaptivity section."""
    return {
        "marker": _marker(settings),
        "coarsen_fraction": settings["coarsen_fraction"],
        "maximum_refinement_level": settings["maximum_refinement_level"],
    }


def _adapt(validated: dict, mesh, engine, variables: dict, report: str, options: dict):
    """The steady adaptive loop, solve_with_adaptive_refinement on the problems of the input, until
    no cell below the maximum refinement level is marked to refine. It returns the problem on
    the last mesh and its fields."""
    settings = validated["mesh_adaptivity"]
    build = _rebuilder(validated, mesh, engine, variables)
    solve_with_adaptive_refinement(
        build,
        mesh,
        variables[settings["field"]],
        # Refinement and coarsening may undo each other, so the cycles are bounded.
        cycles=4 * mesh.dimension * settings["maximum_refinement_level"] + 1,
        report=report,
        **_adaptive_options(settings),
        **options,
    )
    return build.engine, build.variables


def _adapt_in_time(validated, mesh, engine, variables, series, report, options) -> _run:
    """The transient adaptive loop, solve_transient_with_adaptive_refinement on the problems of
    the input, from the time 0 to the end time. It returns the problem on the last mesh, its
    fields, the postprocessor table of all the meshes and the times of the accepted steps."""
    settings = validated["mesh_adaptivity"]
    build = _rebuilder(validated, mesh, engine, variables)
    result = solve_transient_with_adaptive_refinement(
        build,
        mesh,
        variables[settings["field"]],
        step_interval=settings["step_interval"],
        report=report,
        output=series,
        **_adaptive_options(settings),
        **transient_options(validated["time"]),
        **options,
    )
    return _run(build.engine, build.variables, result.history, result.times)


def with_paths(tree: dict, change) -> dict:
    """A copy of tree with change applied to every file path: the mesh file, the CSV tables and
    the output, which all resolve against the folder of the input."""
    result = copy.deepcopy(tree)

    def visit(value) -> None:
        if isinstance(value, dict):
            for key, entry in value.items():
                if key == "file" and isinstance(entry, str):
                    value[key] = change(entry)
                else:
                    visit(entry)
        elif isinstance(value, list):
            for entry in value:
                visit(entry)

    visit(result)
    return result
