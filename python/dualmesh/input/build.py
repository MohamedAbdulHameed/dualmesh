"""Builds the engine's problem from a validated input tree.

The schema has checked the keys, the units and the dimensions. This module lowers what is
left onto the objects of the engine: the mesh, one property object per property and
block, the physics with the names of the properties they read, the boundary conditions as
the text that the physics read, and the postprocessors. The schema refuses what the engine
cannot run, and the checks that need the mesh stop here with their key, so that no part of
the input is dropped without a message.
"""

from dataclasses import dataclass

import numpy

from dualmesh import _core, units
from dualmesh.engine import Problem
from dualmesh.input import user_model
from dualmesh.input.physics_options import (
    continuum_formulations,
    damping_properties,
    foundations,
    fracture_properties,
    physics_functions,
    section_stiffnesses,
    viscous_properties,
)
from dualmesh.input.schema import (
    axis_keys,
    check_axis_dimension,
    context,
    fixed,
    generated_block,
    join,
    point_loads_key,
    symmetry,
)
from dualmesh.meshing import (
    generate_box_mesh,
    generate_line_mesh,
    generate_rectangle_mesh,
    read_mesh,
)
from dualmesh.model import graph, parse
from dualmesh.model.engine_form import (
    add_boundary_condition,
    engine_formula,
    engine_text,
    write_expression,
)
from dualmesh.model.syntax import formula_text
from dualmesh.parameters import suggestion
from dualmesh.physics import HYPERELASTIC, MEMBERS, STRUCTURAL
from dualmesh.physics.formulas import strain_energy_formula
from dualmesh.postprocessors import von_Mises_stress
from dualmesh.tables import Table
from dualmesh.units import fail

# The properties that the kernels read by name, from property objects on their blocks: the
# isotropic moduli of a continuum among them. The density and the heat source of heat_conduction
# are property objects too. The others are values of a physics or a coupling: the density of a
# flow or of a moving solid, the viscosity, the thermal expansion, the material laws and the
# sections of the solid.
property_objects = (
    "thermal_conductivity",
    "specific_heat_capacity",
    "Young_modulus",
    "Poisson_ratio",
)
# The fields that each physics solves for, by standard name.
physics_fields = {
    "heat_conduction": ("temperature",),
    "solid_mechanics": ("displacement", "displacement_rate"),
    "fluid_dynamics": ("velocity", "pressure"),
}
# What a solid needs to read a property that it reads only in some problems.
property_hints = {
    "density": " A solid reads the density for its inertia, in an eigenvalue study and in a "
    "transient run unless its inertia is neglected, and for its weight under gravity.",
    "Rayleigh_mass_coefficient": " Rayleigh damping acts on the inertia of a solid.",
    "Rayleigh_stiffness_coefficient": " Rayleigh damping acts on the inertia of a solid.",
}
# The continua that take phase-field fracture.
fracture_formulations = ("plane_strain", "generalized_plane_strain", "axisymmetric")
# The engine's element types of each cell type of a generated mesh, by order: the linear cells,
# and the quadratic Lagrange cells of the same shape, which have a node at the middle of each
# edge, and of each face and cell where the Lagrange cell has one (Quad9, Hex27).
engine_element_types = {
    "segment": {1: "Edge2", 2: "Edge3"},
    "quadrilateral": {1: "Quad4", 2: "Quad9"},
    "triangle": {1: "Tri3", 2: "Tri6"},
    "hexahedron": {1: "Hex8", 2: "Hex27"},
    "tetrahedron": {1: "Tet4", 2: "Tet10"},
}
# The postprocessors that read one field: a reduction over the domain or the value at a point.
field_reductions = ("integral", "average", "maximum", "minimum", "value")
# The unit of the heat through a boundary, by the dimension of the integral: per unit area at
# the end of a line, per unit thickness of a plane body, and the whole heat of a solid body.
heat_flow_units = {1: "W/m^2", 2: "W/m", 3: "W"}


class problem_view:
    """What the physics functions of `physics_options` ask of a problem: whether it has time terms
    (transient, which an eigenvalue study has too), whether it is an eigenvalue study, has gravity,
    has a flow and is heated, the names of the properties it gives, and whether it has the time
    section (timed)."""

    def __init__(
        self,
        transient: bool,
        gravity: bool = False,
        physics=(),
        given=(),
        eigenvalue=False,
        timed=False,
    ):
        self.transient = transient
        self.eigenvalue = eigenvalue
        self.timed = timed
        self.gravity = gravity
        self.flow = "fluid_dynamics" in physics
        self.heated = "heat_conduction" in physics
        self.given = set(given)


# The mesh


def build_mesh(mesh: dict):
    """The engine's mesh of the mesh section. The grading of a generated mesh is the bias of the
    engine's generators: the ratio of the length of each cell to the one before it."""
    if "segment" in mesh:
        segment = mesh["segment"]
        start = segment["origin"]
        return generate_line_mesh(
            start,
            start + segment["length"],
            segment["cells"],
            bias=segment["grading"],
            element_type=engine_element_types["segment"][segment["order"]],
        )
    for form, generate in (
        ("rectangle", generate_rectangle_mesh),
        ("box", generate_box_mesh),
    ):
        if form not in mesh:
            continue
        generated = mesh[form]
        axes = "xyz"[: len(generated["size"])]
        options = {}
        for axis, start, size, cells, grading in zip(
            axes, generated["origin"], generated["size"], generated["cells"], generated["grading"]
        ):
            options |= {axis: [start, start + size], f"num_{axis}_elements": cells}
            options[f"{axis}_bias"] = grading
        element_type = engine_element_types[generated["cell_type"]][generated["order"]]
        return generate(element_type=element_type, **options)
    return read_mesh(mesh["file"], length_unit=mesh["length_unit"])


def block_restriction(mesh: dict, engine_mesh, block: str, path: str) -> dict:
    """The keyword that restricts an object to a block: none for the one block of a generated mesh."""
    if "file" not in mesh:
        return {}
    names = set(engine_mesh.block_names().values())
    if block not in names:
        fail(
            path,
            f"the mesh file has no block '{block}'. Its blocks are {', '.join(sorted(names))}.",
        )
    return {"block": [block]}


# Values


def engine_value(
    value, unit: str, path: str, coordinate_system: str, variables: dict | None = None, symbols=None
) -> str:
    """A constant or a formula of the validated tree as an expression of the engine.

    `variables` maps each field to the engine's names of its variables, and `symbols` the names
    outside the vocabulary that a formula reads, such as the unknown of a model."""
    if isinstance(value, (int, float)):
        return engine_text(repr(float(value)))
    return engine_formula(value, unit, path, coordinate_system, variables, symbols)


def constant_everywhere(properties: dict, name: str) -> float:
    """The value of a property that the engine takes as one number of its physics."""
    return float(_value_everywhere(properties, name, formula=False))


def _value_everywhere(properties: dict, name: str, formula: bool):
    """The value of a property that has one value in every block: one constant, or with
    `formula` one constant or one formula of the solid. Any other value stops the run."""
    entry = properties[name]
    value = entry["value"]
    allowed = not isinstance(value, dict) if formula else isinstance(value, (int, float))
    if entry["blocks"] or not allowed:
        if formula:
            message = (
                f"the {name.replace('_', ' ')} is one constant or one formula of the solid, the "
                "same in every block."
            )
        else:
            message = (
                f"the engine takes {name} as one number of its physics, so it is one constant, "
                "the same in every block."
            )
        fail(join("properties", name), message)
    return value


# The problem


def build_problem(validated: dict, engine_mesh=None):
    """The engine's problem of a validated tree, with its physics by name and the fields they solve for.

    It is built on ``engine_mesh`` when given (an adapted mesh), and otherwise on the mesh section.
    It returns (engine problem, physics by input name, engine variable names by field name).
    """
    mesh = validated["mesh"]
    coordinate_system = mesh["coordinate_system"]
    transient = "time" in validated
    # A transient run and an eigenvalue study both take the time terms: the storage, the inertia
    # and the properties that they read.
    dynamic = transient or "eigenvalues" in validated
    if engine_mesh is None:
        engine_mesh = build_mesh(mesh)
    physics = validated.get("physics", {})
    models = user_model.prepare(validated, engine_mesh, user_model.parameter_names(validated))
    if not physics and not models:
        fail("physics", "the problem needs a physics, such as heat_conduction.")
    problem = Problem(engine_mesh, **_problem_options(validated, coordinate_system))

    properties = validated.get("properties", {})
    # The parameters of a sensitivity study, registered before the objects that read them.
    parameters = user_model.parameter_names(validated)
    for name, engine_name in parameters.items():
        problem.add_parameter(engine_name, float(properties[name]["value"]))
    gravity = _gravity(validated, physics, engine_mesh, coordinate_system)
    model_reads = set().union(*(model.reads for model in models))
    # A solid has inertia in an eigenvalue study, and in a transient run unless it neglects it.
    solid_inertia = physics.get("solid_mechanics", {}).get("inertia")
    if solid_inertia == "neglected" and not transient:
        fail(
            "physics.solid_mechanics.inertia",
            "a quasi-static solid neglects its inertia in a transient run, and the problem has no "
            "time section. An eigenvalue study takes the inertia.",
        )
    inertia = "eigenvalues" in validated or (transient and solid_inertia == "included")
    cohesive = any("cohesive_zone" in entry for entry in validated.get("interfaces", {}).values())
    rollers = any(
        isinstance(entries, dict) and "normal_displacement" in entries
        for entries in validated.get("boundary_conditions", {}).values()
    )
    view = problem_view(
        dynamic, gravity is not None, physics, properties, "eigenvalues" in validated, transient
    )
    solid_formulation = None
    if "solid_mechanics" in physics:
        solid_formulation = _solid_formulation(
            physics["solid_mechanics"], engine_mesh, coordinate_system, "physics.solid_mechanics"
        )
    reads = {
        name: physics_functions[name](view, **_physics_options(name, entry, solid_formulation))
        for name, entry in physics.items()
    }
    physics_reads = _check_properties(reads, properties, model_reads)

    initial = _initial_values(validated)
    _check_fields(validated, physics, models, transient, initial)
    setting = _physics_setting(
        properties,
        initial,
        transient,
        dynamic,
        engine_mesh,
        coordinate_system,
        gravity,
        "heat_conduction" in physics,
        {key: value for key, value in validated.get("loads", {}).items() if key != point_loads_key},
        solid_formulation,
        _isotropic_continuum(properties, solid_formulation),
        inertia,
        cohesive,
        rollers,
        context(validated, complete=True).functions,
        _temperature_start(validated),
    )
    engine_physics = {
        name: _add_physics(problem, setting, name, entry, reads[name]["needed"])
        for name, entry in physics.items()
    }
    # The engine's names of the variables of each field, which the formulas take.
    variables = _variables(engine_physics, coordinate_system)
    user_model.add_variables(problem, models, initial, variables)
    heat_needed = reads.get("heat_conduction", {}).get("needed", ())
    _check_parameters(parameters, setting, physics_reads, heat_needed, model_reads)
    _add_properties(problem, setting, mesh, physics_reads, heat_needed, variables, parameters)
    _add_thermal_expansion(problem, engine_physics, properties, coordinate_system, variables)
    _add_nonisothermal_flow(problem, engine_physics, properties, gravity)
    user_model.add(
        problem, models, variables, dynamic, engine_mesh.dimension, _postprocessed_fields(validated)
    )
    # The conditions and the interfaces of a solid add variables of their own, such as the contact
    # pressure, which the postprocessors and the output read by their standard names.
    before = set(problem._problem.variable_names())
    _add_boundary_conditions(
        validated.get("boundary_conditions", {}),
        engine_physics,
        variables,
        coordinate_system,
        problem,
        models,
        validated,
    )
    _add_interfaces(validated, engine_physics, variables, problem, models)
    _add_point_loads(validated, engine_physics, variables, problem)
    _add_condition_variables(problem, before, variables)
    return problem, engine_physics, variables


@dataclass
class _physics_setting:
    """What the physics of the input read when they are added: the properties, the initial
    values, whether the run is transient, whether it takes the time terms (dynamic, which an
    eigenvalue study takes too), the engine's mesh, the coordinate system, the gravity or None,
    whether the problem has heat_conduction (heated), the loads section, the formulation of the
    solid resolved from the mesh, whether the solid reads its isotropic moduli from property
    objects (elastic_objects), and whether it has inertia: in an eigenvalue study, and in a
    transient run unless it neglects it, whether the problem has a cohesive zone or a roller,
    which take the moduli as one constant, the functions of your own of the tree, by name,
    which a strain_energy may call, and the start of the temperature of a steady solve."""

    properties: dict
    initial: dict
    transient: bool
    dynamic: bool
    engine_mesh: object
    coordinate_system: str
    gravity: list | None
    heated: bool
    loads: dict
    solid_formulation: str | None
    elastic_objects: bool
    inertia: bool
    cohesive: bool
    rollers: bool
    functions: dict
    temperature_start: float


def _physics_options(name: str, entry: dict, solid_formulation) -> dict:
    """The options of one physics as its function in physics_options takes them: those of the
    entry, with the formulation of a solid resolved from the mesh."""
    options = dict(entry)
    if name == "solid_mechanics":
        options["formulation"] = solid_formulation
    return options


def _one_constant_modulus(properties: dict) -> bool:
    """Whether the Young modulus and the Poisson ratio are each one constant in every block."""
    return all(
        name in properties
        and not properties[name]["blocks"]
        and isinstance(properties[name]["value"], (int, float))
        for name in ("Young_modulus", "Poisson_ratio")
    )


def _isotropic_continuum(properties: dict, formulation) -> bool:
    """Whether the solid is a continuum of an isotropic elastic material whose moduli vary, by
    block or as a formula, which its stress object reads from property objects. Moduli that are
    one constant everywhere, an anisotropic continuum, a structure and a member take their
    moduli as values of the physics."""
    return (
        formulation in continuum_formulations
        and "elastic_stiffness" not in properties
        and not _list_valued(properties, "Young_modulus")
        and not _one_constant_modulus(properties)
    )


def _list_valued(properties: dict, name: str) -> bool:
    """Whether a property is given as a list of constants, in every block or in one."""
    entry = properties.get(name)
    if entry is None:
        return False
    return any(isinstance(value, list) for value in [entry["value"], *entry["blocks"].values()])


def _problem_options(validated: dict, coordinate_system: str) -> dict:
    """The keywords of the engine's Problem: the coordinate system, and the method when the input
    gives it."""
    options = {"coordinate_system": coordinate_system} if coordinate_system != "cartesian" else {}
    if "method" in validated:
        options["method"] = validated["method"]
    return options


def _check_fields(validated: dict, physics: dict, models: list, transient: bool, initial: dict):
    """Stops the run at a model that does not fit the fields of the physics, at the states of a
    model in a transient run with mesh_adaptivity, and at an initial condition of a field that no
    physics or model solves for."""
    solved = {field for name in physics for field in physics_fields[name]}
    user_model.check(models, solved, transient, initial)
    if transient and "mesh_adaptivity" in validated and any(model.law.states() for model in models):
        fail(
            "mesh_adaptivity",
            "the states of a model live at the integration points, which a new mesh does not "
            "keep, so a transient problem with states takes no mesh_adaptivity.",
        )
    solved |= {model.unknown for model in models}
    for key in initial:
        if key not in solved:
            fail(join("initial_conditions", key), f"no physics of the problem solves for {key}.")


def _object_properties(setting: _physics_setting, physics_reads: set, heat_needed) -> list:
    """The properties that become property objects, which the kernels read by name: those of
    property_objects that the physics read, and those that the kernels of heat_conduction read
    (heat_needed) with the source of heat, a property that the source term reads."""
    heat_objects = [*heat_needed, "volumetric_heat_source"]
    objects = [
        name
        for name in property_objects
        if setting.elastic_objects or name not in ("Young_modulus", "Poisson_ratio")
    ]
    return [
        name
        for name in setting.properties
        if name in physics_reads and (name in objects or name in heat_objects)
    ]


def _check_parameters(
    parameters: dict, setting: _physics_setting, physics_reads: set, heat_needed, model_reads
) -> None:
    """A parameter of a sensitivity study is a property that a property object or a model reads,
    whose value the engine varies by its name. A property that a physics takes as a number of its
    own, such as a constant Young modulus, is refused at its key."""
    lowered = {*_object_properties(setting, physics_reads, heat_needed), *model_reads}
    for index, name in enumerate(parameters):
        if name not in lowered:
            fail(
                f"sensitivities.parameters[{index}]",
                f"the physics take {name} as a number of their own, which the adjoint does not "
                "vary. A parameter is a property that the kernels read by name: the "
                "thermal_conductivity, volumetric_heat_source, density and specific_heat_capacity "
                "of heat_conduction, or a property that a model reads.",
            )


def _add_properties(
    problem,
    setting: _physics_setting,
    mesh: dict,
    physics_reads: set,
    heat_needed,
    variables,
    parameters: dict,
) -> None:
    """Adds the property objects that the kernels read (_object_properties). A parameter of a
    sensitivity study becomes a property object that reads the parameter by its engine name."""
    for name in _object_properties(setting, physics_reads, heat_needed):
        if name in parameters:
            problem.add_property("parsed", property_name=name, expression=parameters[name])
            if name == "volumetric_heat_source":
                problem.add_kernel("body_force", variable="temperature", source=name)
            continue
        _add_property(
            problem,
            mesh,
            setting.engine_mesh,
            name,
            setting.properties[name],
            setting.coordinate_system,
            variables,
        )


def _add_thermal_expansion(
    problem, engine_physics: dict, properties: dict, coordinate_system: str, variables: dict
) -> None:
    """Adds the thermal expansion of the solid by the temperature of heat_conduction, when the
    input gives the linear expansion coefficient and the stress-free temperature."""
    expansion = [
        key
        for key in ("linear_expansion_coefficient", "stress_free_temperature")
        if key in properties
    ]
    if len(expansion) == 1:
        fail(
            join("properties", expansion[0]),
            "a thermal expansion takes linear_expansion_coefficient and stress_free_temperature "
            f"together, and the input gives only {expansion[0]}.",
        )
    if expansion and "heat_conduction" not in engine_physics:
        fail(
            "properties.linear_expansion_coefficient",
            "a thermal expansion follows the temperature of heat_conduction, which the problem "
            "does not have.",
        )
    if "heat_conduction" not in engine_physics or "linear_expansion_coefficient" not in properties:
        return
    if "solid_mechanics" not in engine_physics:
        fail(
            "properties.linear_expansion_coefficient",
            "the thermal expansion needs solid_mechanics.",
        )
    problem.add_coupling(
        "thermal_expansion",
        heat_conduction=engine_physics["heat_conduction"],
        solid_mechanics=engine_physics["solid_mechanics"],
        linear_expansion_coefficient=_expansion_coefficient(
            properties,
            coordinate_system,
            variables,
            engine_physics["solid_mechanics"].formulation,
        ),
        stress_free_temperature=constant_everywhere(properties, "stress_free_temperature"),
    )


def _add_nonisothermal_flow(problem, engine_physics: dict, properties: dict, gravity) -> None:
    """Couples heat_conduction and fluid_dynamics, when the problem has both. Under gravity the
    fluid takes the Boussinesq force -rho beta (T - T_0) g, on top of its weight rho g, which
    the flow took with its density at T_0."""
    if "heat_conduction" not in engine_physics or "fluid_dynamics" not in engine_physics:
        return
    buoyancy = {}
    if gravity is not None:
        buoyancy = {
            "gravity": gravity,
            **{
                name: constant_everywhere(properties, name)
                for name in ("volumetric_expansion_coefficient", "reference_temperature")
            },
        }
    problem.add_coupling(
        "nonisothermal_flow",
        heat_conduction=engine_physics["heat_conduction"],
        fluid_dynamics=engine_physics["fluid_dynamics"],
        **buoyancy,
    )


def _postprocessed_fields(validated: dict) -> set:
    """The fields and the quantities of the models that the postprocessors read."""
    return {
        definition[reduction]
        for definition in validated.get("postprocessors", {}).values()
        for reduction in field_reductions
        if reduction in definition
    }


def _initial_values(validated: dict) -> dict:
    """The initial conditions as the engine takes them: a number, or the text of a formula of the
    coordinates, for each field or component."""
    coordinate_system = validated["mesh"]["coordinate_system"]
    tree_context = context(validated, complete=True)
    result = {}
    for name, value in validated.get("initial_conditions", {}).items():
        path = join("initial_conditions", name)
        unit = tree_context.quantity_of(name, path)[1]
        if isinstance(value, list):
            result[name] = [
                _initial_value(entry, unit, f"{path}[{index}]", coordinate_system)
                for index, entry in enumerate(value)
            ]
        else:
            result[name] = _initial_value(value, unit, path, coordinate_system)
    return result


def _initial_value(value, unit: str, path: str, coordinate_system: str):
    if isinstance(value, (int, float)):
        return float(value)
    return engine_formula(value, unit, path, coordinate_system)


def _gravity(validated: dict, physics: dict, engine_mesh, coordinate_system: str):
    """The gravitational acceleration of the input in m/s^2, one value per direction of space, or
    None.  The solid and the flow take its force rho g.  A body force along the radius would
    break the symmetry of an axisymmetric problem, so there it acts along the axis alone."""
    if "gravity" not in validated:
        return None
    g = list(validated["gravity"])
    if len(g) != engine_mesh.dimension:
        fail(
            "gravity",
            f"gravity takes one acceleration per direction of the mesh, which has "
            f"{engine_mesh.dimension}, and the input gives {len(g)}.",
        )
    if not {"solid_mechanics", "fluid_dynamics"} & set(physics):
        fail("gravity", "no physics of the problem reads gravity: it acts on solids and flows.")
    if coordinate_system == "axisymmetric" and g[0] != 0.0:
        fail(
            "gravity",
            "in axisymmetric coordinates gravity acts along the axis z, so its radial component "
            "is 0.",
        )
    return g


def _check_properties(reads: dict, properties: dict, model_reads: set) -> set:
    """A property that no physics or model reads, or one that a physics needs and the input leaves
    out, stops the run. `reads` holds what each physics function returns. It returns the
    properties that the physics read. A model takes the properties it reads into its own terms."""
    needed, readable = {}, set()
    for name, read in reads.items():
        for property_name in read["needed"]:
            needed.setdefault(property_name, name)
        readable.update(read["needed"], read["optional"])
    for property_name, physics_name in needed.items():
        if property_name not in properties:
            fail("properties", f"{physics_name} needs the property {property_name}.")
    for property_name in properties:
        if property_name not in readable and property_name not in model_reads:
            reader = "physics or model" if model_reads else "physics"
            hint = property_hints.get(property_name, "") if "solid_mechanics" in reads else ""
            fail(
                join("properties", property_name),
                f"no {reader} of the problem reads this property.{hint}",
            )
    return readable


def _add_property(
    problem, mesh, engine_mesh, name: str, entry: dict, coordinate_system: str, variables: dict
) -> None:
    """One property object per block: a constant, a formula or a table of one input."""
    path = join("properties", name)
    values = {generated_block: entry["value"]} if not entry["blocks"] else entry["blocks"]
    for block, value in values.items():
        block_path = path if not entry["blocks"] else join(path, block)
        restriction = (
            block_restriction(mesh, engine_mesh, block, block_path) if entry["blocks"] else {}
        )
        if isinstance(value, (int, float)):
            problem.add_property("constant", properties={name: float(value)}, **restriction)
        elif isinstance(value, dict):
            table = value["table"]
            argument = table["inputs"][0]
            node = parse(argument["name"], None, coordinate_system)
            problem.add_property(
                "table",
                property_name=name,
                argument=write_expression(node, block_path, variables),
                argument_values=argument["values"],
                values=table["values"],
                **restriction,
            )
        else:
            expression = engine_value(
                value, entry["unit"], block_path, coordinate_system, variables
            )
            problem.add_property("parsed", property_name=name, expression=expression, **restriction)
        if name == "volumetric_heat_source":
            problem.add_kernel("body_force", variable="temperature", source=name, **restriction)


def _add_physics(problem, setting: _physics_setting, name: str, entry: dict, needed):
    """Adds one physics of the input, with the names of the properties it reads from property
    objects and the numbers of the others. `needed` lists the properties that its physics
    function needs."""
    if name == "heat_conduction":
        return _add_heat_conduction(problem, setting, entry, needed)
    # The density of the solid or the fluid, and its weight rho g per volume.
    density = constant_everywhere(setting.properties, "density") if "density" in needed else None
    weight = (
        None
        if density is None or setting.gravity is None
        else [density * g for g in setting.gravity]
    )
    if name == "solid_mechanics":
        return _add_solid_mechanics(problem, setting, entry, density, weight)
    return _add_fluid_dynamics(problem, setting, entry, density, weight)


def _add_heat_conduction(problem, setting: _physics_setting, entry: dict, needed):
    """Adds heat_conduction, which reads its properties from property objects by their names, with
    the advection scheme of the heat that a flow carries."""
    options = {"thermal_conductivity": engine_text("thermal_conductivity")}
    if "advection_scheme" in entry:
        options["advection_scheme"] = entry["advection_scheme"]
    # The heat capacity stores heat in time and carries it with a flow.
    if "density" in needed:
        options.update(
            density=engine_text("density"),
            specific_heat_capacity=engine_text("specific_heat_capacity"),
        )
    if setting.transient and "temperature" not in setting.initial:
        fail(
            "initial_conditions",
            "a transient heat_conduction needs the initial temperature, such as temperature: "
            "293.15 K.",
        )
    options["initial_condition"] = setting.initial.get("temperature", setting.temperature_start)
    return problem.add_physics("heat_conduction", **options)


def _temperature_start(validated: dict) -> float:
    """The start of Newton's method for the temperature of a steady solve without an initial
    temperature: the mean of the constant temperatures that the boundary conditions give, the
    temperatures held on boundaries and at points and the ambient temperatures of convection and
    radiation, and 0 K when they give none. An absolute temperature is positive, and a
    conductivity, a table or a law of the temperature may hold above 0 K only, so the start lies
    among the temperatures of the problem."""
    values = []
    for entries in validated.get("boundary_conditions", {}).values():
        if not isinstance(entries, dict):
            continue
        values.append(entries.get("temperature"))
        for key in ("convection", "radiation"):
            values.append(_mapping(entries.get(key)).get("ambient_temperature"))
    values = [value for value in values if isinstance(value, float)]
    return sum(values) / len(values) if values else 0.0


def _mapping(value) -> dict:
    return value if isinstance(value, dict) else {}


def _add_solid_mechanics(problem, setting: _physics_setting, entry: dict, density, weight):
    """Adds solid_mechanics: its formulation and kinematics, the geometry of a structure or a
    member, its elasticity, its material laws or its section, its loads, its density in a run
    with time terms, its damping and its body force with its weight under gravity."""
    properties = setting.properties
    formulation = setting.solid_formulation
    initial = setting.initial
    if setting.gravity is not None and formulation in STRUCTURAL:
        fail(
            "gravity",
            f"the {formulation} takes its distributed loads in the loads section, so it takes no "
            "gravity.",
        )
    # A solid with inertia has the second time derivative of its displacement, so a transient
    # run starts from its displacement and its rate.
    moving = setting.transient and setting.inertia
    for key in ("displacement", "displacement_rate"):
        if key in initial and not moving:
            fail(
                join("initial_conditions", key),
                f"an initial {key} is the start of a transient run with inertia, so it needs the "
                "time section, and the solid takes no inertia: neglected.",
            )
    missing = [key for key in ("displacement", "displacement_rate") if key not in initial]
    if moving and missing:
        fail(
            "initial_conditions",
            "a transient solid_mechanics with inertia needs the initial displacement and "
            f"displacement_rate, and the input gives no {' and no '.join(missing)}. A solid at "
            "rest in its unloaded shape starts from 0 m and 0 m/s in every component. A "
            "quasi-static run takes inertia: neglected and no initial conditions.",
        )
    options = {"formulation": formulation, "kinematics": entry["kinematics"]}
    geometry = ("theory", "beam_formulation", "thickness", "cross_section", "orientation")
    options.update({key: entry[key] for key in geometry if key in entry})
    if formulation in STRUCTURAL:
        options.update(_section(properties, entry, formulation, setting))
    elif formulation in MEMBERS:
        options.update(_member(properties, entry, formulation, setting.coordinate_system))
    else:
        options.update(_continuum(properties, entry, formulation, setting))
    options.update(_loads(setting.loads, setting.coordinate_system))
    # The density and the weight are per volume of the undeformed body at finite strain.
    if setting.inertia:
        options["density"] = density
    damping = {
        name: constant_everywhere(properties, name)
        for name in damping_properties
        if name in properties
    }
    if damping:
        options["damping"] = damping
    force = _body_force(properties, weight, formulation, setting.coordinate_system)
    if force is not None:
        options["body_force_density"] = force
    start = {
        key: list(initial[key]) for key in ("displacement", "displacement_rate") if key in initial
    }
    if start:
        options["initial_condition"] = start
    return problem.add_physics("solid_mechanics", **options)


def _number_or_formula(value, unit: str, path: str, coordinate_system: str):
    """A constant as a number, and a formula as the engine's text of it."""
    if isinstance(value, (int, float)):
        return float(value)
    return engine_formula(value, unit, path, coordinate_system)


def _listed_everywhere(properties: dict, name: str) -> list:
    """A property of a list of constants, or of a matrix, that the engine takes as one value of
    the physics, so the same in every block."""
    entry = properties[name]
    if entry["blocks"] or not isinstance(entry["value"], list):
        fail(
            join("properties", name),
            f"the engine takes {name} as one value of the solid, so it is one list of "
            "constants, the same in every block.",
        )
    return entry["value"]


def _reads_temperature(value) -> bool:
    """Whether a validated formula reads the temperature field."""
    node = getattr(value, "node", None)
    return node is not None and any(
        leaf.kind == "field" and leaf.name == "temperature" for leaf in graph.leaves(node)
    )


def _section(properties: dict, entry: dict, formulation: str, setting: _physics_setting) -> dict:
    """The section of a beam, a plate or a circular plate: its material, which the kernels
    integrate through the cross_section or the thickness, or its section stiffnesses, as of a
    laminated section, and the elastic foundation under it."""
    path = join("physics", "solid_mechanics")
    names = section_stiffnesses[formulation]
    axial, coupling, bending, shear = names
    theory = entry["theory"]
    given = [name for name in names if name in properties]
    options = {}
    if given:
        if "Young_modulus" in properties:
            fail(
                "properties.Young_modulus",
                "the section stiffnesses describe the section, so it takes no Young_modulus.",
            )
        for key in ("thickness", "cross_section"):
            if key in entry:
                fail(
                    join(path, key),
                    f"the section stiffnesses describe the section, so it takes no {key}.",
                )
        if setting.inertia:
            fail(
                path,
                f"the inertia of a {formulation} takes its geometry, the thickness or the "
                "cross_section, and a section given by its stiffnesses has none.",
            )
        needed = [axial, bending] + ([shear] if theory in ("Timoshenko", "first_order") else [])
        missing = [name for name in needed if name not in properties]
        if missing:
            fail(
                "properties",
                f"the {formulation} of the {theory} theory given by its section stiffnesses "
                f"needs {' and '.join(missing)} as well. The {coupling} may be left out: it is "
                "0 for a section symmetric about its mid-surface.",
            )
        for name in given:
            if name not in (*needed, coupling):
                fail(join("properties", name), f"the {theory} theory has no {name}.")
        options.update({name: constant_everywhere(properties, name) for name in given})
    else:
        value = _value_everywhere(properties, "Young_modulus", formula=True)
        options["Young_modulus"] = _number_or_formula(
            _section_height(value, formulation),
            "Pa",
            "properties.Young_modulus",
            setting.coordinate_system,
        )
        geometry = "cross_section" if formulation == "beam" else "thickness"
        if geometry not in entry:
            fail(
                path,
                f"a {formulation} given by its material needs its {geometry}, through which the "
                "material law is integrated.",
            )
    if "Poisson_ratio" in properties:
        options["Poisson_ratio"] = constant_everywhere(properties, "Poisson_ratio")
    foundation = foundations[formulation]
    if foundation in properties:
        options[foundation] = constant_everywhere(properties, foundation)
    return options


def _member(properties: dict, entry: dict, formulation: str, coordinate_system: str) -> dict:
    """The material and the geometry of a truss, whose bars carry the axial force alone, or of a
    shell of flat facets."""
    path = join("physics", "solid_mechanics")
    geometry = "cross_section" if formulation == "truss" else "thickness"
    if geometry not in entry:
        what = (
            "the area of its bars, {area: 1 cm^2}"
            if geometry == "cross_section"
            else "its thickness"
        )
        fail(path, f"a {formulation} needs {geometry}, {what}.")
    if formulation == "truss":
        return {"Young_modulus": constant_everywhere(properties, "Young_modulus")}
    value = _value_everywhere(properties, "Young_modulus", formula=True)
    return {
        "Young_modulus": _number_or_formula(
            value, "Pa", "properties.Young_modulus", coordinate_system
        ),
        "Poisson_ratio": constant_everywhere(properties, "Poisson_ratio"),
    }


def _continuum(properties: dict, entry: dict, formulation: str, setting: _physics_setting) -> dict:
    """The elasticity and the material laws of a continuum. An isotropic material reads its
    moduli from property objects. An orthotropic one takes three Young moduli, three Poisson
    ratios and three shear moduli in its material axes, and a fully anisotropic one its 6 x 6
    elastic_stiffness, each turned by the orientation of the material axes."""
    path = join("physics", "solid_mechanics")
    options = {}
    orthotropic = _list_valued(properties, "Young_modulus")
    anisotropic = orthotropic or "elastic_stiffness" in properties
    if "elastic_stiffness" in properties:
        for name in ("Young_modulus", "Poisson_ratio", "shear_modulus"):
            if name in properties:
                fail(
                    join("properties", name),
                    "an anisotropic material takes its elastic_stiffness or its moduli, not both.",
                )
        options["elastic_stiffness"] = _listed_everywhere(properties, "elastic_stiffness")
    elif orthotropic:
        for name in ("Poisson_ratio", "shear_modulus"):
            if not _list_valued(properties, name):
                fail(
                    join("properties", name),
                    "an orthotropic material takes three Young moduli E1, E2, E3, three Poisson "
                    "ratios nu12, nu13, nu23 and three shear moduli G12, G13, G23, each a list.",
                )
        options.update(
            {
                name: _listed_everywhere(properties, name)
                for name in ("Young_modulus", "Poisson_ratio", "shear_modulus")
            }
        )
    else:
        if "shear_modulus" in properties:
            fail(
                "properties.shear_modulus",
                "the shear moduli belong to an orthotropic material of three Young moduli, and an "
                "isotropic material takes its shear modulus from Young_modulus and Poisson_ratio.",
            )
        if _list_valued(properties, "Poisson_ratio"):
            fail(
                "properties.Poisson_ratio",
                "three Poisson ratios belong to an orthotropic material of three Young moduli.",
            )
        if not setting.elastic_objects:
            for name in ("Young_modulus", "Poisson_ratio"):
                options[name] = float(properties[name]["value"])
        else:
            _refuse_varying_moduli(properties, setting)
    if anisotropic and entry["kinematics"] == "finite":
        fail(join(path, "kinematics"), "an anisotropic material is available at small strain only.")
    if "orientation" in entry and not anisotropic and "Hill_coefficients" not in properties:
        fail(
            join(path, "orientation"),
            "the material axes turn an anisotropic elasticity or Hill's coefficients, and the "
            "material has neither.",
        )
    options.update(_material_laws(properties, entry, formulation, setting, anisotropic))
    return options


def _refuse_varying_moduli(properties: dict, setting: _physics_setting) -> None:
    """Refuses moduli that vary, by block or as a formula, where the engine takes them as one
    constant: Hill's equivalent stress, a cohesive zone, whose stiffness 50 E / h is that of the
    Young modulus E, and a roller, whose equations it scales."""
    for needs, what in (
        ("Hill_coefficients" in properties, "Hill's equivalent stress"),
        (setting.cohesive, "a cohesive zone, 50 E / h stiff before it opens,"),
        (setting.rollers, "a normal_displacement, whose equations E scales,"),
    ):
        if needs:
            fail(
                "properties.Young_modulus",
                f"{what} takes the Young modulus E and the Poisson ratio as one constant each, "
                "the same in every block.",
            )


def _material_laws(
    properties: dict, entry: dict, formulation: str, setting: _physics_setting, anisotropic: bool
) -> dict:
    """The material laws of a continuum, each assembled into the block the engine takes from the
    properties of its standard names: J2 plasticity with its isotropic hardening (yield_stress),
    its back stresses (kinematic_hardening_moduli, dynamic_recovery) and Hill's equivalent stress
    (Hill_coefficients), creep (creep_rate, grain_size, Hill_coefficients), generalized Maxwell
    viscoelasticity (the viscous moduli and times) and phase-field fracture (fracture_energy,
    phase_field_length). An elastic solid at finite strain takes its strain_energy, and a plastic
    or creeping one the rotated small-strain update."""
    path = join("physics", "solid_mechanics")
    coordinate_system = setting.coordinate_system
    finite = entry["kinematics"] == "finite"
    options = {}
    readers = []
    hill = (
        _listed_everywhere(properties, "Hill_coefficients")
        if "Hill_coefficients" in properties
        else None
    )
    if "yield_stress" in properties:
        value = _value_everywhere(properties, "yield_stress", formula=True)
        readers.append(("yield_stress", value))
        plasticity = {
            "yield_stress": engine_value(value, "Pa", "properties.yield_stress", coordinate_system)
        }
        if "kinematic_hardening_moduli" in properties:
            moduli = _listed_everywhere(properties, "kinematic_hardening_moduli")
            plasticity["kinematic_hardening_moduli"] = moduli
            if "dynamic_recovery" in properties:
                recovery = _listed_everywhere(properties, "dynamic_recovery")
                if len(recovery) != len(moduli):
                    fail(
                        "properties.dynamic_recovery",
                        f"each back stress has a modulus and a dynamic recovery, and the "
                        f"properties give {len(moduli)} moduli and {len(recovery)} recoveries.",
                    )
                plasticity["dynamic_recovery"] = recovery
        elif "dynamic_recovery" in properties:
            fail(
                "properties.dynamic_recovery",
                "the dynamic recovery belongs to the back stresses of kinematic_hardening_moduli, "
                "which the properties do not give.",
            )
        if hill is not None:
            plasticity["Hill_coefficients"] = hill
        options["plasticity"] = plasticity
    else:
        for name in ("kinematic_hardening_moduli", "dynamic_recovery"):
            if name in properties:
                fail(
                    join("properties", name),
                    "a back stress belongs to plasticity, which the yield_stress turns on, and "
                    "the properties give no yield_stress.",
                )
    if "creep_rate" in properties:
        value = _value_everywhere(properties, "creep_rate", formula=True)
        readers.append(("creep_rate", value))
        creep = {
            "creep_rate": engine_value(value, "1/s", "properties.creep_rate", coordinate_system)
        }
        if "grain_size" in properties:
            creep["grain_size"] = constant_everywhere(properties, "grain_size")
        if hill is not None:
            creep["Hill_coefficients"] = hill
        options["creep"] = creep
    elif "grain_size" in properties:
        fail(
            "properties.grain_size",
            "the grain size is read by the creep_rate, which the properties do not give.",
        )
    if hill is not None and not readers:
        fail(
            "properties.Hill_coefficients",
            "Hill's coefficients give the equivalent stress of plasticity or creep, and the "
            "properties give neither a yield_stress nor a creep_rate.",
        )
    for name, value in readers:
        if _reads_temperature(value):
            if not setting.heated:
                fail(
                    join("properties", name),
                    f"the {name.replace('_', ' ')} reads the temperature, which heat_conduction "
                    "solves for, and the problem has no heat_conduction.",
                )
            options["temperature"] = "temperature"
    inelastic = bool(readers)
    viscous = {
        name: _listed_everywhere(properties, name)
        for name in viscous_properties
        if name in properties
    }
    if viscous:
        for moduli, times in zip(viscous_properties[::2], viscous_properties[1::2]):
            if (moduli in viscous) != (times in viscous):
                missing = times if moduli in viscous else moduli
                fail(
                    "properties",
                    "each viscous branch has a modulus and a time, so the properties need "
                    f"{missing}.",
                )
            if moduli in viscous and len(viscous[moduli]) != len(viscous[times]):
                fail(
                    join("properties", times),
                    f"each viscous branch has a modulus and a time, and the properties give "
                    f"{len(viscous[moduli])} {moduli} and {len(viscous[times])} {times}.",
                )
        if inelastic:
            fail(
                join("properties", next(iter(viscous))),
                "viscoelasticity acts without plasticity and creep.",
            )
        if formulation == "plane_stress":
            fail(
                join("properties", next(iter(viscous))),
                "viscoelasticity in plane_stress is not available.",
            )
        if finite:
            fail(join(path, "kinematics"), "viscoelasticity is available at small strain only.")
        options["viscoelasticity"] = viscous
    fracture = [name for name in fracture_properties if name in properties]
    if fracture:
        if len(fracture) == 1:
            other = next(name for name in fracture_properties if name not in fracture)
            fail("properties", f"phase-field fracture takes {fracture[0]} and {other} together.")
        if formulation not in fracture_formulations:
            fail(
                "properties.fracture_energy",
                "phase-field fracture is available in "
                + ", ".join(fracture_formulations)
                + f" problems, and the solid has formulation {formulation}.",
            )
        if inelastic or viscous or anisotropic or finite:
            fail(
                "properties.fracture_energy",
                "phase-field fracture is available for an elastic isotropic material at small "
                "strain.",
            )
        options["phase_field_fracture"] = {
            name: constant_everywhere(properties, name) for name in fracture_properties
        }
    if finite and inelastic and formulation == "plane_stress":
        fail(
            join(path, "kinematics"),
            "a plastic or creeping solid at finite strain takes the rotated small-strain update, "
            "which is available in plane_strain, axisymmetric and three_dimensional problems. "
            "plane_stress takes finite strain with an elastic strain_energy.",
        )
    if finite and not inelastic:
        options["strain_energy"] = _strain_energy(
            entry["strain_energy"], join(path, "strain_energy"), setting.functions
        )
    return options


def _body_force(properties: dict, weight, formulation, coordinate_system: str):
    """The body force per volume of a solid or a fluid: the property body_force_density, one
    constant or formula per component, and the weight rho g under gravity. A structure takes its
    loads in the loads section, and a truss or a shell takes constants. A fluid has no
    formulation of a solid (None)."""
    given = properties.get("body_force_density")
    if given is None and weight is None:
        return None
    path = "properties.body_force_density"
    forces = []
    if given is not None:
        if given["blocks"] or not isinstance(given["value"], list):
            fail(
                path,
                "the body force is one list of values, one per component, the same in every block.",
            )
        forces = [
            _number_or_formula(value, "N/m^3", f"{path}[{index}]", coordinate_system)
            for index, value in enumerate(given["value"])
        ]
        if formulation in MEMBERS and not all(isinstance(force, float) for force in forces):
            fail(path, f"the body force of a {formulation} is one constant per direction of space.")
    if weight is None:
        return forces
    if not forces:
        return list(weight)
    if len(forces) != len(weight):
        fail(path, f"the body force takes {len(weight)} values, one per direction of gravity.")
    return [
        force + g if isinstance(force, float) else engine_text(f"({force}) + ({g!r})")
        for force, g in zip(forces, weight)
    ]


def _loads(loads: dict, coordinate_system: str) -> dict:
    """The distributed loads of a structure and the axial force of a generalized plane strain
    body, each a number or the engine's text of a formula in its unit."""
    result = {}
    for key, value in loads.items():
        path = join("loads", key)
        unit = units.standard_names()[key].unit
        if isinstance(value, list):
            result[key] = [
                _number_or_formula(item, unit, f"{path}[{index}]", coordinate_system)
                for index, item in enumerate(value)
            ]
        else:
            result[key] = _number_or_formula(value, unit, path, coordinate_system)
    return result


# The options of fluid_dynamics that the input passes to the engine as they are.
flow_options = (
    "formulation",
    "penalty_parameter",
    "viscous_form",
    "time_integration",
    "time_order",
)


def _add_fluid_dynamics(problem, setting: _physics_setting, entry: dict, density, weight):
    """Adds fluid_dynamics, with its density, its viscosity, its weight under gravity and the
    options of its formulation and of its time integration."""
    options = {
        "density": density,
        "dynamic_viscosity": constant_everywhere(setting.properties, "dynamic_viscosity"),
        **{key: entry[key] for key in flow_options if key in entry},
    }
    force = _body_force(setting.properties, weight, None, setting.coordinate_system)
    if force is not None:
        options["body_force_density"] = force
    initial = setting.initial
    if setting.transient and "velocity" not in initial:
        fail(
            "initial_conditions",
            "a transient fluid_dynamics needs the initial velocity, such as velocity: [0 m/s, "
            "0 m/s] for a fluid at rest. The pressure follows from the velocity, so its initial "
            "value is optional.",
        )
    flow_initial = {key: initial[key] for key in ("velocity", "pressure") if key in initial}
    if flow_initial:
        options["initial_condition"] = flow_initial
    return problem.add_physics("fluid_dynamics", **options)


def _section_height(value, formulation):
    """A formula of the material of a circular plate in the engine's coordinates. The input names
    the coordinates r and z in axisymmetric coordinates, and z is the height above the
    mid-surface of a structure, which the engine reads as its coordinate z, while it reads the
    axial coordinate of a body of revolution as y. So the z of a circular plate becomes the
    engine's z. A beam and a plate have z among their coordinates, and take it as it is."""
    node = getattr(value, "node", None)
    if formulation != "circular_plate" or node is None:
        return value
    heights, pending, seen = {}, [node], set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        if current.kind == "component" and current.operands[0].kind == "position":
            if current.component == (1,):
                heights[current] = graph.position_component(2)
        elif current.kind == "position_component" and current.direction == 1:
            heights[current] = graph.position_component(2)
        pending.extend(current.operands)
    return formula_text(str(value), graph.substitute(node, heights)) if heights else value


def _expansion_coefficient(
    properties: dict, coordinate_system: str, variables: dict, solid_formulation=None
):
    """The linear expansion coefficient of the thermal expansion as the engine takes it: a number,
    or the text of a formula of the temperature, the other fields and the coordinates. It is the
    secant coefficient between the stress-free temperature and the temperature, one value of the
    solid, so it is the same in every block and takes no table."""
    path = join("properties", "linear_expansion_coefficient")
    entry = properties["linear_expansion_coefficient"]
    value = _value_everywhere(properties, "linear_expansion_coefficient", formula=True)
    if isinstance(value, (int, float)):
        return float(value)
    value = _section_height(value, solid_formulation)
    return engine_formula(value, entry["unit"], path, coordinate_system, variables)


def _strain_energy(text: str, path: str, functions: dict):
    """The strain_energy of solid_mechanics for that of the input: a named law, or the formula
    of the energy per unit volume in the invariants of the elastic part of the deformation,
    which the engine differentiates."""
    if text in HYPERELASTIC:
        return text
    return strain_energy_formula(text, path, functions)


# The mesh that each structural formulation takes: its dimension and its coordinate system.
structural_meshes = {
    "beam": (1, "cartesian", "a segment along x"),
    "plate": (2, "cartesian", "a plane mesh of the mid-plane"),
    "circular_plate": (1, "axisymmetric", "a segment along the radius in axisymmetric coordinates"),
}


def _solid_formulation(entry: dict, engine_mesh, coordinate_system: str, path: str) -> str:
    """The formulation of the solid on its mesh. The mesh sets that of a continuum in three
    dimensions (three_dimensional) and in axisymmetric coordinates (axisymmetric). A plane
    continuum takes plane_strain, plane_stress or generalized_plane_strain, which the input
    gives. A structure and a member take the mesh of their theory."""
    given = entry.get("formulation")
    dimension, space = engine_mesh.dimension, engine_mesh.space_dimension
    key = join(path, "formulation")
    if given in MEMBERS:
        if coordinate_system == "axisymmetric":
            fail(key, f"a {given} takes cartesian coordinates.")
        if given == "truss" and dimension != 1:
            fail(key, "a truss takes a mesh of lines: a segment, or a mesh file of bars in space.")
        if given == "shell" and (dimension != 2 or space != 3):
            fail(key, "a shell takes a mesh file of a surface in three dimensions.")
        return given
    if space > dimension:
        fail(
            key,
            f"the mesh is a {'curve' if dimension == 1 else 'surface'} in a space of {space} "
            f"dimensions, so the solid takes formulation {'truss' if dimension == 1 else 'shell'}.",
        )
    if given in STRUCTURAL:
        needed_dimension, needed_coordinates, description = structural_meshes[given]
        if (dimension, coordinate_system) != (needed_dimension, needed_coordinates):
            fail(key, f"a {given} takes {description}.")
        return given
    implied = None
    if coordinate_system == "axisymmetric":
        implied = "axisymmetric"
    elif dimension == 3:
        implied = "three_dimensional"
    if implied is not None:
        if given not in (None, implied):
            fail(key, f"the mesh makes the solid {implied}, so it takes no formulation {given}.")
        return implied
    if dimension != 2:
        fail(
            path,
            "solid_mechanics on a segment takes formulation beam or truss, or circular_plate in "
            "axisymmetric coordinates.",
        )
    if given not in ("plane_strain", "plane_stress", "generalized_plane_strain"):
        fail(
            path,
            "a plane solid needs formulation: plane_strain, plane_stress or "
            "generalized_plane_strain.",
        )
    return given


def _solid_variables(names: list, coordinate_system: str) -> dict:
    """The fields of the variables of a solid: the components of a vector field, such as the
    displacement or the section rotation, under the name of the field, and every other variable,
    such as the bending moment, the damage or the axial strain strain_zz, under its own name."""
    standard = units.standard_names()
    fields = {}
    for name in names:
        split = units.split_component(name, coordinate_system)
        vector = (
            name not in standard
            and split is not None
            and split[0] in standard
            and standard[split[0]].shape == "vector"
        )
        fields.setdefault(split[0] if vector else name, []).append(name)
    return fields


def _variables(engine_physics: dict, coordinate_system: str) -> dict:
    """The engine's variable names of each field of the input."""
    variables = {}
    for name, physics in engine_physics.items():
        variables.update(_physics_variables(name, physics, coordinate_system))
    return variables


def _physics_variables(name: str, physics, coordinate_system: str) -> dict:
    """The engine's variable names of each field of one physics."""
    names = list(physics.variable_names())
    if name == "heat_conduction":
        return {"temperature": names[:1]}
    if name == "solid_mechanics":
        return _solid_variables(names, coordinate_system)
    variables = {"velocity": list(physics.velocities)}
    # The penalty formulation eliminates the pressure, so it has no pressure variable.
    if physics.pressure in names:
        variables["pressure"] = [physics.pressure]
    return variables


# Boundary conditions


def _add_boundary_conditions(
    conditions: dict,
    engine_physics: dict,
    variables: dict,
    coordinate_system: str,
    problem,
    models: list,
    validated: dict,
):
    # The unknown of a model takes its value, and its flux_name the outward normal flux. Their
    # formulas may read the names that the models declare.
    unknowns = {model.unknown: model for model in models}
    fluxes = {model.flux_name: model for model in models if model.flux_name is not None}
    symbols = user_model.formula_symbols(validated) if models else None
    owner = {
        field: name
        for name, physics in engine_physics.items()
        for field in _physics_variables(name, physics, coordinate_system)
    }
    solid = validated.get("physics", {}).get("solid_mechanics")
    formulation = engine_physics["solid_mechanics"].formulation if solid is not None else None
    for boundary, entries in conditions.items():
        boundary_path = join("boundary_conditions", boundary)
        if isinstance(entries, dict) and "point" in entries:
            _add_point_condition(
                boundary,
                entries,
                engine_physics,
                variables,
                owner,
                coordinate_system,
                problem,
                unknowns,
                symbols,
            )
            continue
        if entries == symmetry:
            if formulation in (*STRUCTURAL, *MEMBERS) and formulation != "beam":
                fail(
                    boundary_path,
                    f"a plane of symmetry of a {formulation} holds its own components, so give "
                    "them, such as displacement_x: 0 m with the section rotation about the "
                    "plane.",
                )
            _add_symmetry(boundary, engine_physics)
            continue
        for key, value in entries.items():
            path = join(boundary_path, key)
            if key == fixed:
                if solid is None:
                    fail(path, "a fixed support holds the displacement of solid_mechanics.")
                if value:
                    engine_physics["solid_mechanics"].add_boundary_condition(
                        fixed, boundary=boundary
                    )
                continue
            if key in axis_keys:
                continue  # The center and the axis belong to the angle or the torque
            if key in solid_conditions and solid is None:
                fail(path, f"the {key.replace('_', ' ')} acts on solid_mechanics.")
            if key in ("traction", "surface_pressure", "total_force") and formulation in STRUCTURAL:
                fail(
                    path,
                    f"a {formulation} takes its distributed loads in the loads section, and a "
                    "boundary condition holds its displacements and rotations.",
                )
            if key in ("angle", "torque", "normal_displacement"):
                _add_solid_condition(
                    engine_physics["solid_mechanics"], key, value, entries, boundary, path
                )
                continue
            if key in unknowns or key in fluxes:
                model = unknowns.get(key) or fluxes[key]
                unit = model.unit if key in unknowns else model.flux_unit
                text = engine_value(value, unit, path, coordinate_system, variables, symbols)
                add_boundary_condition(
                    problem, boundary, model.unknown, text, flux=key not in unknowns
                )
                continue
            conditions, physics_name = _engine_conditions(
                key, value, variables, owner, coordinate_system, path
            )
            # The expressions are lowered, so the physics take them as they are.
            for target, expression in conditions:
                engine_physics[physics_name].add_boundary_condition(
                    engine_text(f"{target} = {expression}"), boundary=boundary
                )


def _add_point_condition(
    name: str,
    entries: dict,
    engine_physics: dict,
    variables: dict,
    owner: dict,
    coordinate_system: str,
    problem,
    unknowns: dict,
    symbols,
) -> None:
    """A value at a point: each field of the entry, of a physics or the unknown of a model, held
    at the node of the mesh at its point, by the engine's point condition. The engine holds the
    node nearest to the point however far it is, so a point away from the nodes of the variable
    is refused with the nearest node."""
    path = join("boundary_conditions", name)
    mesh = problem.mesh
    if name in set(mesh.sideset_names()) | set(mesh.nodeset_names()):
        fail(
            path,
            f"'{name}' is a boundary of the mesh, and the entry holds a point. A value at a point "
            "takes a name of its own, such as reference_pressure.",
        )
    first_order = set()
    for physics in engine_physics.values():
        first_order |= set(getattr(physics, "_variable_order", dict)())
    for key, value in entries.items():
        if key == "point":
            continue
        key_path = join(path, key)

        def node(variable: str) -> list:
            return _node_at(
                entries["point"],
                mesh,
                join(path, "point"),
                "a value at a point holds a node of the mesh",
                corners=variable in first_order,
            )

        if key in unknowns:
            model = unknowns[key]
            text = engine_value(value, model.unit, key_path, coordinate_system, variables, symbols)
            problem.add_boundary_condition(
                "point_Dirichlet", variable=model.unknown, point=node(model.unknown), value=text
            )
            continue
        conditions, physics_name = _engine_conditions(
            key, value, variables, owner, coordinate_system, key_path
        )
        for variable, expression in conditions:
            engine_physics[physics_name].add_boundary_condition(
                engine_text(f"{variable} = {expression}"), point=node(variable)
            )


# The conditions of a boundary that only a solid takes.
solid_conditions = ("angle", "torque", "normal_displacement", "total_force", *axis_keys)
# The continua that turn about an axis: the axis z of a plane body, or any axis in three dimensions.
turning_formulations = ("plane_strain", "plane_stress", "three_dimensional")


def _physics_text(value) -> str:
    """A validated constant or formula as the text that a physics lowers itself: the SI number,
    or the formula as the input wrote it, which the physics reads in the same language."""
    return repr(float(value)) if isinstance(value, (int, float)) else str(value)


def _add_solid_condition(solid, key: str, value, entries: dict, boundary: str, path: str) -> None:
    """A rotation of the boundary by an angle, a torque on it, each about the axis through its
    center, or a roller that prescribes its displacement along the outward normal."""
    formulation = solid.formulation
    if key == "normal_displacement":
        if formulation in (*STRUCTURAL, *MEMBERS):
            fail(
                path,
                f"a roller holds a continuum along the normal of its boundary, and the solid has "
                f"formulation {formulation}, whose components are given one by one.",
            )
        solid.add_boundary_condition(f"normal_displacement = {_physics_text(value)}", boundary)
        return
    if formulation not in turning_formulations:
        fail(
            path,
            f"the {key} turns a boundary about an axis, which is available in plane_strain, "
            f"plane_stress and three_dimensional problems, and the solid has formulation "
            f"{formulation}.",
        )
    dimension = solid._dimension()
    boundary_path = path.rpartition(".")[0]
    center = entries["center"]
    if len(center) != dimension:
        fail(
            join(boundary_path, "center"),
            f"the center is a point of {dimension} coordinates, got {len(center)}.",
        )
    check_axis_dimension(entries, boundary_path, dimension, key)
    placement = {"center": list(center)}
    if "axis" in entries:
        placement["axis"] = list(entries["axis"])
    if key == "angle":
        solid.add_boundary_condition(
            "rigid_rotation", boundary=boundary, angle=_physics_text(value), **placement
        )
    else:
        solid.add_boundary_condition(f"torque = {_physics_text(value)}", boundary, **placement)


def _add_symmetry(boundary: str, engine_physics: dict) -> None:
    """A plane of symmetry, where each physics applies its own condition. The solid holds the
    displacement normal to the boundary at zero, and the flow the normal velocity, which leaves
    the tangential traction zero. The heat flux and the flux of a model, whose unknown is a
    scalar, are zero there, the natural condition of their equations, so they take no object."""
    for name in ("solid_mechanics", "fluid_dynamics"):
        if name in engine_physics:
            engine_physics[name].add_boundary_condition(symmetry, boundary=boundary)


def _engine_conditions(key, value, variables, owner, coordinate_system, path):
    """The engine's boundary conditions of one key of the input, each a pair of the quantity it
    sets and its lowered expression, and the physics they belong to."""
    if key in ("heat_flux", "convection", "radiation"):
        if "heat_conduction" not in owner.values():
            fail(path, "a heat flux needs heat_conduction.")
        return [("heat_flux", _heat_flux(key, value, coordinate_system, path))], "heat_conduction"
    if key == "surface_pressure":
        if "solid_mechanics" not in owner.values():
            fail(path, "a surface pressure needs solid_mechanics.")
        # The surface pressure on a boundary is the load -p n on the solid.
        return [
            ("surface_pressure", engine_value(value, "Pa", path, coordinate_system, variables))
        ], "solid_mechanics"
    if key == "traction":
        if "solid_mechanics" not in owner.values():
            fail(path, "a traction needs solid_mechanics.")
        components = [
            engine_value(component, "Pa", path, coordinate_system, variables)
            for component in _listed(value, path)
        ]
        return [("traction", f"[{', '.join(components)}]")], "solid_mechanics"
    if key == "total_force":
        components = [
            engine_value(component, "N", path, coordinate_system, variables)
            for component in _listed(value, path)
        ]
        return [("total_force", f"[{', '.join(components)}]")], "solid_mechanics"
    base_name, component = units.split_component(key, coordinate_system) or (key, ())
    if base_name not in owner:
        fail(path, f"no physics of the problem solves for {base_name}.")
    names = variables[base_name]
    unit = units.standard_names()[base_name].unit
    if component:
        variable = _component_variable(base_name, component, variables, coordinate_system, path)
        return [(variable, engine_value(value, unit, path, coordinate_system, variables))], owner[
            base_name
        ]
    if len(names) == 1:
        return [(names[0], engine_value(value, unit, path, coordinate_system, variables))], owner[
            base_name
        ]
    listed = _listed(value, path)
    if len(listed) != len(names):
        fail(path, f"{base_name} takes {len(names)} components, got {len(listed)}.")
    return [
        (name, engine_value(entry, unit, path, coordinate_system, variables))
        for name, entry in zip(names, listed)
    ], owner[base_name]


def _component_variable(base_name: str, component, variables: dict, coordinate_system, path):
    """The engine's variable of one component of a field. The variables carry the names of their
    components, and a beam, whose displacement has the components x and z, has no y."""
    name = units.component_name(base_name, component, coordinate_system)
    if name not in variables[base_name]:
        fail(
            path,
            f"the {base_name} of this problem has the components "
            f"{', '.join(variables[base_name])}, and not {name}.",
        )
    return name


def _listed(value, path):
    if not isinstance(value, (list, tuple)):
        fail(path, "expects one value per component, as a list.")
    return list(value)


def _heat_flux(key, value, coordinate_system, path) -> str:
    """The outward heat flux of a heat_flux, convection or radiation condition, in W/m^2."""
    if key == "heat_flux":
        return engine_value(value, "W/m^2", path, coordinate_system)
    # The schema checked the constants of the block (schema.condition_block).
    ambient = engine_value(
        value["ambient_temperature"], "K", join(path, "ambient_temperature"), coordinate_system
    )
    if key == "convection":
        coefficient = engine_value(
            value["heat_transfer_coefficient"],
            "W/(m^2*K)",
            join(path, "heat_transfer_coefficient"),
            coordinate_system,
        )
        return f"{coefficient}*(temperature - {ambient})"
    emissivity = engine_value(value["emissivity"], "1", join(path, "emissivity"), coordinate_system)
    sigma = units.standard_names()["Stefan_Boltzmann_constant"].value
    return f"{sigma!r}*{emissivity}*(temperature^4 - ({ambient})^4)"


# Interfaces and point loads


def _known_boundary(name: str, mesh, path: str) -> None:
    """Stops the run at a boundary that the mesh does not have."""
    known = set(mesh.sideset_names()) | set(mesh.nodeset_names())
    if name not in known:
        fail(path, f"the mesh has no boundary '{name}'." + suggestion(name, known))


def _add_interfaces(validated: dict, engine_physics: dict, variables: dict, problem, models):
    """The interfaces between two boundaries: a contact and a cohesive zone of the solid, the heat
    across a gap, and a periodic pair, which joins every field of the problem."""
    coordinate_system = validated["mesh"]["coordinate_system"]
    for name, entry in validated.get("interfaces", {}).items():
        path = join("interfaces", name)
        for side in ("primary", "secondary"):
            _known_boundary(entry[side], problem.mesh, join(path, side))
        sides = {"primary": entry["primary"], "secondary": entry["secondary"]}
        if "contact" in entry:
            engine_physics["solid_mechanics"].add_boundary_condition(
                "contact", **sides, **entry["contact"]
            )
        elif "cohesive_zone" in entry:
            engine_physics["solid_mechanics"].add_boundary_condition(
                "cohesive_zone", **sides, **entry["cohesive_zone"]
            )
        elif "gap_heat_transfer" in entry:
            parameters = dict(entry["gap_heat_transfer"])
            if "gap_conductance" in parameters:
                parameters["gap_conductance"] = engine_value(
                    parameters["gap_conductance"],
                    "W/(m^2*K)",
                    join(path, "gap_heat_transfer.gap_conductance"),
                    coordinate_system,
                )
            problem.add_boundary_condition(
                "gap_heat_transfer",
                variable=variables["temperature"][0],
                primary=[sides["primary"]],
                secondary=[sides["secondary"]],
                **parameters,
            )
        else:
            names = [
                variable
                for physics in engine_physics.values()
                for variable in physics.variable_names()
            ]
            names += [model.unknown for model in models]
            problem.add_boundary_condition("periodic", variable=names, **sides)


# The number of corner nodes of each element type of the engine, which come first in its nodes.
corner_counts = {
    "Edge2": 2,
    "Tri3": 3,
    "Quad4": 4,
    "Tet4": 4,
    "Hex8": 8,
    "Wedge6": 6,
    "Pyramid5": 5,
}


def _node_at(point: list, mesh, path: str, what: str, corners: bool = False) -> list:
    """The node of the mesh at a point, where a point load or a value at a point acts, or a corner
    node when `corners` is set, for a variable of the first order on a quadratic mesh. The engine
    moves the point to the nearest node however far it is, so a point away from every node is
    refused with the nearest one. `what` says why the point is a node."""
    space = mesh.space_dimension
    if len(point) != space:
        fail(path, f"a point of this mesh has {space} coordinates, got {len(point)}.")
    points = numpy.asarray(mesh.points())[:, :space]
    low, high = points.min(axis=0), points.max(axis=0)
    tolerance = 1e-6 * float(numpy.max(high - low))
    if corners:
        nodes = {
            node
            for element_type, cell, _ in mesh.cells()
            for node in cell[: corner_counts[_core.element_corner_type(element_type)]]
        }
        points = points[sorted(nodes)]
    distances = numpy.linalg.norm(points - numpy.asarray(point), axis=1)
    nearest = int(numpy.argmin(distances))
    if distances[nearest] <= tolerance:
        return [float(c) for c in points[nearest]]
    if numpy.any(numpy.asarray(point) < low - tolerance) or numpy.any(
        numpy.asarray(point) > high + tolerance
    ):
        fail(path, f"the point {list(point)} m lies outside the mesh.")
    kind = (
        "corner node, which a variable of the first order on quadratic cells has,"
        if corners
        else "node"
    )
    fail(
        path,
        f"{what}, and the nearest {kind} to the point is at "
        f"{[float(c) for c in points[nearest]]} m, {distances[nearest]:.3g} m away.",
    )


def _add_point_loads(validated: dict, engine_physics: dict, variables: dict, problem) -> None:
    """The loads at points: each a source at the node of its point, of the equation of the
    variable that its quantity is conjugate to."""
    coordinate_system = validated["mesh"]["coordinate_system"]
    for index, entry in enumerate(validated.get("loads", {}).get(point_loads_key, [])):
        path = f"loads.{point_loads_key}[{index}]"
        point = _node_at(
            entry["point"],
            problem.mesh,
            join(path, "point"),
            "a point load acts at a node of the mesh",
        )
        for key, value in entry.items():
            if key == "point":
                continue
            key_path = join(path, key)
            unit = units.standard_names()[
                (units.split_component(key, coordinate_system) or (key,))[0]
            ]
            for variable, source in _point_sources(
                key, value, engine_physics, variables, problem.mesh, coordinate_system, key_path
            ):
                if source == 0.0:
                    continue
                if not isinstance(source, float):
                    source = engine_value(source, unit.unit, key_path, coordinate_system)
                problem.add_point_source(variable=variable, source=source, points=[point])


def _point_sources(key, value, engine_physics, variables, mesh, coordinate_system, path):
    """The pairs (variable, value) of one quantity of a point load: the temperature takes the
    heat_flow, each component of the displacement a component of the force, and the section
    rotation of a beam the moment about y."""
    point_of_space = mesh.dimension == 3 or (
        coordinate_system == "axisymmetric" and mesh.dimension == 2
    )
    if key == "heat_flow":
        if not point_of_space:
            fail(
                path,
                "heat_conduction on a plane mesh holds one unit of depth, and on a segment one "
                "unit of area, so a point there is a line or a plane of the body. heat_flow, in "
                "W, acts at a point of a three-dimensional or an axisymmetric mesh, where a point "
                "off the axis is a ring and the heat_flow the heat into the whole ring.",
            )
        return [(variables["temperature"][0], value)]
    solid = engine_physics["solid_mechanics"]
    formulation = solid.formulation
    base_name, component = units.split_component(key, coordinate_system) or (key, ())
    if base_name == "moment":
        rotation = variables.get("section_rotation", [])
        if formulation != "beam" or not rotation:
            fail(
                path,
                "a moment at a point acts on the section rotation of a beam of the Timoshenko "
                "theory with beam_formulation: displacement, and the solid has formulation "
                f"{formulation} with the unknowns {', '.join(solid.variable_names())}.",
            )
        if component != (1,):
            fail(path, "a beam along x bends in the x-z plane, so it turns about y: give moment_y.")
        # The section rotation of a beam is the rotation about y, positive from z towards x.
        return [(rotation[0], value)]
    if formulation in ("plane_strain", "plane_stress") and solid.thickness is None:
        fail(
            path,
            "a point of a plane body is a line through its thickness, so a force at a point needs "
            "the thickness of solid_mechanics, and the force is the total along that line.",
        )
    if formulation == "generalized_plane_strain":
        fail(
            path,
            "a point of a generalized plane strain section is a line along its axis, of no set "
            "length, so it takes no force at a point.",
        )
    names = variables["displacement"]
    if not component:
        if len(value) != len(names):
            fail(
                path,
                f"the force takes one value per component of the displacement, "
                f"{', '.join(names)}, got {len(value)}.",
            )
        return list(zip(names, value))
    name = units.component_name("displacement", component, coordinate_system)
    if name not in names:
        letters = [variable.rpartition("_")[2] for variable in names]
        fail(
            path,
            f"the displacement of this problem has the components {', '.join(names)}, so the "
            f"force takes {', '.join(f'force_{letter}' for letter in letters)}.",
        )
    return [(name, value)]


def _add_condition_variables(problem, before: set, variables: dict) -> None:
    """Names the variables that the conditions and the interfaces added, such as the contact
    pressure and the normal force of a roller, by their standard names: contact_pressure_1 is the
    contact_pressure of the second contact."""
    standard = units.standard_names()
    for name in problem._problem.variable_names():
        if name in before:
            continue
        field = name if name in standard else name.rpartition("_")[0]
        if field in standard:
            variables.setdefault(field, []).append(name)


# Time and postprocessors


def transient_options(time: dict) -> dict:
    """The keywords of the engine's transient solve of the time section: the interval, the first
    step, the time scheme, its damping, the limit of the steps and the step control with its
    settings. An option that the input leaves out takes the engine's default."""
    options = {"end_time": time["end_time"], "time_step": time["time_step"]}
    options.update(
        {
            key: time[key]
            for key in ("time_scheme", "spectral_radius", "maximum_steps")
            if key in time
        }
    )
    control = time.get("step_control")
    if control is not None:
        options["step_control"] = {"by": control["by"]}
        # Each setting of the step control is a keyword of the engine's solve by its name.
        options.update({key: value for key, value in control.items() if key != "by"})
    return options


def add_postprocessors(problem, validated: dict, variables: dict) -> None:
    """Adds the postprocessors of the input that the engine computes, each with its SI unit.

    The models of the tree name the states, the expressions and the fluxes that a postprocessor
    may read. A state or an expression lives at the integration points, so its integral,
    average, maximum and minimum read the average of the points of each cell. A stress component
    or the von Mises stress at a point is that of the stress of the solid in the cell that holds
    the point, and the flow of the traction through a boundary is the reaction force of the solid
    there."""
    quantities, model_fluxes = {}, {}
    if validated.get("models"):
        quantities = user_model.quantity_units(validated)
        model_fluxes = user_model.flux_unknowns(validated)
    coordinate_system = validated["mesh"]["coordinate_system"]
    # An axisymmetric integral spans the revolved body (the factor 2 pi r), so it has the
    # dimension of a three-dimensional one.
    measured = 3 if coordinate_system == "axisymmetric" else problem.mesh.dimension
    names = set(validated.get("postprocessors", {}))
    for name, definition in validated.get("postprocessors", {}).items():
        if "flow" in definition:
            flux = definition["flow"]
            if (units.split_component(flux, coordinate_system) or (flux,))[0] == "traction":
                _add_traction(
                    problem,
                    name,
                    definition,
                    variables,
                    coordinate_system,
                    _force_unit(validated, measured),
                    names,
                )
            elif flux == "velocity":
                _add_volume_flow(problem, name, definition, variables, measured)
            else:
                _add_boundary_flux(
                    problem, name, definition, variables, measured, quantities, model_fluxes
                )
            continue
        if "line" in definition:
            continue
        reduction = next(key for key in field_reductions if key in definition)
        if reduction in ("integral", "average") and "boundary" in definition:
            _add_boundary_integral(
                problem, name, definition, reduction, variables, coordinate_system, measured
            )
            continue
        field = definition[reduction]
        path = join("postprocessors", name)
        place = _place(definition, validated, problem, path)
        if field in quantities and field not in variables:
            _add_model_quantity(
                problem, name, reduction, quantities[field], field, measured, place, path
            )
        elif reduction == "value":
            _add_value(problem, name, definition, variables, validated)
        else:
            variable, unit = _scalar_variable(field, variables, coordinate_system, problem, path)
            problem.add_postprocessor(
                name,
                **{reduction: variable},
                **place,
                unit=_reduction_unit(unit, reduction, measured),
            )


def _place(definition: dict, validated: dict, problem, path: str) -> dict:
    """The block or the boundary of a reduction of a region as the engine takes it, or nothing
    for the whole domain. The one block of a generated mesh is the whole domain, and a block of a
    mesh file is one that the file has."""
    if "boundary" in definition:
        return {"boundary": definition["boundary"]}
    if "block" not in definition or "file" not in validated["mesh"]:
        return {}
    blocks = definition["block"]
    blocks = [blocks] if isinstance(blocks, str) else list(blocks)
    known = set(problem.mesh.block_names().values())
    for block in blocks:
        if block not in known:
            fail(
                join(path, "block"),
                f"the mesh file has no block '{block}'. Its blocks are "
                f"{', '.join(sorted(known))}." + suggestion(block, known),
            )
    return {"block": blocks}


def _reduction_unit(unit: str, reduction: str, measured: int) -> str:
    """The unit of a reduction of a field in `unit`: an integral over `measured` dimensions
    takes the unit times m^measured, and the average, maximum, minimum and point value the unit
    itself."""
    return f"{unit}*m^{measured}" if reduction == "integral" else unit


def _add_boundary_flux(
    problem, name: str, definition: dict, variables: dict, measured, quantities, model_fluxes
):
    """The integral of the outward normal flux of a model, or of the heat flux, over a
    boundary of measured - 1 dimensions."""
    flux = definition["flow"]
    if flux in model_fluxes:
        flow = units.parse_unit(quantities[flux])[1] * units.base("length") ** (measured - 1)
        variable, unit = model_fluxes[flux], units.SI_unit_text(flow)
    else:
        if "temperature" not in variables:
            fail(join("postprocessors", name), "the flow of heat_flux needs heat_conduction.")
        variable = variables["temperature"][0]
        unit = heat_flow_units[measured]
    problem.add_postprocessor(name, flow=variable, boundary=definition["boundary"], unit=unit)


def _add_volume_flow(problem, name: str, definition: dict, variables: dict, measured: int):
    """The volume of fluid that leaves through a boundary per unit time: the flow of the mass
    equation of the flow, which it conserves exactly, per unit depth of a plane flow."""
    if "velocity" not in variables:
        fail(join("postprocessors", name), "the flow of velocity needs fluid_dynamics.")
    problem.add_postprocessor(
        name,
        flow="velocity",
        boundary=definition["boundary"],
        physics="fluid_dynamics",
        unit=f"m^{measured}/s" if measured > 1 else "m/s",
    )


def _add_boundary_integral(
    problem,
    name: str,
    definition: dict,
    reduction: str,
    variables: dict,
    coordinate_system: str,
    measured: int,
):
    """The integral of a constant or a formula of the fields over one boundary or several, each
    side once, with the unit of the integrand times the area: m^2 of a surface, m per unit depth
    of a plane body, and 1 at the end of a segment, per unit area. The average divides it by the
    area, so it has the unit of the integrand."""
    path = join(join("postprocessors", name), reduction)
    integrand = definition[reduction]
    if isinstance(integrand, float):
        expression, dimension = engine_text(repr(integrand)), units.dimensionless
    else:
        node = integrand.node
        for leaf in graph.leaves(node):
            if leaf.kind in ("field", "field_component") and leaf.name not in variables:
                fail(
                    path,
                    f"the integrand over a boundary reads the fields of the problem, which are "
                    f"{', '.join(sorted(variables))}, and {leaf.name} is not one of them.",
                )
        dimension = node.dimension
        expression = engine_formula(
            integrand, units.SI_unit_text(dimension), path, coordinate_system, variables
        )
    area = (
        units.base("length") ** (measured - 1) if reduction == "integral" else units.dimensionless
    )
    unit = units.SI_unit_text(dimension * area)
    problem.add_postprocessor(
        name, **{reduction: expression}, boundary=definition["boundary"], unit=unit
    )


def _add_model_quantity(
    problem, name: str, reduction: str, unit: str, field: str, measured, place: dict, path: str
):
    """A reduction of a state or an expression of a model, which lives at the integration
    points, so it takes the whole domain or a block, and no point and no boundary."""
    if reduction == "value" or "boundary" in place:
        fail(
            path,
            f"{field} lives at the integration points, so it takes an integral, an average, a "
            "maximum or a minimum over the whole domain or a block.",
        )
    problem.add_postprocessor(
        name, **{reduction: field}, **place, unit=_reduction_unit(unit, reduction, measured)
    )


def _add_value(problem, name: str, definition: dict, variables: dict, validated: dict):
    """The value of a field, of a stress component or of the von Mises stress at a point."""
    path = join("postprocessors", name)
    field = definition["value"]
    coordinate_system = validated["mesh"]["coordinate_system"]
    kind, source, unit = point_quantity(
        field, variables, coordinate_system, problem, path, _continuum_stress(validated)
    )
    point = list(definition["point"])
    if kind == "variable":
        point += [0.0] * (3 - len(point))
        problem.add_postprocessor(name, value=source, point=point, unit=unit)
    else:
        # A stress component, such as stress_xy, or von_Mises_stress, of the stress property.
        problem.add_postprocessor(name, value=field, point=point, unit=unit)


def _force_unit(validated: dict, measured: int) -> str:
    """The unit of the force through a boundary: N/m per unit thickness of a plane continuum that
    gives no thickness, and N for any other solid, whose equations hold its thickness, its section
    or its revolution."""
    solid = validated.get("physics", {}).get("solid_mechanics") or {}
    plane = solid.get("formulation") in ("plane_strain", "plane_stress", "generalized_plane_strain")
    return "N/m" if measured == 2 and plane and "thickness" not in solid else "N"


def _add_traction(
    problem, name: str, definition: dict, variables: dict, coordinate_system, unit, names
):
    """The integral of the traction over a boundary, by component. On a solid it is the force on
    the body through the boundary, which is the reaction where the boundary prescribes the
    displacement and the load where it prescribes the traction: the reaction_force of the solid
    module, the residual of the equations at the nodes of the boundary, so it balances the loads
    to the tolerance of the solve. On a fluid it is the force of the fluid on the boundary, the
    drag and the lift of a body in the flow, from the residual of the momentum equations. The
    vector traction gives one postprocessor per component, named <name>_x, <name>_y and
    <name>_z, or <name>_r and <name>_z in axisymmetric coordinates."""
    path = join("postprocessors", name)
    if "displacement" in variables:
        physics, field = "solid_mechanics", "displacement"
    elif "velocity" in variables:
        physics, field, unit = "fluid_dynamics", "velocity", _flow_force_unit(problem)
    else:
        fail(path, "the flow of traction needs solid_mechanics or fluid_dynamics.")
    # The letters of the components: x and z of the displacement of a beam, for example.
    letters = [variable.rpartition("_")[2] for variable in variables[field]]
    split = units.split_component(definition["flow"], coordinate_system)
    if split is None:
        components = {f"{name}_{letter}": letter for letter in letters}
    elif units.position_names[coordinate_system][split[1][0]] in letters:
        components = {name: units.position_names[coordinate_system][split[1][0]]}
    else:
        fail(path, f"the {field} has the traction components {', '.join(letters)}.")
    for component_name, letter in components.items():
        if component_name != name and component_name in names:
            fail(path, f"the component {component_name} takes the name of another postprocessor.")
        problem.add_postprocessor(
            component_name,
            flow=f"traction_{letter}",
            boundary=definition["boundary"],
            physics=physics,
            unit=unit,
        )


def _flow_force_unit(problem) -> str:
    """The unit of the force of a fluid on a boundary: N/m per unit depth of a plane flow, and N
    in three dimensions and in axisymmetric coordinates."""
    plane = problem.mesh.dimension == 2 and problem.coordinate_system == "cartesian"
    return "N/m" if plane else "N"


def _scalar_variable(field: str, variables: dict, coordinate_system: str, problem, path: str):
    """The engine's variable of a scalar field or of one component of a field, with its unit."""
    if field in variables and len(variables[field]) == 1:
        # A scalar field, a vector of one component, or a variable of its own, such as strain_zz.
        variable = variables[field][0]
        standard = units.standard_names().get(field)
        return variable, standard.unit if standard is not None else problem.variable_unit(variable)
    base_name, component = units.split_component(field, coordinate_system) or (field, ())
    if base_name in ("stress", "von_Mises_stress"):
        fail(
            path,
            "a stress is available at points, as the value or the line of one component, "
            "such as stress_yy, or of von_Mises_stress.",
        )
    if base_name not in variables or (len(variables[base_name]) > 1 and not component):
        fail(
            path,
            f"a postprocessor reads one scalar field or component, and {field} is not one of the "
            "problem.",
        )
    if component:
        variable = _component_variable(base_name, component, variables, coordinate_system, path)
    else:
        variable = variables[base_name][0]
    standard = units.standard_names().get(base_name)
    return variable, standard.unit if standard is not None else problem.variable_unit(variable)


def objective_variable(problem, validated: dict, variables: dict) -> str:
    """The engine's variable of the objective of a sensitivity study, the field whose integral
    over the domain its postprocessor is."""
    name = validated["sensitivities"]["objective"]
    field = validated["postprocessors"][name]["integral"]
    coordinate_system = validated["mesh"]["coordinate_system"]
    path = "sensitivities.objective"
    base_name = (units.split_component(field, coordinate_system) or (field, ()))[0]
    if field not in variables and base_name not in variables:
        fail(
            path,
            "the adjoint differentiates the integral of a field that the problem solves for, and "
            f"the postprocessor '{name}' integrates {field}.",
        )
    return _scalar_variable(field, variables, coordinate_system, problem, path)[0]


def _continuum_stress(validated: dict) -> bool:
    """Whether the solid of the tree, if any, is a continuum, whose stress object gives the stress
    at a point. A structure and a member compute their stresses through the section."""
    solid = validated.get("physics", {}).get("solid_mechanics") or {}
    return solid.get("formulation") not in (*STRUCTURAL, *MEMBERS)


def point_quantity(
    field: str, variables: dict, coordinate_system: str, problem, path: str, continuum=True
):
    """What a value at a point reads, as (kind, source, unit): ("variable", the engine's variable,
    its unit) for a scalar field or one component of a field, ("stress", the Voigt index of the
    component, "Pa") for one component of the Cauchy stress of the solid, which is the stress in
    the cell that holds the point, and ("von_Mises_stress", None, "Pa") for the von Mises stress
    of that stress."""
    base_name, component = units.split_component(field, coordinate_system) or (field, ())
    if base_name in ("stress", "von_Mises_stress") and not continuum:
        fail(
            path,
            "the stress at a point is that of a continuum, and a structure or a member computes "
            "its stresses through its section.",
        )
    if field == "von_Mises_stress":
        if "displacement" not in variables:
            fail(path, "a stress needs solid_mechanics.")
        return "von_Mises_stress", None, "Pa"
    if base_name != "stress":
        return ("variable", *_scalar_variable(field, variables, coordinate_system, problem, path))
    if len(component) != 2:
        fail(path, "a stress at a point is one component, such as stress_yy.")
    if "displacement" not in variables:
        fail(path, "a stress needs solid_mechanics.")
    return "stress", units.voigt_index(component), "Pa"


class line_sampler:
    """The values of one field at `count` evenly spaced points from `start` to `end`, both ends
    included, as the rows of a table: the time in a transient run, the distance along the line,
    the coordinates and the field, each with its unit."""

    def __init__(self, name: str, definition: dict, variables: dict, validated: dict, problem):
        coordinate_system = validated["mesh"]["coordinate_system"]
        path = join("postprocessors", name)
        self.name = name
        self.field = definition["value"]
        self.kind, self.source, unit = point_quantity(
            self.field, variables, coordinate_system, problem, path, _continuum_stress(validated)
        )
        line = definition["line"]
        self.start = numpy.asarray(line["from"], dtype=float)
        self.end = numpy.asarray(line["to"], dtype=float)
        self.fractions = numpy.linspace(0.0, 1.0, line["count"])

        self.transient = "time" in validated
        coordinates = list(units.position_names[coordinate_system][: len(self.start)])
        self.columns = [*(["time"] if self.transient else []), "distance", *coordinates]
        self.columns.append(self.field)
        self.units = [*(["s"] if self.transient else []), "m", *(["m"] * len(coordinates)), unit]
        self.rows = []

    def sample(self, engine, time: float) -> None:
        """Adds the rows of the line at `time`. Every process of a distributed run samples."""
        points = self.start + numpy.outer(self.fractions, self.end - self.start)
        if self.kind == "stress":
            values = engine.property_at_points("stress", points)[:, self.source]
        elif self.kind == "von_Mises_stress":
            values = von_Mises_stress(engine.property_at_points("stress", points))
        else:
            values = engine.sample(self.source, points)
        distances = self.fractions * float(numpy.linalg.norm(self.end - self.start))
        for distance, point, value in zip(distances, points, values):
            row = [distance, *point, value]
            self.rows.append([time, *row] if self.transient else row)

    def table(self):
        return Table(self.columns, self.units, self.rows, title=self.name)


def line_samplers(problem, validated: dict, variables: dict) -> list:
    """The postprocessors of the values of a field at the points of a line."""
    return [
        line_sampler(name, definition, variables, validated, problem)
        for name, definition in validated.get("postprocessors", {}).items()
        if "line" in definition
    ]
