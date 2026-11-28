# SPDX-License-Identifier: LGPL-2.1-or-later
"""Post-processors: scalar quantities computed from a solution.

A post-processor reduces a quantity to one number: its ``integral``, ``average``, ``maximum``
or ``minimum``, its ``value`` at a point, or the ``flow`` of a flux through a boundary (a heat
flow, a force, a flow rate).  Each takes one reduction, written as a keyword whose value is the
quantity, and its place: a ``point`` for ``value``, a ``boundary`` for ``flow``, and for the
other four the whole domain, a ``block`` or a ``boundary``.  They are evaluated after a steady
solve and after every accepted time step of a transient one::

    problem.add_postprocessor("mean_temperature", average="temperature")
    problem.add_postprocessor("heat_out", flow="heat_flux", boundary="left")
    problem.solve()
    print(problem.postprocessor_table())  # the history, a table that prints aligned
    problem.write_postprocessor_csv("out.csv")

The quantity of ``integral``, ``average``, ``maximum``, ``minimum`` and ``value`` is a variable
of the problem or a property, such as a state of a material law.  A variable takes its nodal
values, and a property the average of its values at the points of each cell.  The ``value`` of
a component of a property takes the suffix of the component, as in ``stress_xy``, and
``von_Mises_stress`` is the von Mises stress of the property ``stress``.

A ``block``, one block of the mesh or a list of them, by name or by id, restricts the four
reductions to the cells of the blocks.  An ``integral`` or an ``average`` with a ``boundary``,
one side set or a list of them, integrates an expression of the variables, the coordinates and
the time over the boundary (:func:`boundary_integral`), such as ``"1"`` for its area, and the
average divides by that area.  A ``maximum`` or a ``minimum`` with a ``boundary`` takes the
largest or the smallest value of a variable at the nodes of the boundary.

The quantity of ``flow`` is a flux, through one boundary or a list of them, each node once
(:func:`outflow`).  ``heat_flux`` gives the heat leaving the body.  A
component of ``traction``, such as ``traction_x``, gives the force on a solid through the
boundary or the force of a fluid on it.  ``velocity`` gives the volume flow leaving a fluid.  A
variable gives the flow of the flux of its equation (:meth:`~dualmesh.engine.Problem.boundary_flux`).  The flow of a physics takes
that physics as ``physics``, which may be left out when the problem has one physics that
carries the flux.  ``kernel_boundary_flux`` takes the kernel whose normal flux it integrates.
Every post-processor takes a ``unit``, which heads its column of the history.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from typing import ClassVar

import numpy

from . import _core, units
from ._core import InputError
from .parameters import suggestion
from .tables import Table


@dataclass
class Postprocessor:
    """Base class: a named scalar computed from a problem, with the unit of its value, which
    heads its column of the history (empty when it is not given)."""

    name: str
    unit: str = ""
    #: Whether the value needs a solve: a flow through a boundary is the residual of the
    #: equations, which exists only after a solve, so its value at the start of a transient run
    #: is not defined.
    needs_solve: ClassVar[bool] = False

    def compute(self, problem) -> float:  # pragma: no cover - abstract
        raise NotImplementedError


def _is_variable(problem, quantity: str) -> bool:
    """Whether ``quantity`` is a variable of the problem, which a reduction takes at the nodes;
    any other quantity is a property, which it takes at the points of the cells."""
    return quantity in problem._problem.variable_names()


def _cell_values(problem, property_name: str):
    """The average of a scalar property over the points of each cell of this process, and the
    measure of each cell with the coordinate factor of the problem.  A property with a history,
    such as a state of a model, takes its value at the last accepted step."""
    values = numpy.asarray(problem.property_at_centroids(property_name), dtype=float)
    values = values[:, 0] if values.size else numpy.zeros(0)
    return values, numpy.asarray(problem.element_volumes())[: values.size]


def _names(places) -> list[str]:
    """One block or boundary, or a list of them, as a list of names."""
    return [places] if isinstance(places, (str, int)) else list(places)


def _in_blocks(problem, blocks, where: str) -> numpy.ndarray:
    """Whether each cell of the mesh lies in one of ``blocks``, given by name or by id, in the
    order of the cells of the engine.  A distributed problem holds part of the cells on each
    process and gives no block of its local cells, so it refuses a block."""
    if problem.is_distributed:
        raise InputError(
            f"Post-processor '{where}': a reduction over a block reads the block of each cell, "
            "which a distributed problem does not give. Run it on one process, or reduce over "
            "the whole domain."
        )
    mesh = problem.mesh
    names = mesh.block_names()
    ids = set(mesh.block_ids())
    wanted = set()
    for block in _names(blocks):
        text = str(block)
        found = [number for number, name in names.items() if name == text]
        if not found and text.lstrip("-").isdigit() and int(text) in ids:
            found = [int(text)]
        if not found:
            known = sorted(set(names.values()) or {str(number) for number in ids})
            raise InputError(
                f"Post-processor '{where}': the mesh has no block '{text}'. Its blocks are "
                f"{', '.join(known)}." + suggestion(text, known)
            )
        wanted.update(found)
    return numpy.asarray([block in wanted for _, _, block in mesh.cells()], dtype=bool)


def _nodal_values(problem, variable: str, block, boundary, where: str) -> numpy.ndarray:
    """The values of a variable at the nodes of the cells of ``block`` or at the nodes of
    ``boundary``, each node once, interpolated at the nodes so that a field of a lower order
    than the mesh, such as the pressure of Taylor-Hood, takes its own interpolation there.
    Collective in a distributed problem for a boundary."""
    mesh = problem.mesh
    if block:
        inside = _in_blocks(problem, block, where)
        nodes = {node for (_, cell, _), keep in zip(mesh.cells(), inside) if keep for node in cell}
    else:
        nodes = set()
        for name in _names(boundary):
            if name not in mesh.sideset_names():
                raise InputError(
                    f"Post-processor '{where}': the mesh has no boundary '{name}'."
                    + suggestion(name, mesh.sideset_names())
                )
            nodes.update(mesh.boundary_nodes(name))
    points = numpy.asarray(mesh.points(), dtype=float)[sorted(nodes)]
    return numpy.asarray(problem.sample(variable, points), dtype=float)


def _property_on_place(problem, quantity: str, block, boundary, where: str):
    """The cell averages and the cell measures of a property, restricted to ``block``. A property
    lives at the points of the cells, so it takes no boundary."""
    if boundary:
        raise InputError(
            f"Post-processor '{where}': {quantity} lives at the points of the cells, so it takes "
            "the whole domain or a block, and no boundary."
        )
    values, volumes = _cell_values(problem, quantity)
    if block:
        inside = _in_blocks(problem, block, where)[: values.size]
        values, volumes = values[inside], volumes[inside]
    return values, volumes


@dataclass
class Integral(Postprocessor):
    """The integral of a variable or of a scalar property over the domain or over the cells of a
    ``block``, with the coordinate factor of the problem (so an axisymmetric integral is over the
    body of revolution).  A property is integrated as the sum over the cells of the average of
    the property at the points of each cell times the measure of the cell.  With a ``boundary``,
    one side set or a list of them, it is the integral over the boundary of an expression of the
    variables, the coordinates x, y, z and the time t (:func:`boundary_integral`), such as
    ``"1"`` for its area."""

    integral: str = ""
    block: str | list = ""
    boundary: str | list = ""

    def compute(self, problem) -> float:
        if self.boundary:
            return boundary_integral(problem, self.integral, self.boundary)
        if _is_variable(problem, self.integral):
            if not self.block:
                return float(problem.integrate(self.integral))
            inside = _in_blocks(problem, self.block, self.name)
            return float(problem.element_integrals(self.integral)[inside].sum())
        values, volumes = _property_on_place(problem, self.integral, self.block, "", self.name)
        return problem._sum(float(values @ volumes))


@dataclass
class Average(Postprocessor):
    """The average of a variable or of a scalar property over the domain or over the cells of a
    ``block``: its integral divided by the volume, both with the coordinate factor of the
    problem.  With a ``boundary`` it is the integral of an expression over the boundary
    (:func:`boundary_integral`) divided by the area of the boundary."""

    average: str = ""
    block: str | list = ""
    boundary: str | list = ""

    def compute(self, problem) -> float:
        if self.boundary:
            area = boundary_integral(problem, "1", self.boundary)
            return boundary_integral(problem, self.average, self.boundary) / area
        if _is_variable(problem, self.average):
            if not self.block:
                return float(problem.integrate(self.average) / problem.domain_volume())
            inside = _in_blocks(problem, self.block, self.name)
            integral = problem.element_integrals(self.average)[inside].sum()
            return float(integral / problem.element_volumes()[inside].sum())
        values, volumes = _property_on_place(problem, self.average, self.block, "", self.name)
        return problem._sum(float(values @ volumes)) / problem._sum(float(volumes.sum()))


@dataclass
class Maximum(Postprocessor):
    """The largest nodal value of a variable, or the largest average of a scalar property over
    the points of a cell, over the domain or a ``block``, and the largest value of a variable at
    the nodes of a ``boundary``."""

    maximum: str = ""
    block: str | list = ""
    boundary: str | list = ""

    def compute(self, problem) -> float:
        if _is_variable(problem, self.maximum):
            if not (self.block or self.boundary):
                return float(problem.maximum(self.maximum))
            values = _nodal_values(problem, self.maximum, self.block, self.boundary, self.name)
            return float(numpy.nanmax(values))
        values, _ = _property_on_place(problem, self.maximum, self.block, self.boundary, self.name)
        local = float(values.max()) if values.size else -numpy.inf
        return problem._parallel.maximum(local)


@dataclass
class Minimum(Postprocessor):
    """The smallest nodal value of a variable, or the smallest average of a scalar property over
    the points of a cell, over the domain or a ``block``, and the smallest value of a variable at
    the nodes of a ``boundary``."""

    minimum: str = ""
    block: str | list = ""
    boundary: str | list = ""

    def compute(self, problem) -> float:
        if _is_variable(problem, self.minimum):
            if not (self.block or self.boundary):
                return float(problem.minimum(self.minimum))
            values = _nodal_values(problem, self.minimum, self.block, self.boundary, self.name)
            return float(numpy.nanmin(values))
        values, _ = _property_on_place(problem, self.minimum, self.block, self.boundary, self.name)
        local = float(values.min()) if values.size else numpy.inf
        return problem._parallel.minimum(local)


def von_Mises_stress(stress) -> numpy.ndarray:
    """The von Mises equivalent stress of rows of the stress in the Voigt order of the engine:
    xx, yy, zz, yz, xz and xy, or rr, zz, the hoop component and rz in its last place in
    axisymmetric coordinates."""
    s = numpy.atleast_2d(numpy.asarray(stress, dtype=float))
    normal = (s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2
    return numpy.sqrt(0.5 * normal + 3.0 * (s[:, 3] ** 2 + s[:, 4] ** 2 + s[:, 5] ** 2))


def _property_component(quantity: str, coordinate_system: str) -> tuple[str, int]:
    """The property and the index of its component that ``quantity`` names: a tensor or a
    vector of the vocabulary with the suffix of one component, as in ``stress_xy``, or a scalar
    property, whose one component is 0."""
    system = "axisymmetric" if coordinate_system == "axisymmetric" else "cartesian"
    split = units.split_component(quantity, system)
    if split is not None and split[0] in units.standard_names():
        base, component = split
        if len(component) == 2:
            return base, units.voigt_index(component)
        return base, component[0]
    return quantity, 0


@dataclass
class Value(Postprocessor):
    """The value of a quantity at a point, NaN outside the mesh: a variable interpolated in the
    element that contains the point, or one component of a property, or the von Mises stress,
    in the element that holds the point.  A property with a history takes the average history
    of that element at the last accepted step."""

    value: str = ""
    point: tuple = (0.0, 0.0, 0.0)

    def compute(self, problem) -> float:
        point = list(self.point) + [0.0] * (3 - len(self.point))
        if _is_variable(problem, self.value):
            return float(problem.sample(self.value, [point])[0])
        if self.value == "von_Mises_stress":
            return float(von_Mises_stress(problem.property_at_points("stress", [point]))[0])
        name, index = _property_component(self.value, problem.coordinate_system)
        return float(problem.property_at_points(name, [point])[0, index])


#: The Gauss-Legendre points and weights on [-1, 1] of the integrals over a boundary: five points,
#: exact for a polynomial of degree 9 along a side.
_GAUSS_POINTS, _GAUSS_WEIGHTS = numpy.polynomial.legendre.leggauss(5)


def _side_rule(coordinates: numpy.ndarray, dimension: int):
    """The points and weights of one side of a mesh of ``dimension``, its nodes at ``coordinates``:
    the node of the end of a segment, an edge of 2 or 3 nodes mapped by its shape functions, or a
    face mapped by its corners, a triangle (3 or 6 nodes) or a quadrilateral (4, 8 or 9 nodes)."""
    xi, w = _GAUSS_POINTS, _GAUSS_WEIGHTS
    if dimension == 1:
        return coordinates[:1], numpy.ones(1)
    if dimension == 2:
        if len(coordinates) == 2:
            shapes = numpy.stack([(1 - xi) / 2, (1 + xi) / 2], axis=1)
            slopes = numpy.stack([-0.5 + 0 * xi, 0.5 + 0 * xi], axis=1)
        else:
            shapes = numpy.stack([xi * (xi - 1) / 2, xi * (xi + 1) / 2, 1 - xi**2], axis=1)
            slopes = numpy.stack([xi - 0.5, xi + 0.5, -2 * xi], axis=1)
        tangents = slopes @ coordinates[:3]
        return shapes @ coordinates[:3], w * numpy.linalg.norm(tangents, axis=1)
    u, v = numpy.meshgrid((xi + 1) / 2, (xi + 1) / 2, indexing="ij")
    weights = numpy.outer(w, w).ravel() / 4
    u, v = u.ravel(), v.ravel()
    if len(coordinates) in (3, 6):
        origin, first, second = coordinates[0], coordinates[1], coordinates[2]
        edges = (first - origin, second - origin)
        s, t = u, v * (1 - u)
        points = origin + numpy.outer(s, edges[0]) + numpy.outer(t, edges[1])
        return points, weights * (1 - u) * numpy.linalg.norm(numpy.cross(*edges))
    corners = coordinates[:4]
    # The bilinear map of the unit square onto the corners, taken in their cyclic order.
    shapes = numpy.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], axis=1)
    along_u = numpy.stack([-(1 - v), 1 - v, v, -v], axis=1) @ corners
    along_v = numpy.stack([-(1 - u), -u, u, 1 - u], axis=1) @ corners
    return shapes @ corners, weights * numpy.linalg.norm(numpy.cross(along_u, along_v), axis=1)


def boundary_quadrature(problem, boundary) -> tuple[numpy.ndarray, numpy.ndarray]:
    """The points (one row of x, y, z each) and the weights of the integral over one side set or a
    list of them, with the coordinate factor of the problem: 2 pi r in axisymmetric coordinates
    and 4 pi r^2 in spherical ones.  A side that two of the side sets share is taken once.  An
    edge of three nodes follows its middle node, and a face is mapped by its corners."""
    mesh = problem.mesh
    known = set(mesh.sideset_names())
    coordinates = numpy.asarray(mesh.points(), dtype=float)
    sides = {}
    for name in _names(boundary):
        if name not in known:
            raise ValueError(
                f"The integral over '{name}' needs a side set of the mesh."
                + suggestion(name, known)
            )
        for nodes in mesh.side_nodes(mesh.sideset(name)):
            sides.setdefault(tuple(sorted(nodes)), list(nodes))
    points, weights = [], []
    for nodes in sides.values():
        side_points, side_weights = _side_rule(coordinates[nodes], mesh.dimension)
        points.append(side_points)
        weights.append(side_weights)
    points = numpy.concatenate(points) if points else numpy.zeros((0, 3))
    weights = numpy.concatenate(weights) if weights else numpy.zeros(0)
    radius = points[:, 0]
    factor = {"axisymmetric": 2 * numpy.pi * radius, "spherical": 4 * numpy.pi * radius**2}
    return points, weights * factor.get(problem.coordinate_system, 1.0)


def boundary_integral(problem, integrand: str, boundary) -> float:
    """The integral of ``integrand`` over one side set or a list of them: an expression of the
    variables of the problem, the coordinates x, y, z and the time t, such as ``"1"`` for the
    area, evaluated at the points of :func:`boundary_quadrature`.  Collective in a distributed
    problem: every process calls it."""
    points, weights = boundary_quadrature(problem, boundary)
    names = list(problem._problem.variable_names())
    expression = _core.Expression(str(integrand), [*names, "x", "y", "z", "t"])
    values = dict.fromkeys(expression.variables, 0.0)
    for name in expression.used_variables:
        if name in "xyz":
            values[name] = points[:, "xyz".index(name)]
        elif name == "t":
            values[name] = float(problem.time)
        else:
            values[name] = numpy.asarray(problem.sample(name, points), dtype=float)
    result = numpy.broadcast_to(numpy.asarray(expression(**values), dtype=float), weights.shape)
    return float(result @ weights)


def _held_boundaries(problem, variable: str) -> set:
    """The boundaries on which a condition of prescribed value, such as Dirichlet or symmetry,
    holds ``variable``."""
    held = set()
    for name in problem._problem.object_names():
        entry = problem._problem.object(name)
        if _core.object_category(entry.type) != "nodal_boundary_condition":
            continue
        # A condition at a point holds a node and names no boundary.
        declared = {row["name"] for row in entry.parameter_rows()}
        if {"variable", "boundary"} <= declared and variable in entry.names("variable"):
            held |= set(entry.names("boundary"))
    return held


def outflow(problem, variable: str, boundary) -> float:
    """The flow of the flux of the equation of ``variable`` out of the body through one boundary
    or a list of them (:meth:`~dualmesh.engine.Problem.boundary_flux`).  A node that two of the
    boundaries share carries its reaction once: the reaction of a node is the residual of its
    equation, which each boundary that holds the node counts whole, and the flux of the
    conditions of each boundary is added to it."""
    names = _names(boundary)
    if len(names) == 1:
        return float(problem.boundary_flux(variable, names[0]))
    if problem.is_distributed:
        raise InputError(
            "The flow through several boundaries counts each node once, which needs the share of "
            "each node, and a distributed problem does not give it. Take the flow through each "
            "boundary in a postprocessor of its own."
        )
    held = _held_boundaries(problem, variable)
    total, counted = 0.0, set()
    for name in names:
        for node, flow in problem.boundary_flux(variable, name, per_node=True).items():
            if name in held:
                if node in counted:
                    continue
                counted.add(node)
            total += flow
    return total


def _physics_of(problem, physics, type_names: tuple, where: str):
    """The physics given by ``physics`` (the object or its name), or the only physics of the
    problem of one of ``type_names``."""
    if physics is not None and not isinstance(physics, str):
        return physics
    found = [p for p in problem._physics.values() if p.type_name in type_names]
    if physics is not None:
        found = [p for p in found if p.name == physics]
    if len(found) != 1:
        names = ", ".join(p.name for p in problem._physics.values() if p.type_name in type_names)
        raise ValueError(
            f"Post-processor '{where}': give the {' or '.join(type_names)} physics as physics (the problem has: {names or 'none'})."
        )
    return found[0]


@dataclass
class Flow(Postprocessor):
    """The flow of a flux out of the body through a boundary: ``heat_flux``, the heat leaving
    (:meth:`~dualmesh.physics.HeatConduction.heat_flow`), a component of ``traction``, the force
    on a solid through the boundary (:meth:`~dualmesh.physics.SolidMechanics.reaction_force`) or
    the force of a fluid on it (:meth:`~dualmesh.physics.FluidDynamics.force`), ``velocity``, the
    volume flow leaving (:meth:`~dualmesh.physics.FluidDynamics.flow_rate`), or a variable, the
    flow of the flux of its equation (:meth:`~dualmesh.engine.Problem.boundary_flux`)."""

    needs_solve: ClassVar[bool] = True

    flow: str = ""
    boundary: str | list = ""
    physics: object = None

    def compute(self, problem) -> float:
        if self.flow == "heat_flux":
            heat = _physics_of(problem, self.physics, ("heat_conduction",), self.name)
            return outflow(problem, heat.temperature, self.boundary)
        if self.flow.startswith("traction_"):
            direction = self.flow[len("traction_") :]
            body = _physics_of(
                problem, self.physics, ("solid_mechanics", "fluid_dynamics"), self.name
            )
            solid = body.type_name == "solid_mechanics"
            variable = f"displacement_{direction}" if solid else f"{body.velocity}_{direction}"
            if variable not in body.variable_names():
                raise ValueError(
                    f"Post-processor '{self.name}': the {body.type_name} has no {variable}; its "
                    f"variables are {', '.join(body.variable_names())}."
                )
            # The flow of the momentum equations of a solid is the force of the body on its
            # supports, and the reaction force is its opposite. That of a fluid is the force of
            # the fluid on the boundary.
            return (-1.0 if solid else 1.0) * outflow(problem, variable, self.boundary)
        if self.flow == "velocity":
            fluid = _physics_of(problem, self.physics, ("fluid_dynamics",), self.name)
            if fluid._pressure_formulation:
                return outflow(problem, fluid.pressure, self.boundary)
            # A side integral of the normal velocity, which takes each side once.
            return float(sum(fluid.flow_rate(name) for name in _names(self.boundary)))
        return outflow(problem, self.flow, self.boundary)


@dataclass
class KernelBoundaryFlux(Postprocessor):
    """The integral of the normal flux of one kernel over a side set: ``kernel_boundary_flux``
    is the object that :meth:`~dualmesh.engine.Problem.add_kernel` returned."""

    kernel_boundary_flux: object = None
    boundary: str = ""

    def compute(self, problem) -> float:
        return float(problem.kernel_boundary_flux(self.kernel_boundary_flux, self.boundary))


REDUCTIONS = {
    "integral": Integral,
    "average": Average,
    "maximum": Maximum,
    "minimum": Minimum,
    "value": Value,
    "flow": Flow,
    "kernel_boundary_flux": KernelBoundaryFlux,
}
"""Post-processors by the name of their reduction."""


def create(name: str, **definition) -> Postprocessor:
    """A post-processor of one reduction of ``definition``, with the place it needs."""
    given = [key for key in definition if key in REDUCTIONS]
    if len(given) != 1:
        unknown = [key for key in definition if key not in REDUCTIONS]
        hint = suggestion(unknown[0], REDUCTIONS) if len(unknown) == 1 and not given else ""
        raise ValueError(
            f"Post-processor '{name}': give exactly one reduction, one of {', '.join(REDUCTIONS)}, with the quantity it reduces, not {', '.join(given) or 'none'}.{hint}"
        )
    reduction = given[0]
    cls = REDUCTIONS[reduction]
    allowed = {f.name for f in fields(cls) if f.name != "name"}
    unknown = set(definition) - allowed
    if unknown:
        raise ValueError(
            f"Post-processor '{name}' ({reduction}): unknown parameter(s) {', '.join(sorted(unknown))}. It takes: {', '.join(sorted(allowed))}."
        )
    if "point" in definition:
        definition["point"] = tuple(float(c) for c in definition["point"])
    if definition.get("block") and definition.get("boundary"):
        raise ValueError(
            f"Post-processor '{name}' ({reduction}): give a block or a boundary, not both."
        )
    return cls(name=name, **definition)


class PostprocessorHistory:
    """The values of a problem's post-processors at every evaluation: a
    column of times and one column per post-processor."""

    def __init__(self):
        self.postprocessors: list[Postprocessor] = []
        self.time: list[float] = []
        self.values: dict[str, list[float]] = {}

    def add(self, postprocessor: Postprocessor) -> None:
        if postprocessor.name in self.values:
            raise ValueError(f"A post-processor named '{postprocessor.name}' already exists.")
        self.postprocessors.append(postprocessor)
        self.values[postprocessor.name] = [float("nan")] * len(self.time)

    def evaluate(self, problem, time: float, before_solve: bool = False) -> dict:
        """Compute every post-processor and append the values. Before the first solve of a run a
        post-processor that needs a solve records NaN, a value that is not defined yet."""
        self.time.append(float(time))
        current = {}
        for pp in self.postprocessors:
            value = float("nan") if before_solve and pp.needs_solve else pp.compute(problem)
            self.values[pp.name].append(value)
            current[pp.name] = value
        return current

    def as_arrays(self) -> dict:
        out = {"time": numpy.asarray(self.time)}
        out.update({name: numpy.asarray(v) for name, v in self.values.items()})
        return out

    def as_table(self):
        """The history as a :class:`~dualmesh.Table`: the time in s, then one column for each
        post-processor, with its unit."""
        names = [pp.name for pp in self.postprocessors]
        rows = [[t] + [self.values[n][i] for n in names] for i, t in enumerate(self.time)]
        return Table(["time", *names], ["s", *(pp.unit for pp in self.postprocessors)], rows)

    def write_json(self, filename: str) -> None:
        """The history as JSON, which load_json reads back when a run restarts from a checkpoint."""
        with open(filename, "w") as f:
            json.dump({"time": self.time, "values": self.values}, f)

    def load_json(self, filename: str) -> None:
        """Continue the history written by write_json, for the post-processors of this problem."""
        with open(filename) as f:
            saved = json.load(f)
        self.time = [float(t) for t in saved["time"]]
        for name in self.values:
            values = saved["values"].get(name)
            self.values[name] = (
                [float(v) for v in values]
                if values is not None
                else [float("nan")] * len(self.time)
            )
