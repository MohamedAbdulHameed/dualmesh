# SPDX-License-Identifier: LGPL-2.1-or-later
"""The symmetries of every physics and coupling, checked on the discrete solution.

A problem whose domain, mesh, data and conditions are symmetric under a mirror or a point
reflection has a solution with the same symmetry: a scalar and the velocity component along the
mirror are even, the component across it is odd.  The discretisation keeps it exactly on a
symmetric mesh, which the tests check to round-off.  The triangles take diagonal="alternate"
of the mesh generator, which a user gives to make a triangulation symmetric (the default draws
every diagonal the same way, and the mesh then has no mirror symmetry), and the problem of the
input tree reads them, and the quadratic cells, from a mesh file.

A self-adjoint operator (conduction, elasticity) gives a symmetric matrix with FEM, whose test
functions are its trial functions, and with it reciprocity: the response at B to a unit source at
A equals the response at A to a unit source at B.  DMCDM tests with the control volumes, so its
matrix is not symmetric where the coefficients vary, and the measured gap is stated.
"""

from __future__ import annotations

import dualmesh
import numpy
import pytest

methods = ["FEM", "DMCDM"]
elements = ["Quad4", "Tri3", "Quad9", "Tri6"]
exact = 1e-12


def mesh(x, y, n, element_type="Quad4"):
    diagonal = "alternate" if element_type.startswith("Tri") else "right"
    return dualmesh.generate_rectangle_mesh(
        x[0], x[1], y[0], y[1], n[0], n[1], element_type=element_type, diagonal=diagonal
    )


def tree(x, y, n, element_type="Quad4", folder=None, coordinate_system="cartesian", **sections):
    """A problem of the input tree on the rectangle x by y of n cells: the generated mesh of
    quadrilaterals, or the mesh of mesh() written to a file in folder for the other cells."""
    if element_type == "Quad4":
        rectangle = {
            "origin": [f"{x[0]} m", f"{y[0]} m"],
            "size": [f"{x[1] - x[0]} m", f"{y[1] - y[0]} m"],
            "cells": list(n),
        }
        entry = {"rectangle": rectangle}
    else:
        pytest.importorskip("meshio")
        path = str(folder / f"{element_type}.msh")
        dualmesh.write_mesh(mesh(x, y, n, element_type), path)
        entry = {"file": path, "length_unit": "m"}
    return dualmesh.Problem({"mesh": {**entry, "coordinate_system": coordinate_system}, **sections})


def odd(solution, field, image, parity=1.0, column=0):
    """The largest difference between a component of a field of the results and its image,
    over its largest value; parity -1 for an odd field."""
    values = solution.field(field)[:, column]
    return numpy.abs(values - parity * values[image]).max() / numpy.abs(values).max()


def image_of(solution, field, centre, axis=None):
    return partner(solution.coordinates(field), centre, axis)


def partner(points, centre, axis=None):
    """The node at the image of every node: across the line x_axis = centre[axis], or through
    the point centre when axis is None."""
    image = points.copy()
    if axis is None:
        image = 2 * numpy.asarray(centre) - image
    else:
        image[:, axis] = 2 * centre[axis] - image[:, axis]
    index = {tuple(numpy.round(p, 9)): i for i, p in enumerate(points)}
    return numpy.array([index[tuple(numpy.round(q, 9))] for q in image])


def asymmetry(problem, variable, image, parity=1.0):
    """The largest difference between a field and its image, over its largest value; parity -1
    for an odd field."""
    values = problem.values(variable)
    return numpy.abs(values - parity * values[image]).max() / numpy.abs(values).max()


def points_of(problem):
    return numpy.asarray(problem.mesh.points())[:, : problem.mesh.space_dimension]


# ---- mirror symmetry ------------------------------------------------------------------------


@pytest.mark.parametrize("method", methods)
@pytest.mark.parametrize("element_type", elements)
def test_conduction(method, element_type, tmp_path):
    """A conductivity, a source and walls symmetric about x = 1."""
    body = tree((0, 2), (0, 1), (8, 4), element_type, tmp_path, method=method)
    body.physics("heat_conduction")
    body.properties(
        thermal_conductivity="1 + [1 W/(m^3*K)]*(x - 1)^2",
        volumetric_heat_source="2 + [1 W/m^3]*cos(3*(x - 1)) + [1 W/m^4]*y",
    )
    body.boundary_conditions("left", temperature="0 K")
    body.boundary_conditions("right", temperature="0 K")
    body.boundary_conditions("top", heat_flux="2*(temperature - 1)")
    solution = body.solve(report="none")
    image = image_of(solution, "temperature", (1.0, 0.0), axis=0)
    assert odd(solution, "temperature", image) < exact


@pytest.mark.parametrize("method", methods)
def test_transient_conduction(method):
    """Crank-Nicolson from a symmetric start."""
    body = tree((0, 2), (0, 1), (8, 4), method=method)
    body.physics("heat_conduction")
    body.properties(
        thermal_conductivity="1 W/(m*K)",
        density="1 kg/m^3",
        specific_heat_capacity="1 J/(kg*K)",
        volumetric_heat_source="1 + [1 W/m^5]*(x - 1)^2",
    )
    body.initial_conditions(temperature="[1 K/m]*cos((x - [1 m])/[1 m])*y")
    body.boundary_conditions("left", temperature="0 K")
    body.boundary_conditions("right", temperature="0 K")
    body.time(end_time="0.1 s", time_step="0.02 s", time_scheme="Crank-Nicolson")
    solution = body.solve(report="none")
    image = image_of(solution, "temperature", (1.0, 0.0), axis=0)
    assert odd(solution, "temperature", image) < exact


@pytest.mark.parametrize("method", methods)
@pytest.mark.parametrize("element_type", elements)
def test_plane_elasticity(method, element_type, tmp_path):
    """A block on a fixed base, loaded on its top: u_x is odd about x = 1, u_y even."""
    block = tree((0, 2), (0, 1), (8, 4), element_type, tmp_path, method=method)
    block.physics("solid_mechanics", formulation="plane_strain")
    block.properties(
        Young_modulus="100*(1 + (x - 1)^2)",
        Poisson_ratio=0.3,
        body_force_density=["0 N/m^3", "-1 N/m^3"],
    )
    block.boundary_conditions("bottom", fixed=True)
    block.boundary_conditions("top", traction=["0 Pa", "-1 Pa"])
    solution = block.solve(report="none")
    image = image_of(solution, "displacement", (1.0, 0.0), axis=0)
    assert odd(solution, "displacement", image, -1.0) < exact
    assert odd(solution, "displacement", image, column=1) < exact


@pytest.mark.parametrize("method", methods)
def test_axisymmetric_elasticity(method):
    """A thick cylinder under an inner pressure, held at both ends: u_r is even about the middle
    plane z = 1, and u_z odd (measured against u_r, as it vanishes up to round-off)."""
    cylinder = tree((1, 2), (0, 2), (4, 8), coordinate_system="axisymmetric", method=method)
    cylinder.physics("solid_mechanics")
    cylinder.properties(Young_modulus="100 Pa", Poisson_ratio=0.3)
    cylinder.boundary_conditions("bottom", displacement_z="0 m")
    cylinder.boundary_conditions("top", displacement_z="0 m")
    cylinder.boundary_conditions("left", surface_pressure="2 Pa")
    solution = cylinder.solve(report="none")
    image = image_of(solution, "displacement", (0.0, 1.0), axis=1)
    assert odd(solution, "displacement", image) < exact
    u_r, u_z = solution.field("displacement").T
    assert numpy.abs(u_z + u_z[image]).max() < exact * numpy.abs(u_r).max()


@pytest.mark.parametrize("method", methods)
@pytest.mark.parametrize("theory", ["Euler-Bernoulli", "Timoshenko"])
def test_beam(method, theory):
    """A beam pinned at both ends under a load symmetric about its middle: the deflection is
    even."""
    beam = dualmesh.Problem({"mesh": {"segment": {"length": "2 m", "cells": 8}}, "method": method})
    beam.physics(
        "solid_mechanics",
        formulation="beam",
        theory=theory,
        cross_section={"width": "0.2 m", "height": "0.1 m"},
    )
    beam.properties(Young_modulus="100 Pa", Poisson_ratio=0.3)
    beam.loads(line_load="1 + [1 N/m^3]*(x - 1)^2")
    beam.boundary_conditions("left", displacement_x="0 m", displacement_z="0 m")
    beam.boundary_conditions("right", displacement_z="0 m")
    solution = beam.solve(report="none")
    image = image_of(solution, "displacement", (1.0,), axis=0)
    assert odd(solution, "displacement", image, column=1) < exact


@pytest.mark.parametrize("method", methods)
@pytest.mark.parametrize("element_type", elements)
@pytest.mark.parametrize("density", [0.0, 50.0])
def test_channel_flow(method, element_type, density, tmp_path):
    """A channel with an inflow symmetric about y = 1/2: u and p even, v odd, Stokes and
    Navier-Stokes."""
    channel = tree((0, 3), (0, 1), (12, 4), element_type, tmp_path, method=method)
    channel.physics("fluid_dynamics", formulation="equal_order")
    channel.properties(density=f"{density} kg/m^3", dynamic_viscosity="1 Pa*s")
    channel.boundary_conditions("left", velocity=["6*y*(1 - y)", "0 m/s"])
    channel.boundary_conditions("top", velocity=["0 m/s", "0 m/s"])
    channel.boundary_conditions("bottom", velocity=["0 m/s", "0 m/s"])
    solution = channel.solve(report="none")
    image = image_of(solution, "velocity", (0.0, 0.5), axis=1)
    u, v = solution.field("velocity").T
    assert odd(solution, "velocity", image) < exact
    assert numpy.abs(v + v[image]).max() < exact * numpy.abs(u).max()
    assert odd(solution, "pressure", image) < exact


schemes = [("FEM", None), ("FEM", "central"), ("DMCDM", None), ("DMCDM", "central")]
schemes += [("DMCDM", "upwind"), ("DMCDM", "limited")]


@pytest.mark.parametrize("method, scheme", schemes)
def test_natural_convection(method, scheme):
    """A cavity heated on the left and cooled on the right is symmetric under the point
    reflection through its centre: T and the velocity are odd, the pressure even. Newton's method
    starts from the symmetric state, T = 0, the mean of the walls, so that every iterate is
    symmetric and the solution is so to round-off, whatever path Newton's method takes."""
    problem = dualmesh.engine.Problem(mesh((0, 1), (0, 1), (10, 10)), method=method)
    flow = problem.add_physics(
        "fluid_dynamics", dynamic_viscosity=0.71, density=1.0, formulation="equal_order"
    )
    heat = problem.add_physics(
        "heat_conduction",
        thermal_conductivity=1.0,
        density=1.0,
        specific_heat_capacity=1.0,
        advection_scheme=scheme,
        initial_condition=0.0,
    )
    problem.add_coupling(
        "nonisothermal_flow",
        heat_conduction=heat,
        fluid_dynamics=flow,
        gravity=[0.0, -1.0],
        volumetric_expansion_coefficient=1e4 * 0.71,
    )
    flow.add_boundary_condition(
        ["velocity_x = 0", "velocity_y = 0"], boundary=["left", "right", "bottom", "top"]
    )
    heat.add_boundary_condition("temperature = 0.5", boundary="left")
    heat.add_boundary_condition("temperature = -0.5", boundary="right")
    problem.solve(report="none")
    image = partner(points_of(problem), (0.5, 0.5))
    for variable in ("temperature", "velocity_x", "velocity_y"):
        assert asymmetry(problem, variable, image, -1.0) < exact, variable
    assert asymmetry(problem, "pressure", image) < exact


@pytest.mark.parametrize("method", methods)
def test_thermal_expansion(method):
    """A plate heated by a source symmetric about x = 1 and held on its base."""
    plate = tree((0, 2), (0, 1), (8, 4), method=method)
    plate.physics("solid_mechanics", formulation="plane_stress")
    plate.physics("heat_conduction")
    plate.properties(
        Young_modulus="100 Pa",
        Poisson_ratio=0.3,
        thermal_conductivity="1 W/(m*K)",
        volumetric_heat_source="5*(1 + (x - 1)^2)",
        linear_expansion_coefficient="1e-3 1/K",
        stress_free_temperature="0 K",
    )
    plate.boundary_conditions("bottom", fixed=True, temperature="0 K")
    plate.boundary_conditions("left", temperature="0 K")
    plate.boundary_conditions("right", temperature="0 K")
    solution = plate.solve(report="none")
    image = image_of(solution, "temperature", (1.0, 0.0), axis=0)
    assert odd(solution, "temperature", image) < exact
    assert odd(solution, "displacement", image, -1.0) < exact
    assert odd(solution, "displacement", image, column=1) < exact


@pytest.mark.parametrize("method", methods)
def test_a_model_of_your_own(method):
    """div(-D grad c - w c) + a c = f of a model, with D, f even about x = 1 and the velocity w
    along the mirror."""
    body = tree((0, 2), (0, 1), (8, 4), method=method)
    body.models(
        "transport",
        unknown={"solute": {"unit": "mol/m^3"}},
        flux="-[1 m^2/s]*(1 + (x - [1 m])^2/[1 m^2])*grad(solute) - [0, 0.5]*[1 m/s]*solute",
        source="[1 mol/(m^3*s)]*(3 + cos((x - [1 m])/[1 m])) - [2 1/s]*solute",
    )
    body.boundary_conditions("left", solute="0 mol/m^3")
    body.boundary_conditions("right", solute="0 mol/m^3")
    solution = body.solve(report="none")
    image = image_of(solution, "solute", (1.0, 0.0), axis=0)
    assert odd(solution, "solute", image) < exact


# ---- symmetric matrices and reciprocity -----------------------------------------------------


def conduction(method, element_type, coordinates, source=None):
    problem = dualmesh.engine.Problem(
        mesh((0.5, 1.5), (0, 1), (8, 8), element_type), method=method, coordinate_system=coordinates
    )
    heat = problem.add_physics(
        "heat_conduction", thermal_conductivity="1 + [1 W/(m^3*K)]*x*y", initial_condition=0.0
    )
    heat.add_boundary_condition("temperature = 0", boundary="left")
    heat.add_boundary_condition("heat_flux = 2*temperature", boundary="top")
    if source is not None:
        problem.add_point_source(variable="temperature", source=1.0, points=source)
    return problem


def elasticity(method, element_type, coordinates, load=None):
    problem = dualmesh.engine.Problem(
        mesh((0.5, 1.5), (0, 1), (8, 8), element_type), method=method, coordinate_system=coordinates
    )
    plane = {} if coordinates == "axisymmetric" else {"formulation": "plane_strain"}
    solid = problem.add_physics(
        "solid_mechanics", Young_modulus="100*(1 + x)", Poisson_ratio=0.3, **plane
    )
    solid.add_boundary_condition("fixed", boundary="bottom")
    if load is not None:
        point, component = load
        problem.add_point_source(
            variable=solid.variable_names()[component],
            source=1.0,
            points=point,
        )
    return problem, solid.variable_names()


def matrix_asymmetry(problem):
    _, Jacobian = problem.linear_system()
    Jacobian = Jacobian.toarray()
    return numpy.abs(Jacobian - Jacobian.T).max() / numpy.abs(Jacobian).max()


coordinate_systems = ["cartesian", "axisymmetric"]


@pytest.mark.parametrize("element_type", ["Quad4", "Tri3", "Quad9"])
@pytest.mark.parametrize("coordinates", coordinate_systems)
def test_finite_element_matrices_are_symmetric(element_type, coordinates):
    """Conduction with a varying conductivity and a convective condition, and elasticity with a
    varying modulus."""
    assert matrix_asymmetry(conduction("FEM", element_type, coordinates)) < exact
    assert matrix_asymmetry(elasticity("FEM", element_type, coordinates)[0]) < exact


@pytest.mark.parametrize(
    "method, formulation, element_type",
    [
        ("FEM", "Taylor-Hood", "Quad9"),
        ("FEM", "equal_order", "Quad4"),
        ("DMCDM", "equal_order", "Quad4"),
    ],
)
def test_the_Stokes_blocks_are_symmetric(method, formulation, element_type):
    """The viscous block is symmetric, and the gradient block is minus the transpose of the
    divergence block, on both methods."""
    problem = dualmesh.engine.Problem(mesh((0, 1), (0, 1), (4, 4), element_type), method=method)
    flow = problem.add_physics(
        "fluid_dynamics", density=0.0, dynamic_viscosity=1.0, formulation=formulation
    )
    flow.add_boundary_condition(["velocity_x = 1", "velocity_y = 0"], boundary="top")
    flow.add_boundary_condition(
        ["velocity_x = 0", "velocity_y = 0"], boundary=["left", "right", "bottom"]
    )
    _, Jacobian = problem.linear_system()
    Jacobian = Jacobian.toarray()
    pressure = numpy.arange(Jacobian.shape[0]) % 3 == problem.variable_index("pressure")
    viscous = Jacobian[numpy.ix_(~pressure, ~pressure)]
    gradient = Jacobian[numpy.ix_(~pressure, pressure)]
    divergence = Jacobian[numpy.ix_(pressure, ~pressure)]
    assert numpy.abs(viscous - viscous.T).max() < exact * numpy.abs(viscous).max()
    assert numpy.abs(gradient + divergence.T).max() < exact * numpy.abs(gradient).max()


A, B = (0.75, 0.25), (1.25, 0.75)


@pytest.mark.parametrize("element_type", ["Quad4", "Tri3", "Quad9"])
@pytest.mark.parametrize("coordinates", coordinate_systems)
def test_reciprocity(element_type, coordinates):
    """The temperature at B of a unit source at A is that at A of a unit source at B (the Green's
    function is symmetric), and the displacement along y at B of a unit load along x at A is
    the displacement along x at A of a unit load along y at B (Maxwell-Betti).  In
    axisymmetric coordinates the sources are rings."""
    at_b = conduction("FEM", element_type, coordinates, A)
    at_a = conduction("FEM", element_type, coordinates, B)
    at_b.solve(report="none")
    at_a.solve(report="none")
    t_b = at_b.sample("temperature", numpy.array([B]))[0]
    t_a = at_a.sample("temperature", numpy.array([A]))[0]
    assert abs(t_b - t_a) < exact * abs(t_b)
    first, names = elasticity("FEM", element_type, coordinates, (A, 0))
    second, _ = elasticity("FEM", element_type, coordinates, (B, 1))
    first.solve(report="none")
    second.solve(report="none")
    u = first.sample(names[1], numpy.array([B]))[0]
    w = second.sample(names[0], numpy.array([A]))[0]
    assert abs(u - w) < exact * abs(u)
