# SPDX-License-Identifier: LGPL-2.1-or-later
"""The conservation laws of every physics and coupling, checked on the discrete solution.

A conservation law says that what enters a region equals what leaves it plus what it stores.  The
reactions (the residual at the nodes of prescribed values) are the conductive heat flux or the
force that the prescribed boundaries put into the domain.  With the sources, the boundary fluxes
and the storage they close the balance exactly where the discretisation conserves: to round-off,
which the tests check, with Newton's method taken to the round-off level.  Where it does not (the
source form of the advection in the penalty and Taylor-Hood formulations of a flow) the test states
the measured gap.

The tests build each problem as an input, whose postprocessors give the reactions, the flows
through boundaries and the integrals over them.  A test builds it on the engine where it reads
what the results of the input do not hold: the residual of the advection, the node measures of
the lumped storage, and the rate form of a storage, which the conservation law of a model does
not write.  The refusal of a flow that carries another heat capacity than it stores is a check
of the engine, since the input gives the flow and the heat one density.
"""

from __future__ import annotations

import dualmesh
import numpy
import pytest
from dualmesh._core import InputError
from helpers import rectangle_mesh

methods = ["FEM", "DMCDM"]
exact = 1e-11
#: Newton's method to the round-off level of every equation, so that the balances close to it.
to_round_off = {"relative_tolerance": 1e-14}


def rectangle(x, y, cells, element_type="Quad4", coordinates="cartesian"):
    """A problem of the input on the rectangle x[0] < x < x[1], y[0] < y < y[1] of cells[0] by
    cells[1] generated cells of the shape and the order of element_type."""
    mesh = rectangle_mesh((x[1] - x[0], y[1] - y[0]), cells, element_type, (x[0], y[0]))
    options = {} if coordinates == "cartesian" else {"coordinate_system": coordinates}
    return dualmesh.Problem({"mesh": {**mesh, **options}})


def reaction(problem, variable, boundaries):
    """The flow of the equation of a variable into the body through side sets of prescribed
    values, each node once (a corner node belongs to two side sets)."""
    nodes = {}
    for boundary in boundaries:
        nodes.update(problem.boundary_flux(variable, boundary, per_node=True))
    return -sum(nodes.values())


def advective_outflow(problem, kernel, variable, coefficient):
    """What an advection kernel carries out of the domain with the discrete mass flux: through
    the boundary with the velocity there, and through the nodes whose pressure is prescribed, where
    the residual of the mass equation is the mass flux that leaves beyond it, at the value of the
    node (coefficient is rho c_p for the heat and rho for the momentum).  This is the identity of
    the discretisation, so it reads the residual itself."""
    through = sum(
        -problem.kernel_boundary_flux(kernel, side) for side in problem.mesh.sideset_names()
    )
    # The residual is zero, to round-off, at the nodes whose mass equations are solved.
    values = problem.values(variable)
    residual = problem._problem._last_residual()
    pressure = problem.variable_index("pressure")
    count = len(problem._problem.variable_names())
    nodes = {
        node
        for side in problem.mesh.sideset_names()
        for node in problem.boundary_flux("pressure", side, per_node=True)
    }
    return through - coefficient * sum(values[n] * residual[n * count + pressure] for n in nodes)


# ---- heat transfer --------------------------------------------------------------------------


@pytest.mark.parametrize("method", methods)
@pytest.mark.parametrize("element_type", ["Quad4", "Tri3", "Quad9", "Tri6"])
@pytest.mark.parametrize("coordinates", ["cartesian", "axisymmetric"])
def test_steady_conduction(method, element_type, coordinates):
    """The heat that the prescribed temperature takes away equals the heat source plus the heat
    that flows in through a given flux and a convective (Robin) condition."""
    plate = rectangle((0.5, 1.5), (0, 1), (6, 5), element_type, coordinates)
    plate.method(method)
    plate.physics("heat_conduction")
    # The first coordinate is x, or the radius r in axisymmetric coordinates, and the second y,
    # or the axial coordinate z.
    first, second = ("r", "z") if coordinates == "axisymmetric" else ("x", "y")
    plate.properties(
        thermal_conductivity=f"[1 W/(m*K)] + [0.5 W/(m^2*K)]*{first}",
        volumetric_heat_source=f"[10 W/m^3] + [5 W/m^5]*{first}*{second}",
    )
    plate.boundary_conditions("left", temperature="0 K")
    plate.boundary_conditions("right", heat_flux="3 W/m^2")
    plate.boundary_conditions(
        "top",
        convection={"heat_transfer_coefficient": "2 W/(m^2*K)", "ambient_temperature": "1 K"},
    )
    plate.postprocessors("heat_out_left", flow="heat_flux", boundary="left")
    plate.postprocessors("area_right", integral=1, boundary="right")
    plate.postprocessors("area_top", integral=1, boundary="top")
    plate.postprocessors("temperature_top", integral="temperature", boundary="top")
    plate.solver(**to_round_off)
    solution = plate.solve(report="none")
    # The integral of the source 10 + 5 x y over [0.5, 1.5] x [0, 1], with 2 pi r in axisymmetry.
    if coordinates == "axisymmetric":
        source = 2 * numpy.pi * (10 * 1.0 + 5 * (1.5**3 - 0.5**3) / 3 * 0.5)
    else:
        source = 10 * 1.0 + 5 * 1.0 * 0.5
    final = {name: solution.postprocessor(name)[-1] for name in solution.postprocessor_names()}
    given = 3 * final["area_right"]
    robin = 2 * (final["temperature_top"] - final["area_top"])
    balance = -final["heat_out_left"] + source - given - robin
    assert abs(balance) < exact * source, balance


@pytest.mark.parametrize("method", methods)
@pytest.mark.parametrize("element_type", ["Quad4", "Quad9"])
@pytest.mark.parametrize("time_scheme", ["backward_Euler", "Crank-Nicolson"])
def test_transient_conduction(method, element_type, time_scheme):
    """Over a step of the theta method the stored heat rho c_p dT/dt equals the source, the flux
    given at a boundary and the reaction, each at its weight of the two time levels."""
    plate = rectangle((0, 1), (0, 1), (6, 5), element_type)
    plate.method(method)
    plate.physics("heat_conduction")
    plate.properties(
        thermal_conductivity="1 W/(m*K)",
        density="2 kg/m^3",
        specific_heat_capacity="3 J/(kg*K)",
        volumetric_heat_source="10 W/m^3",
    )
    plate.initial_conditions(temperature="[1 K/m^3]*x*(1 - x)*y")
    plate.boundary_conditions("left", temperature="0 K")
    plate.boundary_conditions("right", heat_flux="3 W/m^2")
    plate.postprocessors("heat_out_left", flow="heat_flux", boundary="left")
    plate.postprocessors("integral", integral="temperature")
    plate.time(
        end_time="0.05 s", time_step="0.05 s", time_scheme=time_scheme, step_control={"by": "fixed"}
    )
    plate.solver(**to_round_off)
    solution = plate.solve(report="none")
    integral = solution.postprocessor("integral")
    storage = 6.0 * (integral[-1] - integral[0]) / 0.05
    balance = -solution.postprocessor("heat_out_left")[-1] + 10.0 - 3.0 - storage
    assert abs(balance) < exact * abs(storage), balance


@pytest.mark.parametrize("method", methods)
def test_a_nonlinear_storage_is_conserved_exactly(method):
    """The storage m = u + u^3 of an insulated bar, taken as (m - m_old) / dt over each step:
    nothing crosses the boundary, so the stored amount, the sum of m(u_i) w_i over the nodes with
    the weights w_i of the lumped storage of linear elements, stays the same to round-off.  The
    rate form (1 + 3 u^2) du/dt of the same storage does not conserve it."""

    def bar(**storage):
        mesh = dualmesh.generate_line_mesh(start=0.0, end=1.0, num_elements=20)
        problem = dualmesh.engine.Problem(mesh, method=method)
        problem.add_variable(
            "u", initial_condition=lambda x, y, z, t: 1.0 + 0.8 * numpy.cos(numpy.pi * x)
        )
        problem.add_kernel("diffusion", variable="u")
        problem.add_kernel("time_derivative", variable="u", **storage)
        problem.initialize()
        return problem

    def stored(problem):
        x = problem.node_coordinates()[:, 0]
        order = numpy.argsort(x)
        x, u = x[order], problem.values("u")[order]
        weights = numpy.zeros_like(x)
        weights[1:] += 0.5 * numpy.diff(x)
        weights[:-1] += 0.5 * numpy.diff(x)
        return float(numpy.sum(weights * (u + u**3)))

    steps = {"end_time": 0.2, "time_step": 0.05, "time_scheme": "backward_Euler", "report": "none"}
    conserving = bar(storage="u + u^3")
    start = stored(conserving)
    conserving.solve_transient(**steps, **to_round_off)
    assert abs(stored(conserving) - start) < exact * start
    rate = bar(coefficient="1 + 3*u^2")
    rate.solve_transient(**steps, **to_round_off)
    assert abs(stored(rate) - start) > 1e-6 * start


@pytest.mark.parametrize("method", methods)
@pytest.mark.parametrize("element_type", ["Quad4", "Tri3"])
def test_an_insulated_body_of_revolution_heats_uniformly(method, element_type):
    """The cylinder 0 <= r <= 1, 0 <= z <= 1 in axisymmetric coordinates, insulated, at the
    temperature 1 and heated by the uniform source Q = 10 with rho c_p = 6.  It heats uniformly,
    T = 1 + Q t / (rho c_p), and its heat, the integral of rho c_p T, rises by Q V t, with
    V = int 2 pi r dr dz = pi its volume.  The storage is lumped on these linear elements, and a
    uniform field conducts no heat, so node i heats at the rate S_i / (rho c_p M_i), with M_i
    the node measure of the lumped storage and S_i the integral of the source over the node.
    The field stays uniform only where M_i integrates 2 pi r as S_i does, which includes the
    nodes on the axis r = 0."""
    cylinder = rectangle((0, 1), (0, 1), (4, 4), element_type, "axisymmetric")
    cylinder.method(method)
    cylinder.physics("heat_conduction")
    cylinder.properties(
        thermal_conductivity="1 W/(m*K)",
        density="2 kg/m^3",
        specific_heat_capacity="3 J/(kg*K)",
        volumetric_heat_source="10 W/m^3",
    )
    cylinder.initial_conditions(temperature="1 K")
    cylinder.postprocessors("integral", integral="temperature")
    cylinder.time(
        end_time="0.2 s",
        time_step="0.05 s",
        time_scheme="backward_Euler",
        step_control={"by": "fixed"},
    )
    cylinder.solver(**to_round_off)
    solution = cylinder.solve(report="none")
    assert solution.field("temperature")[:, 0] == pytest.approx(1.0 + 10.0 * 0.2 / 6.0, rel=1e-12)
    heat = 6.0 * solution.postprocessor("integral")
    assert abs(heat[-1] - heat[0] - 10.0 * numpy.pi * 0.2) < exact * heat[-1]


@pytest.mark.parametrize("method", methods)
def test_a_body_of_revolution_heated_through_its_base_heats_as_a_column(method):
    """The cylinder 0 <= r <= 1, 0 <= z <= 1 in axisymmetric coordinates, insulated but for the
    uniform inflow q = 5 through its base z = 0, with rho c_p = 6 and the storage and the inflow
    lumped at the nodes.  The temperature depends on z and t only, so the nodes of each row of the
    Quad4 grid share it.  The heat that enters, q pi t through the base of area pi, is the heat
    stored, sum_i rho c_p (T_i - 1) M_i with M_i the node measures.  On this grid every term of
    the equation of a node, the storage, the conduction along z and the inflow, carries the same
    integral of 2 pi r over the node, so the rows hold the same temperature only where the lumped
    storage and the lumped inflow integrate 2 pi r, which includes the nodes on the axis."""
    mesh = dualmesh.generate_rectangle_mesh(0, 1, 0, 1, 4, 4, element_type="Quad4")
    problem = dualmesh.engine.Problem(mesh, method=method, coordinate_system="axisymmetric")
    problem.add_variable("temperature", initial_condition=lambda x, y, z, t: 1.0)
    problem.add_kernel("diffusion", variable="temperature", diffusivity=1.0)
    problem.add_kernel("time_derivative", variable="temperature", coefficient=6.0)
    problem.add_boundary_condition(
        "Neumann", "bottom", variable="temperature", inflow=5.0, quadrature="nodal"
    )
    problem.initialize()
    measures = problem.node_measures()
    problem.solve_transient(
        end_time=0.2,
        time_step=0.05,
        time_scheme="backward_Euler",
        step_control={"by": "fixed"},
        report="none",
        **to_round_off,
    )
    temperature = problem.values("temperature")
    z = problem.node_coordinates()[:, 1]
    for height in numpy.unique(numpy.round(z, 12)):
        row = temperature[numpy.isclose(z, height)]
        assert numpy.ptp(row) < 1e-12 * numpy.abs(row).max(), (height, row)
    stored = 6.0 * numpy.sum((temperature - 1.0) * measures)
    assert abs(stored - 5.0 * numpy.pi * 0.2) < exact * stored


# ---- solid mechanics ------------------------------------------------------------------------


@pytest.mark.parametrize("method", methods)
@pytest.mark.parametrize("element_type", ["Quad4", "Tri3", "Quad9"])
def test_plane_stress_equilibrium(method, element_type):
    """The reactions of the support balance the traction and the body force."""
    plate = rectangle((0, 2), (0, 1), (6, 4), element_type)
    plate.method(method)
    plate.physics("solid_mechanics", formulation="plane_stress")
    plate.properties(
        Young_modulus="100 Pa", Poisson_ratio=0.3, body_force_density=["0.5 N/m^3", "-2 N/m^3"]
    )
    plate.boundary_conditions("left", fixed=True)
    plate.boundary_conditions("right", traction=["1 Pa", "-3 Pa"])
    plate.postprocessors("support", flow="traction", boundary="left")
    plate.solver(**to_round_off)
    solution = plate.solve(report="none")
    assert abs(solution.postprocessor("support_x")[-1] + 1.0 * 1 + 0.5 * 2) < exact
    assert abs(solution.postprocessor("support_y")[-1] - 3.0 * 1 - 2.0 * 2) < exact


@pytest.mark.parametrize("method", methods)
def test_axisymmetric_equilibrium(method):
    """A thick cylinder under its weight and an inner pressure: the reaction of the support is the
    weight, and the pressure, which is radial, has no resultant along the axis."""
    cylinder = rectangle((1, 2), (0, 1), (5, 4), coordinates="axisymmetric")
    cylinder.method(method)
    cylinder.physics("solid_mechanics")
    cylinder.properties(
        Young_modulus="100 Pa", Poisson_ratio=0.3, body_force_density=["0 N/m^3", "-1 N/m^3"]
    )
    cylinder.boundary_conditions("bottom", displacement_z="0 m")
    cylinder.boundary_conditions("left", surface_pressure="2 Pa")
    cylinder.postprocessors("support", flow="traction_z", boundary="bottom")
    cylinder.solver(**to_round_off)
    solution = cylinder.solve(report="none")
    weight = numpy.pi * (2**2 - 1**2) * 1.0
    assert abs(solution.postprocessor("support")[-1] - weight) < exact * weight


@pytest.mark.parametrize("method", methods)
@pytest.mark.parametrize("theory", ["Euler-Bernoulli", "Timoshenko"])
def test_beam_equilibrium(method, theory):
    """A cantilever under the load 3 + x per unit length: the shear at the clamp is the load, 8."""
    beam = dualmesh.Problem({"mesh": {"segment": {"length": "2 m", "cells": 8}}})
    beam.method(method)
    beam.physics(
        "solid_mechanics",
        formulation="beam",
        theory=theory,
        cross_section={"width": "0.2 m", "height": "0.1 m"},
    )
    beam.properties(Young_modulus="100 Pa", Poisson_ratio=0.3)
    beam.loads(line_load="3 + [1 N/m^2]*x")
    beam.boundary_conditions("left", fixed=True)
    beam.postprocessors("clamp", flow="traction_z", boundary="left")
    beam.solver(**to_round_off)
    solution = beam.solve(report="none")
    assert abs(solution.postprocessor("clamp")[-1] + 8.0) < exact * 8.0


@pytest.mark.parametrize("method", methods)
@pytest.mark.parametrize("theory", ["first_order", "classical"])
def test_circular_plate_equilibrium(method, theory):
    """A clamped circular plate of radius 1 under the pressure 2: the edge carries 2 pi."""
    plate = dualmesh.Problem(
        {"mesh": {"segment": {"length": "1 m", "cells": 8}, "coordinate_system": "axisymmetric"}}
    )
    plate.method(method)
    plate.physics("solid_mechanics", formulation="circular_plate", theory=theory, thickness="0.1 m")
    plate.properties(Young_modulus="100 Pa", Poisson_ratio=0.3)
    plate.loads(surface_load="2 N/m^2")
    plate.boundary_conditions("right", fixed=True)
    plate.postprocessors("edge", flow="traction_z", boundary="right")
    plate.solver(**to_round_off)
    solution = plate.solve(report="none")
    assert abs(solution.postprocessor("edge")[-1] + 2 * numpy.pi) < exact * 2 * numpy.pi


# ---- general form ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", methods)
def test_general_form(method):
    """div(-c grad u - alpha u + gamma) + a u = f, a model of the input: the conservative fluxes
    leave only at the prescribed boundary (the others hold zero total flux), so the reaction
    balances the source f less the absorption a u.  The unknown u is a length, so that the
    flux takes the term x of gamma."""
    plate = dualmesh.Problem({"mesh": {"rectangle": {"size": ["2 m", "1 m"], "cells": [8, 4]}}})
    plate.method(method)
    plate.models(
        "general_form",
        unknown={"u": {"unit": "m"}},
        flux="-(1 + x)*grad(u) - [1, 0.5]*u + [0.2, x]",
        source="3 + [1 1/m]*y - 2*u",
        flux_name="u_flux",
    )
    plate.boundary_conditions("left", u="0 m")
    plate.postprocessors("out_left", flow="u_flux", boundary="left")
    plate.postprocessors("integral", integral="u")
    plate.solver(**to_round_off)
    solution = plate.solve(report="none")
    source = 3.0 * 2 + 0.5 * 2
    balance = (
        -solution.postprocessor("out_left")[-1]
        + source
        - 2.0 * solution.postprocessor("integral")[-1]
    )
    assert abs(balance) < exact * source, balance


# ---- couplings of solids --------------------------------------------------------------------


@pytest.mark.parametrize("method", methods)
def test_thermal_expansion(method):
    """A heated bar held at both ends: the two supports push with equal and opposite forces, and
    they take away the heat of the source."""
    bar = dualmesh.Problem({"mesh": {"rectangle": {"size": ["2 m", "1 m"], "cells": [6, 3]}}})
    bar.method(method)
    bar.physics("solid_mechanics", formulation="plane_stress")
    bar.physics("heat_conduction")
    bar.properties(
        Young_modulus="100 Pa",
        Poisson_ratio=0.3,
        thermal_conductivity="1 W/(m*K)",
        volumetric_heat_source="5 W/m^3",
        linear_expansion_coefficient="1e-3 1/K",
        stress_free_temperature="0 K",
    )
    for side in ("left", "right"):
        bar.boundary_conditions(side, fixed=True, temperature="0 K")
        bar.postprocessors(f"support_{side}", flow="traction_x", boundary=side)
        bar.postprocessors(f"heat_out_{side}", flow="heat_flux", boundary=side)
    bar.solver(**to_round_off)
    solution = bar.solve(report="none")
    left = solution.postprocessor("support_left")[-1]
    right = solution.postprocessor("support_right")[-1]
    heat_out = sum(solution.postprocessor(f"heat_out_{side}")[-1] for side in ("left", "right"))
    assert abs(left) > 1e-3
    assert abs(left + right) < exact * abs(left)
    assert abs(-heat_out + 5.0 * 2) < exact * 10


# ---- fluid dynamics -------------------------------------------------------------------------


def channel(method, element_type="Quad4", formulation="equal_order", density=10.0, outlet="free"):
    """A channel 3 x 1 with a skewed inflow and a body force: it develops along its length, so the
    momentum that enters differs from the momentum that leaves.  The outlet is traction-free, or
    has its pressure prescribed."""
    mesh = dualmesh.generate_rectangle_mesh(0, 3, 0, 1, 12, 4, element_type=element_type)
    problem = dualmesh.engine.Problem(mesh, method=method)
    flow = problem.add_physics(
        "fluid_dynamics",
        density=density,
        dynamic_viscosity=1.0,
        formulation=formulation,
        viscous_form="laplacian",
        body_force_density=[0.3, 0.1],
    )
    flow.add_boundary_condition(
        ["velocity_x = 6*y*(1 - y)*(1 + y)/1.5", "velocity_y = 0"], boundary="left"
    )
    flow.add_boundary_condition(["velocity_x = 0", "velocity_y = 0"], boundary=["top", "bottom"])
    if outlet == "pressure":
        problem.add_boundary_condition("Dirichlet", "right", variable="pressure", value=0.0)
    problem.solve(report="none", **to_round_off)
    return problem


def channel_input(method, outlet="free"):
    """A channel 3 x 1 of 12 x 4 cells with a skewed inflow and a body force, as an input, solved:
    the flow of the mass equation through each boundary and the inflow of the inlet profile.
    The outlet is traction-free, or has its pressure prescribed."""
    flow = rectangle((0, 3), (0, 1), (12, 4))
    flow.method(method)
    flow.physics("fluid_dynamics", formulation="equal_order", viscous_form="laplacian")
    flow.properties(
        density="10 kg/m^3",
        dynamic_viscosity="1 Pa*s",
        body_force_density=["0.3 N/m^3", "0.1 N/m^3"],
    )
    flow.boundary_conditions(
        "left",
        velocity_x="[6 m/s]*(y/[1 m])*(1 - y/[1 m])*(1 + y/[1 m])/1.5",
        velocity_y="0 m/s",
    )
    for side in ("top", "bottom"):
        flow.boundary_conditions(side, velocity_x="0 m/s", velocity_y="0 m/s")
    if outlet == "pressure":
        flow.boundary_conditions("right", pressure="0 Pa")
    for side in ("left", "right", "bottom", "top"):
        flow.postprocessors(f"volume_{side}", flow="velocity", boundary=side)
    flow.postprocessors("inflow", integral="velocity_x", boundary="left")
    flow.solver(**to_round_off)
    return flow.solve(report="none")


@pytest.mark.parametrize("method", methods)
@pytest.mark.parametrize("outlet", ["free", "pressure"])
def test_mass(method, outlet):
    """What flows in flows out: the flows of the mass equation through the boundaries sum to zero,
    and the inflow is that of the inlet profile.  Where the outlet pressure is prescribed, the
    mass equations of its nodes are replaced, and the flow there is their reaction."""
    solution = channel_input(method, outlet)
    inflow = solution.postprocessor("inflow")[-1]
    flows = {
        side: solution.postprocessor(f"volume_{side}")[-1]
        for side in ("left", "right", "bottom", "top")
    }
    assert abs(flows["left"] + inflow) < exact * inflow, flows
    assert abs(sum(flows.values())) < exact * inflow, flows


@pytest.mark.parametrize("method", methods)
@pytest.mark.parametrize("element_type", ["Quad4", "Tri3", "Quad9"])
@pytest.mark.parametrize("outlet", ["free", "pressure"])
@pytest.mark.parametrize("density", [0.0, 10.0])
def test_momentum(method, element_type, outlet, density):
    """The forces on the fluid (the reactions of the walls and the inlet, and the body force)
    equal the momentum that it carries out with the discrete mass flux.  The outlet takes no
    force: it is traction-free, or its pressure is zero."""
    problem = channel(method, element_type, density=density, outlet=outlet)
    walls = ["left", "top", "bottom"]
    for component, (velocity, force) in enumerate((("velocity_x", 0.3), ("velocity_y", 0.1))):
        kernel = f"advection_{component}"
        carried = advective_outflow(problem, kernel, velocity, density) if density else 0.0
        balance = reaction(problem, velocity, walls) + force * 3.0 - carried
        assert abs(balance) < exact * 10, (velocity, balance)


def cavity(method, n=8):
    """A closed cavity with a smooth lid, as an input: the force of the fluid on all the walls
    and on the lid, by component."""
    flow = rectangle((0, 1), (0, 1), (n, n))
    flow.method(method)
    flow.physics("fluid_dynamics", formulation="equal_order")
    flow.properties(density="100 kg/m^3", dynamic_viscosity="1 Pa*s")
    flow.boundary_conditions(
        "top", velocity_x="[16 m/s]*(x/[1 m])^2*(1 - x/[1 m])^2", velocity_y="0 m/s"
    )
    for side in ("left", "right", "bottom"):
        flow.boundary_conditions(side, velocity_x="0 m/s", velocity_y="0 m/s")
    flow.postprocessors("walls", flow="traction", boundary=["left", "right", "bottom", "top"])
    flow.postprocessors("lid", flow="traction_x", boundary="top")
    return flow


@pytest.mark.parametrize("method", methods)
def test_momentum_of_a_closed_flow(method):
    """The forces of the walls on a steady enclosed flow sum to zero: the lid drags the fluid one
    way and the other walls hold it back."""
    flow = cavity(method)
    flow.solver(**to_round_off)
    solution = flow.solve(report="none")
    lid = solution.postprocessor("lid")[-1]
    for component in ("walls_x", "walls_y"):
        assert abs(solution.postprocessor(component)[-1]) < exact * abs(lid), component


@pytest.mark.parametrize("method", methods)
def test_the_walls_of_a_driven_channel_carry_its_body_force(method):
    """A body force f drives the flow through a channel of 8 by 6 triangles, periodic in x, from
    rest to its steady state at t = 4: the walls then carry the whole force, so the force of the
    fluid on them is f times the area of the channel.  The transient solve of the flow is the
    monolithic one, whose steady state does not depend on the step (that of the projection does
    above a step, test_projection.py)."""
    flow = rectangle((0, 2), (0, 1), (8, 6), "Tri3")
    flow.method(method)
    flow.physics("fluid_dynamics", formulation="equal_order")
    flow.properties(
        density="1 kg/m^3",
        dynamic_viscosity="1 Pa*s",
        body_force_density=["3 N/m^3", "0 N/m^3"],
    )
    flow.interfaces("ends", periodic={}, primary="left", secondary="right")
    for side in ("bottom", "top"):
        flow.boundary_conditions(side, velocity_x="0 m/s", velocity_y="0 m/s")
    flow.initial_conditions(velocity=["0 m/s", "0 m/s"])
    flow.postprocessors("walls", flow="traction", boundary=["bottom", "top"])
    flow.time(end_time="4 s", time_step="0.05 s")
    solution = flow.solve(report="none")
    assert solution.postprocessor("walls_x")[-1] == pytest.approx(3.0 * 2.0 * 1.0, rel=1e-6)
    assert -solution.postprocessor("walls_y")[-1] == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize("method", methods)
@pytest.mark.parametrize("time_scheme", ["backward_Euler", "Crank-Nicolson"])
def test_momentum_of_a_flow_started_from_rest(method, time_scheme):
    """Over a step the forces of the walls change the momentum of the fluid, rho int dv/dt.  The
    second step is checked: its old time carries the velocity that the mass equation of the
    first step conserved."""
    flow = cavity(method)
    dt = 0.01
    flow.initial_conditions(velocity=["0 m/s", "0 m/s"])
    flow.postprocessors("momentum_x", integral="velocity_x")
    flow.postprocessors("momentum_y", integral="velocity_y")
    flow.time(
        end_time=f"{2 * dt} s",
        time_step=f"{dt} s",
        time_scheme=time_scheme,
        step_control={"by": "fixed"},
    )
    flow.solver(**to_round_off)
    solution = flow.solve(report="none")
    lid = abs(solution.postprocessor("lid")[-1])
    for component in ("x", "y"):
        integral = solution.postprocessor(f"momentum_{component}")
        storage = 100.0 * (integral[-1] - integral[-2]) / dt
        balance = -solution.postprocessor(f"walls_{component}")[-1] - storage
        assert abs(balance) < exact * lid, (component, balance)


# ---- heat carried by a flow -----------------------------------------------------------------

schemes = [("FEM", None), ("FEM", "central"), ("DMCDM", None), ("DMCDM", "central")]
schemes += [("DMCDM", "upwind"), ("DMCDM", "linear_upwind"), ("DMCDM", "limited")]


@pytest.mark.parametrize("method, scheme", schemes)
def test_heat_in_a_closed_cavity(method, scheme):
    """Natural convection in a square heated on the left and cooled at the top, which has no
    symmetry that would make the balance close by itself: the heat that enters equals the heat
    that leaves."""
    cavity = rectangle((0, 1), (0, 1), (8, 8))
    cavity.method(method)
    cavity.physics("fluid_dynamics", formulation="equal_order")
    cavity.physics("heat_conduction", **({} if scheme is None else {"advection_scheme": scheme}))
    cavity.properties(
        dynamic_viscosity="0.71 Pa*s",
        density="1 kg/m^3",
        thermal_conductivity="1 W/(m*K)",
        specific_heat_capacity="1 J/(kg*K)",
        volumetric_expansion_coefficient=f"{1e4 * 0.71} 1/K",
        reference_temperature="0 K",
    )
    cavity.gravity(["0 m/s^2", "-1 m/s^2"])
    for side in ("left", "right", "bottom", "top"):
        cavity.boundary_conditions(side, velocity_x="0 m/s", velocity_y="0 m/s")
    cavity.boundary_conditions("left", temperature="1 K")
    cavity.boundary_conditions("top", temperature="0 K")
    cavity.initial_conditions(temperature="0 K")
    cavity.postprocessors("heat_out_left", flow="heat_flux", boundary="left")
    cavity.postprocessors("heat_out", flow="heat_flux", boundary=["left", "top"])
    cavity.solver(**to_round_off)
    solution = cavity.solve(report="none")
    hot = -solution.postprocessor("heat_out_left")[-1]
    assert abs(solution.postprocessor("heat_out")[-1]) < exact * hot


@pytest.mark.parametrize("method, scheme", schemes)
@pytest.mark.parametrize("outlet", ["free", "pressure"])
def test_heat_carried_out_of_a_channel(method, scheme, outlet):
    """A channel heated from below: the heat that the wall gives and the inlet conducts equals the
    heat that the flow carries out with the discrete mass flux."""
    mesh = dualmesh.generate_rectangle_mesh(0, 3, 0, 1, 12, 4)
    problem = dualmesh.engine.Problem(mesh, method=method)
    flow = problem.add_physics(
        "fluid_dynamics",
        density=10.0,
        dynamic_viscosity=1.0,
        formulation="equal_order",
        viscous_form="laplacian",
    )
    heat = problem.add_physics(
        "heat_conduction",
        thermal_conductivity=0.05,
        density=10.0,
        specific_heat_capacity=1.0,
        advection_scheme=scheme,
    )
    problem.add_coupling("nonisothermal_flow", heat_conduction=heat, fluid_dynamics=flow)
    flow.add_boundary_condition(
        ["velocity_x = 6*y*(1 - y)*(1 + y)/1.5", "velocity_y = 0"], boundary="left"
    )
    flow.add_boundary_condition(["velocity_x = 0", "velocity_y = 0"], boundary=["top", "bottom"])
    if outlet == "pressure":
        problem.add_boundary_condition("Dirichlet", "right", variable="pressure", value=0.0)
    heat.add_boundary_condition("temperature = 0", boundary="left")
    heat.add_boundary_condition("temperature = 1 + [1 K/m]*x", boundary="bottom")
    problem.solve(report="none", **to_round_off)
    carried = advective_outflow(problem, "advection_2", "temperature", 10.0)
    balance = reaction(problem, "temperature", ["left", "bottom"]) - carried
    assert abs(balance) < exact * carried, balance


@pytest.mark.parametrize(
    "heat_capacity, message",
    [
        ({"density": 1.0, "specific_heat_capacity": 4182.0}, "the density 1.0"),
        ({}, "needs its density and specific_heat_capacity"),
    ],
)
def test_a_flow_that_carries_another_heat_capacity_than_it_stores_is_refused(
    heat_capacity, message
):
    """Heat is conserved only when its storage and its convection take one density and one
    specific heat: a heat_conduction physics of another density than the flow, or without a
    specific heat, is refused."""
    mesh = dualmesh.generate_rectangle_mesh(0, 1, 0, 1, 2, 2)
    problem = dualmesh.engine.Problem(mesh)
    flow = problem.add_physics("fluid_dynamics", density=1000.0, dynamic_viscosity=1e-3)
    heat = problem.add_physics("heat_conduction", thermal_conductivity=0.6, **heat_capacity)
    problem.add_coupling("nonisothermal_flow", heat_conduction=heat, fluid_dynamics=flow)
    with pytest.raises(InputError, match=message):
        problem.solve(report="none")
