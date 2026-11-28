"""The pressure level of an enclosed flow, which the solver fixes itself: a flow whose boundary
prescribes no pressure determines it only up to a constant, and the reported pressure has a mean
of zero.  A flow with an outlet keeps the level its outlet sets.

Two tests build the flow on the engine: a momentum source of a Python kernel that reads the
pressure, which the input has no key for, and a second solve of the same problem, which says once
that the velocity of the walls leaves the box."""

from __future__ import annotations

import dualmesh
import numpy
import pytest
from dualmesh._core import InputError

methods = ["FEM", "DMCDM"]


walls = ("left", "bottom", "top")


def cavity(method, pin=None, pin_value=0.0):
    """The lid-driven cavity at Re = 100 on 8 by 8 cells, its walls at rest, with the pressure
    pin_value in Pa prescribed at the point pin when it is given. The results hold the integral
    of the pressure, the pressure at the centre and the force of the fluid on the walls left,
    bottom and top."""
    flow = dualmesh.Problem(
        {"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [8, 8]}}, "method": method}
    )
    flow.physics("fluid_dynamics", formulation="equal_order")
    flow.properties(density="100 kg/m^3", dynamic_viscosity="1 Pa*s")
    flow.boundary_conditions("top", velocity_x="1 m/s", velocity_y="0 m/s")
    for wall in ("left", "right", "bottom"):
        flow.boundary_conditions(wall, velocity_x="0 m/s", velocity_y="0 m/s")
    if pin is not None:
        flow.boundary_conditions(
            "reference_pressure",
            point=[f"{pin[0]!r} m", f"{pin[1]!r} m"],
            pressure=f"{float(pin_value)!r} Pa",
        )
    flow.postprocessors("pressure_integral", integral="pressure")
    flow.postprocessors("centre_pressure", value="pressure", point=["0.5 m", "0.5 m"])
    for wall in walls:
        flow.postprocessors(f"force_{wall}", flow="traction", boundary=wall)
    return flow.solve(report="none")


def enclosed_cavity(method, bottom="wall"):
    """The lid-driven cavity at Re = 100 on 8 by 8 cells, with no pressure prescribed: the lid
    moves at 1 m/s, the side walls are at rest, and the bottom is a wall at rest or a plane of
    symmetry.  Returns the solution with the integral of the pressure, which is its mean over
    the unit square."""
    flow = dualmesh.Problem(
        {"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [8, 8]}}, "method": method}
    )
    flow.physics("fluid_dynamics", formulation="equal_order")
    flow.properties(density="100 kg/m^3", dynamic_viscosity="1 Pa*s")
    flow.boundary_conditions("top", velocity=["1 m/s", "0 m/s"])
    for wall in ("left", "right"):
        flow.boundary_conditions(wall, velocity=["0 m/s", "0 m/s"])
    if bottom == "symmetry":
        flow.boundary_conditions("bottom", "symmetry")
    else:
        flow.boundary_conditions("bottom", velocity=["0 m/s", "0 m/s"])
    flow.postprocessors("pressure_integral", integral="pressure")
    return flow.solve(report="none")


@pytest.mark.parametrize("method", methods)
def test_an_enclosed_flow_reports_the_pressure_with_a_mean_of_zero(method):
    solution = enclosed_cavity(method)
    p = solution.field("pressure")
    assert abs(solution.postprocessor("pressure_integral")[0]) < 1e-10 * numpy.abs(p).max()


@pytest.mark.parametrize("method", methods)
def test_the_held_level_changes_the_pressure_by_a_constant_only(method):
    """Against the pressure prescribed at a point: the velocity is the same, and the pressures
    differ by a constant."""
    free, pinned = cavity(method), cavity(method, pin=(0.5, 0.0))
    numpy.testing.assert_allclose(free.field("velocity"), pinned.field("velocity"), atol=1e-10)
    difference = free.field("pressure") - pinned.field("pressure")
    assert numpy.ptp(difference) < 1e-8 * numpy.abs(pinned.field("pressure")).max()
    # A condition that sets the level is kept: no shift applies to the pinned pressure. The
    # cavity has the area 1 m^2, so the integral of the pressure is its mean.
    mean = pinned.postprocessor("pressure_integral")[-1]
    assert abs(mean) > 1e-3 * numpy.abs(pinned.field("pressure")).max()


@pytest.mark.parametrize("method", methods)
def test_a_plane_of_symmetry_leaves_the_level_free(method):
    """A symmetry plane holds the normal velocity only; the flow is still enclosed."""
    solution = enclosed_cavity(method, bottom="symmetry")
    p = solution.field("pressure")
    assert abs(solution.postprocessor("pressure_integral")[0]) < 1e-10 * numpy.abs(p).max()


def test_the_projection_reports_the_pressure_with_a_mean_of_zero():
    """The projection solves its own pressure equation, with the same convention: the decaying
    Taylor-Green vortex of viscosity 0.1 Pa s in [0, 2 pi]^2, its velocity prescribed on the
    walls."""
    side = 2 * numpy.pi
    vortex = dualmesh.Problem(
        {
            "mesh": {"rectangle": {"size": [f"{side!r} m", f"{side!r} m"], "cells": [16, 16]}},
            "method": "FEM",
        }
    )
    vortex.physics("fluid_dynamics", formulation="equal_order", time_integration="projection")
    vortex.properties(density="1 kg/m^3", dynamic_viscosity="0.1 Pa*s")
    decay = "exp(-[0.2 1/s]*time)"
    velocity = ["-[1 m/s]*cos(x/[1 m])*sin(y/[1 m])", "[1 m/s]*sin(x/[1 m])*cos(y/[1 m])"]
    for wall in ("left", "right", "bottom", "top"):
        vortex.boundary_conditions(wall, velocity=[f"{value}*{decay}" for value in velocity])
    vortex.initial_conditions(velocity=velocity)
    vortex.time(end_time="0.1 s", time_step="0.02 s")
    vortex.postprocessors("pressure_integral", integral="pressure")
    solution = vortex.solve(report="none")
    mean = solution.postprocessor("pressure_integral")[-1] / side**2
    assert abs(mean) < 1e-10 * numpy.abs(solution.field("pressure")).max()


class pressure_source(dualmesh.PythonKernel):
    """A momentum source c p (or c p u, zero at rest, as the stress of a viscosity that depends on
    the pressure, the law of Barus, is): a term whose value changes with the pressure level."""

    def setup(self, problem):
        self.p = problem.variable_index("pressure")
        self.u = problem.variable_index("velocity_x")

    def compute_source(self, ctx):
        value = 0.1 * ctx.value(self.p)
        return value * ctx.value(self.u) if self.zero_at_rest else value


@pytest.mark.parametrize("zero_at_rest", [False, True])
def test_a_level_that_enters_the_flow_is_refused(zero_at_rest):
    """With such a term every pressure level gives a flow of its own, and the mass equations of an
    enclosed flow do not fix it: the level must be given.  The term c p shows at the start, c p u
    only in the converged flow."""
    mesh = dualmesh.generate_rectangle_mesh(0, 1, 0, 1, 6, 6)
    problem = dualmesh.engine.Problem(mesh, method="DMCDM")
    flow = problem.add_physics(
        "fluid_dynamics", density=0.0, dynamic_viscosity=1.0, formulation="equal_order"
    )
    flow.add_boundary_condition(["velocity_x = 1", "velocity_y = 0"], boundary="top")
    flow.add_boundary_condition(
        ["velocity_x = 0", "velocity_y = 0"], boundary=["left", "right", "bottom"]
    )
    problem.add_kernel(pressure_source(variable="velocity_x", zero_at_rest=zero_at_rest))
    with pytest.raises(InputError, match="Give the pressure at a point"):
        problem.solve(report="none")


@pytest.mark.parametrize("method", methods)
def test_a_net_flux_through_the_walls_is_refused(method):
    """A velocity that leaves through every wall of a box cannot belong to an incompressible flow:
    the integral of u.n of the data over the boundary is 2 m^2/s, the whole of the integral of
    |u.n|, so the problem has no solution, and the solve refuses it, with the net flux, at its first
    residual, before any Newton step."""
    mesh = dualmesh.generate_rectangle_mesh(0, 1, 0, 1, 6, 6)
    problem = dualmesh.engine.Problem(mesh, method=method)
    flow = problem.add_physics(
        "fluid_dynamics", density=0.0, dynamic_viscosity=1.0, formulation="equal_order"
    )
    flow.add_boundary_condition(
        ["velocity_x = [1 1/s]*(x - 0.5)", "velocity_y = [1 1/s]*(y - 0.5)"],
        boundary=["left", "right", "bottom", "top"],
    )
    with pytest.raises(
        InputError, match=r"^boundary_conditions: .*net flux of 2 m\^2/s, 1 of its .*no solution"
    ):
        problem.solve(report="none")


def test_the_projection_refuses_a_net_flux_through_the_walls():
    """The projection solves the same enclosed flow by its own pressure equation, and refuses the
    same data."""
    flow = dualmesh.Problem({"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [6, 6]}}})
    flow.method("FEM")
    flow.physics("fluid_dynamics", formulation="equal_order", time_integration="projection")
    flow.properties(density="1 kg/m^3", dynamic_viscosity="1 Pa*s")
    for wall in ("left", "right", "bottom", "top"):
        flow.boundary_conditions(wall, velocity=["[1 1/s]*(x - [0.5 m])", "[1 1/s]*(y - [0.5 m])"])
    flow.initial_conditions(velocity=["0 m/s", "0 m/s"])
    flow.time(end_time="0.2 s", time_step="0.1 s", step_control={"by": "fixed"})
    with pytest.raises(InputError, match=r"^boundary_conditions: .*net flux .*no solution"):
        flow.solve(report="none")


@pytest.mark.parametrize("method", methods)
def test_an_enclosed_potential_flow_converges_to_its_data(method):
    """u = (e^x sin y, e^x cos y) is the gradient of the harmonic potential e^x sin y, so it is a
    Stokes flow with a constant pressure and no net flux through any closed boundary. Prescribed
    on the four walls of the unit square, its interpolation leaves the mass equations a remainder
    of the order of h^2, which the solve spreads over them: the flow is the potential flow, its
    error falls as the mesh is refined, and so does the pressure, whose exact value is constant:
    no remainder concentrates at the held pressure unknown."""
    exact = ("[1 m/s]*exp(x/[1 m])*sin(y/[1 m])", "[1 m/s]*exp(x/[1 m])*cos(y/[1 m])")
    errors, pressures = [], []
    for cells in (8, 16):
        flow = dualmesh.Problem(
            {"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [cells, cells]}}}
        )
        flow.method(method)
        flow.physics("fluid_dynamics", formulation="equal_order")
        flow.properties(density="0 kg/m^3", dynamic_viscosity="1 Pa*s")
        for wall in ("left", "right", "bottom", "top"):
            flow.boundary_conditions(wall, velocity=list(exact))
        solution = flow.solve(report="none")
        x, y = solution.coordinates("velocity")[:, 0], solution.coordinates("velocity")[:, 1]
        velocity = solution.field("velocity")
        reference = numpy.c_[numpy.exp(x) * numpy.sin(y), numpy.exp(x) * numpy.cos(y)]
        errors.append(numpy.abs(velocity - reference).max())
        pressure = numpy.asarray(solution.field("pressure")).ravel()
        pressures.append(numpy.abs(pressure - pressure.mean()).max())
    assert errors[1] < 0.5 * errors[0]
    assert pressures[1] < 0.6 * pressures[0]


@pytest.mark.parametrize("method", methods)
def test_a_cavity_at_a_loose_tolerance_solves(method):
    """The walls of the lid-driven cavity carry no net flux, so the cavity solves at a loose
    Newton tolerance too, whose unconverged mass equations leave a remainder of that size."""
    flow = dualmesh.Problem(
        {"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [16, 16]}}, "method": method}
    )
    flow.physics("fluid_dynamics", formulation="equal_order")
    flow.properties(density="400 kg/m^3", dynamic_viscosity="1 Pa*s")
    flow.boundary_conditions("top", velocity=["1 m/s", "0 m/s"])
    for wall in ("left", "right", "bottom"):
        flow.boundary_conditions(wall, velocity=["0 m/s", "0 m/s"])
    flow.solver(relative_tolerance=1e-4)
    assert flow.solve(report="none").statistics.converged


@pytest.mark.parametrize("method", methods)
def test_the_reactions_belong_to_the_reported_pressure(method):
    """The force on a wall depends on the pressure level.  It is taken with the pressure as
    reported: the reported pressure prescribed at a point gives the same reactions."""
    free = cavity(method)
    p = free.postprocessor("centre_pressure")[-1]
    pinned = cavity(method, pin=(0.5, 0.5), pin_value=p)
    for wall in walls:
        for component in ("x", "y"):
            name = f"force_{wall}_{component}"
            assert free.postprocessor(name)[-1] == pytest.approx(
                pinned.postprocessor(name)[-1], rel=1e-8, abs=1e-10
            ), name


def channel(method, top_velocity=0.0, force=1.0):
    """A channel 2 m by 1 m periodic in x between walls, filled with a fluid of density 1 kg/m^3
    and viscosity 1 Pa s, driven by its weight under the acceleration force along x or by a
    moving top wall: the exact pressure is zero, which the solve must not take for a level that
    changes the flow.  Returns the velocity at the centre."""
    flow = dualmesh.Problem(
        {"mesh": {"rectangle": {"size": ["2 m", "1 m"], "cells": [8, 4]}}, "method": method}
    )
    flow.physics("fluid_dynamics", formulation="equal_order")
    flow.properties(density="1 kg/m^3", dynamic_viscosity="1 Pa*s")
    flow.gravity([f"{force} m/s^2", "0 m/s^2"])
    flow.interfaces("ends", periodic={}, primary="left", secondary="right")
    flow.boundary_conditions("bottom", velocity=["0 m/s", "0 m/s"])
    flow.boundary_conditions("top", velocity=[f"{top_velocity} m/s", "0 m/s"])
    flow.postprocessors("centre", value="velocity_x", point=["1 m", "0.5 m"])
    return flow.solve(report="none").postprocessor("centre")[0]


@pytest.mark.parametrize("method", methods)
def test_a_flow_with_no_pressure_keeps_its_level_free(method):
    """Poiseuille flow by the weight of the fluid (u = y (1 - y) / 2) and Couette flow (u = y).
    The walls carry no net flux, only round-off, so the solve takes it."""
    assert channel(method) == pytest.approx(0.125, rel=1e-6)
    assert channel(method, top_velocity=1.0, force=0.0) == pytest.approx(0.5, rel=1e-6)


def test_changed_data_are_checked_again():
    """A steady solve runs at the time 0, again and again: a parameter that gives a wall a net flux
    after a first solve without one is refused at the next solve."""
    mesh = dualmesh.generate_rectangle_mesh(0, 1, 0, 1, 6, 6)
    problem = dualmesh.engine.Problem(mesh, method="FEM")
    problem.add_parameter("a", 0.0)
    flow = problem.add_physics(
        "fluid_dynamics", density=0.0, dynamic_viscosity=1.0, formulation="equal_order"
    )
    flow.add_boundary_condition(["velocity_x = 0", "velocity_y = 0"], boundary=["left", "bottom"])
    flow.add_boundary_condition(["velocity_x = 0", "velocity_y = 0"], boundary="top")
    flow.add_boundary_condition("velocity_y = 0", boundary="right")
    problem.add_boundary_condition("Dirichlet", "right", variable="velocity_x", value="a")
    assert problem.solve(report="none").converged
    problem.set_parameter("a", 1.0)
    with pytest.raises(InputError, match=r"net flux of 1 m\^2/s"):
        problem.solve(report="none")


def test_a_velocity_on_a_node_set_solves():
    """A velocity condition on a node set gives no sides to integrate its flux over, so the check
    of the data leaves it, and the cavity solves."""
    mesh = dualmesh.generate_rectangle_mesh(0, 1, 0, 1, 6, 6)
    top = [n for n, point in enumerate(numpy.asarray(mesh.points())) if point[1] > 1 - 1e-12]
    mesh.add_nodeset("lid_nodes", top)
    problem = dualmesh.engine.Problem(mesh, method="FEM")
    flow = problem.add_physics(
        "fluid_dynamics", density=1.0, dynamic_viscosity=1.0, formulation="equal_order"
    )
    flow.add_boundary_condition(
        ["velocity_x = 0", "velocity_y = 0"], boundary=["left", "right", "bottom"]
    )
    flow.add_boundary_condition(["velocity_x = 1", "velocity_y = 0"], boundary="lid_nodes")
    assert problem.solve(report="none").converged
