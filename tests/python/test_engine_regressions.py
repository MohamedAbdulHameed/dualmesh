# SPDX-License-Identifier: LGPL-2.1-or-later
"""Regressions of the engine: the threaded assembly, the Jacobian of a flow with its weight, and
Newton's test on an equation whose exact solution is zero.

* A threaded assembly gives the same residual to the last bit every time it assembles one state.
  The elements of a thread add to a residual of their own, summed in a fixed order, so the order
  in which the threads run does not change the round-off.  The pressure level check of an
  enclosed Taylor-Hood flow compares the mass balance at two pressure levels exactly, and it
  refused the cavity when the round-off changed between two assemblies.  The tests take twice as
  many threads as the machine has cores, so that the threads run in an order that changes from
  one assembly to the next.
* The Jacobian of natural convection with the weight of the fluid, under the dual mesh control
  domain method (DMCDM) with the streamline upwind Petrov-Galerkin (SUPG) term of the heat, is
  the derivative of its residual, and Newton's method converges at its quadratic rate from a
  start near the data.
* A homogeneous circular plate heated uniformly and free of load has a deflection and a moment
  that vanish.  The thermal moment and the membrane-bending coupling of its section are sums
  through the thickness whose terms cancel, so these equations hold round-off alone.  The sizes
  of those terms set the round-off level at which Newton's test accepts them.
* A heat conduction without an initial temperature starts the Newton's method of a steady solve
  from the mean of the constant temperatures of its conditions, as the input does.  A
  conductivity that vanishes at 0 K gives a zero Jacobian at a start of 0 K, so the solve
  converges only from a start among the temperatures of the problem.  A transient run has no
  such start, so it refuses to run without an initial temperature.
"""

from __future__ import annotations

import math
import os

import dualmesh
import numpy
import pytest
from helpers import lid_driven_cavity
from test_Jacobian import compare, finite_difference_Jacobian

# The assembly runs serially below this many elements per thread (kMinElementsPerThread).
elements_per_thread = 400


def oversubscribed_threads(limit):
    """Twice as many threads as cores, at most limit."""
    return min(2 * (os.cpu_count() or 1), limit)


def cells_per_side(threads):
    """The cells per side of a square mesh that every one of threads assembles."""
    return math.isqrt(elements_per_thread * threads) + 1


def threaded(problem, threads):
    problem.set_num_threads(threads)
    problem.initialize()
    if problem.effective_threads() < 2:
        pytest.skip("the assembly needs a build with OpenMP and at least two threads")
    assert problem.effective_threads() == threads


def test_a_threaded_assembly_repeats_its_residual_to_the_last_bit():
    threads = oversubscribed_threads(32)
    problem = lid_driven_cavity(
        "fem", cells_per_side(threads), "Quad4", density=1.0, formulation="equal_order"
    )
    threaded(problem, threads)
    points = problem.node_coordinates()
    x, y = points[:, 0], points[:, 1]
    problem.set_values("velocity_x", numpy.sin(3.0 * x) * numpy.cos(2.0 * y))
    problem.set_values("velocity_y", numpy.cos(3.0 * x) * y**2)
    problem.set_values("pressure", x * y)
    first_residual, first_Jacobian = problem.linear_system()
    for _ in range(10):
        residual, Jacobian = problem.linear_system()
        assert numpy.array_equal(residual, first_residual)
        assert (Jacobian != first_Jacobian).nnz == 0


def test_a_threaded_Taylor_Hood_cavity_keeps_its_pressure_level_free():
    """The enclosed Stokes cavity of Taylor-Hood elements: the pressure level enters none of its
    equations, which the solve checks at the solution by a shift of the level."""
    threads = oversubscribed_threads(24)
    for _ in range(5):
        problem = lid_driven_cavity(
            "fem", cells_per_side(threads), "Quad9", density=0.0, formulation="Taylor-Hood"
        )
        threaded(problem, threads)
        result = problem.solve(PETSc_options="-ksp_type preonly -pc_type lu", report="none")
        assert result.converged


def natural_convection(n, initial_temperature=None, method="DMCDM"):
    """The square cavity heated on the left and cooled on the right of
    test_symmetry::test_natural_convection, with the weight of the fluid."""
    mesh = dualmesh.generate_rectangle_mesh(0, 1, 0, 1, n, n)
    problem = dualmesh.engine.Problem(mesh, method=method)
    flow = problem.add_physics(
        "fluid_dynamics",
        dynamic_viscosity=0.71,
        density=1.0,
        formulation="equal_order",
        body_force_density=[0.0, -1.0],
    )
    start = {} if initial_temperature is None else {"initial_condition": initial_temperature}
    heat = problem.add_physics(
        "heat_conduction",
        thermal_conductivity=1.0,
        density=1.0,
        specific_heat_capacity=1.0,
        **start,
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
    return problem


def test_the_Jacobian_of_natural_convection_with_the_weight_of_the_fluid_is_exact():
    problem = natural_convection(3)
    problem.initialize()
    points = problem.node_coordinates()
    x, y = points[:, 0], points[:, 1]
    problem.set_values("velocity_x", 0.3 * numpy.sin(numpy.pi * x) * numpy.sin(2 * numpy.pi * y))
    problem.set_values("velocity_y", -0.2 * numpy.sin(2 * numpy.pi * x) * numpy.sin(numpy.pi * y))
    problem.set_values("pressure", 1.0 - y + 0.3 * x * y)
    problem.set_values("temperature", 0.5 - x + 0.1 * numpy.sin(3 * y))
    _, Jacobian = problem.linear_system()
    assert compare(Jacobian.toarray(), finite_difference_Jacobian(problem)) < 1e-7


def test_natural_convection_with_the_weight_of_the_fluid_converges_quadratically():
    """From the reference temperature 0 of the dimensionless problem, Newton's method converges
    without continuation, and its last steps square the residual."""
    result = natural_convection(10, initial_temperature=0.0).solve(report="none")
    assert result.converged
    assert max(row.continuation_step for row in result.history) == 1
    assert result.total_iterations <= 15
    residuals = [row.residual_norm for row in result.history]
    assert residuals[-2] < residuals[-3] ** 1.5


@pytest.mark.parametrize("theory", ["classical", "first_order"])
def test_a_homogeneous_heated_circular_plate_converges_with_no_deflection(theory):
    """A plate of radius a = 0.1 m and thickness 0.01 m, heated uniformly from 293 K to 393 K and
    free of load: it expands freely, u(a) = alpha dT a, and neither bends nor carries a moment.
    The problem is linear, so Newton's method converges in its first step."""
    alpha, radius = 1.2e-5, 0.1
    mesh = dualmesh.generate_line_mesh(start=0.0, end=radius, num_elements=64)
    problem = dualmesh.engine.Problem(mesh, method="fem", coordinate_system="axisymmetric")
    heat = problem.add_physics("heat_conduction", thermal_conductivity=50.0)
    heat.add_boundary_condition("temperature = 393", boundary=["left", "right"])
    plate = problem.add_physics(
        "solid_mechanics",
        formulation="circular_plate",
        theory=theory,
        Young_modulus=2.0e11,
        Poisson_ratio=0.3,
        thickness=0.01,
    )
    plate.add_boundary_condition("displacement_r = 0", boundary="left")
    plate.add_boundary_condition("displacement_z = 0", boundary="right")
    problem.add_coupling(
        "thermal_expansion",
        heat_conduction=None,
        solid_mechanics=plate,
        linear_expansion_coefficient=alpha,
        stress_free_temperature=293.0,
    )
    result = problem.solve(report="none")
    assert result.converged
    assert result.total_iterations <= 3
    u = numpy.asarray(problem.values("displacement_r"))
    assert u.max() == pytest.approx(alpha * 100.0 * radius, rel=1e-10)
    assert numpy.abs(problem.values("displacement_z")).max() < 1e-12 * radius


def test_a_flow_solves_to_the_same_bits_twice():
    """The lid-driven cavity of examples/lid_driven_cavity.py, solved twice with the threads of
    the machine. The direct solve keeps the subtrees of the elimination tree of MUMPS on one
    thread each, so its sums run in one order, and the two solves take the same Newton steps to
    the same velocity, to the last bit."""
    runs = []
    for _ in range(2):
        flow = dualmesh.Problem()
        flow.mesh(rectangle={"size": ["1 m", "1 m"], "cells": [16, 20], "grading": [1, 0.964]})
        flow.method("DMCDM")
        flow.physics("fluid_dynamics", formulation="penalty", penalty_parameter="1e8 Pa*s")
        flow.properties(density="1000 kg/m^3", dynamic_viscosity="1 Pa*s")
        for wall in ("left", "right", "bottom"):
            flow.boundary_conditions(wall, velocity=["0 m/s", "0 m/s"])
        flow.boundary_conditions("top", velocity=["1 m/s", "0 m/s"])
        solution = flow.solve(report="none")
        runs.append(
            (solution.statistics.total_iterations, numpy.asarray(solution.field("velocity")))
        )
    assert runs[0][0] == runs[1][0]
    assert numpy.array_equal(runs[0][1], runs[1][1])


def test_a_threaded_solve_repeats_its_bits_when_the_threads_change_between():
    """A threaded cavity solved from rest with N threads, then N - 1, then N again: Newton adds
    the residual, its reference and its term sizes of every part (Problem::addParts) in every
    iteration, and the two solves with N threads take the same steps to the same solution, to the
    last bit, as do the error norms of the field."""
    threads = oversubscribed_threads(8)
    problem = lid_driven_cavity(
        "fem", cells_per_side(threads), "Quad4", density=1.0, formulation="equal_order"
    )
    threaded(problem, threads)
    nodes = len(problem.node_coordinates())

    def solved(count):
        problem.set_num_threads(count)
        for name in ("velocity_x", "velocity_y", "pressure"):
            problem.set_values(name, numpy.zeros(nodes))
        result = problem.solve(PETSc_options="-ksp_type preonly -pc_type lu", report="none")
        assert result.converged
        field = numpy.asarray(problem.values("velocity_x"))
        norms = problem.error_norms("velocity_x", "x*(1 - x)*y", ["(1 - 2*x)*y", "x*(1 - x)", "0"])
        return result.total_iterations, field, norms

    first = solved(threads)
    solved(threads - 1)
    again = solved(threads)
    assert first[0] == again[0]
    assert numpy.array_equal(first[1], again[1])
    assert first[2] == again[2]


def _graded_bar(**storage) -> dualmesh.engine.Problem:
    """A bar 1 m long held at 300 K and 500 K at its ends, of conductivity k = a T with
    a = 1e-3 W/(m K^2). The heat flux -a T T' is uniform, so T^2 is linear in x."""
    mesh = dualmesh.generate_rectangle_mesh(0, 1, 0, 0.1, 20, 2)
    problem = dualmesh.engine.Problem(mesh)
    heat = problem.add_physics(
        "heat_conduction", thermal_conductivity="1e-3*temperature", **storage
    )
    heat.add_boundary_condition("temperature = 300", boundary="left")
    heat.add_boundary_condition("temperature = 500", boundary="right")
    return problem


def test_a_steady_heat_solve_starts_among_the_temperatures_of_its_conditions():
    """The start is 400 K, the mean of 300 K and 500 K, where the Jacobian of k = a T is regular,
    and the solve reaches T = sqrt(300^2 + (500^2 - 300^2) x)."""
    problem = _graded_bar()
    assert problem.solve(report="none").converged
    x = problem.node_coordinates()[:, 0]
    exact = numpy.sqrt(300.0**2 + (500.0**2 - 300.0**2) * x)
    assert problem.values("temperature") == pytest.approx(exact, rel=1e-3)


def test_a_transient_heat_run_needs_its_initial_temperature():
    """A transient run refuses to start without an initial temperature, and runs from the values
    that the user sets."""
    problem = _graded_bar(density=1.0, specific_heat_capacity=1.0)
    run = {"end_time": 1.0, "time_step": 1.0, "step_control": {"by": "fixed"}, "report": "none"}
    with pytest.raises(dualmesh.InputError, match=r"^heat_conduction: a transient run starts from"):
        problem.solve_transient(**run)
    problem.set_values("temperature", numpy.full(problem.values("temperature").size, 400.0))
    assert problem.solve_transient(**run).converged
