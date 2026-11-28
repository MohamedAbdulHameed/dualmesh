# SPDX-License-Identifier: LGPL-2.1-or-later
"""Conduction with both methods: a nonlinear conductivity, a transient slab, a convecting end
and a jump of the conductivity between blocks, each against its closed-form solution."""

from __future__ import annotations

import dualmesh
import numpy
import pytest


@pytest.mark.parametrize("method", ["FEM", "DMCDM"])
@pytest.mark.parametrize("solver", ["Newton", "Picard"])
def test_nonlinear_conduction(method, solver):
    """-d/dx(k(T) dT/dx) = 0 with k(T) = 1 + T/2, T(0) = 0, T(1) = 1.

    The Kirchhoff transform gives T + T^2/4 = x (1 + 1/4) in closed form.
    """
    mesh = dualmesh.generate_line_mesh(start=0.0, end=1.0, num_elements=40)
    problem = dualmesh.engine.Problem(mesh, method=method)
    problem.add_variable("temperature")
    problem.add_kernel(
        "diffusion",
        variable="temperature",
        diffusivity=1.0,
        solution_polynomial=[1.0, 0.5],
    )
    problem.add_boundary_condition("Dirichlet", "left", variable="temperature", value=0.0)
    problem.add_boundary_condition("Dirichlet", "right", variable="temperature", value=1.0)
    result = problem.solve(nonlinear_solver=solver)
    assert result.converged
    x = problem.node_coordinates()[:, 0]
    exact = (-1.0 + numpy.sqrt(1.0 + x * (1.0 + 0.25))) / 0.5
    assert problem.values("temperature") == pytest.approx(exact, abs=1e-4)


@pytest.mark.parametrize("method", ["FEM", "DMCDM"])
def test_transient_slab(method):
    """T_t = T_xx with T(x, 0) = sin(pi x) decays as exp(-pi^2 t) sin(pi x)."""
    mesh = dualmesh.generate_line_mesh(start=0.0, end=1.0, num_elements=40)
    problem = dualmesh.engine.Problem(mesh, method=method)
    problem.add_variable(
        "temperature", initial_condition=lambda x, y, z, t: numpy.sin(numpy.pi * x)
    )
    problem.add_kernel("diffusion", variable="temperature")
    problem.add_kernel("time_derivative", variable="temperature")
    problem.add_boundary_condition(
        "Dirichlet",
        ["left", "right"],
        variable="temperature",
        value=0.0,
    )
    # The fixed step isolates the spatial error, which the bound measures.
    problem.solve_transient(
        end_time=0.1, time_step=0.001, time_scheme="Crank-Nicolson", step_control={"by": "fixed"}
    )
    x = problem.node_coordinates()[:, 0]
    exact = numpy.exp(-(numpy.pi**2) * 0.1) * numpy.sin(numpy.pi * x)
    assert problem.values("temperature") == pytest.approx(exact, abs=3e-4)


@pytest.mark.parametrize("method", ["FEM", "DMCDM"])
def test_convective_boundary_condition(method):
    """A fin with a convecting end: both methods converge to the same
    analytical solution, which checks the sign of the Robin condition."""
    length, base, transfer, m = 1.0, 100.0, 2.0, 2.0

    def exact(x):
        return (
            base
            * (numpy.cosh(m * (length - x)) + (transfer / m) * numpy.sinh(m * (length - x)))
            / (numpy.cosh(m * length) + (transfer / m) * numpy.sinh(m * length))
        )

    errors = []
    for n in (8, 16, 32):
        mesh = dualmesh.generate_line_mesh(start=0.0, end=length, num_elements=n)
        problem = dualmesh.engine.Problem(mesh, method=method)
        problem.add_variable("u")
        problem.add_kernel("diffusion", variable="u", diffusivity=1.0)
        problem.add_kernel("reaction", variable="u", coefficient=m * m)
        problem.add_boundary_condition("Dirichlet", "left", variable="u", value=base)
        problem.add_boundary_condition(
            "Robin",
            "right",
            variable="u",
            transfer_coefficient=transfer,
        )
        problem.solve()
        errors.append(
            numpy.abs(problem.values("u") - exact(problem.node_coordinates()[:, 0])).max()
        )
    rates = [numpy.log2(errors[i] / errors[i + 1]) for i in range(2)]
    assert min(rates) > 1.8


# ---------------------------------------------------------------------------
# Example 3.3.1 and Table 3.3.1: one-dimensional problem, both formulations
# ---------------------------------------------------------------------------
def _two_block_line(n):
    """The unit interval of the engine with a block 'inner' on x < 0.6 and 'outer' beyond,
    which the input reads from a mesh file."""
    x = numpy.linspace(0.0, 1.0, n + 1)
    cells = numpy.array([[i, i + 1] for i in range(n)])
    blocks = [0 if (i + 0.5) / n < 0.6 else 1 for i in range(n)]
    mesh = dualmesh.mesh_from_arrays(
        x[:, None], cells, element_type="Edge2", blocks=blocks, dimension=1
    )
    mesh.set_block_name(0, "inner")
    mesh.set_block_name(1, "outer")
    mesh.add_sideset_by_predicate("left", lambda x, y, z: x < 0.5)
    mesh.add_sideset_by_predicate("right", lambda x, y, z: x > 0.5)
    return mesh


@pytest.mark.parametrize("method", ["FEM", "DMCDM"])
def test_a_jump_of_the_conductivity_between_blocks_is_exact_at_the_nodes(method, tmp_path):
    """-(k u')' = 1 with k = 1 for x < 0.6 and k = 3 beyond, u = 0 at both
    ends: the exact solution is piecewise quadratic with a continuous flux,
    which both methods hold at the nodes of the face between the blocks."""
    from helpers import on_mesh

    a = 0.6
    matrix = numpy.array([[a, -(a - 1.0)], [1.0, -3.0]])
    RHS = numpy.array([-((a - 1.0) ** 2) / 6.0 + a**2 / 2.0, -(a - 1.0) + a])
    c1, c2 = numpy.linalg.solve(matrix, RHS)
    errors = []
    for n in (10, 20, 40):
        bar = on_mesh(_two_block_line(n), tmp_path / f"bar_{n}.msh")
        bar.method(method)
        bar.physics("heat_conduction")
        bar.properties(
            thermal_conductivity={"inner": "1 W/(m*K)", "outer": "3 W/(m*K)"},
            volumetric_heat_source="1 W/m^3",
        )
        bar.initial_conditions(temperature="0 K")
        bar.boundary_conditions("left", temperature="0 K")
        bar.boundary_conditions("right", temperature="0 K")
        solution = bar.solve(report="none")
        x = solution.coordinates("temperature")[:, 0]
        exact = numpy.where(x < a, -(x**2) / 2.0 + c1 * x, -((x - 1.0) ** 2) / 6.0 + c2 * (x - 1.0))
        errors.append(numpy.abs(solution.field("temperature")[:, 0] - exact).max())
    # Both methods are exact at the nodes in one dimension, where the nodes include the face
    # between the blocks.
    assert max(errors) < 1e-12, errors


@pytest.mark.parametrize("method", ["FEM", "DMCDM"])
def test_a_short_step_keeps_the_temperature_between_its_initial_and_boundary_values(method):
    """A plate at 300 K takes 400 K on its left side.  The step is far shorter than the time
    heat takes to cross an element (diffusivity times step over size squared is 0.0064), where a
    consistent heat capacity undershoots ahead of the front.  The lumped capacity of linear
    elements keeps the maximum principle of conduction."""
    plate = dualmesh.Problem(
        {"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [8, 8], "cell_type": "triangle"}}}
    )
    plate.method(method)
    plate.physics("heat_conduction")
    plate.properties(
        thermal_conductivity="1 W/(m*K)",
        density="1 kg/m^3",
        specific_heat_capacity="1 J/(kg*K)",
    )
    plate.initial_conditions(temperature="300 K")
    plate.boundary_conditions("left", temperature="400 K")
    plate.time(end_time="1e-3 s", time_step="1e-4 s")
    temperature = plate.solve(report="none").field("temperature")
    assert temperature.min() >= 300.0 - 1e-9
    assert temperature.max() <= 400.0 + 1e-9
