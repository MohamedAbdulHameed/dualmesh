# SPDX-License-Identifier: LGPL-2.1-or-later
"""Linear buckling: the Euler columns of beams and of a plane continuum."""

from __future__ import annotations

import dualmesh
import numpy
import pytest

E, B, H, L, P = 200e9, 0.02, 0.01, 1.0, 1000.0
second_moment_of_area = B * H**3 / 12


def pinned_column(theory, n, end_force=-P):
    mesh = dualmesh.generate_line_mesh(start=0.0, end=L, num_elements=n)
    problem = dualmesh.engine.Problem(mesh)
    beam = problem.add_physics(
        "solid_mechanics",
        formulation="beam",
        theory=theory,
        Young_modulus=E,
        Poisson_ratio=0.3,
        cross_section={"width": B, "height": H},
        kinematics="von_Karman",
    )
    beam.add_boundary_condition("displacement_x = 0", boundary="left")
    beam.add_boundary_condition("displacement_z = 0", boundary=["left", "right"])
    problem.add_point_source(variable="displacement_x", source=end_force, points=[L])
    problem.solve(report="none")
    return problem


@pytest.mark.parametrize("theory", ["Euler-Bernoulli", "Timoshenko"])
def test_a_pinned_column_buckles_at_the_Euler_load(theory):
    """P_k = k^2 pi^2 E I / L^2 (Euler-Bernoulli), and for Timoshenko P_k / (1 + P_k / (kappa G
    A)) with kappa = 5/6: the first two load factors converge at second order in the element
    size (measured 0.32 % and 0.08 % at 16 and 32 elements), and the study leaves the solution as
    it was."""
    Euler_loads = numpy.pi**2 * E * second_moment_of_area / L**2 * numpy.array([1.0, 4.0])
    if theory == "Timoshenko":
        shear = 5.0 / 6.0 * E / (2 * 1.3) * B * H
        Euler_loads = Euler_loads / (1 + Euler_loads / shear)
    exact = Euler_loads / P
    errors = []
    for n in (16, 32):
        problem = pinned_column(theory, n)
        before = numpy.asarray(problem._problem.solution()).copy()
        result = problem.solve_buckling(count=2, report="none")
        assert numpy.asarray(problem._problem.solution()) == pytest.approx(before, abs=0.0)
        assert max(result.residual_norms) < 1e-10
        errors.append(abs(result.load_factors[0] - exact[0]))
        assert result.load_factors == pytest.approx(exact, rel=0.02)
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.1)


def test_a_plane_column_buckles_at_the_Euler_load_of_a_cantilever():
    """A clamped-free plane-strain column (nu = 0, L/h = 40) at finite strain, on quadratic
    cells: P = pi^2 E I / (4 L^2) per unit thickness, to the shear correction of its
    slenderness (measured 8e-5)."""
    h = 0.025
    column = dualmesh.Problem(
        {"mesh": {"rectangle": {"size": [f"{h} m", "1 m"], "cells": [2, 40], "order": 2}}}
    )
    column.physics("solid_mechanics", formulation="plane_strain", kinematics="finite")
    column.properties(Young_modulus=f"{E} Pa", Poisson_ratio=0)
    column.boundary_conditions("bottom", fixed=True)
    column.boundary_conditions("top", traction=["0 Pa", "-1 MPa"])
    column.buckling()
    solution = column.solve(report="none")
    exact = numpy.pi**2 * E * h**3 / 12 / 4 / (1e6 * h)
    assert solution.load_factors[0] == pytest.approx(exact, rel=2e-4)


def test_buckling_needs_a_geometric_stiffness():
    mesh = dualmesh.generate_line_mesh(start=0.0, end=L, num_elements=8)
    problem = dualmesh.engine.Problem(mesh)
    beam = problem.add_physics(
        "solid_mechanics",
        formulation="beam",
        Young_modulus=E,
        Poisson_ratio=0.3,
        cross_section={"width": B, "height": H},
    )
    beam.add_boundary_condition("fixed", boundary="left")
    problem.add_point_source(variable="displacement_x", source=-P, points=[L])
    problem.solve(report="none")
    with pytest.raises(ValueError, match="no geometric stiffness"):
        problem.solve_buckling(report="none")


def test_a_column_in_tension_is_refused_as_it_cannot_buckle():
    """A tensile axial force stiffens the column, so no positive multiple of it buckles it."""
    column = dualmesh.Problem({"mesh": {"segment": {"length": f"{L} m", "cells": 16}}})
    column.physics(
        "solid_mechanics",
        formulation="beam",
        theory="Euler-Bernoulli",
        kinematics="von_Karman",
        cross_section={"width": f"{B} m", "height": f"{H} m"},
    )
    column.properties(Young_modulus=f"{E} Pa", Poisson_ratio=0.3)
    column.boundary_conditions("left", displacement_x="0 m", displacement_z="0 m")
    column.boundary_conditions("right", displacement_z="0 m")
    column.loads(point_loads=[{"point": [f"{L} m"], "force": [f"{P} N", "0 N"]}])
    column.buckling()
    with pytest.raises(ValueError, match="has 0 positive load factors"):
        column.solve(report="none")


def test_buckling_needs_at_least_one_mode():
    problem = pinned_column("Euler-Bernoulli", 8)
    with pytest.raises(ValueError, match="count must be at least 1"):
        problem.solve_buckling(count=0, report="none")
