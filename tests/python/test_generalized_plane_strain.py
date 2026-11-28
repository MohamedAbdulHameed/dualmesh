# SPDX-License-Identifier: LGPL-2.1-or-later
"""Generalized plane strain: a long body whose uniform axial strain is one unknown of its
section, set by the axial force it carries."""

from __future__ import annotations

import dualmesh
import numpy
import pytest
from helpers import on_mesh

E, nu = 200e9, 0.3


def square():
    """The unit square on 3 x 3 cells in generalized plane strain, on rollers at its left and
    bottom sides."""
    body = dualmesh.Problem({"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [3, 3]}}})
    body.physics("solid_mechanics", formulation="generalized_plane_strain")
    body.properties(Young_modulus=f"{E} Pa", Poisson_ratio=nu)
    body.boundary_conditions("left", displacement_x="0 m")
    body.boundary_conditions("bottom", displacement_y="0 m")
    return body


@pytest.mark.parametrize("force", [0.0, 5e9])
def test_the_axial_strain_carries_the_axial_force(force):
    """A traction of 100 MPa along x and the axial force F on the unit section: sigma_zz = F,
    so eps_zz = (F - nu 100 MPa)/E and eps_xx = (100 MPa - nu F)/E, and strain_zz is uniform."""
    body = square()
    body.loads(axial_force=f"{force} N")
    body.boundary_conditions("right", traction=["100 MPa", "0 Pa"])
    body.postprocessors("stretch", value="displacement_x", point=[f"{1 - 1e-12} m", "0.5 m"])
    solution = body.solve(report="none")
    axial = solution.field("strain_zz")[:, 0]
    assert numpy.ptp(axial) == 0.0
    assert axial[0] == pytest.approx((force - nu * 100e6) / E, rel=1e-10)
    strain = solution.postprocessor("stretch")[-1]
    assert strain == pytest.approx((100e6 - nu * force) / E, rel=1e-10)


def test_a_free_thermal_expansion_is_free_of_stress():
    """Heated uniformly with no load and no axial force: eps_zz = alpha dT, and no stress at the
    centre of any cell."""
    body = square()
    body.physics("heat_conduction")
    body.properties(
        thermal_conductivity="1 W/(m*K)",
        linear_expansion_coefficient="1e-5 1/K",
        stress_free_temperature="300 K",
    )
    for side in ("left", "right"):
        body.boundary_conditions(side, temperature="400 K")
    centres = [(i + 0.5) / 3 for i in range(3)]
    names = []
    for i, x in enumerate(centres):
        for j, y in enumerate(centres):
            for component in ("xx", "yy", "zz", "xy"):
                name = f"stress_{component}_{i}_{j}"
                body.postprocessors(name, value=f"stress_{component}", point=[f"{x} m", f"{y} m"])
                names.append(name)
    solution = body.solve(report="none")
    assert solution.field("strain_zz")[0, 0] == pytest.approx(1e-3, rel=1e-10)
    stress = numpy.array([solution.postprocessor(name)[-1] for name in names])
    assert numpy.abs(stress).max() < 1e-6 * E * 1e-3


def test_an_open_ended_tube_under_pressure_is_lames(tmp_path):
    """A tube a = 1, b = 2 under the inner pressure p with free ends (no axial force): A = p a^2
    / (b^2 - a^2), eps_zz = -2 nu A / E, and the radial displacement of the bore is
    ((1 - nu) A a + (1 + nu) B / a) / E with B = A b^2, to second order in the mesh."""
    a, b, p = 1.0, 2.0, 100e6
    A = p * a**2 / (b**2 - a**2)
    exact_bore = ((1 - nu) * A * a + (1 + nu) * A * b**2 / a) / E
    errors = []
    for n in (8, 16):
        mesh = dualmesh.generate_annulus_mesh(a, b, n, n, element_type="Quad9")
        tube = on_mesh(mesh, tmp_path / f"tube_{n}.msh")
        tube.physics("solid_mechanics", formulation="generalized_plane_strain")
        tube.properties(Young_modulus=f"{E} Pa", Poisson_ratio=nu)
        tube.boundary_conditions("start", "symmetry")
        tube.boundary_conditions("end", "symmetry")
        tube.boundary_conditions("inner", surface_pressure=f"{p} Pa")
        tube.postprocessors("bore", value="displacement_x", point=[f"{a} m", "0 m"])
        solution = tube.solve(report="none")
        assert solution.field("strain_zz")[0, 0] == pytest.approx(-2 * nu * A / E, rel=1e-4)
        errors.append(abs(solution.postprocessor("bore")[-1] - exact_bore))
    assert errors[1] < errors[0] and errors[1] < 1e-4 * exact_bore
