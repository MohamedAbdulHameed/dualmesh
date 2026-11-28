# SPDX-License-Identifier: LGPL-2.1-or-later
"""Reactor criticality with the generic PDE solver: neutron diffusion written as models of the
input, or with general_form_PDE of the engine on a segment along the radius of an infinite
cylinder or a sphere, which the input does not take, and k from the eigenvalue study of any
problem.

The fission source carries the symbol eigenvalue, which is 1 / k, so the
smallest eigenvalue gives the largest k. The checks are the analytical
solutions of one- and two-group diffusion theory (J. C. Lee, Nuclear Reactor
Physics and Engineering, 2nd ed., Wiley 2025, Chapters 5 and 7): k = nu
Sigma_f / (Sigma_a + D B_g^2) (Eq. 5.71) for a bare core of geometrical
buckling B_g^2, which is (pi/H)^2 for a slab of thickness H, (2.405/R)^2 for
an infinite cylinder of radius R and (pi/R)^2 for a sphere, the two-group k of
Eq. (7.26), the example examples/reactor_criticality.py, and the IAEA 2D PWR
benchmark (ANL-7416 Suppl. 2, problem 11-A2, k = 1.02959).
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import dualmesh
import numpy
import pytest
from scipy.optimize import brentq

root = Path(__file__).resolve().parents[2]
# One group, SI units: D = 1 cm, Sigma_a = 0.02 /cm, nu Sigma_f = 0.03 /cm.
D, sigma_a, nu_sigma_f = 0.01, 2.0, 3.0
j0_zero = 2.404825557695773


#: The unit of a neutron flux.
flux_unit = "1/(m^2*s)"


def one_group(mesh, coordinates):
    """One-group diffusion of the engine on a segment along the radius, in axisymmetric or
    spherical coordinates, with zero flux at the outer radius."""
    problem = dualmesh.engine.Problem(mesh, coordinate_system=coordinates)
    neutrons = problem.add_physics(
        "general_form_PDE",
        variables=["phi"],
        c=D,
        a=sigma_a,
        f="eigenvalue*nu_sigma_f*phi",
        nu_sigma_f=nu_sigma_f,
    )
    neutrons.add_boundary_condition("phi = 0", boundary="right")
    return problem


def k_effective(problem) -> float:
    result = problem.solve_eigenvalue(count=1, report="none")
    return 1.0 / float(result.eigenvalues[0])


def one_group_core(mesh: dict, method="FEM", zero_flux=(), vacuum_ratio=None):
    """One-group diffusion as a model of the input on the mesh section mesh, with zero flux on
    the boundaries zero_flux, or the vacuum condition -D dphi/dn = phi / ratio on the boundaries
    left and right of a segment. The fission source reads the eigenvalue 1/k."""
    core = dualmesh.Problem({"mesh": mesh})
    core.method(method)
    core.models(
        "neutrons",
        unknown={"phi": {"unit": flux_unit}},
        flux=f"-[{D} m]*grad(phi)",
        source=f"-[{sigma_a} 1/m]*phi + eigenvalue*[{nu_sigma_f} 1/m]*phi",
        flux_name="neutron_current",
    )
    for boundary in zero_flux:
        core.boundary_conditions(boundary, phi=f"0 {flux_unit}")
    if vacuum_ratio:
        for boundary in ("left", "right"):
            core.boundary_conditions(boundary, neutron_current=f"phi/{vacuum_ratio}")
    core.eigenvalues(count=1)
    return core


def k_of(solution) -> float:
    """The effective multiplication factor, 1 over the smallest eigenvalue."""
    return 1.0 / float(solution.eigenvalues[0])


def k_bare(buckling):
    return nu_sigma_f / (sigma_a + D * buckling)


def orders(errors):
    return [math.log2(errors[i] / errors[i + 1]) for i in range(len(errors) - 1)]


def slab(cells: int) -> dict:
    """The mesh section of a slab of thickness 1 m."""
    return {"segment": {"length": "1 m", "cells": cells}}


@pytest.mark.parametrize("method", ["FEM", "DMCDM"])
def test_bare_slab_converges_at_second_order(method):
    """H = 1 m with zero flux at both faces: k = 3 / (2 + 0.01 pi^2)."""
    exact = k_bare(math.pi**2)
    errors = []
    for n in (20, 40, 80):
        core = one_group_core(slab(n), method, zero_flux=("left", "right"))
        errors.append(abs(k_of(core.solve(report="none")) - exact))
    assert errors[-1] < 2e-5
    assert min(orders(errors)) > 1.9, errors


def test_the_fundamental_mode_of_a_slab_is_the_cosine():
    solution = one_group_core(slab(40), zero_flux=("left", "right")).solve(report="none")
    x = solution.coordinates("phi")[:, 0]
    phi = solution.field("phi")[:, 0]
    assert numpy.all(phi >= -1e-12)
    assert numpy.max(numpy.abs(phi / phi.max() - numpy.cos(math.pi * (x - 0.5)))) < 2e-3


def test_bare_infinite_cylinder_and_sphere():
    """Radius 0.5 m: B^2 = (2.405 / R)^2 in axisymmetric coordinates and
    (pi / R)^2 in spherical coordinates, with zero flux at r = R."""
    radius = 0.5
    mesh = dualmesh.generate_line_mesh(start=0.0, end=radius, num_elements=80)
    cylinder = k_effective(one_group(mesh, "axisymmetric"))
    assert cylinder == pytest.approx(k_bare((j0_zero / radius) ** 2), rel=2e-5)
    sphere = k_effective(one_group(mesh, "spherical"))
    assert sphere == pytest.approx(k_bare((math.pi / radius) ** 2), rel=2e-5)


def test_finite_cylinder_in_two_dimensions():
    """A bare cylinder of radius R = 0.5 m and height H = 1 m: B^2 =
    (2.405 / R)^2 + (pi / H)^2 (Lee, Sect. 5.3.3)."""
    mesh = {
        "rectangle": {"size": ["0.5 m", "1 m"], "cells": [40, 80]},
        "coordinate_system": "axisymmetric",
    }
    core = one_group_core(mesh, zero_flux=("right", "top", "bottom"))
    assert k_of(core.solve(report="none")) == pytest.approx(
        k_bare((j0_zero / 0.5) ** 2 + math.pi**2), rel=3e-5
    )


@pytest.mark.parametrize("ratio", [2.0, 2.1312])
def test_vacuum_boundary_of_a_slab(ratio):
    """A slab of half thickness a = 0.5 m with -D dphi/dn = phi / r at both
    faces: the flux is cos(B x) with D B tan(B a) = 1 / r, and k = nu Sigma_f /
    (Sigma_a + D B^2). r = 2 is no incoming current, and r = 2.1312 the
    transport extrapolation distance."""
    a = 0.5
    buckling = (
        brentq(lambda b: D * b * math.tan(b * a) - 1.0 / ratio, 1e-6, math.pi / (2 * a) - 1e-9) ** 2
    )
    mesh = {"segment": {"origin": f"{-a} m", "length": f"{2 * a} m", "cells": 200}}
    solution = one_group_core(mesh, vacuum_ratio=ratio).solve(report="none")
    assert k_of(solution) == pytest.approx(k_bare(buckling), rel=1e-6)


def two_group(mesh: dict, buckling=0.0):
    """Fuel 1 of the IAEA PWR benchmark in SI units, as two models of the input, with a
    transverse buckling that adds D_g B^2 to the removal of each group."""
    core = dualmesh.Problem({"mesh": mesh})
    core.models(
        "fast_group",
        unknown={"phi1": {"unit": flux_unit}},
        flux="-[0.015 m]*grad(phi1)",
        source=f"-[{1.0 + 2.0 + 0.015 * buckling} 1/m]*phi1 + eigenvalue*[13.5 1/m]*phi2",
    )
    core.models(
        "thermal_group",
        unknown={"phi2": {"unit": flux_unit}},
        flux="-[0.004 m]*grad(phi2)",
        source=f"-[{8.0 + 0.004 * buckling} 1/m]*phi2 + [2 1/m]*phi1",
    )
    core.eigenvalues(count=1)
    return core


def test_two_group_infinite_medium():
    """With reflection at every face the flux is flat and k_inf = nu Sigma_f2
    Sigma_12 / ((Sigma_a1 + Sigma_12) Sigma_a2) = 1.125 (Lee, Eq. 7.27), with
    the thermal to fast ratio Sigma_12 / Sigma_a2 = 0.25."""
    solution = two_group({"rectangle": {"size": ["0.2 m", "0.2 m"], "cells": [4, 4]}}).solve(
        report="none"
    )
    assert k_of(solution) == pytest.approx(1.125, rel=1e-12)
    ratio = solution.field("phi2")[:, 0] / solution.field("phi1")[:, 0]
    assert numpy.allclose(ratio, 0.25, rtol=1e-10)


def test_two_group_bare_core_with_a_transverse_buckling():
    """A square of side 2 m with zero flux and a transverse buckling of 0.8
    /m^2: B^2 = 2 (pi / 2)^2 + 0.8."""
    side, transverse = 2.0, 0.8
    core = two_group(
        {"rectangle": {"size": [f"{side} m", f"{side} m"], "cells": [40, 40]}}, transverse
    )
    for boundary in ("left", "right", "bottom", "top"):
        core.boundary_conditions(boundary, phi1=f"0 {flux_unit}", phi2=f"0 {flux_unit}")
    b2 = 2 * (math.pi / side) ** 2 + transverse
    exact = 13.5 * 2.0 / ((1.0 + 2.0 + 0.015 * b2) * (8.0 + 0.004 * b2))
    assert k_of(core.solve(report="none")) == pytest.approx(exact, rel=1e-4)


def test_the_example_matches_two_group_theory():
    spec = importlib.util.spec_from_file_location(
        "reactor_criticality", root / "examples" / "reactor_criticality.py"
    )
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    errors = [abs(example.criticality(n) - example.exact_criticality()) for n in (10, 20, 40)]
    assert errors[-1] < 2e-5 * example.exact_criticality()
    assert min(orders(errors)) > 1.8


def test_the_iaea_pwr_benchmark():
    """The IAEA 2D PWR benchmark with the generic solver: |k - 1.02959| falls
    at second order with the element size, to 5.5 pcm with 8 finite elements
    per assembly."""
    sys.path.insert(0, str(root / "verification" / "benchmarks" / "neutronics"))
    sys.path.insert(0, str(root / "verification" / "benchmarks"))
    import run_iaea_2d_pwr as iaea

    errors = [abs(iaea.solve("fem", divisions)["k"] - iaea.reference_k) for divisions in (4, 8)]
    assert 1e5 * errors[1] < 6.0
    assert orders(errors)[0] > 1.8
