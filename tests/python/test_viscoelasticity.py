# SPDX-License-Identifier: LGPL-2.1-or-later
"""Generalized Maxwell viscoelasticity: relaxation and creep against the closed forms."""

from __future__ import annotations

import dualmesh
import numpy
import pytest

E, nu = 2e9, 0.3
g_long = E / (2 * (1 + nu))
shear_moduli, shear_times = [1e9, 5e8], [0.1, 2.0]
branches = {
    "viscous_shear_moduli": [f"{value} Pa" for value in shear_moduli],
    "viscous_shear_times": [f"{value} s" for value in shear_times],
}
sides = ("left", "right", "bottom", "top", "back", "front")
centre = ["0.5 m"] * 3


def sheared_cube(shear: str, **properties):
    """A unit cube on one cell whose every face is held at the simple shear u_x = shear y, with
    the shear stress at its centre as the postprocessor shear."""
    body = dualmesh.Problem({"mesh": {"box": {"size": ["1 m"] * 3, "cells": [1, 1, 1]}}})
    body.physics("solid_mechanics")
    body.properties(Young_modulus=f"{E} Pa", Poisson_ratio=nu, **properties)
    for side in sides:
        body.boundary_conditions(
            side, displacement_x=f"{shear}*y", displacement_y="0 m", displacement_z="0 m"
        )
    body.postprocessors("shear", value="stress_xy", point=centre)
    return body


def after_start(solution, *names):
    """The rows of the postprocessors after the time 0 s, each as (t, values...)."""
    columns = [solution.postprocessor(name) for name in names]
    return [row for row in zip(solution.output_times, *columns) if row[0] > 0]


def test_a_held_shear_relaxes_as_the_Prony_series():
    """A shear strain reached over the first step and then held: each branch carries
    G_i gamma (tau_i / dt)(1 - exp(-dt / tau_i)) exp(-(t - dt) / tau_i), the exact response of
    the ramp, so the update is exact at any step. The run is quasi-static."""
    gamma, dt = 1e-3, 0.05
    body = sheared_cube(f"{gamma}*min(time/[{dt} s], 1)", **branches)
    body.physics("solid_mechanics", inertia="neglected")
    body.time(end_time="1 s", time_step=f"{dt} s", step_control={"by": "fixed"})
    rows = after_start(body.solve(report="none"), "shear")
    assert rows
    for t, s in rows:
        expected = g_long * gamma
        for G, tau in zip(shear_moduli, shear_times):
            expected += (
                G * gamma * (tau / dt) * (-numpy.expm1(-dt / tau)) * numpy.exp(-(t - dt) / tau)
            )
        assert s == pytest.approx(expected, rel=1e-10)


def test_a_steady_solve_takes_the_long_term_moduli():
    body = sheared_cube(
        "1e-3",
        **branches,
        viscous_bulk_moduli=["1 GPa"],
        viscous_bulk_times=["0.5 s"],
    )
    shear = body.solve(report="none").postprocessor("shear")[-1]
    assert shear == pytest.approx(g_long * 1e-3, rel=1e-12)


def test_a_bulk_branch_relaxes_the_pressure():
    """A uniform dilatation theta held after the first step: the mean stress is K_long theta plus
    the relaxing bulk branch, K_1 theta (tau / dt)(1 - exp(-dt/tau)) exp(-(t - dt)/tau). The run
    is quasi-static."""
    theta, dt, k1, tau = 3e-3, 0.1, 1e9, 0.5
    body = dualmesh.Problem({"mesh": {"box": {"size": ["1 m"] * 3, "cells": [1, 1, 1]}}})
    body.physics("solid_mechanics", inertia="neglected")
    body.properties(
        Young_modulus=f"{E} Pa",
        Poisson_ratio=nu,
        viscous_bulk_moduli=[f"{k1} Pa"],
        viscous_bulk_times=[f"{tau} s"],
    )
    ramp = f"min(time/[{dt} s], 1)"
    for side in sides:
        body.boundary_conditions(
            side,
            **{f"displacement_{c}": f"{theta / 3}*{ramp}*{c}" for c in "xyz"},
        )
    for component in ("xx", "yy", "zz"):
        body.postprocessors(component, value=f"stress_{component}", point=centre)
    body.time(end_time="1 s", time_step=f"{dt} s", step_control={"by": "fixed"})
    rows = after_start(body.solve(report="none"), "xx", "yy", "zz")
    assert rows
    K_long = E / (3 * (1 - 2 * nu))
    for t, *normal in rows:
        expected = K_long * theta + k1 * theta * (tau / dt) * (-numpy.expm1(-dt / tau)) * numpy.exp(
            -(t - dt) / tau
        )
        assert numpy.mean(normal) == pytest.approx(expected, rel=1e-10)
