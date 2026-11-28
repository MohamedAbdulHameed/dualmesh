# SPDX-License-Identifier: LGPL-2.1-or-later
"""The formulas of the physics level and of the input have their dimensions checked.

A text given to a parameter of a physics, to the right side of a boundary condition, or to a
property or a boundary value of the input is a formula of the model language of the case files.
A bare number is a value in SI units, which takes the unit that its term needs, and a number in
square brackets with its unit is converted to SI.  The dimension of the formula must agree with
the unit of the parameter.
"""

from __future__ import annotations

import dualmesh
import numpy
import pytest
from dualmesh import InputError


def slab_problem():
    """The slab of the engine: a thickness of 0.1 m, meshed by 80 linear elements along x."""
    mesh = dualmesh.generate_line_mesh(start=0.0, end=0.1, num_elements=80)
    return dualmesh.engine.Problem(mesh)


@pytest.mark.parametrize(
    "parameter, text, message",
    [
        (
            "volumetric_heat_source",
            "1e6*exp(-x)",
            r"heat_conduction, volumetric_heat_source in W/m\^3: formula .*exp needs a dimensionless argument",
        ),
        (
            "volumetric_heat_source",
            "[15 W/(m*K)]",
            r"heat_conduction, volumetric_heat_source in W/m\^3: the formula '\[15 W/\(m\*K\)\]' has the "
            r"unit W/\(m\*K\), and volumetric_heat_source takes W/m\^3",
        ),
        (
            "thermal_conductivity",
            "[15 W/(m*K)] + [0.01 W/m]*temperature",
            r"heat_conduction, thermal_conductivity in W/\(m\*K\): .*"
            r"add needs operands of equal dimension",
        ),
    ],
)
def test_a_formula_of_an_impossible_dimension_is_refused(parameter, text, message):
    """exp of a length, which no number scales, a conductivity given as a heat source, and a
    sum of two quantities of different dimensions."""
    parameters = {"thermal_conductivity": 15.0, parameter: text}
    with pytest.raises(InputError, match=message):
        slab_problem().add_physics("heat_conduction", **parameters)


def slab():
    """The slab of the input: a thickness of 0.1 m, meshed by 80 linear cells along x."""
    return dualmesh.Problem({"mesh": {"segment": {"length": "0.1 m", "cells": 80}}})


def test_bare_numbers_are_SI_values_that_take_the_unit_of_their_term():
    """15 is in W/(m K) and 0.01 in W/(m K^2), 75 in W/(m^2 K) and 293 in K. The slab is held at
    300 K on its left and loses heat by the flux 75 (T - 293) on its right."""
    problem = slab()
    problem.physics("heat_conduction")
    problem.properties(thermal_conductivity="15 + 0.01*temperature")
    problem.boundary_conditions("right", heat_flux="75*(temperature - 293)")
    problem.boundary_conditions("left", temperature="300")
    problem.solve(report="none")


def test_a_law_with_units_equals_the_law_with_bare_SI_numbers():
    """A slab of thickness L = 0.1 m with the heat source s = 1e6 W/m^3, the temperature
    T_0 = 300 K at x = 0 and T_1 = 350 K at x = L, and the conductivity
    k = k_0 (1 + beta (T - T_0)) with k_0 = 15 W/(m K) and beta = 2e-3 1/K.  The Kirchhoff
    transform Phi(T) = k_0 ((T - T_0) + beta (T - T_0)^2 / 2) obeys -Phi'' = s, so
    Phi(x) = s x (L - x) / 2 + Phi(T_1) x / L, and T = T_0 + (sqrt(1 + 2 beta Phi / k_0) - 1) / beta.
    The law written with units, the source in MW/m^3, solves to the temperature of the law
    written with bare SI numbers, and both match the closed form."""
    length, source, k_0, beta, cold, hot = 0.1, 1e6, 15.0, 2e-3, 300.0, 350.0
    forms = {
        "units": (
            "[15 W/(m*K)]*(1 + [2e-3 1/K]*(temperature - [300 K]))",
            "1 MW/m^3",
            ("[300 K]", "[350 K]"),
        ),
        "SI numbers": ("15*(1 + 2e-3*(temperature - 300))", 1e6, (300, 350)),
    }
    temperatures = {}
    for form, (conductivity, volumetric_heat_source, (left, right)) in forms.items():
        problem = slab()
        problem.physics("heat_conduction")
        problem.properties(
            thermal_conductivity=conductivity, volumetric_heat_source=volumetric_heat_source
        )
        problem.initial_conditions(temperature="300 K")
        problem.boundary_conditions("left", temperature=left)
        problem.boundary_conditions("right", temperature=right)
        solution = problem.solve(report="none")
        temperatures[form] = solution.field("temperature")[:, 0]

    assert temperatures["units"] == pytest.approx(temperatures["SI numbers"], rel=1e-12)

    x = solution.coordinates("temperature")[:, 0]
    rise = hot - cold
    total = k_0 * (rise + 0.5 * beta * rise**2)
    kirchhoff = source * x * (length - x) / 2 + total * x / length
    exact = cold + (numpy.sqrt(1 + 2 * beta * kirchhoff / k_0) - 1) / beta
    assert temperatures["units"] == pytest.approx(exact, abs=0.05)
