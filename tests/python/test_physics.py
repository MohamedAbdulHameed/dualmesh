# SPDX-License-Identifier: LGPL-2.1-or-later
"""The physics level: every physics and coupling generates the same equations
as the objects written one by one, its vector conditions split into the
right components, and its errors say what to do."""

from __future__ import annotations

import math
import re

import dualmesh
import numpy
import pytest
from dualmesh._core import InputError
from helpers import unit_square


def largest_difference(objects, solution, variables):
    """The largest difference of the fields of the input from those of the objects of the
    engine, relative to the largest value of the objects."""
    return max(
        float(numpy.max(numpy.abs(numpy.asarray(objects.values(v)) - solution.field(f)[:, k])))
        / max(float(numpy.max(numpy.abs(objects.values(v)))), 1e-300)
        for f, components in variables.items()
        for k, v in enumerate(components)
    )


# ---- heat transfer ---------------------------------------------------------------
def bus_bar_mesh():
    return dualmesh.generate_rectangle_mesh(
        x_min=0.0, x_max=0.1, y_min=0.0, y_max=0.05, num_x_elements=10, num_y_elements=5
    )


def test_heat_conduction_equals_the_objects_and_reproduces_Reddy():
    objects = dualmesh.engine.Problem(bus_bar_mesh(), method="dmcdm")
    objects.add_variable("temperature")
    objects.add_kernel("diffusion", variable="temperature", diffusivity=20.0)
    objects.add_kernel("body_force", variable="temperature", source=1.0e6)
    objects.add_boundary_condition("Dirichlet", "left", variable="temperature", value=40.0)
    objects.add_boundary_condition("Dirichlet", "right", variable="temperature", value=10.0)
    objects.add_boundary_condition(
        "Robin", "top", variable="temperature", transfer_coefficient=75.0
    )
    objects.solve()

    bar = dualmesh.Problem({"mesh": {"rectangle": {"size": ["0.1 m", "0.05 m"], "cells": [10, 5]}}})
    bar.method("DMCDM")
    bar.physics("heat_conduction")
    bar.properties(thermal_conductivity="20 W/(m*K)", volumetric_heat_source="1 MW/m^3")
    # The objects start at 0, so the input does too, for the same iterates.
    bar.initial_conditions(temperature="0 K")
    bar.boundary_conditions("left", temperature="40 K")
    bar.boundary_conditions("right", temperature="10 K")
    bar.boundary_conditions(
        "top",
        convection={"heat_transfer_coefficient": "75 W/(m^2*K)", "ambient_temperature": "0 K"},
    )
    bar.postprocessors("middle_of_bottom", value="temperature", point=["0.05 m", "0 m"])
    solution = bar.solve()
    assert largest_difference(objects, solution, {"temperature": ["temperature"]}) == 0.0
    # Reddy, Table 5.4.3
    assert solution.postprocessor("middle_of_bottom")[-1] == pytest.approx(83.142, abs=5e-3)


# ---- solid mechanics -------------------------------------------------------------
def beam_mesh():
    return dualmesh.generate_box_mesh(
        x_min=0.0,
        x_max=1.0,
        y_min=0.0,
        y_max=0.2,
        z_min=0.0,
        z_max=0.1,
        num_x_elements=10,
        num_y_elements=2,
        num_z_elements=2,
    )


def test_solid_mechanics_equals_the_objects_and_splits_the_force():
    objects = dualmesh.engine.Problem(beam_mesh(), method="fem")
    for name in ("displacement_x", "displacement_y", "displacement_z"):
        objects.add_variable(name)
    objects.add_property(
        "small_strain_stress",
        displacement=["displacement_x", "displacement_y", "displacement_z"],
        formulation="three_dimensional",
        Young_modulus=200.0e9,
        Poisson_ratio=0.3,
    )
    for name in ("displacement_x", "displacement_y", "displacement_z"):
        objects.add_kernel(
            "stress_divergence",
            variable=name,
            displacement=["displacement_x", "displacement_y", "displacement_z"],
        )
    objects.add_boundary_condition(
        "Dirichlet",
        "left",
        variable=["displacement_x", "displacement_y", "displacement_z"],
        value=0.0,
    )
    objects.add_boundary_condition(
        "traction", "right", variable="displacement_y", total_force=-50.0
    )
    objects.add_boundary_condition("traction", "right", variable="displacement_z", total_force=20.0)
    objects.solve()

    beam = dualmesh.Problem(
        {"mesh": {"box": {"size": ["1 m", "0.2 m", "0.1 m"], "cells": [10, 2, 2]}}, "method": "FEM"}
    )
    beam.physics("solid_mechanics")
    beam.properties(Young_modulus="200 GPa", Poisson_ratio=0.3)
    beam.boundary_conditions("left", fixed=True)
    beam.boundary_conditions("right", total_force=["0 N", "-50 N", "20 N"])
    beam.postprocessors("support", flow="traction", boundary="left")
    solution = beam.solve()
    displacement = {"displacement": ["displacement_x", "displacement_y", "displacement_z"]}
    assert largest_difference(objects, solution, displacement) < 1e-10
    # The reaction balances the applied force.
    assert solution.postprocessor("support_y")[-1] == pytest.approx(50.0, rel=1e-8)
    assert solution.postprocessor("support_z")[-1] == pytest.approx(-20.0, rel=1e-8)


# Timoshenko and Goodier, Theory of Elasticity, 3rd ed. (1970), Art. 150: a long
# hollow cylinder in plane strain with the temperature T_a ln(b/r)/ln(b/a).
inner, outer, t_inner, modulus, Poisson_ratio, expansion = 0.1, 0.2, 100.0, 200.0e9, 0.3, 1.2e-5


def hoop_stress(r):
    L = math.log(outer / inner)
    c = expansion * modulus * t_inner / (2.0 * (1.0 - Poisson_ratio) * L)
    return c * (
        1.0 - math.log(outer / r) - inner**2 / (outer**2 - inner**2) * (1.0 + outer**2 / r**2) * L
    )


def test_thermal_expansion_reproduces_the_thermal_stress_of_a_hollow_cylinder(tmp_path):
    """A quarter of the cylinder of quadratic cells, held normal to its straight sides, whose
    stress the input gives at the centroid of each cell."""
    from helpers import on_mesh

    mesh = dualmesh.generate_annulus_mesh(
        inner_radius=inner,
        outer_radius=outer,
        num_radial_elements=16,
        num_angular_elements=16,
        element_type="Quad9",
    )
    centroids = numpy.array([mesh.element_centroid(e) for e in range(mesh.num_elements)])
    cylinder = on_mesh(mesh, tmp_path / "cylinder.msh")
    cylinder.method("FEM")
    cylinder.physics("heat_conduction")
    cylinder.physics("solid_mechanics", formulation="plane_strain")
    cylinder.properties(
        thermal_conductivity="50 W/(m*K)",
        Young_modulus=f"{modulus} Pa",
        Poisson_ratio=Poisson_ratio,
        linear_expansion_coefficient=f"{expansion} 1/K",
        stress_free_temperature="0 K",
    )
    cylinder.boundary_conditions("inner", temperature=f"{t_inner} K")
    cylinder.boundary_conditions("outer", temperature="0 K")
    cylinder.boundary_conditions("start", displacement_y="0 m")
    cylinder.boundary_conditions("end", displacement_x="0 m")
    for cell, (x, y, _) in enumerate(centroids):
        for component in ("xx", "yy", "xy"):
            cylinder.postprocessors(
                f"stress_{component}_{cell}", value=f"stress_{component}", point=[x, y]
            )
    solution = cylinder.solve(report="none")
    stress = {
        component: numpy.array(
            [
                solution.postprocessor(f"stress_{component}_{cell}")[-1]
                for cell in range(len(centroids))
            ]
        )
        for component in ("xx", "yy", "xy")
    }
    r = numpy.hypot(centroids[:, 0], centroids[:, 1])
    theta = numpy.arctan2(centroids[:, 1], centroids[:, 0])
    hoop = (
        stress["xx"] * numpy.sin(theta) ** 2
        + stress["yy"] * numpy.cos(theta) ** 2
        - 2.0 * stress["xy"] * numpy.sin(theta) * numpy.cos(theta)
    )
    exact = numpy.array([hoop_stress(x) for x in r])
    assert numpy.max(numpy.abs(hoop - exact)) < 5e-3 * numpy.max(numpy.abs(exact))


def test_symmetry_condition_refuses_an_inclined_side_set():
    mesh = dualmesh.generate_annulus_mesh(
        inner_radius=1.0,
        outer_radius=2.0,
        num_radial_elements=2,
        num_angular_elements=4,
        start_angle=10.0,
        end_angle=80.0,
    )
    problem = dualmesh.engine.Problem(mesh)
    solid = problem.add_physics(
        "solid_mechanics",
        formulation="plane_stress",
        Young_modulus=1.0,
        Poisson_ratio=0.3,
    )
    with pytest.raises(ValueError, match="plane normal to a coordinate axis"):
        solid.add_boundary_condition("symmetry", boundary="start")


# ---- the registry and the errors -------------------------------------------------
# ---- coefficient form PDE ---------------------------------------------------------
@pytest.mark.parametrize(
    "definitions, message",
    [
        (dict(conductivity="1 + s", s="u^2"), "defined after this expression"),
        (dict(s="1 + s"), "defined after this expression"),
        (dict(u="1"), "cannot be defined"),
        (dict(x=1.0), "cannot be defined"),
        (dict(equation="1"), "Did you mean 'equations'"),
        (dict(k=[1.0, 2.0]), "is not a number or an expression"),
    ],
)
def test_definitions_of_the_general_form_are_checked(definitions, message):
    problem = dualmesh.engine.Problem(unit_square(8), method="fem")
    with pytest.raises(InputError, match=message):
        problem.add_physics(
            "general_form_PDE",
            variables="u",
            equations="-laplacian(u) = conductivity"
            if "conductivity" in definitions
            else "-laplacian(u) = 1",
            **definitions,
        )


def test_an_unused_definition_is_refused():
    problem = dualmesh.engine.Problem(unit_square(8), method="fem")
    PDE = problem.add_physics(
        "general_form_PDE", variables="u", equations="-laplacian(u) = 1", h=2.0
    )
    PDE.add_boundary_condition("u = 0", boundary="left")
    with pytest.raises(InputError, match="'h' is defined and not used"):
        problem.solve()


@pytest.mark.parametrize(
    "condition, message",
    [
        ("-2*k*du/dn = 1", "is not the normal flux"),
        ("u + 1 = 0", "the left side is a field"),
        ("u = du/dx", "may not depend on derivatives"),
    ],
)
def test_boundary_conditions_as_text_are_checked(condition, message):
    problem = dualmesh.engine.Problem(unit_square(8), method="fem")
    PDE = problem.add_physics(
        "general_form_PDE", variables="u", k=2.0, equations="-div(k*grad(u)) = 1"
    )
    with pytest.raises(InputError, match=message):
        PDE.add_boundary_condition(condition, boundary="left")


def test_a_coupled_system_in_general_form_converges():
    from dualmesh import mms
    from test_MMS import check, square_family

    study = mms.ManufacturedSolution(
        {"u": "1 + sin(x)*cos(y)", "v": "x**2 + x*y + 0.5"}, dimension=2
    )
    study.add_physics(
        "general_form_PDE",
        variables=["u", "v"],
        c={"u": "1 + 0.5*v", "v": {"v": "1 + u^2", "u": 0.5}},
        a={"u": {"v": -1.0}},
        beta={"v": {"u": [0.3, "v"]}},
        f={"u": "sin(x)"},
    )
    for method in ("fem", "dmcdm"):
        result = study.convergence_study(
            square_family("Quad4"), [4, 8, 16, 32], method=method, report="none"
        )
        check(result, "u", method, "Quad4")
        check(result, "v", method, "Quad4")


def test_misuse_is_answered_with_what_to_do():
    problem = dualmesh.engine.Problem(bus_bar_mesh())
    with pytest.raises(ValueError, match="Did you mean 'heat_conduction'"):
        problem.add_physics("heat_conductoin")
    with pytest.raises(ValueError, match="Did you mean 'thermal_conductivity'"):
        problem.add_physics("heat_conduction", thermal_conductivty=1.0)
    with pytest.raises(ValueError, match="is a coupling"):
        problem.add_physics(
            "thermal_expansion",
            heat_conduction="a",
            solid_mechanics="b",
            linear_expansion_coefficient=1.0,
            stress_free_temperature=0.0,
        )
    with pytest.raises(ValueError, match="has 0 heat_conduction physics"):
        problem.add_coupling(
            "thermal_expansion",
            linear_expansion_coefficient=1.0,
            stress_free_temperature=0.0,
        )
    heat = problem.add_physics("heat_conduction", thermal_conductivity=1.0)
    other = problem.add_physics("heat_conduction", thermal_conductivity=1.0)
    assert (heat.name, other.name) == ("heat_conduction", "heat_conduction_2")
    solid = problem.add_physics(
        "solid_mechanics",
        formulation="plane_stress",
        Young_modulus=1.0,
        Poisson_ratio=0.3,
    )
    with pytest.raises(ValueError, match="has 2 heat_conduction physics"):
        problem.add_coupling(
            "thermal_expansion", linear_expansion_coefficient=1.0, stress_free_temperature=0.0
        )
    with pytest.raises(ValueError, match="the object that add_physics returned, not 'heat'"):
        problem.add_coupling(
            "thermal_expansion",
            heat_conduction="heat",
            linear_expansion_coefficient=1.0,
            stress_free_temperature=0.0,
        )
    with pytest.raises(
        ValueError, match="is a heat_conduction physics, and needs a solid_mechanics"
    ):
        problem.add_coupling(
            "thermal_expansion",
            heat_conduction=heat,
            solid_mechanics=other,
            linear_expansion_coefficient=1.0,
            stress_free_temperature=0.0,
        )
    with pytest.raises(ValueError, match="one value per component"):
        solid.add_boundary_condition("traction = 1", boundary="right")
    with pytest.raises(ValueError, match="the vector has 3 values, and it needs 2"):
        solid.add_boundary_condition("traction = [1, 0, 0]", boundary="right")
    with pytest.raises(ValueError, match="write the condition as text"):
        solid.add_boundary_condition("traction", "right", traction=[1.0, 0.0])
    with pytest.raises(ValueError, match="between -1 and 0.5"):
        dualmesh.engine.Problem(bus_bar_mesh()).add_physics(
            "solid_mechanics", formulation="plane_stress", Young_modulus=1.0, Poisson_ratio=0.5
        )
    with pytest.raises(ValueError, match="Taylor-Hood element needs the finite element method"):
        dualmesh.engine.Problem(bus_bar_mesh(), method="DMCDM").add_physics(
            "fluid_dynamics", formulation="Taylor-Hood"
        )


def test_couplings_are_added_before_the_solve():
    problem = dualmesh.engine.Problem(bus_bar_mesh(), method="fem")
    heat = problem.add_physics("heat_conduction", thermal_conductivity=1.0)
    heat.add_boundary_condition("temperature = 1", boundary="left")
    solid = problem.add_physics(
        "solid_mechanics",
        formulation="plane_strain",
        Young_modulus=1.0,
        Poisson_ratio=0.3,
    )
    solid.add_boundary_condition("fixed", boundary="left")
    problem.solve()
    with pytest.raises(ValueError, match="before the problem is solved"):
        problem.add_coupling(
            "thermal_expansion",
            heat_conduction=heat,
            solid_mechanics=solid,
            linear_expansion_coefficient=1.0,
            stress_free_temperature=0.0,
        )


def test_a_traction_that_depends_on_the_displacement_has_an_exact_Jacobian():
    # An elastic support of stiffness k_s on the right edge, sigma . n = -k_s U, under a
    # pull: the support carries load, and the Jacobian is exact.
    from test_Jacobian import compare, finite_difference_Jacobian

    problem = dualmesh.engine.Problem(unit_square(4), method="fem")
    solid = problem.add_physics(
        "solid_mechanics", formulation="plane_stress", Young_modulus=200.0, Poisson_ratio=0.3
    )
    solid.add_boundary_condition("fixed", boundary="left")
    solid.add_boundary_condition(
        "traction = [1 - k_s*displacement_x, -k_s*displacement_y]", boundary="right", k_s=50.0
    )
    problem.solve()
    free = dualmesh.engine.Problem(unit_square(4), method="fem")
    unsupported = free.add_physics(
        "solid_mechanics", formulation="plane_stress", Young_modulus=200.0, Poisson_ratio=0.3
    )
    unsupported.add_boundary_condition("fixed", boundary="left")
    unsupported.add_boundary_condition("traction = [1, 0]", boundary="right")
    free.solve()
    supported = problem.sample("displacement_x", [[1.0, 0.5]])[0]
    assert 0.0 < supported < free.sample("displacement_x", [[1.0, 0.5]])[0]
    _, Jacobian = problem.linear_system()
    assert compare(Jacobian.toarray(), finite_difference_Jacobian(problem)) < 1e-7


# ---- refusals of the front end ---------------------------------------------------------------
def test_a_physics_type_registered_twice_is_refused():
    """A second class under the name of a registered physics would replace it unseen."""

    class SecondHeatConduction:
        type_name = "heat_conduction"

    with pytest.raises(TypeError, match="'heat_conduction' is registered twice"):
        dualmesh.physics.register(SecondHeatConduction)
    assert dualmesh.physics._REGISTRY["heat_conduction"] is dualmesh.physics.HeatConduction


@pytest.mark.parametrize("value, written", [("hot", "hot"), (True, "True"), ([1.0], "[1.0]")])
def test_a_mapping_of_names_takes_a_number_for_each_name(value, written):
    """A mapping such as the properties of a constant property object holds numbers: a text, a
    boolean or a list is refused with the value."""
    problem = dualmesh.engine.Problem(dualmesh.generate_rectangle_mesh(0, 1, 0, 1, 2, 2))
    message = "A mapping of names takes a number for each name, not " + re.escape(f"'{written}'")
    with pytest.raises(InputError, match=message):
        problem.add_property("constant", properties={"thermal_conductivity": value})


@pytest.mark.parametrize("coordinates", ["rz", "xyz", "cylindrical"])
def test_a_coordinate_system_has_one_name(coordinates):
    """The coordinate systems are cartesian, axisymmetric and spherical, with no other names."""
    mesh = dualmesh.generate_rectangle_mesh(0, 1, 0, 1, 2, 2)
    with pytest.raises(InputError, match=f"Unknown coordinate system '{coordinates}'"):
        dualmesh.engine.Problem(mesh, coordinate_system=coordinates)
