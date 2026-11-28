# SPDX-License-Identifier: LGPL-2.1-or-later
"""The direction of every flux, load, source and result, against hand results.

Each test pins one convention with a problem whose answer is known by hand, in every method:

* a boundary condition on a flux gives it along the outward normal, out of the body
  (``heat_flux``, the ``flux_name`` of a model), and a traction is the force per area on the
  body;
* a source, a body force and a point load push their variable up;
* the ``flow`` of ``heat_flux`` and of the flux of a model, and the engine's ``flow_rate``, are
  what leaves the body, the ``flow`` of ``traction`` is the force of the supports on the solid,
  and the engine's ``force`` is the force of the fluid on the wall;
* a boundary without a condition carries exactly nothing, and a corner node belongs to the
  boundary whose condition holds it.
"""

from __future__ import annotations

import dualmesh
import numpy
import pytest

methods = ["FEM", "DMCDM"]
exact = 1e-10


def square(method, cells=(8, 2), **mesh):
    """The unit square in the input tree, which with conditions on left and right only is a bar
    along x."""
    rectangle = {"size": ["1 m", "1 m"], "cells": list(cells)}
    return dualmesh.Problem({"mesh": {"rectangle": rectangle, **mesh}, "method": method})


def conducting(method, cells=(8, 2), **properties):
    """The unit square conducting heat, with the heat that leaves through each of its sides."""
    body = square(method, cells)
    body.physics("heat_conduction")
    body.properties(**properties)
    for side in ("left", "right", "bottom", "top"):
        body.postprocessors(f"out_{side}", flow="heat_flux", boundary=side)
    return body


def results(solution):
    """The last value of every postprocessor, by name."""
    return {name: solution.postprocessor(name)[-1] for name in solution.postprocessor_names()}


# ---- heat transfer ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", methods)
def test_a_heat_flux_condition_is_the_heat_leaving(method):
    """T(0) = 0 and 2 W/m^2 leaving at x = 1: the heat flows to the right, so T falls,
    T = -2x/k, and the same heat enters at the left."""
    body = conducting(method, thermal_conductivity="4 W/(m*K)")
    body.boundary_conditions("left", temperature="0 K")
    body.boundary_conditions("right", heat_flux="2 W/m^2")
    body.postprocessors("coldest", minimum="temperature")
    value = results(body.solve(report="none"))
    assert value["coldest"] == pytest.approx(-0.5, rel=1e-10)
    assert value["out_right"] == pytest.approx(2.0, rel=exact)
    assert value["out_left"] == pytest.approx(-2.0, rel=exact)


@pytest.mark.parametrize("method", methods)
def test_a_heat_source_heats_and_its_heat_leaves_through_the_held_walls(method):
    """q = 8 W/m^3 between walls at 0: T rises to q/(8k) in the middle, and each wall takes half."""
    body = conducting(method, thermal_conductivity="1 W/(m*K)", volumetric_heat_source="8 W/m^3")
    body.boundary_conditions("left", temperature="0 K")
    body.boundary_conditions("right", temperature="0 K")
    body.postprocessors("hottest", maximum="temperature")
    value = results(body.solve(report="none"))
    assert value["hottest"] == pytest.approx(1.0, rel=1e-10)
    assert value["out_left"] == pytest.approx(4.0, rel=exact)
    assert value["out_right"] == pytest.approx(4.0, rel=exact)
    assert value["out_top"] == 0.0
    assert value["out_bottom"] == 0.0


@pytest.mark.parametrize("method", methods)
def test_cooling_by_convection_is_heat_leaving(method):
    """A body at 300 K on the left cooled to 290 K air on the right: heat leaves on the right."""
    body = conducting(method, thermal_conductivity="1 W/(m*K)")
    body.boundary_conditions("left", temperature="300 K")
    body.boundary_conditions(
        "right",
        convection={"heat_transfer_coefficient": "2 W/(m^2*K)", "ambient_temperature": "290 K"},
    )
    value = results(body.solve(report="none"))
    # In series, 1/k + 1/h = 1.5: the heat flow is 10 / 1.5.
    assert value["out_right"] == pytest.approx(10.0 / 1.5, rel=exact)
    assert value["out_left"] == pytest.approx(-10.0 / 1.5, rel=exact)


@pytest.mark.parametrize("method", methods)
def test_a_corner_belongs_to_the_boundary_that_holds_it(method):
    """A source in a square held at 0 on the left only: the corners of the left wall belong to it,
    so the insulated top and bottom carry nothing and the left takes the whole source."""
    body = conducting(
        method, (5, 4), thermal_conductivity="1 W/(m*K)", volumetric_heat_source="3 W/m^3"
    )
    body.boundary_conditions("left", temperature="0 K")
    value = results(body.solve(report="none"))
    assert value["out_top"] == 0.0
    assert value["out_bottom"] == 0.0
    assert value["out_left"] == pytest.approx(3.0, rel=exact)


@pytest.mark.parametrize("method", methods)
def test_a_point_heat_source_heats(method):
    problem = dualmesh.engine.Problem(
        dualmesh.generate_rectangle_mesh(0, 1, 0, 1, 8, 2), method=method
    )
    heat = problem.add_physics("heat_conduction", thermal_conductivity=1.0)
    heat.add_boundary_condition("temperature = 0", boundary=["left", "right"])
    problem.add_point_source(variable="temperature", source=2.0, points=[[0.5, 0.5]])
    problem.solve(report="none")
    assert problem.minimum("temperature") >= -1e-12
    assert heat.heat_flow("left") + heat.heat_flow("right") == pytest.approx(2.0, rel=exact)


@pytest.mark.parametrize("method", methods)
def test_the_heat_of_an_axisymmetric_body_counts_its_whole_circumference(method):
    """A cylinder of radius 1 and height 1 with q = 1 W/m^3, held at 0 on its outer surface: the
    heat leaving is the heat generated, q pi R^2 H = pi W."""
    body = square(method, (6, 3), coordinate_system="axisymmetric")
    body.physics("heat_conduction")
    body.properties(thermal_conductivity="1 W/(m*K)", volumetric_heat_source="1 W/m^3")
    body.boundary_conditions("right", temperature="0 K")
    body.postprocessors("out_right", flow="heat_flux", boundary="right")
    body.postprocessors("out_left", flow="heat_flux", boundary="left")
    value = results(body.solve(report="none"))
    assert value["out_right"] == pytest.approx(numpy.pi, rel=exact)
    assert value["out_left"] == 0.0


# ---- a model of your own ---------------------------------------------------------------------
@pytest.mark.parametrize("method", methods)
def test_a_normal_flux_condition_is_the_flux_leaving(method):
    """The diffusion div(-D grad c) = 0 of a model with D = 1 m^2/s, c(0) = 1 mol/m^3 and the
    outward flux 3 mol/(m^2 s) at x = 1: c falls as 1 - 3x."""
    body = square(method)
    body.models(
        "diffusion",
        unknown={"solute": {"unit": "mol/m^3"}},
        flux="-[1 m^2/s]*grad(solute)",
        flux_name="solute_flux",
    )
    body.boundary_conditions("left", solute="1 mol/m^3")
    body.boundary_conditions("right", solute_flux="3 mol/(m^2*s)")
    body.postprocessors("lowest", minimum="solute")
    body.postprocessors("out_right", flow="solute_flux", boundary="right")
    body.postprocessors("out_left", flow="solute_flux", boundary="left")
    value = results(body.solve(report="none"))
    assert value["lowest"] == pytest.approx(-2.0, rel=1e-10)
    assert value["out_right"] == pytest.approx(3.0, rel=exact)
    assert value["out_left"] == pytest.approx(-3.0, rel=exact)


# ---- solids ----------------------------------------------------------------------------------
def plane_strain(method):
    """A plate 2 m x 1 m in plane strain, with the force on it through each of its sides and the
    displacement of its corner (2 m, 1 m)."""
    plate = dualmesh.Problem(
        {"mesh": {"rectangle": {"size": ["2 m", "1 m"], "cells": [6, 3]}}, "method": method}
    )
    plate.physics("solid_mechanics", formulation="plane_strain")
    plate.properties(Young_modulus="100 Pa", Poisson_ratio=0.25)
    for side in ("left", "right", "bottom", "top"):
        plate.postprocessors(side, flow="traction", boundary=side)
    for k in "xy":
        plate.postprocessors(f"corner_{k}", value=f"displacement_{k}", point=["2 m", "1 m"])
    return plate


@pytest.mark.parametrize("method", methods)
def test_a_traction_pulls_the_body_and_the_support_holds_it_back(method):
    """A traction [1, -3] on the right of a plate fixed on the left: the right end moves along it,
    and the support pushes the other way."""
    plate = plane_strain(method)
    plate.boundary_conditions("left", fixed=True)
    plate.boundary_conditions("right", traction=["1 Pa", "-3 Pa"])
    value = results(plate.solve(report="none"))
    assert value["corner_x"] > 0.0
    assert value["corner_y"] < 0.0
    assert value["left_x"] == pytest.approx(-1.0, rel=exact)
    assert value["left_y"] == pytest.approx(3.0, rel=exact)
    assert value["right_x"] == pytest.approx(1.0, rel=exact)
    assert value["right_y"] == pytest.approx(-3.0, rel=exact)
    assert (value["top_x"], value["top_y"]) == (0.0, 0.0)


@pytest.mark.parametrize("method", methods)
def test_a_pressure_pushes_into_the_body(method):
    plate = plane_strain(method)
    plate.boundary_conditions("left", fixed=True)
    plate.boundary_conditions("right", surface_pressure="2 Pa")
    value = results(plate.solve(report="none"))
    assert value["corner_x"] < 0.0
    assert value["left_x"] == pytest.approx(2.0, rel=exact)


@pytest.mark.parametrize("method", methods)
def test_the_weight_rests_on_the_support(method):
    """A body force [0, -5] on a 2 x 1 plate standing on its bottom: it sags, and the support
    pushes up with the weight."""
    plate = plane_strain(method)
    plate.properties(body_force_density=["0 N/m^3", "-5 N/m^3"])
    plate.boundary_conditions("bottom", fixed=True)
    plate.postprocessors("middle", value="displacement_y", point=["1 m", "1 m"])
    value = results(plate.solve(report="none"))
    assert value["middle"] < 0.0
    assert value["bottom_y"] == pytest.approx(10.0, rel=exact)


@pytest.mark.parametrize("method", methods)
def test_a_point_force_pushes_along_its_value(method):
    """A force of -4 N along x at the corner of the plate, whose thickness 1 m makes it -4 N per
    unit thickness: the corner moves along -x, and the support pushes with 4 N along +x."""
    plate = plane_strain(method)
    plate.physics("solid_mechanics", formulation="plane_strain", thickness="1 m")
    plate.boundary_conditions("left", fixed=True)
    plate.loads(point_loads=[{"point": ["2 m", "1 m"], "force_x": "-4 N"}])
    value = results(plate.solve(report="none"))
    assert value["corner_x"] < 0.0
    assert value["left_x"] == pytest.approx(4.0, rel=exact)


def test_a_transverse_load_lifts_a_beam_and_the_clamp_holds_it_down():
    beam = dualmesh.Problem({"mesh": {"segment": {"length": "2 m", "cells": 8}}})
    beam.physics(
        "solid_mechanics", formulation="beam", cross_section={"width": "0.2 m", "height": "0.1 m"}
    )
    beam.properties(Young_modulus="100 Pa", Poisson_ratio=0.3)
    beam.loads(line_load="3 N/m")
    beam.boundary_conditions("left", fixed=True)
    beam.postprocessors("end", value="displacement_z", point=["2 m"])
    beam.postprocessors("clamp", flow="traction_z", boundary="left")
    value = results(beam.solve(report="none"))
    assert value["end"] > 0.0
    assert value["clamp"] == pytest.approx(-6.0, rel=exact)


# ---- flows -----------------------------------------------------------------------------------
@pytest.mark.parametrize("method", methods)
def test_a_flow_drags_its_walls_downstream_and_leaves_through_the_outlet(method):
    """Poiseuille flow along x: the fluid pulls the walls along x and pushes them apart (its
    pressure is positive upstream of the outlet); the flow rate is negative at the inlet and
    positive at the outlet, and the walls pass none."""
    mesh = dualmesh.generate_rectangle_mesh(0, 4, 0, 1, 16, 6)
    problem = dualmesh.engine.Problem(mesh, method=method)
    flow = problem.add_physics("fluid_dynamics", density=1.0, dynamic_viscosity=1.0)
    flow.add_boundary_condition(["velocity_x = 6*y*(1 - y)", "velocity_y = 0"], boundary="left")
    flow.add_boundary_condition(["velocity_x = 0", "velocity_y = 0"], boundary=["top", "bottom"])
    flow.add_boundary_condition("pressure = 0", boundary="right")
    problem.solve(report="none")
    top, bottom = flow.force("top"), flow.force("bottom")
    assert top["x"] > 0.0 and bottom["x"] > 0.0
    assert top["y"] > 0.0 and bottom["y"] < 0.0
    # The inflow is the integral of the linear interpolant of the profile, 1 - h^2 = 35/36.
    assert flow.flow_rate("left") == pytest.approx(-35.0 / 36.0, rel=exact)
    assert flow.flow_rate("right") == pytest.approx(35.0 / 36.0, rel=exact)
    assert flow.flow_rate("top") == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("method", methods)
def test_a_heated_fluid_rises(method):
    """Natural convection with the hot wall on the left and gravity along -y: the fluid rises
    along the hot wall and falls along the cold one."""
    cavity = dualmesh.Problem(
        {"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [12, 12]}}, "method": method}
    )
    cavity.physics("fluid_dynamics")
    cavity.physics("heat_conduction")
    cavity.properties(
        density="1 kg/m^3",
        dynamic_viscosity="1 Pa*s",
        thermal_conductivity="1 W/(m*K)",
        specific_heat_capacity="1 J/(kg*K)",
        volumetric_expansion_coefficient="1000 1/K",
        reference_temperature="0 K",
    )
    cavity.gravity(["0 m/s^2", "-1 m/s^2"])
    for side in ("left", "right", "bottom", "top"):
        cavity.boundary_conditions(side, velocity=["0 m/s", "0 m/s"])
    cavity.boundary_conditions("left", temperature="1 K")
    cavity.boundary_conditions("right", temperature="0 K")
    cavity.postprocessors("rising", value="velocity_y", point=["0.1 m", "0.5 m"])
    cavity.postprocessors("falling", value="velocity_y", point=["0.9 m", "0.5 m"])
    cavity.postprocessors("out_left", flow="heat_flux", boundary="left")
    cavity.postprocessors("out_right", flow="heat_flux", boundary="right")
    value = results(cavity.solve(report="none"))
    assert value["rising"] > 0.0 and value["falling"] < 0.0
    assert value["out_left"] < 0.0 and value["out_right"] > 0.0


# ---- couplings and time ----------------------------------------------------------------------
@pytest.mark.parametrize("method", methods)
def test_heating_expands_a_free_body(method):
    """A plate fixed only at its left edge, heated 10 K above its stress-free temperature with
    alpha = 1e-3: its right edge moves out by alpha dT L = 0.02 (plane strain adds (1 + nu))."""
    plate = plane_strain(method)
    plate.physics("heat_conduction")
    plate.properties(
        thermal_conductivity="1 W/(m*K)",
        linear_expansion_coefficient="1e-3 1/K",
        stress_free_temperature="300 K",
    )
    plate.boundary_conditions("left", temperature="310 K", displacement_x="0 m")
    plate.boundary_conditions("right", temperature="310 K")
    plate.boundary_conditions("bottom", displacement_y="0 m")
    value = results(plate.solve(report="none"))
    assert value["corner_x"] == pytest.approx(1.25 * 0.02, rel=1e-8)


@pytest.mark.parametrize("method", methods)
def test_a_source_heats_a_body_in_time(method):
    """An insulated body with q = 6 W/m^3 and rho c_p = 3: dT/dt = 2 K/s everywhere."""
    body = square(method)
    body.physics("heat_conduction")
    body.properties(
        thermal_conductivity="1 W/(m*K)",
        volumetric_heat_source="6 W/m^3",
        density="1 kg/m^3",
        specific_heat_capacity="3 J/(kg*K)",
    )
    body.initial_conditions(temperature="300 K")
    body.time(end_time="0.5 s", time_step="0.25 s")
    solution = body.solve(report="none")
    assert solution.field("temperature") == pytest.approx(301.0, rel=1e-12)


@pytest.mark.parametrize("method", methods)
def test_a_flow_carries_heat_downstream(method):
    """Plug flow along x through a channel with a hot inlet and a cold outlet: the flow carries
    the inlet temperature downstream, where conduction alone would give a linear fall."""
    channel = dualmesh.Problem(
        {"mesh": {"rectangle": {"size": ["4 m", "1 m"], "cells": [16, 2]}}, "method": method}
    )
    channel.physics("fluid_dynamics")
    channel.physics("heat_conduction")
    channel.properties(
        density="1 kg/m^3",
        dynamic_viscosity="1 Pa*s",
        thermal_conductivity="0.1 W/(m*K)",
        specific_heat_capacity="1 J/(kg*K)",
    )
    channel.boundary_conditions("left", velocity=["1 m/s", "0 m/s"], temperature="1 K")
    channel.boundary_conditions("top", velocity_y="0 m/s")
    channel.boundary_conditions("bottom", velocity_y="0 m/s")
    channel.boundary_conditions("right", pressure="0 Pa", temperature="0 K")
    channel.postprocessors("downstream", value="temperature", point=["3 m", "0.5 m"])
    # Pe = 40: the temperature stays near 1 until a boundary layer at the outlet.
    assert results(channel.solve(report="none"))["downstream"] > 0.9
