# SPDX-License-Identifier: LGPL-2.1-or-later
"""The interfaces, the conditions about an axis and the point loads of the input tree that no
test of the tree in the file of its physics covers, each against the closed form or the answer of
the engine-level test of the same problem: the bilinear cohesive zone (test_cohesive), the heat
across a gap of a given conductance and of radiation alone (test_gaps), a periodic pair
(test_periodic), a torque (test_conditions), the tripod truss (test_members), a point heat
source (test_signs), and the end moment of a Timoshenko beam. Each key that does not apply is
refused at its path."""

from __future__ import annotations

import math

import dualmesh
import numpy
import pytest
from dualmesh._core import InputError
from helpers import on_mesh

E, nu = 100e9, 0.3
plane = E / (1 - nu**2)


def stacked(tmp_path, **options):
    """The two blocks of test_contact on top of each other, in plane strain, held at the bottom."""
    from test_contact import two_blocks

    body = on_mesh(two_blocks(**options), tmp_path / "blocks.msh")
    body.physics("solid_mechanics", formulation="plane_strain")
    body.properties(Young_modulus=f"{E} Pa", Poisson_ratio=nu)
    body.boundary_conditions("bottom", displacement_y="0 m")
    return body


# Cohesive zone

strength, toughness = 3e6, 100.0


def bilinear(opening, reached, stiffness):
    """The traction of the bilinear law of test_cohesive at an opening, with the largest opening
    reached so far."""
    if opening < 0.0:
        return stiffness * opening
    d0, df = strength / stiffness, 2 * toughness / strength
    kappa = max(reached, opening)
    damage = 0.0 if kappa <= d0 else 1.0 if kappa >= df else df * (kappa - d0) / (kappa * (df - d0))
    return stiffness * (1 - damage) * opening


def test_the_cohesive_zone_follows_the_bilinear_law_and_does_not_heal(tmp_path):
    """test_cohesive: the top pulled into the softening branch, pushed back into compression and
    pulled until the zone separates, quasi-statically. At every step the traction is the bilinear
    law of the opening and of the largest opening reached, the forces on the two bodies balance,
    and the work of the top force is the fracture energy."""
    body = stacked(tmp_path)
    body.physics("solid_mechanics", formulation="plane_strain", inertia="neglected")
    body.interfaces(
        "glue",
        cohesive_zone={
            "cohesive_strength": f"{strength} Pa",
            "fracture_energy": f"{toughness} J/m^2",
        },
        primary="lower_top",
        secondary="upper_bottom",
    )
    body.boundary_conditions("left", displacement_x="0 m")
    body.boundary_conditions(
        "top",
        displacement_y="[4e-5 m/s]*time - [5e-5 m/s]*max(time - [1 s], [0 s])"
        " + [6e-5 m/s]*max(time - [2 s], [0 s])",
    )
    body.postprocessors("top", value="displacement_y", point=["0.5 m", "1 m"])
    body.postprocessors("force", flow="traction_y", boundary="top")
    body.postprocessors("upper", flow="traction_y", boundary="upper_bottom")
    body.postprocessors("lower", flow="traction_y", boundary="lower_top")
    body.time(end_time="4 s", time_step="0.02 s", step_control={"by": "fixed"})
    solution = body.solve(report="none")
    # The first row is the start, before the first solve gives the forces through the boundaries.
    series = {name: solution.postprocessor(name)[1:] for name in ("top", "force", "upper", "lower")}
    stiffness = 50 * E / 0.2
    reached, work, before = 0.0, 0.0, (0.0, 0.0)
    for top, force, upper, lower in zip(*series.values(), strict=True):
        opening = top - force / plane
        assert force == pytest.approx(
            bilinear(opening, reached, stiffness), rel=1e-7, abs=1e-6 * strength
        )
        assert upper == pytest.approx(-force, rel=1e-8, abs=1e-6 * strength)
        assert lower == pytest.approx(force, rel=1e-8, abs=1e-6 * strength)
        reached = max(reached, opening)
        work += 0.5 * (force + before[1]) * (top - before[0])
        before = (top, force)
    assert reached > 2 * toughness / strength
    assert work == pytest.approx(toughness, rel=1e-3)


def test_a_cohesive_zone_takes_one_Young_modulus(tmp_path):
    body = stacked(tmp_path)
    body.properties(Young_modulus={"block_1": f"{E} Pa"})
    body.interfaces(
        "glue",
        cohesive_zone={"cohesive_strength": "3 MPa", "fracture_energy": "100 J/m^2"},
        primary="lower_top",
        secondary="upper_bottom",
    )
    with pytest.raises(
        InputError, match=r"properties\.Young_modulus: a cohesive zone, 50 E / h stiff"
    ):
        body.solve(report="none")


# Gaps


def slabs(tmp_path, **options):
    """The two slabs of test_gaps in two dimensions, the blocks inner and outer, conducting."""
    from test_gaps import k_inner, k_outer, two_slabs

    body = on_mesh(two_slabs(2, 4, 2, 2), tmp_path / "slabs.msh")
    body.physics("heat_conduction")
    body.properties(
        thermal_conductivity={"inner": f"{k_inner} W/(m*K)", "outer": f"{k_outer} W/(m*K)"},
        **options,
    )
    return body


def test_a_given_gap_conductance_is_exact_on_matching_meshes(tmp_path):
    """test_gaps: an inner slab heated by a uniform source faces a cooled outer slab across a gap
    of conductance h_g. The temperature is a parabola in the heated slab, a straight line in the
    cooled one, and drops by q / h_g across the gap, exactly at the nodes."""
    from test_gaps import A, B, C, conductance, k_outer, slab_temperature, source, t_cool

    body = slabs(tmp_path, volumetric_heat_source={"inner": f"{source} W/m^3", "outer": "0 W/m^3"})
    body.boundary_conditions("right", temperature=f"{t_cool} K")
    body.interfaces(
        "gap",
        gap_heat_transfer={"gap_conductance": f"{conductance} W/(m^2*K)"},
        primary="primary",
        secondary="secondary",
    )
    solution = body.solve(report="none")
    secondary = t_cool + source * A * (C - B) / k_outer
    x = solution.coordinates("temperature")[:, 0]
    exact = slab_temperature(x, secondary + source * A / conductance, secondary)
    assert numpy.abs(solution.field("temperature")[:, 0] - exact).max() < 1e-9


def test_a_radiating_gap_matches_two_grey_parallel_surfaces(tmp_path):
    """test_gaps: radiation alone crosses the gap between two slabs held at T_hot and T_cold. The
    flux and the surface temperatures are the closed form of two grey parallel surfaces in series
    with the slabs."""
    from test_gaps import (
        A,
        B,
        emissivity_inner,
        emissivity_outer,
        height,
        radiating_gap_exact,
        t_cold,
        t_hot,
    )

    body = slabs(tmp_path)
    body.initial_conditions(temperature=f"{0.5 * (t_hot + t_cold)} K")
    body.boundary_conditions("left", temperature=f"{t_hot} K")
    body.boundary_conditions("right", temperature=f"{t_cold} K")
    body.interfaces(
        "gap",
        gap_heat_transfer={
            "primary_emissivity": emissivity_inner,
            "secondary_emissivity": emissivity_outer,
        },
        primary="primary",
        secondary="secondary",
    )
    body.postprocessors("out", flow="heat_flux", boundary="right")
    solution = body.solve(report="none")
    q, t_primary, t_secondary = radiating_gap_exact()
    assert solution.postprocessor("out")[-1] == pytest.approx(q * height, rel=1e-8)
    x = solution.coordinates("temperature")[:, 0]
    temperature = solution.field("temperature")[:, 0]
    assert temperature[numpy.abs(x - A) < 1e-12] == pytest.approx(t_primary, rel=1e-9)
    assert temperature[numpy.abs(x - B) < 1e-12] == pytest.approx(t_secondary, rel=1e-9)


# Periodic pairs


def periodic_error(n):
    """test_periodic: -div grad T = 5 pi^2 cos(2 pi x + 0.3) sin(pi y) on the unit square,
    periodic in x, T = 0 at y = 0 and y = 1, with T = cos(2 pi x + 0.3) sin(pi y)."""
    square = dualmesh.Problem({"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [n, n]}}})
    square.physics("heat_conduction")
    square.properties(
        thermal_conductivity="1 W/(m*K)",
        volumetric_heat_source="[5 W/m^3]*pi^2*cos(2*pi*x/[1 m] + 0.3)*sin(pi*y/[1 m])",
    )
    square.boundary_conditions("bottom", temperature="0 K")
    square.boundary_conditions("top", temperature="0 K")
    square.interfaces("sides", periodic={}, primary="left", secondary="right")
    solution = square.solve(report="none")
    x, y = solution.coordinates("temperature")[:, :2].T
    exact = numpy.cos(2 * numpy.pi * x + 0.3) * numpy.sin(numpy.pi * y)
    return numpy.abs(solution.field("temperature")[:, 0] - exact).max()


def test_a_periodic_pair_converges_at_second_order():
    errors = [periodic_error(n) for n in (8, 16, 32)]
    assert errors[-1] < 5e-3
    assert min(math.log2(a / b) for a, b in zip(errors, errors[1:])) > 1.8


# Conditions about an axis


def test_a_torque_twists_an_annulus_as_the_closed_form(tmp_path):
    """test_conditions: a plane strain annulus a < r < b of thickness h, its outer edge held and
    its inner edge loaded by a torque T. The support takes no force, and the hoop displacement of
    the inner edge is T r (1/r^2 - 1/b^2) / (4 pi G h)."""
    from test_conditions import closed_annulus

    a, b, T, h = 0.5, 1.0, 1e6, 0.2
    young = 2e11
    shear = young / (2 * (1 + nu))
    ring = on_mesh(closed_annulus(a, b, 16, 64), tmp_path / "annulus.msh")
    ring.physics("solid_mechanics", formulation="plane_strain", thickness=f"{h} m")
    ring.properties(Young_modulus=f"{young} Pa", Poisson_ratio=nu)
    ring.boundary_conditions("outer", fixed=True)
    ring.boundary_conditions("inner", torque=f"{T} N*m", center=["0 m", "0 m"])
    ring.postprocessors("support", flow="traction", boundary="outer")
    solution = ring.solve(report="none")
    assert abs(solution.postprocessor("support_x")[-1]) < 1e-9 * T
    assert abs(solution.postprocessor("support_y")[-1]) < 1e-9 * T
    xy = solution.coordinates("displacement")[:, :2]
    u = solution.field("displacement")
    r = numpy.hypot(xy[:, 0], xy[:, 1])
    hoop = (xy[:, 0] * u[:, 1] - xy[:, 1] * u[:, 0]) / r
    inner = numpy.abs(r - a) < 1e-9
    expected = T * r * (1 / r**2 - 1 / b**2) / (4 * math.pi * shear * h)
    assert hoop[inner] == pytest.approx(expected[inner], rel=3e-3)


# Point loads


def test_a_tripod_carries_its_point_load_by_axial_forces(tmp_path):
    """test_members: three bars from the apex (0, 0, H) to feet unequally spaced on a circle of
    radius a, a load P down at the apex. The bar forces are those of the statics of the apex, each
    bar shortens by N L / EA, and the supports hold P."""
    pytest.importorskip("meshio")
    H, a, P, ea = 1.0, 0.75, 1e4, 2e11 * 1e-4
    feet = [[a * math.cos(phi), a * math.sin(phi), 0.0] for phi in (0.3, 0.3 + 2.1, 0.3 + 4.0)]
    points = numpy.array([[0.0, 0.0, H]] + feet)
    mesh = dualmesh.mesh_from_arrays(points, [("Edge2", numpy.array([[0, 1], [0, 2], [0, 3]]))])
    # The feet, the ends of the bars at z = 0, are the side set that the supports hold.
    mesh.add_sideset_from_faces("feet", [[1], [2], [3]])
    dualmesh.write_mesh(mesh, str(tmp_path / "tripod.msh"))
    tripod = dualmesh.Problem({"mesh": {"file": str(tmp_path / "tripod.msh"), "length_unit": "m"}})
    tripod.physics("solid_mechanics", formulation="truss", cross_section={"area": "1 cm^2"})
    tripod.properties(Young_modulus="200 GPa")
    tripod.boundary_conditions("feet", fixed=True)
    tripod.loads(
        point_loads=[{"point": ["0 m", "0 m", f"{H} m"], "force": ["0 N", "0 N", f"{-P} N"]}]
    )
    tripod.postprocessors("support", flow="traction_z", boundary="feet")
    solution = tripod.solve(report="none")
    directions = numpy.array(
        [(foot - points[0]) / numpy.linalg.norm(foot - points[0]) for foot in points[1:]]
    )
    tension = numpy.linalg.solve(directions.T, [0.0, 0.0, P])
    lengths = numpy.linalg.norm(points[1:] - points[0], axis=1)
    apex = numpy.flatnonzero(
        numpy.linalg.norm(solution.coordinates("displacement") - points[0], axis=1) < 1e-12
    )
    moved = solution.field("displacement")[apex[0]]
    assert -directions @ moved == pytest.approx(tension * lengths / ea, rel=1e-10)
    assert all(t < 0.0 for t in tension)
    assert solution.postprocessor("support")[-1] == pytest.approx(P, rel=1e-9)


def test_a_point_heat_source_heats():
    """test_signs, in three dimensions: 2 W into the middle of a bar held at 0 K at its two ends.
    The temperature is positive, and the 2 W leave through the two ends."""
    bar = dualmesh.Problem({"mesh": {"box": {"size": ["1 m"] * 3, "cells": [4, 4, 4]}}})
    bar.physics("heat_conduction")
    bar.properties(thermal_conductivity="1 W/(m*K)")
    bar.boundary_conditions("left", temperature="0 K")
    bar.boundary_conditions("right", temperature="0 K")
    bar.loads(point_loads=[{"point": ["0.5 m"] * 3, "heat_flow": "2 W"}])
    bar.postprocessors("coldest", minimum="temperature")
    bar.postprocessors("out_left", flow="heat_flux", boundary="left")
    bar.postprocessors("out_right", flow="heat_flux", boundary="right")
    solution = bar.solve(report="none")
    assert solution.postprocessor("coldest")[-1] >= -1e-12
    out = solution.postprocessor("out_left")[-1] + solution.postprocessor("out_right")[-1]
    assert out == pytest.approx(2.0, rel=1e-10)


def cantilever(**load):
    """A Timoshenko beam of length 2 m in the displacement form, clamped at x = 0, loaded at x = L."""
    beam = dualmesh.Problem({"mesh": {"segment": {"length": "2 m", "cells": 10}}})
    beam.physics(
        "solid_mechanics",
        formulation="beam",
        theory="Timoshenko",
        beam_formulation="displacement",
        cross_section={"width": "0.1 m", "height": "0.2 m"},
    )
    beam.properties(Young_modulus="200 GPa", Poisson_ratio=0.3)
    beam.boundary_conditions("left", fixed=True)
    beam.loads(point_loads=[{"point": ["2 m"], **load}])
    return beam


def test_an_end_moment_bends_a_beam_as_the_closed_form():
    """A couple M about +y at the end of a cantilever: the section rotation grows as M x / (E I),
    and the end moves by -M L^2 / (2 E I), down for a couple that turns z towards x, exactly at
    the nodes, since the bending is pure and the shear strain of the cells is zero."""
    M, L, EI = 1e4, 2.0, 200e9 * 0.1 * 0.2**3 / 12
    beam = cantilever(moment_y=f"{M} N*m")
    beam.postprocessors("end", value="displacement_z", point=["2 m"])
    beam.postprocessors("turn", value="section_rotation_x", point=["2 m"])
    solution = beam.solve(report="none")
    assert solution.postprocessor("end")[-1] == pytest.approx(-M * L**2 / (2 * EI), rel=1e-9)
    assert solution.postprocessor("turn")[-1] == pytest.approx(M * L / EI, rel=1e-9)


# Refusals


def refused(build, match):
    with pytest.raises(InputError, match=match):
        build()


def test_point_loads_that_do_not_apply_are_refused():
    heat = {"heat_flow": "2 W"}
    box = {"box": {"size": ["1 m"] * 3, "cells": [2, 2, 2]}}

    def case(entry, physics="heat_conduction", mesh=None, **options):
        body = dualmesh.Problem({"mesh": mesh or box})
        body.physics(physics, **options)
        body.properties(
            **(
                {"thermal_conductivity": "1 W/(m*K)"}
                if physics == "heat_conduction"
                else {"Young_modulus": "1 GPa", "Poisson_ratio": 0.3}
            )
        )
        body.loads(point_loads=[entry])
        return body.solve(report="none")

    refused(
        lambda: case({"point": ["2 m", "0 m", "0 m"], **heat}),
        r"point_loads\[0\]\.point: the point \[2\.0, 0\.0, 0\.0\] m lies outside the mesh",
    )
    refused(
        lambda: case({"point": ["0.3 m", "0 m", "0 m"], **heat}),
        r"point_loads\[0\]\.point: a point load acts at a node",
    )
    refused(
        lambda: case({"point": ["0 m"] * 3, "force": ["1 N"] * 3}),
        r"point_loads\[0\]\.force: force is a concentrated force at a point, which solid_mechanics balances",
    )
    refused(
        lambda: case({"point": ["0 m"] * 3, "heat_flow": "2 J"}), r"point_loads\[0\]\.heat_flow"
    )
    refused(
        lambda: case({"point": ["0 m"] * 3, "heat_flux": "2 W/m^2"}),
        r"'heat_flux' is not a load at a point",
    )
    refused(
        lambda: case({"point": ["0 m"] * 3}), r"point_loads\[0\]: a point load needs a quantity"
    )
    refused(
        lambda: case({"point": ["0 m"] * 3, "heat_flow": "temperature*[1 W/K]"}),
        r"formula reads temperature",
    )
    square = {"rectangle": {"size": ["1 m", "1 m"], "cells": [2, 2]}}
    refused(
        lambda: case({"point": ["0 m", "0 m"], **heat}, mesh=square),
        r"heat_flow\: heat_conduction on a plane mesh holds one unit of depth",
    )
    refused(
        lambda: case(
            {"point": ["0 m", "0 m"], "force": ["1 N", "0 N"]},
            "solid_mechanics",
            square,
            formulation="plane_strain",
        ),
        r"force: a point of a plane body is a line through its thickness",
    )
    refused(
        lambda: case({"point": ["0 m"] * 3, "moment_y": "1 N*m"}, "solid_mechanics"),
        r"moment_y: a moment at a point acts on the section rotation of a beam",
    )
    refused(
        lambda: case({"point": ["0 m"] * 3, "moment": ["1 N*m"] * 3}, "solid_mechanics"),
        r"moment: a moment acts about the axes",
    )
    refused(
        lambda: case({"point": ["0 m"] * 3, "force": ["1 N"] * 2}, "solid_mechanics"),
        r"force takes a list of one value per component of the displacement, 3 values",
    )
    refused(lambda: cantilever(moment_x="1 N*m").solve(report="none"), r"give moment_y")
    beam = dualmesh.Problem({"mesh": {"segment": {"length": "2 m", "cells": 4}}})
    beam.physics(
        "solid_mechanics", formulation="beam", cross_section={"width": "0.1 m", "height": "0.1 m"}
    )
    beam.properties(Young_modulus="200 GPa", Poisson_ratio=0.3)
    beam.boundary_conditions("left", fixed=True)
    beam.loads(point_loads=[{"point": ["2 m"], "moment_y": "1 N*m"}])
    refused(
        lambda: beam.solve(report="none"), r"Timoshenko theory with beam_formulation: displacement"
    )


def test_interfaces_that_do_not_apply_are_refused():
    square = {"rectangle": {"size": ["1 m", "1 m"], "cells": [2, 2]}}

    def case(name="sides", physics="heat_conduction", **entry):
        body = dualmesh.Problem({"mesh": square})
        body.physics(
            physics, **({"formulation": "plane_strain"} if physics == "solid_mechanics" else {})
        )
        body.interfaces(name, **entry)

    sides = {"primary": "left", "secondary": "right"}
    refused(
        lambda: case(periodic={}, primary="left"),
        r"interfaces\.sides: the key 'secondary' is missing",
    )
    refused(
        lambda: case(periodic={}, contact={}, **sides), r"interfaces\.sides: expects exactly one of"
    )
    refused(lambda: case(periodc={}, **sides), r"unknown key 'periodc'\. Did you mean 'periodic'\?")
    refused(
        lambda: case(periodic={}, primary="left", secondary="left"),
        r"secondary: an interface joins two different",
    )
    refused(
        lambda: case(periodic={}, primary="lft", secondary="right"), r"primary: unknown value 'lft'"
    )
    refused(
        lambda: case(contact={"friction_coefficient": 0}, **sides),
        r"contact: a contact acts on solid_mechanics",
    )
    refused(
        lambda: case(physics="solid_mechanics", contact={}, **sides),
        r"contact: a contact needs its friction_coefficient",
    )
    refused(
        lambda: case(
            physics="solid_mechanics", gap_heat_transfer={"gap_conductance": "1 W/(m^2*K)"}, **sides
        ),
        r"acts on heat_conduction",
    )
    refused(
        lambda: case(gap_heat_transfer={"primary_emissivity": 0.5}, **sides),
        r"takes primary_emissivity and secondary_emissivity together",
    )
    refused(lambda: case(gap_heat_transfer={}, **sides), r"a gap transfers heat")
    refused(
        lambda: case(
            gap_heat_transfer={"primary_emissivity": 1.5, "secondary_emissivity": 0.5}, **sides
        ),
        r"primary_emissivity: expects a number",
    )
    refused(
        lambda: case(gap_heat_transfer={"gap_conductance": "1 W/m^2"}, **sides), r"gap_conductance"
    )
    refused(
        lambda: case(
            physics="solid_mechanics", cohesive_zone={"cohesive_strength": "20 MPa"}, **sides
        ),
        r"cohesive_zone: the key 'fracture_energy' is missing",
    )
    refused(
        lambda: case(
            physics="solid_mechanics",
            cohesive_zone={"cohesive_strength": "20 J/m^2", "fracture_energy": "1 J/m^2"},
            **sides,
        ),
        r"cohesive_strength",
    )
    refused(
        lambda: case(physics="solid_mechanics", contact={"friction_coefficient": -0.1}, **sides),
        r"friction_coefficient: expects a number",
    )
    cube = dualmesh.Problem({"mesh": {"box": {"size": ["1 m"] * 3, "cells": [1, 1, 1]}}})
    cube.physics("solid_mechanics")
    refused(
        lambda: cube.interfaces(
            "joint", contact={"friction_coefficient": 0}, primary="left", secondary="right"
        ),
        r"interfaces\.joint\.contact: a contact acts between two surfaces of a two-dimensional",
    )
    beam = dualmesh.Problem({"mesh": {"segment": {"length": "1 m", "cells": 2}}})
    beam.physics("solid_mechanics", formulation="beam")
    refused(
        lambda: beam.interfaces(
            "joint", contact={"friction_coefficient": 0}, primary="left", secondary="right"
        ),
        r"contact acts between continua, and the solid has formulation beam",
    )


def test_conditions_about_an_axis_that_do_not_apply_are_refused():
    square = {"rectangle": {"size": ["1 m", "1 m"], "cells": [2, 2]}}
    box = {"box": {"size": ["1 m"] * 3, "cells": [1, 1, 1]}}

    def case(mesh=square, **conditions):
        body = dualmesh.Problem({"mesh": mesh})
        body.physics(
            "solid_mechanics", **({"formulation": "plane_strain"} if mesh is square else {})
        )
        body.properties(Young_modulus="1 GPa", Poisson_ratio=0.3)
        body.boundary_conditions("left", **conditions)
        return body

    refused(lambda: case(center=["0 m", "0 m"]), r"left\.center: the center places the axis")
    refused(lambda: case(angle="0.1 rad"), r"left: the angle turns about an axis through a point")
    refused(
        lambda: case(angle="0.1 rad", center=["0 m", "0 m"], axis=[0, 0, 1]),
        r"left\.axis: a plane problem turns about z",
    )
    refused(
        lambda: case(angle="0.1 rad", torque="1 N*m", center=["0 m", "0 m"]),
        r"left\.torque: a boundary takes an angle",
    )
    refused(
        lambda: case(box, torque="1 N*m", center=["0 m"] * 3),
        r"left: in three dimensions the torque needs axis",
    )
    refused(
        lambda: case(box, torque="1 N*m", center=["0 m"] * 3, axis=[0, 0, 0]),
        r"left\.axis: the axis is a direction",
    )
    refused(lambda: case(torque="1 N", center=["0 m", "0 m"]), r"left\.torque")
    tube = dualmesh.Problem(
        {
            "mesh": {
                "rectangle": {"size": ["1 m", "1 m"], "cells": [2, 2]},
                "coordinate_system": "axisymmetric",
            }
        }
    )
    tube.physics("solid_mechanics")
    tube.properties(Young_modulus="1 GPa", Poisson_ratio=0.3)
    tube.boundary_conditions("top", torque="1 N*m", center=["0 m", "0 m"])
    refused(
        lambda: tube.solve(report="none"),
        r"top\.torque: the torque turns a boundary about an axis, which is available in plane_strain",
    )
    heat = dualmesh.Problem({"mesh": square})
    heat.physics("heat_conduction")
    heat.properties(thermal_conductivity="1 W/(m*K)")
    heat.boundary_conditions("left", normal_displacement="0 m")
    refused(
        lambda: heat.solve(report="none"),
        r"left\.normal_displacement: the normal displacement acts on solid_mechanics",
    )


# Files


@pytest.mark.parametrize("suffix", ["yaml", "toml"])
def test_interfaces_and_point_loads_survive_a_file(tmp_path, suffix):
    """A tree with every kind of interface and a point load is the same tree after a YAML or a
    TOML file."""
    body = dualmesh.Problem({"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [2, 2]}}})
    body.physics("heat_conduction")
    body.physics("solid_mechanics", formulation="plane_strain", thickness="1 m")
    body.interfaces("ends", periodic={}, primary="bottom", secondary="top")
    body.interfaces(
        "gap",
        gap_heat_transfer={"gap_conductance": "5 kW/(m^2*K)"},
        primary="left",
        secondary="right",
    )
    body.interfaces(
        "joint", contact={"friction_coefficient": 0.3}, primary="right", secondary="left"
    )
    body.loads(point_loads=[{"point": ["0 m", "0 m"], "force": ["1 N", "0 N"]}])
    path = tmp_path / f"case.{suffix}"
    getattr(body, f"to_{suffix.upper()}")(str(path))
    assert dualmesh.Problem(str(path)).to_tree() == body.to_tree()
