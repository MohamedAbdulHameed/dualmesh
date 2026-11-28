# SPDX-License-Identifier: LGPL-2.1-or-later
"""The solid mechanics of the input tree that no file of its physics covers: J2 plasticity with
back stresses and finite-strain plasticity, creep with and without the temperature, a beam by
its section stiffnesses, the foundations and the loads of a beam and a plate, the inertia of a
transient solid, and the options, loads and material laws that a formulation does not take,
each refused at its key. The files of the physics hold the other solid tests of the tree."""

from __future__ import annotations

import dualmesh
import numpy
import pytest
from dualmesh._core import InputError

E, nu, size = 200e9, 0.3, 1e-3
far = size * (1 - 1e-9)
box = {"box": {"size": [f"{size} m"] * 3, "cells": [1, 1, 1]}}


def rollers(body):
    """Rollers on the three faces of the cube at the origin."""
    body.boundary_conditions("left", displacement_x="0 m")
    body.boundary_conditions("bottom", displacement_y="0 m")
    body.boundary_conditions("back", displacement_z="0 m")


def uniaxial_cube(stress, axis="z", **properties):
    """The cube of side 1 mm of test_plasticity and test_anisotropy, on rollers, pulled by
    `stress` on the face normal to `axis`, with the strains along x, y and z sampled 1e-9 inside
    the far faces."""
    body = dualmesh.Problem({"mesh": box})
    body.physics("solid_mechanics")
    body.properties(**properties)
    rollers(body)
    face = {"x": "right", "y": "top", "z": "front"}[axis]
    traction = ["0 Pa"] * 3
    traction["xyz".index(axis)] = stress
    body.boundary_conditions(face, traction=traction)
    middle = f"{size / 2} m"
    body.postprocessors("strain_x", value="displacement_x", point=[f"{far} m", middle, middle])
    body.postprocessors("strain_y", value="displacement_y", point=[middle, f"{far} m", middle])
    body.postprocessors("strain_z", value="displacement_z", point=[middle, middle, f"{far} m"])
    return body


def strains(solution):
    return numpy.array([solution.postprocessor(f"strain_{c}")[-1] for c in "xyz"]) / size


# J2 plasticity


def test_Prager_kinematic_hardening_is_linear_hardening_in_tension():
    """test_plasticity: a back stress of modulus C hardens a monotonic uniaxial load as
    sigma_y + C p, so 300 MPa on sigma_y = 250 MPa and C = 1 GPa gives p = 0.05."""
    body = uniaxial_cube(
        "300 MPa",
        Young_modulus="200 GPa",
        Poisson_ratio=nu,
        yield_stress="250 MPa",
        kinematic_hardening_moduli=["1 GPa"],
    )
    assert strains(body.solve(report="none"))[2] == pytest.approx(300e6 / E + 0.05, rel=1e-8)


def test_the_back_stress_of_simple_shear_is_its_closed_form():
    """test_plasticity, Armstrong-Frederick: simple shear gamma = 1e-2 on sigma_0 = 250 MPa with
    a back stress of C = 20 GPa and the dynamic recovery r = 100, so that p solves
    sqrt(3) mu gamma - 3 mu p - C p / (1 + r p) = sigma_0 and tau = mu (gamma - sqrt(3) p)."""
    from scipy.optimize import brentq

    C, recovery, shear = 20e9, 100.0, 1e-2
    mu = E / (2 * (1 + nu))
    body = dualmesh.Problem({"mesh": box})
    body.physics("solid_mechanics")
    body.properties(
        Young_modulus="200 GPa",
        Poisson_ratio=nu,
        yield_stress="250 MPa",
        kinematic_hardening_moduli=["20 GPa"],
        dynamic_recovery=[recovery],
    )
    for side in ("left", "right", "bottom", "top", "back", "front"):
        body.boundary_conditions(
            side, displacement_x=f"{shear!r}*y", displacement_y="0 m", displacement_z="0 m"
        )
    middle = f"{size / 2} m"
    body.postprocessors("tau", value="stress_xy", point=[middle] * 3)

    def yield_function(p):
        return numpy.sqrt(3) * mu * shear - 3 * mu * p - C * p / (1 + recovery * p) - 250e6

    plastic = brentq(yield_function, 0.0, 1.0, xtol=1e-16, rtol=1e-15)
    tau = mu * (shear - numpy.sqrt(3) * plastic)
    assert body.solve(report="none").postprocessor("tau")[-1] == pytest.approx(tau, rel=1e-8)


def test_finite_strain_plasticity_carries_the_nominal_force():
    """test_plasticity: at finite strain the plastic cube takes the rotated small-strain update,
    and the Cauchy stress on the deformed section carries the nominal force of 300 MPa, with no
    lateral stress."""
    body = uniaxial_cube(
        "300 MPa",
        Young_modulus="200 GPa",
        Poisson_ratio=nu,
        yield_stress="[250 MPa] + [1 GPa]*equivalent_plastic_strain",
    )
    body.physics("solid_mechanics", kinematics="finite")
    middle = f"{size / 2} m"
    for component in ("xx", "yy", "zz"):
        body.postprocessors(f"stress_{component}", value=f"stress_{component}", point=[middle] * 3)
    body.solver(relative_tolerance=1e-14)
    solution = body.solve(report="none")
    stress = [solution.postprocessor(f"stress_{c}")[-1] for c in ("xx", "yy", "zz")]
    stretch = 1 + strains(solution)
    assert abs(stress[0]) < 1e-6 * stress[2] and abs(stress[1]) < 1e-6 * stress[2]
    assert stress[2] * stretch[0] * stretch[1] == pytest.approx(300e6, rel=1e-10)


# Creep


def test_plasticity_and_creep_act_together():
    """test_plasticity: under a constant 300 MPa at 700 K, sigma_y = 250 MPa + 1 GPa p yields
    p = 0.05 at once, and creep at A sigma^n adds A sigma^n t over 1e6 s."""
    A, n = 1e-34, 3
    body = uniaxial_cube(
        "300 MPa",
        Young_modulus="200 GPa",
        Poisson_ratio=nu,
        yield_stress="[250 MPa] + [1 GPa]*equivalent_plastic_strain",
        creep_rate=f"[{A!r} 1/s]*(von_Mises_stress/[1 Pa])^{n}",
        thermal_conductivity="1 W/(m*K)",
        density="7850 kg/m^3",
        specific_heat_capacity="490 J/(kg*K)",
    )
    body.physics("solid_mechanics", inertia="neglected")
    body.physics("heat_conduction")
    for side in ("left", "right", "bottom", "top", "back", "front"):
        body.boundary_conditions(side, temperature="700 K")
    body.initial_conditions(temperature="700 K")
    body.time(end_time="1e6 s", time_step="2.5e5 s", step_control={"by": "fixed"})
    expected = 300e6 / E + 0.05 + A * 300e6**n * 1e6
    assert strains(body.solve(report="none"))[2] == pytest.approx(expected, rel=1e-8)


# Beams

beam_width, beam_height = 0.1, 0.2


@pytest.mark.parametrize(
    "theory, form, expected",
    [
        ("Timoshenko", "displacement", 0.2743),
        ("Euler-Bernoulli", None, 0.2743),
        ("Timoshenko", None, 0.2743),
    ],
)
def test_a_von_Karman_beam_of_section_stiffnesses_has_the_deflection_of_table_7_6_1(
    theory, form, expected
):
    """test_beams, Table 7.6.1 of Reddy at q0 = 10: half of a pinned beam of L = 100 on 16
    cells, given by the stiffnesses of its section, with a plane of symmetry at mid-span. The
    normalized deflection is w(L/2) (D - B^2/A) / L^4 x 10."""
    from test_beams import length, stiffness

    s = stiffness(0.0)
    options = {"formulation": "beam", "theory": theory, "kinematics": "von_Karman"}
    if form is not None:
        options["beam_formulation"] = form
    beam = dualmesh.Problem({"mesh": {"segment": {"length": f"{length / 2} m", "cells": 16}}})
    beam.physics("solid_mechanics", **options)
    section = {
        "axial_stiffness": s.extensional,
        "coupling_stiffness": s.coupling,
        "bending_stiffness": s.bending,
    }
    if theory == "Timoshenko":
        section["shear_stiffness"] = s.shear
    beam.properties(**section)
    beam.loads(line_load="10 N/m")
    beam.boundary_conditions("left", displacement_x="0 m", displacement_z="0 m")
    beam.boundary_conditions("right", "symmetry")
    beam.postprocessors("middle", value="displacement_z", point=[f"{length / 2} m"])
    deflection = beam.solve(report="none").postprocessor("middle")[-1]
    reduced = s.bending - s.coupling**2 / s.extensional
    assert deflection * reduced / length**4 * 10 == pytest.approx(expected, abs=1.1e-4)


def test_a_free_beam_on_a_foundation_settles_and_stretches_as_the_closed_forms():
    """A free beam on a Winkler foundation of k = 1e7 N/m^2 under the line load q settles by
    w = q / k without bending, and the axial line load p on the beam held at x = 0 stretches it
    as u(x) = p (2 L x - x^2) / (2 E A), exact at the nodes."""
    q, p, k, L = 1.0e4, 2.0e5, 1.0e7, 2.0
    beam = dualmesh.Problem({"mesh": {"segment": {"length": f"{L} m", "cells": 8}}})
    beam.physics(
        "solid_mechanics",
        formulation="beam",
        cross_section={"width": f"{beam_width} m", "height": f"{beam_height} m"},
    )
    beam.properties(Young_modulus="200 GPa", Poisson_ratio=nu, foundation_stiffness=f"{k} N/m^2")
    beam.loads(line_load=f"{q} N/m", axial_line_load=f"{p} N/m")
    beam.boundary_conditions("left", displacement_x="0 m")
    beam.postprocessors("settlement", value="displacement_z", point=[f"{L / 4} m"])
    beam.postprocessors("stretch", value="displacement_x", point=[f"{L} m"])
    solution = beam.solve(report="none")
    assert solution.postprocessor("settlement")[-1] == pytest.approx(q / k, rel=1e-9)
    assert solution.postprocessor("stretch")[-1] == pytest.approx(
        p * L**2 / (2 * E * beam_width * beam_height), rel=1e-9
    )


# Plates


def test_a_free_plate_on_a_foundation_settles_and_stretches_as_the_closed_forms():
    """A free plate of thickness h with nu = 0 on a Winkler foundation of k = 1e7 N/m^3 under the
    surface load q settles by w = q / k without bending, and the in-plane load f_x on the plate
    held at x = 0 stretches it as u(x) = f_x (2 L x - x^2) / (2 E h), exact at the nodes."""
    q, f, k, L, h = 1.0e3, 1.0e5, 1.0e7, 1.0, 0.01
    plate = dualmesh.Problem(
        {"mesh": {"rectangle": {"size": [f"{L} m", "0.25 m"], "cells": [8, 2]}}}
    )
    plate.physics("solid_mechanics", formulation="plate", thickness=f"{h} m")
    plate.properties(Young_modulus="200 GPa", Poisson_ratio=0, foundation_modulus=f"{k} N/m^3")
    plate.loads(surface_load=f"{q} N/m^2", in_plane_load=[f"{f} N/m^2", "0 N/m^2"])
    plate.boundary_conditions("left", displacement_x="0 m")
    plate.boundary_conditions("bottom", displacement_y="0 m")
    plate.postprocessors("settlement", value="displacement_z", point=["0.5 m", "0.125 m"])
    plate.postprocessors("stretch", value="displacement_x", point=[f"{L} m", "0.125 m"])
    solution = plate.solve(report="none")
    assert solution.postprocessor("settlement")[-1] == pytest.approx(q / k, rel=1e-9)
    assert solution.postprocessor("stretch")[-1] == pytest.approx(f * L**2 / (2 * E * h), rel=1e-9)


# Refusals


def test_an_option_or_a_load_that_the_formulation_does_not_take_is_refused_at_its_key():
    segment = {"segment": {"length": "1 m", "cells": 4}}
    beam = dualmesh.Problem({"mesh": segment})
    beam.physics("solid_mechanics", formulation="beam")
    with pytest.raises(InputError, match=r"^loads\.surface_load: .*line_load and axial_line_load"):
        beam.loads(surface_load="1 kPa")
    with pytest.raises(InputError, match=r"^physics\.solid_mechanics\.theory: .*Euler-Bernoulli"):
        beam.physics("solid_mechanics", formulation="beam", theory="classical")
    with pytest.raises(InputError, match=r"^physics\.solid_mechanics\.beam_formulation: "):
        beam.physics(
            "solid_mechanics",
            formulation="beam",
            theory="Euler-Bernoulli",
            beam_formulation="displacement",
        )
    # A beam without a theory is a Timoshenko beam, whose section of an area needs its shear
    # correction factor.
    with pytest.raises(InputError, match=r"^physics\.solid_mechanics\.cross_section: .*Timoshenko"):
        beam.physics(
            "solid_mechanics",
            formulation="beam",
            cross_section={"area": "1 cm^2", "second_moment_of_area": "1 cm^4"},
        )
    with pytest.raises(InputError, match=r"^physics\.solid_mechanics\.cross_section: "):
        beam.physics(
            "solid_mechanics",
            formulation="beam",
            theory="Timoshenko",
            cross_section={"area": "1 cm^2", "second_moment_of_area": "1 cm^4"},
        )
    with pytest.raises(InputError, match=r"^boundary_conditions\.left\.fixed: "):
        beam.boundary_conditions("left", fixed="yes")
    plate = dualmesh.Problem({"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [2, 2]}}})
    with pytest.raises(InputError, match=r"^physics\.solid_mechanics\.kinematics: .*von_Karman"):
        plate.physics("solid_mechanics", formulation="plane_stress", kinematics="von_Karman")
    with pytest.raises(InputError, match=r"^physics\.solid_mechanics\.thickness: "):
        plate.physics("solid_mechanics", formulation="generalized_plane_strain", thickness="1 mm")
    with pytest.raises(InputError, match=r"^physics\.solid_mechanics\.cross_section: "):
        plate.physics("solid_mechanics", formulation="plate", cross_section={"area": "1 m^2"})
    plate.physics("solid_mechanics", formulation="plate", thickness="1 cm")
    with pytest.raises(InputError, match=r"^loads\.in_plane_load: .*\[f_x, f_y\]"):
        plate.loads(in_plane_load="1 kPa")
    with pytest.raises(InputError, match=r"^properties\.Hill_coefficients: .*six constants"):
        plate.properties(Hill_coefficients=[1, 1, 1])
    with pytest.raises(InputError, match=r"^properties\.Young_modulus: .*three constants"):
        plate.properties(Young_modulus=["1 GPa", "2 GPa"])


def plane_body(**properties):
    """A plane strain square, fixed on its left side, with the given properties beside its
    moduli."""
    body = dualmesh.Problem({"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [2, 2]}}})
    body.physics("solid_mechanics", formulation="plane_strain")
    body.properties(Young_modulus="200 GPa", Poisson_ratio=nu, **properties)
    body.boundary_conditions("left", fixed=True)
    return body


@pytest.mark.parametrize(
    "properties, key",
    [
        ({"Hill_coefficients": [0.5, 0.5, 0.5, 1.5, 1.5, 1.5]}, "properties.Hill_coefficients"),
        ({"kinematic_hardening_moduli": ["1 GPa"]}, "properties.kinematic_hardening_moduli"),
        ({"fracture_energy": "1 J/m^2"}, "properties"),
        (
            {"creep_rate": "[1e-20 1/s]*von_Mises_stress/[1 Pa]*temperature/[1 K]"},
            "properties.creep_rate",
        ),
        ({"shear_modulus": ["1 GPa", "1 GPa", "1 GPa"]}, "properties.shear_modulus"),
        ({"viscous_shear_moduli": ["1 GPa"]}, "properties"),
    ],
)
def test_a_material_law_without_its_companion_is_refused_at_its_key(properties, key):
    """Hill's coefficients without a yield stress or a creep rate, a back stress without a yield
    stress, a fracture energy without its length, a creep rate of the temperature without its
    field, shear
    moduli of an isotropic material and a viscous modulus without its time."""
    with pytest.raises(InputError, match="^" + key.replace(".", r"\.") + ": "):
        plane_body(**properties).solve(report="none")


def test_a_strain_energy_of_a_plastic_solid_and_loads_without_a_solid_are_refused():
    body = plane_body(yield_stress="250 MPa")
    with pytest.raises(InputError, match=r"^physics\.solid_mechanics\.strain_energy: "):
        body.physics(
            "solid_mechanics",
            formulation="plane_strain",
            kinematics="finite",
            strain_energy="neo-Hookean",
        )
    heated = dualmesh.Problem({"mesh": {"segment": {"length": "1 m", "cells": 2}}})
    heated.physics("heat_conduction")
    with pytest.raises(InputError, match=r"^loads: .*solid_mechanics"):
        heated.loads(line_load="1 N/m")


def test_a_transient_solid_takes_its_inertia_unless_it_neglects_it():
    """A transient solid has inertia by default, so it needs its density. A quasi-static run
    neglects the inertia, which a problem without the time section has no use for."""
    body = uniaxial_cube("300 MPa", Young_modulus="200 GPa", Poisson_ratio=nu)
    body.time(end_time="1 s", time_step="1 s", step_control={"by": "fixed"})
    with pytest.raises(InputError, match=r"^properties: solid_mechanics needs .*density"):
        body.solve(report="none")
    body.physics("solid_mechanics", inertia="neglected")
    assert strains(body.solve(report="none"))[2] == pytest.approx(300e6 / E, rel=1e-8)
    static = uniaxial_cube("300 MPa", Young_modulus="200 GPa", Poisson_ratio=nu)
    static.physics("solid_mechanics", inertia="neglected")
    with pytest.raises(InputError, match=r"^physics\.solid_mechanics\.inertia: .*no time section"):
        static.solve(report="none")


def test_creep_of_a_rate_free_of_temperature_needs_no_heat_conduction():
    """Under a constant 300 MPa, Norton creep at A sigma^n adds A sigma^n t to the elastic strain,
    and a rate that does not read the temperature needs no temperature field."""
    A, n = 1e-34, 3
    body = uniaxial_cube(
        "300 MPa",
        Young_modulus="200 GPa",
        Poisson_ratio=nu,
        creep_rate=f"[{A!r} 1/s]*(von_Mises_stress/[1 Pa])^{n}",
    )
    body.physics("solid_mechanics", inertia="neglected")
    body.time(end_time="1e6 s", time_step="2.5e5 s", step_control={"by": "fixed"})
    expected = 300e6 / E + A * 300e6**n * 1e6
    assert strains(body.solve(report="none"))[2] == pytest.approx(expected, rel=1e-8)


def test_a_strain_energy_is_checked_where_it_is_given():
    """A misspelled hyperelastic law is refused at its key with the closest name, and a formula
    that does not parse is refused at its key when the problem is solved."""
    block = dualmesh.Problem({"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [2, 2]}}})
    with pytest.raises(
        InputError, match=r"^physics\.solid_mechanics\.strain_energy: .*'neo-Hookean'"
    ):
        block.physics(
            "solid_mechanics",
            formulation="plane_strain",
            kinematics="finite",
            strain_energy="neo-Hokean",
        )
    block.physics(
        "solid_mechanics",
        formulation="plane_strain",
        kinematics="finite",
        strain_energy="shear_modulus/2*(I_C - 3) +",
    )
    block.properties(Young_modulus="1 MPa", Poisson_ratio=0.3)
    block.boundary_conditions("left", displacement=["0 m", "0 m"])
    with pytest.raises(InputError, match=r"^physics\.solid_mechanics\.strain_energy"):
        block.solve(report="none")


def test_the_hoop_stress_of_a_thick_cylinder_is_that_of_Lame():
    """A thick cylinder of radii a = 1 m and b = 2 m under the inner pressure p = 1 MPa, held at
    its two ends along the axis: its stresses are those of Lame, the hoop stress
    p a^2 / (b^2 - a^2) (1 + b^2 / r^2) and the radial stress -p a^2 / (b^2 - a^2) (b^2 / r^2 - 1),
    which stress_thetatheta and stress_rr give at the centre of a cell."""
    a, b, p = 1.0, 2.0, 1e6
    cylinder = dualmesh.Problem(
        {
            "mesh": {
                "rectangle": {"origin": ["1 m", "0 m"], "size": ["1 m", "0.1 m"], "cells": [40, 1]},
                "coordinate_system": "axisymmetric",
            }
        }
    )
    cylinder.physics("solid_mechanics")
    cylinder.properties(Young_modulus="200 GPa", Poisson_ratio=0.3)
    cylinder.boundary_conditions("bottom", displacement_z="0 m")
    cylinder.boundary_conditions("top", displacement_z="0 m")
    cylinder.boundary_conditions("left", surface_pressure="1 MPa")
    r = 1.5125
    cylinder.postprocessors("hoop", value="stress_thetatheta", point=[f"{r} m", "0.05 m"])
    cylinder.postprocessors("radial", value="stress_rr", point=[f"{r} m", "0.05 m"])
    solution = cylinder.solve(report="none")
    share = p * a**2 / (b**2 - a**2)
    assert solution.postprocessor("hoop")[-1] == pytest.approx(share * (1 + b**2 / r**2), rel=2e-4)
    assert solution.postprocessor("radial")[-1] == pytest.approx(
        -share * (b**2 / r**2 - 1), rel=2e-4
    )
    with pytest.raises(InputError, match="displacement has the shape vector"):
        cylinder.postprocessors("twist", value="displacement_thetatheta", point=["1.5 m", "0 m"])
