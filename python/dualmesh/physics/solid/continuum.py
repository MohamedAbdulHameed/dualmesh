# SPDX-License-Identifier: LGPL-2.1-or-later
"""The continuum formulations of a solid: the material law with creep, plasticity and
viscoelasticity, the stress and its divergence, the axial strain of generalized plane strain,
phase-field fracture, the crack-tip integrals and the terms of a manufactured solution."""

from __future__ import annotations

import re

from ... import units
from ...model import graph
from ...model.sympy_form import coordinate_symbols, sympy_expression, sympy_gradient
from ...parameters import InputError
from ..base import label
from ..formulas import constant_symbols, model_unit
from . import anisotropy
from .structures import STRUCTURAL

#: The named hyperelastic laws of strain_energy, each at finite strain.
HYPERELASTIC = ("neo-Hookean", "Saint_Venant_Kirchhoff")


#: The formula of each material law, its SI unit, and the names that it reads beside the fields
#: (the temperature), the time t and its constants, with the SI unit of each.
MATERIAL_LAW_FORMULAS = {
    "creep": (
        "creep_rate",
        "1/s",
        {"von_Mises_stress": "Pa", "equivalent_creep_strain": "1", "grain_size": "m"},
    ),
    "plasticity": ("yield_stress", "Pa", {}),
}
#: The keys of each material law: those it needs, and all it takes.
MATERIAL_LAW_KEYS = {
    "creep": ({"creep_rate"}, {"creep_rate", "constants", "grain_size", "Hill_coefficients"}),
    "plasticity": (
        {"yield_stress"},
        {
            "yield_stress",
            "kinematic_hardening_moduli",
            "dynamic_recovery",
            "constants",
            "Hill_coefficients",
        },
    ),
}
#: The branches of viscoelasticity: the moduli and the relaxation times of each kind.
VISCOUS_BRANCHES = {
    "shear": ("viscous_shear_moduli", "viscous_shear_times"),
    "bulk": ("viscous_bulk_moduli", "viscous_bulk_times"),
}


def lower_material_law(law, name: str, context, where: str):
    """The creep or the plasticity ``law`` of a solid with its formula as the engine takes it.
    Its constants, a number (dimensionless) or a quantity with its unit each, are written into
    the formula, so the lowered law has none."""
    key, unit, names = MATERIAL_LAW_FORMULAS[name]
    if not isinstance(law, dict) or not isinstance(law.get(key), str):
        return law
    # A standard name carries its own unit, so only the other names declare one.
    standard = units.standard_names()
    symbols = {
        n: graph.field(n) if n in standard else graph.field(n, model_unit(u))
        for n, u in names.items()
    }
    symbols |= constant_symbols(law.get("constants"), f"{where}, {name}")
    lowered = dict(law)
    lowered[key] = context.lower(law[key], unit, where, f"{name} {key}", symbols)
    lowered["constants"] = {}
    return lowered


def check_material(solid) -> None:
    """The checks of the material law, creep, plasticity and the isotropic elastic constants."""
    if (
        solid.strain_energy is not None
        and solid.strain_energy not in HYPERELASTIC
        and not isinstance(solid.strain_energy, str)
    ):
        raise InputError(
            "solid_mechanics: strain_energy is neo-Hookean, Saint_Venant_Kirchhoff or an expression of the strain energy, a text."
        )
    for name, (needed, known) in MATERIAL_LAW_KEYS.items():
        spec = getattr(solid, name)
        if spec is None:
            continue
        unknown = sorted(set(spec) - known)
        missing = sorted(needed - set(spec))
        if unknown or missing:
            raise InputError(
                f"solid_mechanics: {name} takes {', '.join(sorted(known))}, with {', '.join(sorted(needed))} required."
            )
    plasticity = solid.plasticity or {}
    if "dynamic_recovery" in plasticity and "kinematic_hardening_moduli" not in plasticity:
        raise InputError(
            "solid_mechanics: dynamic_recovery belongs to the back stresses of kinematic_hardening_moduli (Pa), which the plasticity does not give."
        )
    if solid._hyperelastic and (solid.creep or solid.plasticity):
        raise InputError(
            "solid_mechanics: creep and plasticity act with linear elasticity, and a hyperelastic law has neither."
        )
    if solid.formulation in STRUCTURAL and (
        solid._hyperelastic
        or solid.creep
        or solid.plasticity
        or solid.viscoelasticity
        or solid._anisotropic
        or solid.orientation is not None
    ):
        raise InputError(
            f"solid_mechanics: the {solid.formulation} is linear elastic at small strain (with the kinematics von_Karman for moderate rotations); strain_energy, creep, plasticity and anisotropy act on the continua."
        )
    if isinstance(solid.Poisson_ratio, (int, float)) and not -1.0 < solid.Poisson_ratio < 0.5:
        raise InputError(
            f"solid_mechanics: Poisson's ratio must lie between -1 and 0.5, and {solid.Poisson_ratio} does not."
        )
    if isinstance(solid.Young_modulus, (int, float)) and solid.Young_modulus <= 0.0:
        raise InputError("solid_mechanics: Young's modulus must be positive.")


def _constants(solid, where: str) -> dict:
    """The one map of the named constants of the creep and the plasticity of a solid, in which a
    name that both laws use has one value."""
    constants: dict = {}
    for spec in (solid.creep, solid.plasticity):
        for name, value in ((spec or {}).get("constants") or {}).items():
            if name in constants and constants[name] != value:
                raise InputError(
                    f"{where}: the constant {name} has two values, {constants[name]!r} and {value!r}, and creep and plasticity take one value of each name."
                )
            constants[name] = value
    return constants


def material_parameters(solid) -> dict:
    """The parameters of the stress object for the material law, creep and plasticity."""
    where = label(solid.type_name, solid.name)
    parameters: dict = {}
    if solid.strain_energy is not None:
        parameters["strain_energy"] = solid.strain_energy
    rate = (solid.creep or {}).get("creep_rate")
    yield_stress = (solid.plasticity or {}).get("yield_stress")
    if yield_stress is not None and not isinstance(yield_stress, str):
        yield_stress = repr(float(yield_stress))
    uses_temperature = any(
        text is not None and re.search(r"(?<![A-Za-z0-9_])temperature(?![A-Za-z0-9_])", text)
        for text in (rate, yield_stress)
    )
    temperature = solid.temperature
    if temperature is None and "thermal_expansion" in solid._coupled:
        temperature = solid._coupled["thermal_expansion"]["temperature"]
    if uses_temperature and temperature is None:
        raise InputError(
            f"{where}: the creep rate or the yield stress reads the temperature: give temperature (a field or a number), or couple the solid to a heat_conduction by thermal_expansion."
        )
    if isinstance(temperature, (int, float)):
        # A fixed temperature is written into the expressions.
        value = f"({float(temperature)!r})"
        pattern = r"(?<![A-Za-z0-9_])temperature(?![A-Za-z0-9_])"
        rate = re.sub(pattern, value, rate) if rate else rate
        yield_stress = re.sub(pattern, value, yield_stress) if yield_stress else yield_stress
        temperature = None
    if solid.creep is not None or solid.plasticity is not None:
        parameters["constants"] = _constants(solid, where)
    if solid.creep is not None:
        parameters["creep_rate"] = rate
        if "grain_size" in solid.creep:
            parameters["grain_size"] = float(solid.creep["grain_size"])
    if solid.plasticity is not None:
        parameters["yield_stress"] = yield_stress
        if "kinematic_hardening_moduli" in solid.plasticity:

            def values(x):
                return [float(v) for v in (x if isinstance(x, (list, tuple)) else [x])]

            moduli = values(solid.plasticity["kinematic_hardening_moduli"])
            recovery = values(solid.plasticity.get("dynamic_recovery", [0.0] * len(moduli)))
            parameters.update(kinematic_hardening_moduli=moduli, dynamic_recovery=recovery)
    if solid.viscoelasticity is not None:
        known = {name for pair in VISCOUS_BRANCHES.values() for name in pair}
        unknown = sorted(set(solid.viscoelasticity) - known)
        if unknown:
            raise InputError(
                f"{where}: viscoelasticity takes {', '.join(sorted(known))}, not {', '.join(unknown)}."
            )
        for moduli_name, times_name in VISCOUS_BRANCHES.values():
            moduli = [float(m) for m in solid.viscoelasticity.get(moduli_name, [])]
            times = [float(t) for t in solid.viscoelasticity.get(times_name, [])]
            if len(moduli) != len(times):
                raise InputError(
                    f"{where}: each viscoelastic branch has a modulus (Pa) and a relaxation time (s), and {moduli_name} has {len(moduli)} values and {times_name} {len(times)}."
                )
            parameters[moduli_name] = moduli
            parameters[times_name] = times
    hills = [
        spec["Hill_coefficients"]
        for spec in (solid.creep, solid.plasticity)
        if spec and "Hill_coefficients" in spec
    ]
    if len(hills) == 2 and [float(v) for v in hills[0]] != [float(v) for v in hills[1]]:
        raise InputError(
            f"{where}: creep and plasticity take one Hill equivalent stress; give the same Hill_coefficients."
        )
    if hills:
        parameters["Hill_coefficients"] = [
            float(v) for v in anisotropy.hill_matrix(solid, hills[0]).ravel()
        ]
    if solid._anisotropic:
        parameters["elastic_stiffness"] = [
            float(v) for v in anisotropy.global_stiffness(solid).ravel()
        ]
    if temperature is not None:
        parameters["temperature"] = temperature
    return parameters


def build_axial_strain(solid, problem) -> None:
    """Generalized plane strain: strain_zz is one unknown of the section, whose equation is
    int sigma_zz dA = F, the axial force."""
    where = label(solid.type_name, solid.name)
    if solid.thickness is not None:
        raise InputError(
            f"{where}: generalized_plane_strain describes a long body by its section, with no thickness."
        )
    restrict = solid._restriction()
    problem.add_boundary_condition("uniform_field", variable="strain_zz")
    problem.add_kernel("out_of_plane_stress", variable="strain_zz", **restrict)
    force = solid.axial_force
    if force != 0.0:
        # The force acts on the section of this solid, which its blocks bound.
        area = problem.block_volume(restrict["block"]) if restrict else problem.domain_volume()
        value = f"({force})/{area!r}" if isinstance(force, str) else float(force) / area
        problem.add_kernel("body_force", variable="strain_zz", source=value, **restrict)


def build_continuum(solid, problem) -> None:
    """The stress object of the material law, the stress divergence and the body force of
    each displacement, the axial strain of generalized plane strain and the damage of
    phase-field fracture."""
    names = [v for v in solid.variable_names() if v.startswith("displacement_")]
    restrict = solid._restriction()
    expansion = solid._coupled.get("thermal_expansion")
    eigenstrains = []
    if expansion is not None:
        problem.add_property(
            "thermal_expansion_eigenstrain",
            property_name=solid._object_name("thermal_strain"),
            temperature=expansion["temperature"],
            linear_expansion_coefficient=expansion["linear_expansion_coefficient"],
            stress_free_temperature=expansion["stress_free_temperature"],
            **restrict,
        )
        eigenstrains.append(solid._object_name("thermal_strain"))
    # A modulus that is not given is read from the property of the same name.
    moduli = {
        k: getattr(solid, k)
        for k in ("Young_modulus", "Poisson_ratio")
        if getattr(solid, k) is not None and not solid._anisotropic
    }
    if solid._anisotropic and solid._finite:
        raise InputError(
            f"{label(solid.type_name, solid.name)}: an anisotropic material is available at small strain only."
        )
    if solid._finite and not solid._hyperelastic and solid.formulation == "plane_stress":
        raise InputError(
            f"{label(solid.type_name, solid.name)}: the kinematics finite with linear elasticity is available in plane_strain, axisymmetric and three_dimensional problems, not in plane_stress. A hyperelastic law (a strain_energy) takes plane_stress."
        )
    problem.add_property(
        "finite_strain_stress" if solid._finite else "small_strain_stress",
        displacement=names,
        formulation=solid.formulation,
        eigenstrain_names=eigenstrains,
        **moduli,
        **material_parameters(solid),
        **({"strain_zz": "strain_zz"} if solid.formulation == "generalized_plane_strain" else {}),
        **({"damage": "damage"} if solid.phase_field_fracture is not None else {}),
        **restrict,
    )
    if solid.formulation == "generalized_plane_strain":
        build_axial_strain(solid, problem)
    if solid.phase_field_fracture is not None:
        spec = solid.phase_field_fracture
        if set(spec) != {"fracture_energy", "phase_field_length"}:
            raise InputError(
                f"{label(solid.type_name, solid.name)}: phase_field_fracture takes fracture_energy (J/m^2) and phase_field_length (m)."
            )
        problem.add_kernel(
            "phase_field_damage",
            variable="damage",
            fracture_energy=float(spec["fracture_energy"]),
            phase_field_length=float(spec["phase_field_length"]),
            **restrict,
        )
    force = (
        [f if isinstance(f, str) else float(f) for f in solid.body_force_density]
        if solid.body_force_density is not None
        else [0.0] * len(names)
    )
    thickness = solid._plane_thickness()
    for component, variable in enumerate(names):
        problem.add_kernel(
            "stress_divergence",
            variable=variable,
            displacement=names,
            thickness=solid._plane_thickness(),
            **({"stress_property": "first_Piola_Kirchhoff_stress"} if solid._finite else {}),
            **restrict,
        )
        value = force[component]
        if value != 0.0:
            problem.add_kernel(
                "body_force",
                variable=variable,
                source=f"{thickness}*({value})" if isinstance(value, str) else thickness * value,
                **restrict,
            )


def crack_tip_integrals(solid, crack_tip, radii):
    """The J-integral and the stress intensity factors K_I and K_II of a crack along x whose
    tip is at ``crack_tip``, over the ring between ``radii``."""
    where = label(solid.type_name, solid.name)
    if solid.formulation not in ("plane_strain", "plane_stress"):
        raise InputError(
            f"{where}: the crack tip integrals are available in plane_strain and plane_stress."
        )
    if not (
        isinstance(solid.Young_modulus, (int, float))
        and isinstance(solid.Poisson_ratio, (int, float))
    ):
        raise InputError(
            f"{where}: the crack tip integrals take an isotropic material of constant moduli."
        )
    inner, outer = (float(r) for r in radii)
    names = [v for v in solid.variable_names() if v.startswith("displacement_")]
    return solid._problem._problem.crack_tip_integrals(
        names,
        [float(crack_tip[0]), float(crack_tip[1])],
        0.0,
        inner,
        outer,
        float(solid.Young_modulus),
        float(solid.Poisson_ratio),
        solid.formulation == "plane_strain",
    )


def manufactured_terms(solid, fields, coordinates, dimension):
    """``{variable: (flux, source)}`` of the equations of a linear elastic isotropic
    continuum, in SymPy, for the exact ``fields``."""
    if solid._structural:
        raise InputError(
            f"{label(solid.type_name, solid.name)}: a manufactured solution of the {solid.formulation} formulation is not available."
        )
    if solid.Young_modulus is None or solid.Poisson_ratio is None:
        raise InputError(
            f"{label(solid.type_name, solid.name)}: a manufactured solution needs Young_modulus and Poisson_ratio as constants."
        )
    x = coordinate_symbols()[0]
    nu = float(solid.Poisson_ratio)
    E, f = float(solid.Young_modulus), solid.formulation
    names = solid.variable_names()
    u = [fields[d] for d in names] + [0] * (3 - len(names))
    ux, uy, uz = u
    if f == "axisymmetric":
        # (rr, zz, theta-theta) in slots 0, 1, 2, and the rz shear in slot 5.
        strain = [
            ux.diff(x),
            uy.diff(coordinate_symbols()[1]),
            ux / x,
            0,
            0,
            ux.diff(coordinate_symbols()[1]) + uy.diff(x),
        ]
    else:
        gx, gy, gz = (
            sympy_gradient(ux),
            sympy_gradient(uy),
            sympy_gradient(uz) if f == "three_dimensional" else [0, 0, 0],
        )
        strain = [
            gx[0],
            gy[1],
            gz[2] if f == "three_dimensional" else 0,
            gy[2] + gz[1],
            gx[2] + gz[0],
            gx[1] + gy[0],
        ]
    if f == "plane_stress":
        c = E / (1 - nu**2)
        stress = [
            c * (strain[0] + nu * strain[1]),
            c * (strain[1] + nu * strain[0]),
            0,
            0,
            0,
            E / (2 * (1 + nu)) * strain[5],
        ]
    else:
        lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
        trace = strain[0] + strain[1] + strain[2]
        stress = [
            lam * trace + 2 * mu * strain[0],
            lam * trace + 2 * mu * strain[1],
            lam * trace + 2 * mu * strain[2],
            mu * strain[3],
            mu * strain[4],
            mu * strain[5],
        ]
    h = solid._plane_thickness()
    force = (
        [sympy_expression(b) for b in solid.body_force_density]
        if solid.body_force_density is not None
        else [0.0] * len(names)
    )
    if f == "axisymmetric":
        return {
            names[0]: ([h * stress[0], h * stress[5], 0], h * stress[2] / x - h * force[0]),
            names[1]: ([h * stress[5], h * stress[1], 0], -h * force[1]),
        }
    rows = [
        [stress[0], stress[5], stress[4]],
        [stress[5], stress[1], stress[3]],
        [stress[4], stress[3], stress[2]],
    ]
    return {
        variable: ([h * r for r in rows[component]], -h * force[component])
        for component, variable in enumerate(names)
    }
