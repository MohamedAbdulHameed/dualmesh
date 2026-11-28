# SPDX-License-Identifier: LGPL-2.1-or-later
"""The structural formulations and the members in space of a solid: the section of a plate,
a beam or a circular plate, the truss and shell members, their kernels, the free ends of the
mixed forms and the stress through a section."""

from __future__ import annotations

import numpy

from ...parameters import InputError
from ..base import boundary_names, label

#: The members in space: a line mesh (truss) or a surface mesh (shell) in a space of more dimensions.
MEMBERS = ("truss", "shell")
#: The formulations of the structural theories, which reduce the body to a surface or a line.
STRUCTURAL = ("plate", "beam", "circular_plate")
#: The theories of each structural formulation; the first is the default.
THEORIES = {
    "plate": ("first_order",),
    "beam": ("Euler-Bernoulli", "Timoshenko"),
    "circular_plate": ("first_order", "classical"),
}


#: The names of the section stiffnesses, the distributed loads and the foundation of a beam,
#: per unit length, and of a plate or a circular plate, per unit area.
SECTION_NAMES = {
    "beam": {
        "axial": "axial_stiffness",
        "coupling": "coupling_stiffness",
        "bending": "bending_stiffness",
        "shear": "shear_stiffness",
        "deflection_load": "line_load",
        "in_plane_load": "axial_line_load",
        "foundation": "foundation_stiffness",
    },
    "plate": {
        "axial": "membrane_stiffness",
        "coupling": "membrane_bending_coupling",
        "bending": "flexural_rigidity",
        "shear": "transverse_shear_stiffness",
        "deflection_load": "surface_load",
        "in_plane_load": "in_plane_load",
        "foundation": "foundation_modulus",
    },
}


def section_names(formulation: str) -> dict:
    """The names of the section of a beam, or of a plate or a circular plate."""
    return SECTION_NAMES["beam" if formulation == "beam" else "plate"]


def section(solid) -> dict:
    """The parameters of the section for the structural kernels: the
    material and the geometry, whose law the kernels integrate through
    the thickness, or the section stiffnesses."""
    where = label(solid.type_name, solid.name)
    names = section_names(solid.formulation)
    stiffnesses = [names[k] for k in ("axial", "coupling", "bending", "shear")]
    given = {k: getattr(solid, k) for k in stiffnesses if getattr(solid, k) is not None}
    if given:
        if solid.cross_section is not None or solid.Young_modulus is not None:
            raise InputError(
                f"{where}: give the section by its material (Young_modulus, Poisson_ratio and the thickness or cross_section) or by its section stiffnesses, not both."
            )
        if solid.thickness is not None:
            raise InputError(
                f"{where}: the section stiffnesses describe the section, so the thickness is not given with them."
            )
        needed = [names["axial"], names["bending"]]
        if solid.theory in ("Timoshenko", "first_order"):
            needed.append(names["shear"])
        missing = [k for k in needed if k not in given]
        if missing:
            raise InputError(
                f"{where}: the {solid.formulation} of the {solid.theory} theory given by its section stiffnesses needs {' and '.join(missing)} as well ({names['coupling']} may be left out: it is 0 for a section symmetric about its mid-surface)."
            )
        unused = [k for k in given if k not in needed + [names["coupling"]]]
        if unused:
            raise InputError(f"{where}: the {solid.theory} theory has no {' and '.join(unused)}.")
        values = {k: float(v) for k, v in given.items()}
        if solid.Poisson_ratio is not None:
            values["Poisson_ratio"] = solid.Poisson_ratio
        return values
    if solid.Young_modulus is None:
        raise InputError(
            f"{where}: give Young_modulus (with the thickness or the cross_section), or the section stiffnesses."
        )
    out = dict(Young_modulus=solid.Young_modulus)
    if solid.Poisson_ratio is not None:
        out["Poisson_ratio"] = solid.Poisson_ratio
    if solid.formulation == "beam":
        shape = dict(solid.cross_section or {})
        shapes = ({"width", "height"}, {"area", "second_moment_of_area"})
        keys = set(shape) - {"shear_correction_factor"}
        if keys not in shapes:
            raise InputError(
                f"{where}: give cross_section={{'width': b, 'height': h}} (a rectangle, through whose height the material is integrated) or {{'area': A, 'second_moment_of_area': I}} (a homogeneous section), and 'shear_correction_factor' (default 5/6)."
            )
        if (
            solid.theory == "Timoshenko"
            and "area" in shape
            and "shear_correction_factor" not in shape
        ):
            raise InputError(
                f"{where}: a Timoshenko beam with a section given by its area and second_moment_of_area needs its 'shear_correction_factor' (5/6 for a rectangle, 0.9 for a solid circle), because it depends on the shape of the section."
            )
        if "shear_correction_factor" in shape:
            out["shear_correction_factor"] = float(shape.pop("shear_correction_factor"))
        out["cross_section"] = {k: float(v) for k, v in shape.items()}
        return out
    if solid.cross_section is not None:
        raise InputError(f"{where}: a plate takes its thickness, not a cross_section.")
    if solid.thickness is None:
        raise InputError(
            f"{where}: give the thickness (m) of the {solid.formulation}, which its material needs to make its section."
        )
    out["thickness"] = float(solid.thickness)
    return out


#: The parameters of the structural formulations only, unset (None) on a continuum.
_STRUCTURAL_ONLY = (
    "theory",
    "beam_formulation",
    *(
        SECTION_NAMES[kind][key]
        for kind in ("beam", "plate")
        for key in ("axial", "coupling", "bending", "shear")
    ),
    "in_plane_load",
)
#: The loads of the structural formulations only, zero on a continuum.
_STRUCTURAL_LOADS = (
    "line_load",
    "axial_line_load",
    "surface_load",
    "foundation_stiffness",
    "foundation_modulus",
)


def check_structural_parameters(solid) -> None:
    """The checks that need no problem: the parameters of a plate, a beam or a circular plate,
    and, for any other formulation, that it is given none of them."""
    if solid.formulation in STRUCTURAL:
        _check_structural(solid)
    else:
        _check_no_structural(solid)


def _check_structural(solid) -> None:
    """The damping, theory and loads of a plate, a beam or a circular plate, with its theory
    set to the default when not given."""
    if (solid.damping or {}).get("Rayleigh_stiffness_coefficient"):
        raise InputError(
            f"solid_mechanics: the {solid.formulation} takes mass-proportional damping only. Stiffness-proportional damping of the structures is not available."
        )
    if solid.density is not None and solid.cross_section is None and solid.thickness is None:
        raise InputError(
            f"solid_mechanics: the inertia of the {solid.formulation} needs its geometry (thickness or cross_section), not only its section stiffnesses."
        )
    theories = THEORIES[solid.formulation]
    solid.theory = solid.theory or theories[0]
    if solid.theory not in theories:
        raise InputError(
            f"solid_mechanics: the {solid.formulation} takes the theory {' or '.join(theories)}, not '{solid.theory}'."
        )
    if solid.beam_formulation is not None and not (
        solid.formulation == "beam" and solid.theory == "Timoshenko"
    ):
        raise InputError(
            "solid_mechanics: only the Timoshenko beam has a choice of beam_formulation (mixed or displacement)."
        )
    if solid.beam_formulation not in (None, "mixed", "displacement"):
        raise InputError(
            f"solid_mechanics: beam_formulation is mixed or displacement, not '{solid.beam_formulation}'."
        )
    if solid.body_force_density is not None:
        raise InputError(
            f"solid_mechanics: the {solid.formulation} takes its loads as {' or '.join(solid._load_names())}, not body_force_density."
        )
    # A beam takes its section and its loads per unit length, and a plate per unit area.
    other = SECTION_NAMES["plate" if solid.formulation == "beam" else "beam"]
    given = [
        name
        for name in other.values()
        if name not in SECTION_NAMES["beam" if solid.formulation == "beam" else "plate"].values()
        and getattr(solid, name) not in (None, 0, 0.0)
    ]
    if given:
        unit = (
            "per unit area of a plate"
            if solid.formulation == "beam"
            else "per unit length of a beam"
        )
        raise InputError(
            f"solid_mechanics: {', '.join(given)} are {unit}, and the {solid.formulation} takes {', '.join(section_names(solid.formulation).values())}."
        )
    if solid.in_plane_load is not None:
        vector = isinstance(solid.in_plane_load, (list, tuple))
        if solid.formulation == "plate" and not vector:
            raise InputError(
                "solid_mechanics: the in_plane_load of a plate is [f_x, f_y], one value per direction of its plane."
            )
        if solid.formulation == "circular_plate" and vector:
            raise InputError(
                "solid_mechanics: the in_plane_load of a circular plate is the radial load f_r, one value."
            )
    if solid.kinematics == "finite":
        raise InputError(
            f"solid_mechanics: the {solid.formulation} takes the kinematics small or von_Karman, the moderate rotations of its deflection, not finite."
        )


def _check_no_structural(solid) -> None:
    """That a continuum or a member is given no parameter of the structural formulations.  The
    truss takes a cross_section too."""
    given = [k for k in _STRUCTURAL_ONLY if getattr(solid, k) is not None]
    if solid.cross_section is not None and solid.formulation != "truss":
        given.append("cross_section")
    given += [k for k in _STRUCTURAL_LOADS if getattr(solid, k) not in (0, 0.0)]
    if solid.kinematics == "von_Karman":
        given.append("kinematics von_Karman")
    if given:
        raise InputError(
            f"solid_mechanics: {', '.join(given)} belong to the structural formulations (plate, beam, circular_plate{', and the truss' if 'cross_section' in given else ''}); give formulation= one of them."
        )


def check_member(solid, problem) -> None:
    """The checks of a truss or a shell: the mesh, the section and the parameters the members
    do not take."""
    where = label(solid.type_name, solid.name)
    mesh = problem.mesh
    if problem.coordinate_system == "axisymmetric":
        raise InputError(f"{where}: a {solid.formulation} takes Cartesian coordinates.")
    if solid.formulation == "truss":
        if mesh.dimension != 1:
            raise InputError(
                f"{where}: a truss takes a line mesh, and this mesh has {mesh.dimension} dimensions."
            )
        if set(solid.cross_section or {}) != {"area"} or solid.thickness is not None:
            raise InputError(f"{where}: give the bars' cross_section={{'area': A}}.")
        allowed = {"Edge2"}
    else:
        if mesh.dimension != 2 or mesh.space_dimension != 3:
            raise InputError(f"{where}: a shell takes a surface mesh in three dimensions.")
        if solid.thickness is None or solid.cross_section is not None:
            raise InputError(f"{where}: give the shell's thickness.")
        if not isinstance(solid.Poisson_ratio, (int, float)):
            raise InputError(f"{where}: give the shell's Poisson_ratio, a number.")
        # The one-point shear of a linear triangle still locks; the quadrilateral does not.
        allowed = {"Quad4"}
    other = sorted(mesh.element_types() - allowed)
    if other:
        raise InputError(
            f"{where}: a {solid.formulation} takes {', '.join(sorted(allowed))} elements, and this mesh has {', '.join(other)}."
        )
    if solid.formulation == "truss" and not isinstance(solid.Young_modulus, (int, float)):
        raise InputError(f"{where}: give the truss's Young_modulus, a number.")
    if solid.formulation == "shell" and not isinstance(solid.Young_modulus, (int, float, str)):
        raise InputError(
            f"{where}: give the shell's Young_modulus, a number, a function or an expression."
        )
    components = mesh.space_dimension if solid.formulation == "truss" else 3
    force = solid.body_force_density
    if force is not None and (
        len(force) != components or not all(isinstance(f, (int, float)) for f in force)
    ):
        raise InputError(
            f"{where}: the body_force_density of a {solid.formulation} is {components} numbers (N/m^3), one per direction of space."
        )
    unavailable = [
        k
        for k in (
            "shear_modulus",
            "orientation",
            "elastic_stiffness",
            "creep",
            "plasticity",
            "phase_field_fracture",
            "viscoelasticity",
            "strain_energy",
            "temperature",
        )
        if getattr(solid, k) is not None
    ]
    if solid.kinematics != "small":
        unavailable.append(f"kinematics {solid.kinematics}")
    if (solid.damping or {}).get("Rayleigh_stiffness_coefficient"):
        unavailable.append("stiffness-proportional damping")
    if solid.axial_force not in (0, 0.0):
        unavailable.append("axial_force")
    if unavailable:
        raise InputError(
            f"{where}: a {solid.formulation} is linear elastic, and takes no {', '.join(unavailable)}."
        )


def build_member(solid, problem) -> None:
    """The kernels of a truss, or the membrane, bending and shear kernels of a shell."""
    expansion = solid._coupled.get("thermal_expansion") or {}
    if expansion and solid.formulation == "truss":
        raise InputError(
            f"{label(solid.type_name, solid.name)}: the thermal expansion of a truss is not available."
        )
    names = solid.variable_names()
    force = solid.body_force_density
    force = {"body_force_density": [float(f) for f in force]} if force else {}
    restrict = solid._restriction()
    if solid.formulation == "truss":
        problem.add_kernel(
            "truss",
            displacement=names,
            Young_modulus=float(solid.Young_modulus),
            area=float(solid.cross_section["area"]),
            **force,
            **restrict,
        )
        return
    options = dict(
        displacement=names[:3],
        rotation=names[3:],
        Young_modulus=solid.Young_modulus,
        Poisson_ratio=float(solid.Poisson_ratio),
        thickness=float(solid.thickness),
        # A thermal strain enters the section as its thermal force and moment, as in a plate.
        **expansion,
        **force,
        **restrict,
    )
    problem.add_kernel("shell", shear_treatment="exclude", **options)
    problem.add_kernel(
        "shell",
        shear_treatment="only",
        quadrature="midpoint",
        integration="reduced",
        **options,
    )


def beam_symmetry(solid, boundary, where: str):
    """A plane of symmetry of a beam end.  It holds the axial displacement and the slope
    (the section rotation in the displacement form, the natural condition of the moment
    equation in the mixed forms), and its moment stays free."""
    if solid.formulation != "beam":
        raise InputError(
            f"{where}: a plane of symmetry of a {solid.formulation} is written as text, e.g. 'displacement_x = 0' and 'section_rotation_x = 0'."
        )
    solid._symmetric += boundary_names(boundary)
    held = ["displacement_x"] + ([] if solid._mixed() else [solid._third()])
    return solid._problem.add_boundary_condition("Dirichlet", boundary, variable=held, value=0.0)


def build_structural(solid, problem) -> None:
    """The section kernels of a plate, a beam or a circular plate, with the free ends of the
    mixed forms."""
    restrict = solid._restriction()
    # A thermal strain, uniform through the thickness, enters the section as its thermal force
    # and moment.
    expansion = solid._coupled.get("thermal_expansion") or {}
    names = section_names(solid.formulation)
    sections = dict(
        section(solid),
        **expansion,
        **{
            names["deflection_load"]: getattr(solid, names["deflection_load"]),
            names["foundation"]: getattr(solid, names["foundation"]),
        },
        kinematics=solid.kinematics,
    )
    # A beam and a circular plate take the load along u as one value, and a plate takes its
    # in-plane load [f_x, f_y] only when the user gave a load.
    if solid.formulation == "beam":
        sections["axial_line_load"] = solid.axial_line_load
    elif solid.formulation == "circular_plate":
        sections["in_plane_load"] = 0.0 if solid.in_plane_load is None else solid.in_plane_load
    variables = solid.variable_names()
    if solid.formulation == "plate":
        options = dict(
            sections,
            in_plane_displacement=variables[:2],
            transverse_displacement=variables[2],
            section_rotation=variables[3:],
            **({"in_plane_load": list(solid.in_plane_load)} if solid.in_plane_load else {}),
            **restrict,
        )
        solid._section_kernel = problem.add_kernel(
            "plate_first_order", shear_treatment="exclude", **options
        )
        problem.add_kernel(
            "plate_first_order",
            shear_treatment="only",
            quadrature="midpoint",
            integration="reduced",
            **options,
        )
        return
    third = variables[2]
    mixed = solid._mixed()
    if solid.formulation == "beam":
        model = {
            ("Euler-Bernoulli", True): "beam_Euler-Bernoulli_mixed",
            ("Timoshenko", True): "beam_Timoshenko_mixed",
            ("Timoshenko", False): "beam_Timoshenko_displacement",
        }[(solid.theory, mixed)]
        mapping = dict(axial_displacement=variables[0], transverse_displacement=variables[1])
        mapping["bending_moment" if mixed else "section_rotation"] = third
        for variable in variables:
            options = dict(sections, **mapping, variable=variable, **restrict)
            if not mixed and variable == third:
                options.update(quadrature="midpoint", integration="reduced")
            solid._section_kernel = problem.add_kernel(model, **options)
        if mixed:
            hold_free_ends(solid, problem, third)
        return
    mapping = dict(radial_displacement=variables[0], transverse_displacement=variables[1])
    options = dict(sections, **restrict)
    if solid.theory == "classical":
        solid._section_kernel = problem.add_kernel(
            "circular_plate_classical_mixed", bending_moment=third, **mapping, **options
        )
        hold_free_ends(solid, problem, third)
        return
    solid._section_kernel = problem.add_kernel(
        "circular_plate_first_order",
        section_rotation=third,
        shear_treatment="exclude",
        **mapping,
        **options,
    )
    problem.add_kernel(
        "circular_plate_first_order",
        section_rotation=third,
        shear_treatment="only",
        quadrature="midpoint",
        integration="reduced",
        **mapping,
        **options,
    )


def hold_free_ends(solid, problem, moment: str) -> None:
    """Hold the bending moment at zero on every end of a mixed beam or
    classical circular plate that is not clamped, not a plane of symmetry
    and has no moment of its own.  The natural condition of the moment equation is a zero slope,
    so an end left without a condition would act as a guided end.  The
    axis of a circular plate keeps its natural condition, the zero slope
    of symmetry."""
    mesh = problem._global_mesh
    points = numpy.asarray(mesh.points())
    # An end is an end of the field: the blocks of every physics that shares the moment (a
    # stepped beam of two physics joins at a node that is no end).
    sharing = [p for p in problem._physics.values() if moment in p.variable_names()]
    solid._holds_free_ends = True
    # The ends of the field are derived once, by the first physics that shares it, from the
    # end conditions of all of them.
    if sharing and sharing[0] is not solid:
        return
    blocks = set()
    for physics in sharing:
        if not getattr(physics, "block", ()):
            blocks = set()
            break
        blocks |= {str(b) for b in physics.block}
    names = mesh.block_names()
    uses = numpy.zeros(mesh.num_nodes, dtype=int)
    for _type, nodes, block in mesh.cells():
        if not blocks or str(block) in blocks or names.get(block) in blocks:
            uses[list(nodes[:2])] += 1
    ends = set(numpy.flatnonzero(uses == 1).tolist())
    for physics in sharing or [solid]:
        held = physics._clamped + physics._symmetric + physics._prescribed.get(moment, [])
        for boundary in held:
            ends -= set(mesh.boundary_nodes(boundary))
    size = float(numpy.ptp(points, axis=0).max())
    if solid.formulation == "circular_plate":
        ends = {n for n in ends if abs(points[n, 0]) > 1e-12 * size}
    if not ends:
        return
    targets = points[sorted(ends)]
    name = solid._object_name("free_ends")
    problem.mesh.add_nodeset_by_predicate(
        name,
        lambda x, y, z: bool(
            numpy.min(numpy.linalg.norm(targets - [x, y, z], axis=1)) <= 1e-9 * size
        ),
    )
    problem.add_boundary_condition("Dirichlet", name, variable=moment, value=0.0)


def section_stress(solid, z):
    """The stress at the height ``z`` of the section of a structural formulation, at the
    element centres, one row per element (:meth:`SolidMechanics.stress`)."""
    where = label(solid.type_name, solid.name)
    problem = solid._problem
    if z is None:
        raise InputError(
            f"{where}: give the height z of the {solid.formulation} section: a number in m, or 'top', 'mid' or 'bottom'."
        )
    # The height of the section, when its material and shape give it.
    if solid.formulation == "beam":
        height = (solid.cross_section or {}).get("height")
    else:
        height = solid.thickness
    if isinstance(z, str):
        if height is None:
            raise InputError(
                f"{where}: the faces of this section are not known (it is given by its area or its stiffnesses); give z as a number in m."
            )
        heights = {"top": 0.5 * height, "mid": 0.0, "bottom": -0.5 * height}
        if z not in heights:
            raise InputError(f"{where}: z is a number, 'top', 'mid' or 'bottom', not '{z}'.")
        z = heights[z]
    elif height is not None and abs(float(z)) > 0.5 * float(height) * (1 + 1e-12):
        raise InputError(
            f"{where}: z = {z} m lies outside the section, whose faces are at -{0.5 * float(height)} m and {0.5 * float(height)} m."
        )
    problem.initialize()
    rows = problem._problem.section_stress_at_centroids(solid._section_kernel.name, float(z))
    # An element of a block the physics does not cover has no row: NaN there.
    width = max((len(r) for r in rows), default=0)
    return numpy.array([list(r) if len(r) == width else [numpy.nan] * width for r in rows])
