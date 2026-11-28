"""The physics of the input, with their options and the properties they read.

The schema reads the options of a physics from the parameters of its function after
`properties`: a parameter without a default is a key the input must give, and the schema fills
every other default, except None, which leaves the choice to the engine. Each function returns
the standard names of the properties that the physics reads, split into those it needs and those
it reads when they are given, so that the front end can say which property is missing and refuse
a property that no physics reads. The build calls each function with the options of its physics,
the formulation of a solid resolved from the mesh, and adds the properties that a physics needs
from the same lists.
"""

from dualmesh.physics import FLOW_FORMULATIONS, FORMULATIONS, MEMBERS, STRUCTURAL
from dualmesh.units import option_choices as vocabulary_choices

# The continuum formulations of a solid, which take its material laws.
continuum_formulations = tuple(
    formulation for formulation in FORMULATIONS if formulation not in (*STRUCTURAL, *MEMBERS)
)
# The section stiffnesses of a beam per unit length, and of a plate or a circular plate per unit
# width, each set in the order axial, coupling, bending and shear.
section_stiffnesses = {
    "beam": ("axial_stiffness", "coupling_stiffness", "bending_stiffness", "shear_stiffness"),
    "plate": (
        "membrane_stiffness",
        "membrane_bending_coupling",
        "flexural_rigidity",
        "transverse_shear_stiffness",
    ),
}
section_stiffnesses["circular_plate"] = section_stiffnesses["plate"]
# The elastic foundation under a beam, per unit length, and under a plate, per unit area.
foundations = {
    "beam": "foundation_stiffness",
    "plate": "foundation_modulus",
    "circular_plate": "foundation_modulus",
}
thermal_expansion = ("linear_expansion_coefficient", "stress_free_temperature")
plasticity_properties = (
    "yield_stress",
    "kinematic_hardening_moduli",
    "dynamic_recovery",
    "Hill_coefficients",
)
creep_properties = ("creep_rate", "grain_size")
viscous_properties = (
    "viscous_shear_moduli",
    "viscous_shear_times",
    "viscous_bulk_moduli",
    "viscous_bulk_times",
)
fracture_properties = ("fracture_energy", "phase_field_length")
damping_properties = ("Rayleigh_mass_coefficient", "Rayleigh_stiffness_coefficient")
# The properties that make a solid inelastic, so that a solid at finite strain takes the rotated
# small-strain update in place of a strain energy.
inelastic_properties = (*plasticity_properties[:3], *creep_properties[:1], *viscous_properties)


def heat_conduction(properties, advection_scheme=None):
    """The energy balance, with the flux of Fourier's law.

    `advection_scheme` discretizes the heat that a flow carries: SUPG (the default of the
    engine), central, or a face flux of DMCDM, upwind, linear_upwind or limited.

    A problem with time terms, a transient run or an eigenvalue study, reads the density and the
    specific heat capacity, and so does a flow that carries the heat.  A steady body at rest
    reads neither.
    """
    needed = ["thermal_conductivity"]
    if properties.transient or properties.flow:
        needed += ["density", "specific_heat_capacity"]
    return {"needed": needed, "optional": ["volumetric_heat_source"]}


def solid_mechanics(
    properties,
    formulation=None,
    kinematics="small",
    strain_energy="neo-Hookean",
    theory=None,
    beam_formulation=None,
    thickness=None,
    cross_section=None,
    orientation=None,
    inertia="included",
):
    """The balance of momentum of a solid.

    `formulation` is the idealization of the body. On a plane mesh a continuum is plane_strain,
    plane_stress or generalized_plane_strain, and it follows from the mesh in three dimensions
    and in axisymmetric coordinates. A beam and a truss take a segment, a plate a rectangle, a
    circular_plate a segment in axisymmetric coordinates, and a shell a surface mesh in three
    dimensions. `kinematics` is small or finite strain, and von_Karman is the kinematics of the
    moderate rotations of the plates and the beams. At finite strain, an elastic solid takes
    `strain_energy`: neo-Hookean (the default), Saint_Venant_Kirchhoff, or a formula of I_C,
    trace_C_squared, J, shear_modulus and first_Lame_parameter in J/m^3. A plastic, creeping or
    viscoelastic solid at finite strain takes the rotated small-strain update. `theory` and
    `beam_formulation` choose the theory of a structure, Timoshenko for a beam and first_order
    for a plate and a circular plate when it is left out, `thickness` is that of a plate, a shell
    or a plane body, `cross_section` that of a beam or a truss, and `orientation` turns the
    material axes of an anisotropic continuum.

    A continuum reads its isotropic moduli, or the elastic_stiffness of an anisotropic material,
    and the properties of its material laws. A structure reads its material and its geometry, or
    its section stiffnesses. The solid has inertia in an eigenvalue study, and in a transient run
    unless `inertia` is neglected, for a quasi-static run such as slow creep or a body heated in
    time. A solid with inertia reads the density and its Rayleigh damping. A quasi-static solid
    reads the density only under gravity, for its weight.
    """
    given = properties.given
    inertia = properties.eigenvalue or (properties.timed and inertia == "included")
    dynamic = ["density"] if inertia else []
    optional = []
    if formulation in STRUCTURAL:
        stiffnesses = section_stiffnesses[formulation]
        if given & set(stiffnesses):
            # The inertia of a section needs its geometry, which the stiffnesses do not give, so
            # the build refuses a section of stiffnesses with inertia at its own key.
            needed, optional, dynamic = [], [*stiffnesses, "Poisson_ratio", *dynamic], []
        else:
            needed = ["Young_modulus"]
            if formulation != "beam" or theory == "Timoshenko":
                needed.append("Poisson_ratio")
            optional.append("Poisson_ratio")
        optional += [foundations[formulation], *thermal_expansion]
        if inertia:
            optional.append("Rayleigh_mass_coefficient")
        return {"needed": needed + dynamic, "optional": optional}
    if formulation in MEMBERS:
        needed = ["Young_modulus"] + (["Poisson_ratio"] if formulation == "shell" else [])
        if inertia or properties.gravity:
            needed.append("density")
        optional = ["body_force_density"] + (["Rayleigh_mass_coefficient"] if inertia else [])
        if formulation == "shell":
            optional += thermal_expansion
        return {"needed": needed, "optional": optional}
    needed = [] if "elastic_stiffness" in given else ["Young_modulus", "Poisson_ratio"]
    if properties.gravity and not dynamic:
        dynamic = ["density"]
    optional += [
        "Young_modulus",
        "Poisson_ratio",
        "shear_modulus",
        "elastic_stiffness",
        "body_force_density",
        *thermal_expansion,
        *plasticity_properties,
        *creep_properties,
        *viscous_properties,
        *fracture_properties,
    ]
    if inertia:
        optional += damping_properties
    return {"needed": needed + dynamic, "optional": optional}


def fluid_dynamics(
    properties,
    formulation=None,
    penalty_parameter=None,
    viscous_form=None,
    time_integration=None,
    time_order=None,
):
    """The balance of mass and momentum of an incompressible Newtonian fluid.

    `formulation` is equal_order, with a pressure stabilization, Taylor-Hood, a quadratic
    velocity and a linear pressure on a quadratic mesh with FEM, or penalty, the pressure
    eliminated by a penalty on the divergence, of `penalty_parameter` in Pa*s. Left out, the
    physics chooses it: Taylor-Hood with FEM on a mesh of quadratic cells, and equal_order
    otherwise. `viscous_form` is stress or laplacian. `time_integration` advances a transient
    flow monolithic, Newton's method on the velocity and the pressure together, or projection,
    a splitting with the backward differentiation formula of order `time_order`, 1, 2 or 3.
    The formulation penalty needs its penalty_parameter, since no value suits every flow, and
    each other option left out takes the default of the engine.  A heated fluid under gravity
    reads its volumetric expansion coefficient and the reference temperature at which its
    density holds, for the Boussinesq buoyancy. The fluid reads the body force per volume
    body_force_density, which acts beside its weight under gravity, such as the mean pressure
    gradient that drives a periodic channel.
    """
    needed = ["density", "dynamic_viscosity"]
    if properties.heated and properties.gravity:
        needed += ["volumetric_expansion_coefficient", "reference_temperature"]
    return {"needed": needed, "optional": ["body_force_density"]}


physics_functions = {
    "heat_conduction": heat_conduction,
    "solid_mechanics": solid_mechanics,
    "fluid_dynamics": fluid_dynamics,
}

# The values that each option of a physics takes.
option_choices = {
    "solid_mechanics": {
        "formulation": FORMULATIONS,
        "kinematics": vocabulary_choices("kinematics"),
        "theory": vocabulary_choices("theory"),
        "beam_formulation": vocabulary_choices("beam_formulation"),
        "inertia": vocabulary_choices("inertia"),
    },
    "fluid_dynamics": {
        "formulation": FLOW_FORMULATIONS,
        "viscous_form": vocabulary_choices("viscous_form"),
        "time_integration": vocabulary_choices("time_integration"),
    },
    "heat_conduction": {"advection_scheme": vocabulary_choices("advection_scheme")},
}
# The options that a physics reads only when another option has one value, with the reason:
# option -> (other option, value, reason).
read_only_with = {
    "solid_mechanics": {
        "strain_energy": (
            "kinematics",
            "finite",
            "at small strain every energy is linear elasticity with the Young modulus and the "
            "Poisson ratio",
        )
    }
}
