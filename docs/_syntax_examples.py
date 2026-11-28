# SPDX-License-Identifier: LGPL-2.1-or-later
"""Worked usage examples for the generated syntax reference.

Every registered object has one entry.  The text says when the object is used
and what its keywords do in that context, and the code block below it is a
fragment that runs on a problem with the variables and boundaries it names.
An object missing from this file still receives a generated page without the
usage section, and the documentation build prints a warning that names the
object.
"""

from __future__ import annotations

EXAMPLES: dict[str, str] = {}


def _add(name: str, text: str) -> None:
    EXAMPLES[name] = text.strip("\n")


# ---------------------------------------------------------------------------
# Framework
# ---------------------------------------------------------------------------
_add(
    "diffusion",
    r"""
``diffusion`` is the second-order operator with the flux
:math:`\mathbf{F} = -k \nabla u` of the unknown :math:`u` and the diffusivity
:math:`k`.  Use it for any flux proportional to the gradient of the unknown,
heat conduction included, with the temperature :math:`T` in :math:`\mathrm{K}`
and the thermal conductivity :math:`k` in :math:`\mathrm{W/(m\,K)}`.  The
diffusivity is a number, a named function of position and time, a property or
an expression of the fields, and a polynomial in the unknown can multiply it,
which makes the problem nonlinear:

.. code-block:: python

   problem.add_kernel("diffusion", variable="u", diffusivity=2.5)

   # A diffusivity that varies through the body.
   problem.add_function("k", lambda x, y, z, t: 1.0 + 4.0 * x)
   problem.add_kernel("diffusion", variable="u", diffusivity="k")

   # A diffusivity that depends on the solution: k_eff = 1.0 * (1 + 0.5 u).
   problem.add_kernel("diffusion", variable="u", diffusivity=1.0, solution_polynomial=[1.0, 0.5])

   # Heat conduction with the conductivity k = 45 (1 + 0.002 T) in W/(m K).
   problem.add_kernel("diffusion", variable="temperature", diffusivity=45.0, solution_polynomial=[1.0, 0.002])

The last two forms need a nonlinear solve.  With ``nonlinear_solver="Newton"``
the automatic differentiation carries the derivative of the polynomial
exactly, so the iteration converges quadratically.
""",
)

_add(
    "anisotropic_diffusion",
    """
Use ``anisotropic_diffusion`` when the conductivity or the permeability
depends on direction, as in a laminate, a fibre-reinforced solid or a layered
rock.  Give the tensor as its diagonal or in full, row by row:

.. code-block:: python

   # Orthotropic: ten times more conductive along x than along y.
   problem.add_kernel("anisotropic_diffusion", variable="temperature", diffusivity=[10.0, 1.0])

   # The full tensor, row by row, for principal axes rotated by 30 degrees.
   import numpy

   c, s = numpy.cos(numpy.pi / 6), numpy.sin(numpy.pi / 6)
   k = numpy.array([[10.0, 0.0], [0.0, 1.0]])
   r = numpy.array([[c, -s], [s, c]])
   problem.add_kernel("anisotropic_diffusion", variable="temperature", diffusivity=list((r @ k @ r.T).ravel()))
""",
)

_add(
    "reaction",
    r"""
``reaction`` adds a term proportional to the unknown, which models
radioactive decay, chemical consumption, the heat loss along a fin and the
restoring force of an elastic foundation.  A positive coefficient removes the
unknown:

.. code-block:: python

   # A cooling fin, -u'' + 400 u = 0, with 400 = P h_c / (k A) for the perimeter P,
   # the film coefficient h_c, the conductivity k and the cross-section area A.
   problem.add_kernel("diffusion", variable="u")
   problem.add_kernel("reaction", variable="u", coefficient=400.0)

   # A beam on an elastic foundation of modulus 1e6.
   problem.add_kernel("reaction", variable="deflection", coefficient=1.0e6)

   # A second-order chemical reaction, which is nonlinear.
   problem.add_kernel("reaction", variable="concentration", coefficient=0.1, exponent=2.0)
""",
)

_add(
    "body_force",
    """
``body_force`` is the distributed source of every equation: the heat source of
a temperature, the body force of a displacement or a velocity component, and a
source without a physical name in the verification problems.  The value is a
number, a function, a property or an expression of the fields:

.. code-block:: python

   import numpy

   problem.add_function("source", lambda x, y, z, t: 10.0 * numpy.cos(x))
   problem.add_kernel("body_force", variable="u", source="source")

   # A heat source in W/m^3 that grows with the temperature.
   problem.add_kernel("body_force", variable="temperature", source="1e5*(1 + 0.01*temperature)")

The ``quadrature`` keyword sets the rule that integrates the source.  The
trapezoidal rule over the whole control domain, the source rule of the finite
volume method of [Reddy2024]_, is ``control_domain_trapezoid``:

.. code-block:: python

   problem.add_kernel("body_force", variable="u", source="source", quadrature="control_domain_trapezoid")
""",
)

_add(
    "advection",
    r"""
``advection`` transports the unknown with a velocity, so with ``diffusion`` it
forms the advection-diffusion equation.  A prescribed velocity is constant or
given by functions, one per component:

.. code-block:: python

   problem.add_kernel("diffusion", variable="c", diffusivity=1.0)
   problem.add_kernel("advection", variable="c", velocity=[75.0, 0.0])

The names of the velocity variables of a flow make it the transport by that
flow.  With the coefficient :math:`\rho c_p`, the density :math:`\rho` in
:math:`\mathrm{kg/m^3}` times the specific heat capacity :math:`c_p` in
:math:`\mathrm{J/(kg\,K)}`, it is the heat that the flow carries, which the
``nonisothermal_flow`` coupling of a problem with ``heat_conduction`` and
``fluid_dynamics`` adds.  With the coefficient :math:`\rho` on a velocity
component, it is the inertia of the flow, which ``fluid_dynamics`` adds:

.. code-block:: python

   velocities = ["velocity_x", "velocity_y"]
   problem.add_kernel("advection", variable="temperature", velocity=velocities, coefficient=4.2e6)
   problem.add_kernel("advection", variable=velocities, velocity=velocities, coefficient=1000.0)

The cell Peclet number :math:`Pe_h = |\mathbf{v}| h / k`, with the velocity
:math:`\mathbf{v}`, the element size :math:`h` and the diffusivity :math:`k`,
compares advection with diffusion over one element.  The default
``advection_scheme="central"`` oscillates where :math:`Pe_h > 2`, which here
means :math:`h > 2/75`.  Refine the mesh below that size, or, with
``method="DMCDM"``, choose a face flux: ``advection_scheme="upwind"``,
``"linear_upwind"`` or ``"limited"``.

Choose ``advection_form="conservative"`` when the velocity field is
divergence free and the discrete equations must conserve the transported
quantity exactly over each control domain.
""",
)

_add(
    "coupled_force",
    """
``coupled_force`` couples two equations: it adds to one equation a source
proportional to another variable.  It represents, for example, a heat source
proportional to a concentration, or a two-species reaction:

.. code-block:: python

   problem.add_variable("a")
   problem.add_variable("b")
   problem.add_kernel("diffusion", variable="a")
   problem.add_kernel("diffusion", variable="b")
   problem.add_kernel("coupled_force", variable="a", coupled_variable="b", coefficient=-1.0)

The automatic differentiation carries the derivative with respect to the
coupled variable, so the off-diagonal block of the Jacobian is exact and
Newton's method converges quadratically for a strongly coupled system.
""",
)

_add(
    "second_time_derivative",
    r"""
``second_time_derivative`` is the inertia of a wave equation.  A string of
unit length fixed at both ends, :math:`\partial^2 u/\partial t^2 =
\partial^2 u/\partial x^2`, has the natural frequencies :math:`n/2` in
:math:`\mathrm{Hz}` for :math:`n = 1, 2, \dots`.  A transient run integrates
the inertia by the generalized-alpha method, and an eigenvalue study takes it
as the mass of the natural frequencies:

.. code-block:: python

   import numpy
   import dualmesh

   mesh = dualmesh.generate_line_mesh(start=0.0, end=1.0, num_elements=40)
   problem = dualmesh.engine.Problem(mesh)
   problem.add_variable("u", initial_condition=lambda x, y, z, t: numpy.sin(numpy.pi * x))
   problem.add_kernel("diffusion", variable="u")
   problem.add_kernel("second_time_derivative", variable="u", coefficient=1.0)
   problem.add_boundary_condition("Dirichlet", ["left", "right"], variable="u", value=0.0)
   problem.solve_transient(end_time=1.0, time_step=0.01)
   problem.solve_eigenvalue(count=3).frequencies  # close to 0.5, 1.0 and 1.5 Hz

The ``density`` of ``solid_mechanics`` adds it to every displacement.
""",
)

_add(
    "stiffness_damping",
    r"""
``stiffness_damping`` is the stiffness-proportional part of Rayleigh damping,
which ``solid_mechanics`` with inertia adds for the property
``Rayleigh_stiffness_coefficient``, such as
``Rayleigh_stiffness_coefficient: 1e-5 s``:

.. code-block:: python

   problem.add_kernel("stiffness_damping", variable=["u", "v"], displacement=["u", "v"], formulation="plane_strain", Rayleigh_stiffness_coefficient=1e-5)

A mode of angular frequency :math:`\omega` in :math:`\mathrm{rad/s}` then has
the damping ratio :math:`\zeta = b \omega / 2`, with the coefficient :math:`b`
in :math:`\mathrm{s}`.
""",
)

_add(
    "time_derivative",
    r"""
``time_derivative`` is the storage term of every equation that evolves in
time.  An equation without it holds at every instant, as the moment equation
of a mixed beam does.  With a capacity :math:`c` it is :math:`c\, \partial
u/\partial t`, such as the heat capacity :math:`\rho c_p\, \partial T/\partial
t` of heat conduction:

.. code-block:: python

   problem.add_variable("u", initial_condition=lambda x, y, z, t: numpy.sin(numpy.pi * x))
   problem.add_kernel("diffusion", variable="u")
   problem.add_kernel("time_derivative", variable="u", coefficient=1.0)
   problem.solve_transient(end_time=0.1, time_step=0.001, time_scheme="Crank-Nicolson")

   # Steel: rho c_p = 7850 * 460 J/(m^3 K).
   problem.add_kernel("time_derivative", variable="temperature", coefficient=7850.0 * 460.0)

With a storage :math:`m` it is :math:`(m - m_\mathrm{old})/\Delta t` over a step
of length :math:`\Delta t`, with :math:`m_\mathrm{old}` the storage at the
start of the step.  The stored amount then changes by exactly what the fluxes
and the sources bring, for a storage nonlinear in the fields or in the states
of a ``parsed_state`` object, here a solute ``c`` and its trapped concentration:

.. code-block:: python

   states = problem.add_property("parsed_state", states=["trapped"], rates=["2*c - 0.5*trapped"], rate_derivatives=["-0.5"], initial_values=[0.0])
   problem.add_kernel("time_derivative", variable="c", storage="c + trapped", state_object=states.name)

On a mesh of linear elements the automatic quadrature of time stepping lumps
the storage of an equation of first order in time unless a kernel of the
variable carries it with a flow, and an eigenvalue study takes the Gauss rule.
To lump it on any mesh and in every study, give the nodal quadrature:

.. code-block:: python

   problem.add_kernel("time_derivative", variable="u", quadrature="nodal")
""",
)

_add(
    "Dirichlet",
    """
``Dirichlet`` prescribes the value of a variable, the primary member of the
duality pair.  It replaces the equation of each prescribed degree of freedom,
so the residual of that equation is the reaction, the flux that the condition
supplies:

.. code-block:: python

   problem.add_boundary_condition("Dirichlet", variable="temperature", boundary="left", value=300.0)

   # A value that varies along the boundary.
   problem.add_function("profile", lambda x, y, z, t: numpy.cos(numpy.pi * x / 6.0))
   problem.add_boundary_condition("Dirichlet", variable="temperature", boundary="top", value="profile")

   # One value on several variables: the condition is created once per variable.
   problem.add_boundary_condition("Dirichlet", variable=["u", "v"], boundary="bottom", value=0.0)

   # The heat that flows in through the left edge to hold it at 300 K.
   print(-problem.boundary_flux("temperature", "left"))

A boundary without a boundary condition has a zero normal flux, which is an
insulated surface in heat transfer and a traction-free surface in elasticity.
In the input, a key of ``boundary_conditions`` that holds a field, such as
``temperature: 300 K`` or ``displacement_x: 0 m``, lowers onto this
condition.
""",
)

_add(
    "Neumann",
    r"""
``Neumann`` prescribes the secondary member of the duality pair: ``inflow`` is
the flux :math:`-\mathbf{n} \cdot \mathbf{F}` that enters the body, with the
flux :math:`\mathbf{F}` of the equation and the outward unit normal
:math:`\mathbf{n}`.  In heat conduction :math:`\mathbf{F}` is the heat flux,
so a positive ``inflow`` is heat that enters the body:

.. code-block:: python

   # One watt per square metre entering through the right edge.
   problem.add_boundary_condition("Neumann", variable="temperature", boundary="right", inflow=1.0)

A boundary without a boundary condition has a zero flux, so an insulated or
symmetry boundary needs no object.  In the input, the same condition is the
outward heat flux of a boundary, the flux that leaves the body:
``right: {heat_flux: -1 W/m^2}``.
""",
)

_add(
    "Robin",
    r"""
``Robin`` is the mixed condition :math:`-\mathbf{n} \cdot \mathbf{F} = q_0 -
h_c (u - u_\infty)` on the flux that enters the body, with the flux
:math:`\mathbf{F}` of the equation, the outward unit normal :math:`\mathbf{n}`,
the prescribed part :math:`q_0` (``inflow``), the transfer coefficient
:math:`h_c` (``transfer_coefficient``) and the ambient value
:math:`u_\infty` (``ambient_value``).  It describes convection into a
surrounding medium, a contact resistance and a spring support.  ``Neumann``
is the case :math:`h_c = 0`:

.. code-block:: python

   # Convection from a fin tip into air at 293.15 K.
   problem.add_boundary_condition("Robin", variable="temperature", boundary="right", transfer_coefficient=2.0, ambient_value=293.15)

In the input, the same condition is a convection of the boundary:
``right: {convection: {heat_transfer_coefficient: 2 W/(m^2*K), ambient_temperature: 293.15 K}}``.
""",
)

_add(
    "periodic",
    """
``periodic`` joins two opposite boundaries, so that every node of the
secondary boundary takes the value of the primary node it faces.  It models
one cell of a structure that repeats, such as a channel of a heat exchanger
or a unit cell of a composite.  The translation from a primary node to its
secondary node is the vector between the centroids of the two boundaries
unless you give it, and the meshes of the two boundaries must match node by
node after it:

.. code-block:: python

   # Periodic in x on the unit square: the right edge repeats the left edge.
   problem.add_boundary_condition("periodic", primary="left", secondary="right")

   # Periodic in y as well. The corner nodes are then joined in both directions.
   problem.add_boundary_condition("periodic", primary="bottom", secondary="top")

   # Only the velocity is periodic, in a channel two metres long.
   problem.add_boundary_condition("periodic", primary="inlet", secondary="outlet", variable=["u", "v"], translation=[2.0, 0.0])

A value prescribed on the secondary boundary must also be prescribed on the
primary one.  The condition works with ``method="FEM"`` and
``method="DMCDM"``, in serial and in parallel.  In the input, a periodic
interface joins two boundaries for every field of the problem, with the
translation between their centroids:

.. code-block:: yaml

   interfaces:
     ends: {periodic: {}, primary: left, secondary: right}
""",
)

_add(
    "point_source",
    """
``point_source`` applies a concentrated load or a point source of heat at one
or more nodes.  The load acts at the node nearest to each given point,
however far away, so place the point on a node of the mesh:

.. code-block:: python

   # A concentrated force at the centre of the span.
   problem.add_point_source(variable="deflection", source=-1000.0, points=[0.5])

   # A heat source at every node of a named node set.
   problem.add_point_source(variable="temperature", source=50.0, boundary="heater_nodes")

In a plane-stress or plane-strain model the thickness multiplies a traction
and leaves a point source unchanged, so give the total force through the
thickness.
""",
)

_add(
    "constant",
    """
``constant`` defines named constant properties that kernels read by name.
Several kernels then share one value, and a property can take different
values in different blocks:

.. code-block:: python

   problem.add_property("constant", properties={"conductivity": 400.0}, block=["copper_bar"])
   problem.add_property("constant", properties={"conductivity": 45.0}, block=["steel_bar"])
   problem.add_kernel("diffusion", variable="temperature", diffusivity="conductivity")
""",
)

# ---------------------------------------------------------------------------
# Solid mechanics
# ---------------------------------------------------------------------------
_add(
    "stress_divergence",
    r"""
``stress_divergence`` is the equilibrium equation of the displacements.  One
call adds the equation of every displacement listed in ``displacement``, and
``variable`` restricts it to some of them:

.. code-block:: python

   problem.add_kernel("stress_divergence", displacement=["displacement_x", "displacement_y"], thickness=0.01)

The thickness multiplies the whole equation of a plane problem, and the
``traction`` and ``pressure`` conditions of the same displacement read it
from here.  ``mortar_contact`` takes it as its own parameter.  A
three-dimensional or axisymmetric problem refuses a thickness other than 1,
because the integration measure of the axisymmetric case already carries the
factor :math:`2 \pi r`, with the radius :math:`r`.
""",
)

_add(
    "traction",
    """
``traction`` applies one component of a surface traction, that of the
equation named by ``variable``.  The load is the traction itself, in force
per unit area, or the total force on the boundary, which the condition
spreads uniformly over the area of the boundary.  ``value`` and
``total_force`` define the same load, so give one of them:

.. code-block:: python

   # A uniform shear of 1 MPa on the right edge, acting along +y.
   problem.add_boundary_condition("traction", variable="displacement_y", boundary="right", value=1.0e6)

   # A force of 150 N along -y on the side set 'grip', whatever its area.
   problem.add_boundary_condition("traction", variable="v", boundary="grip", total_force=-150.0)

In a plane problem the thickness is that of the ``stress_divergence`` of the
same displacement.  In the input, a boundary of ``solid_mechanics`` takes the
load as ``right: {traction: [0 Pa, 1 MPa]}`` or
``grip: {total_force: [0 N, -150 N]}``.
""",
)

_add(
    "pressure",
    """
``pressure`` applies a pressure normal to a surface, the usual load on a
vessel, a dam or the surface of a hole in a plate.  One call loads every
displacement listed in ``displacement``:

.. code-block:: python

   problem.add_boundary_condition("pressure", boundary="inner", displacement=["displacement_x", "displacement_y"], value=10.0e6)

A positive ``value`` acts inward, against the outward normal.
""",
)

_add(
    "normal_displacement",
    r"""
``normal_displacement`` prescribes the displacement along the outward unit
normal :math:`\mathbf{n}` of a boundary, :math:`\mathbf{n} \cdot \mathbf{u} =
g`, and leaves the tangential displacements free: a roller on an inclined or
curved face.  A Lagrange multiplier, the variable of the condition, is the
normal force at each node of the boundary and holds the condition exactly.
``stiffness_scale``, of the size of the stiffness of a node, scales the
equation of the condition and changes the conditioning only.  In the input,
a boundary of ``solid_mechanics`` takes it as
``inclined_face: {normal_displacement: 0 m}``:

.. code-block:: python

   problem.add_variable("normal_force", unit="N")
   problem.add_boundary_condition("normal_displacement", "inclined_face", variable="normal_force", displacement=["displacement_x", "displacement_y"], value=0.0, stiffness_scale=2.0e10)
""",
)

# ---------------------------------------------------------------------------
# Beams and plates
# ---------------------------------------------------------------------------
_add(
    "beam_Euler-Bernoulli_mixed",
    """
The classical beam theory gives a fourth-order equation in the deflection.
The dual mesh control domain method (DMCDM) discretizes second-order
equations, so the bending moment is a third unknown and the system becomes
three second-order equations.  One call adds the equations of the three
variables:

.. code-block:: python

   for name in ("axial", "deflection", "moment"):
       problem.add_variable(name)
   problem.add_kernel("beam_Euler-Bernoulli_mixed", axial_displacement="axial", transverse_displacement="deflection", bending_moment="moment", axial_stiffness=2.0e9, bending_stiffness=2.0e6, line_load=-1.0e3)

The boundary conditions follow the duality pairs.  A clamped end prescribes
the deflection and leaves the moment free, because the zero slope is the
natural condition of the moment equation.  A simply supported end prescribes
the deflection and a zero moment.  In the input, ``solid_mechanics`` with
``formulation: beam`` adds these kernels.
""",
)

_add(
    "beam_Timoshenko_displacement",
    """
The shear-deformable beam in displacement form carries the axial
displacement, the deflection and the rotation of the cross-section.  A thin
beam locks in shear unless the shear terms are integrated with one point, so
the kernel of the rotation equation takes the one-point rule.
``solid_mechanics`` adds it in this way for ``theory: Timoshenko`` with
``beam_formulation: displacement``:

.. code-block:: python

   beam = dict(axial_displacement="axial", transverse_displacement="deflection", section_rotation="rotation", axial_stiffness=2.0e9, bending_stiffness=2.0e6, shear_stiffness=6.4e8, line_load=-1.0e3)
   for variable in ("axial", "deflection"):
       problem.add_kernel("beam_Timoshenko_displacement", variable=variable, **beam)
   problem.add_kernel("beam_Timoshenko_displacement", variable="rotation", quadrature="midpoint", integration="reduced", **beam)
""",
)

_add(
    "beam_Timoshenko_mixed",
    r"""
The mixed form of the shear-deformable beam carries the axial displacement,
the deflection and the bending moment as unknowns.  It is free of shear
locking with full integration of every term.  The rotation of the
cross-section follows from :math:`\phi = -dw/dx + (1/S)\, dM/dx`, with the
deflection :math:`w` in :math:`\mathrm{m}`, the bending moment :math:`M` in
:math:`\mathrm{N\,m}` and the shear stiffness :math:`S` in :math:`\mathrm{N}`:

.. code-block:: python

   problem.add_kernel("beam_Timoshenko_mixed", axial_displacement="axial", transverse_displacement="deflection", bending_moment="moment", axial_stiffness=2.0e9, bending_stiffness=2.0e6, shear_stiffness=6.4e8, line_load=-1.0e3)
""",
)

_add(
    "circular_plate_first_order",
    r"""
``circular_plate_first_order`` is the shear-deformable model of an
axisymmetric circular plate, on a one-dimensional radial mesh in axisymmetric
coordinates [ReddyBeams2022]_.  ``solid_mechanics`` with
``formulation: circular_plate`` and ``theory: first_order`` adds it twice:
once without the transverse shear (``shear_treatment="exclude"``) and once
with the shear alone on a reduced rule (``shear_treatment="only"``), which
removes shear locking in thin plates.  A steel plate of radius
:math:`1\,\mathrm{m}` and thickness :math:`1\,\mathrm{cm}`, simply supported
at its edge, under a uniform load:

.. code-block:: python

   import dualmesh

   plate = dualmesh.Problem(
       {
           "mesh": {
               "segment": {"length": "1 m", "cells": 32},
               "coordinate_system": "axisymmetric",
           }
       }
   )
   plate.physics(
       "solid_mechanics", formulation="circular_plate", theory="first_order", thickness="1 cm"
   )
   plate.properties(Young_modulus="200 GPa", Poisson_ratio=0.3)
   plate.loads(surface_load="1 kPa")
   plate.boundary_conditions("left", displacement_r="0 m", section_rotation_r="0 rad")
   plate.boundary_conditions("right", displacement_z="0 m")
   plate.postprocessors("centre", value="displacement_z", point=["0 m"])
   solution = plate.solve()

Symmetry at the centre holds the radial displacement and the rotation at
zero.  The edge condition prescribes the deflection, and a clamped edge
(``fixed: true``) prescribes the rotation as well.
""",
)

_add(
    "circular_plate_classical_mixed",
    r"""
``circular_plate_classical_mixed`` is the classical, shear-rigid model of an
axisymmetric circular plate [ReddyBeams2022]_, written in terms of the radial
displacement, the deflection and the radial bending moment.
``solid_mechanics`` adds it for ``formulation: circular_plate`` with
``theory: classical``.  The plate of ``circular_plate_first_order`` by this
theory takes these conditions:

.. code-block:: python

   plate.physics(
       "solid_mechanics", formulation="circular_plate", theory="classical", thickness="1 cm"
   )
   plate.boundary_conditions("left", displacement_r="0 m")
   plate.boundary_conditions("right", displacement_r="0 m", displacement_z="0 m")

The physics holds the moment of the simply supported edge at zero.  A clamped
edge (``fixed: true``) keeps its zero slope, the natural condition of the
moment.  The moment is a nodal unknown, the field ``radial_bending_moment``,
so the solution gives it without a differentiation of the deflection.
""",
)

_add(
    "plate_first_order",
    r"""
The shear-deformable rectangular plate carries five variables: two in-plane
displacements, the deflection and two rotations.  ``solid_mechanics`` adds it
for ``formulation: plate``.  With ``kinematics: von_Karman`` it models
moderate rotations, as a thin plate needs under a load large enough to
stretch its mid-plane.  A steel plate of side :math:`1\,\mathrm{m}` and
thickness :math:`1\,\mathrm{cm}`, held on its four edges:

.. code-block:: python

   import dualmesh

   plate = dualmesh.Problem({"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [16, 16]}}})
   plate.physics("solid_mechanics", formulation="plate", kinematics="von_Karman", thickness="1 cm")
   plate.properties(Young_modulus="200 GPa", Poisson_ratio=0.3)
   plate.loads(surface_load="100 kPa")
   for edge in ("left", "right", "bottom", "top"):
       plate.boundary_conditions(edge, displacement=["0 m", "0 m", "0 m"])
   plate.postprocessors("centre", value="displacement_z", point=["0.5 m", "0.5 m"])
   solution = plate.solve()

When Newton's method does not converge at the full load, the solve ramps the
load up from zero by itself.
""",
)

# ---------------------------------------------------------------------------
# Fluids
# ---------------------------------------------------------------------------
_add(
    "viscous_stress",
    """
``viscous_stress`` is the viscous term of the momentum equation.  With a
treatment of the pressure, the penalty term or the ``pressure_gradient`` and
``mass_conservation`` kernels, it describes a Stokes flow, and ``advection``
of the velocity by itself adds the inertia of the Navier-Stokes equations:

.. code-block:: python

   velocities = ["velocity_x", "velocity_y"]
   problem.add_kernel("viscous_stress", variable=velocities, velocity=velocities, dynamic_viscosity=1.0)

The ``fluid_dynamics`` physics adds the complete set of kernels.
""",
)

_add(
    "penalty_incompressibility",
    r"""
The penalty formulation replaces the pressure by
:math:`p = -\gamma \nabla \cdot \mathbf{v}`, with the pressure :math:`p` in
:math:`\mathrm{Pa}`, the penalty parameter :math:`\gamma` in
:math:`\mathrm{Pa\,s}` and the velocity :math:`\mathbf{v}` in
:math:`\mathrm{m/s}`.  This leaves a problem in the velocities alone:

.. code-block:: python

   velocities = ["velocity_x", "velocity_y"]
   problem.add_kernel("penalty_incompressibility", variable=velocities, velocity=velocities, penalty_parameter=1.0e8)

The penalty term needs a reduced quadrature rule, which is its default, since
a rule with more points locks the velocity field.
""",
)

_add(
    "Boussinesq_buoyancy",
    r"""
``Boussinesq_buoyancy`` adds the buoyancy force that a temperature field
exerts on the flow.  Add it to the momentum equation of every velocity
component along which gravity has a component, often the vertical one only.
In the non-dimensional form of the natural convection benchmark
[DeVahlDavis1983]_, the lengths are scaled by the cavity width :math:`L`, the
velocities by :math:`\kappa / L` with the thermal diffusivity :math:`\kappa`,
and the temperature by the temperature difference :math:`\Delta T` of the
walls.  The coefficient :math:`\rho \beta |\mathbf{g}|` of the buoyancy, with
the density :math:`\rho`, the volumetric expansion coefficient :math:`\beta`
and the gravitational acceleration :math:`\mathbf{g}`, then becomes
:math:`Ra \, Pr`.  Here :math:`Ra = \rho \beta |\mathbf{g}| \Delta T L^3 /
(\mu \kappa)` is the Rayleigh number and :math:`Pr = \mu / (\rho \kappa)` the
Prandtl number, with the dynamic viscosity :math:`\mu`:

.. code-block:: python

   rayleigh, prandtl = 1.0e5, 0.71
   problem.add_kernel("Boussinesq_buoyancy", variable="v", velocity=["u", "v"], temperature="temperature", gravity=[0.0, -1.0], volumetric_expansion_coefficient=rayleigh * prandtl)
   problem.solve()

The default ``density`` of 1 is the value of the non-dimensional equations.
When Newton's method does not converge on a strongly buoyant flow, the steady
solve ramps the buoyancy up from a fluid at rest.  The input adds this
kernel to a problem with ``fluid_dynamics`` and ``heat_conduction`` under
``gravity``, with the properties ``volumetric_expansion_coefficient`` and
``reference_temperature``.  The example ``examples/natural_convection``
solves a cavity of air with it.
""",
)

_add(
    "heat_streamline_stabilization",
    """
``heat_streamline_stabilization`` adds the streamline upwind Petrov-Galerkin
(SUPG) term of the energy equation.  Its residual is the strong residual of
the other kernels of the temperature (the advection, the heat sources, the
heat capacity term and, on quadratic elements, the conduction), so a source
added as a kernel is part of it.  It takes the conductivity of the
``diffusion`` kernels and the heat capacity of the ``advection`` kernels of
the temperature, and its parameter is that of ``momentum_stabilization``:

.. code-block:: python

   problem.add_kernel("heat_streamline_stabilization", variable="temperature", velocity=["u", "v"])

The input adds it to a problem with ``fluid_dynamics`` and
``heat_conduction``, with the conductivity and the heat capacity of its
properties, when ``advection_scheme`` is ``SUPG``, its default:

.. code-block:: yaml

   physics:
     fluid_dynamics: {}
     heat_conduction: {advection_scheme: SUPG}
""",
)

_add(
    "penalty_pressure",
    """
The penalty formulation eliminates the pressure from the unknowns, and the
pressure follows from the divergence of the velocity.  ``penalty_pressure``
gives it as the property ``pressure``, which the post-processing evaluates at
the element centroids.  Give it the penalty parameter of the
``penalty_incompressibility`` kernels of the same velocities, which the
``fluid_dynamics`` physics passes to both:

.. code-block:: python

   velocities = ["velocity_x", "velocity_y"]
   problem.add_property("penalty_pressure", velocity=velocities, penalty_parameter=1.0e8)
   problem.solve()
   pressure = problem.property_at_centroids("pressure")
""",
)

_add(
    "pressure_gradient",
    """
``pressure_gradient`` is the pressure part of the stress in one momentum
equation of a formulation with a pressure variable.  ``fluid_dynamics`` adds
it, with the viscous stress and the mass equation, for the formulations
``equal_order`` and ``Taylor-Hood``.  To add it yourself, give the momentum
equations it belongs to:

.. code-block:: python

   problem.add_kernel("pressure_gradient", variable=["u", "v"], velocity=["u", "v"], pressure="pressure")
""",
)

_add(
    "mass_conservation",
    """
``mass_conservation`` is the mass equation, on the pressure variable.  With
equal-order interpolation it includes the pressure stabilisation, whose
momentum residual it builds from the momentum kernels of the same velocities.
The Taylor-Hood element, a first-order pressure with quadratic velocities,
takes no stabilisation:

.. code-block:: python

   problem.add_kernel("mass_conservation", variable="pressure", velocity=["u", "v"])
   problem.add_boundary_condition("mass_flux", variable="pressure", boundary=["left", "right", "bottom", "top"], velocity=["u", "v"])

An enclosed flow, whose boundaries all prescribe the velocity, fixes its
pressure up to a constant only.  The solve gives that pressure a mean of
zero, unless a ``point_Dirichlet`` holds it at a point.
""",
)

_add(
    "momentum_stabilization",
    """
``momentum_stabilization`` adds the streamline upwind term to one momentum
equation of a flow with inertia.  Like ``mass_conservation``, it builds the
momentum residual from the kernels of the velocities, the pressure gradient
included:

.. code-block:: python

   problem.add_kernel("momentum_stabilization", variable=["u", "v"], velocity=["u", "v"])
""",
)

_add(
    "mass_flux",
    """
``mass_flux`` adds to the mass equation the flow through the boundary,
computed from the discrete velocity.  Apply it on every boundary without a
prescribed pressure.  The ``fluid_dynamics`` physics applies it on every side
set:

.. code-block:: python

   problem.add_boundary_condition("mass_flux", variable="pressure", boundary=["inlet", "outlet", "walls"], velocity=["u", "v"])
""",
)

_add(
    "point_Dirichlet",
    """
``point_Dirichlet`` fixes a variable at the single entity nearest to a given
point.  It sets, for example, the pressure level of an enclosed flow:

.. code-block:: python

   problem.add_boundary_condition("point_Dirichlet", variable="pressure", point=[0.5, 0.0], value=0.0)
""",
)

# ---------------------------------------------------------------------------
# Contact between bodies, eigenstrains and creep
# ---------------------------------------------------------------------------
_add(
    "gap_heat_transfer",
    r"""
``gap_heat_transfer`` transfers heat across a thin gap between two bodies
meshed separately, such as a shaft and the sleeve around it.  Each
integration point of ``primary``, the primary surface, is paired with the
closest point of ``secondary``.  The heat flux
:math:`h_g (T_s - T_p)`, with the gap conductance :math:`h_g` in
:math:`\mathrm{W/(m^2\,K)}` and the temperatures :math:`T_s` and :math:`T_p`
of the secondary and primary surfaces, enters the primary body, and the same
heat leaves the secondary body.  So the condition conserves energy on
matching and non-matching meshes.  The conductance is a number or a
function, and radiation is added when both emissivities are positive:

.. code-block:: python

   problem.add_boundary_condition("gap_heat_transfer", variable="T", primary=["shaft_outer"], secondary=["sleeve_inner"], gap_conductance=5000.0)

In the input, the same gap is an interface of ``heat_conduction``:

.. code-block:: yaml

   interfaces:
     gap: {gap_heat_transfer: {gap_conductance: 5 kW/(m^2*K)}, primary: shaft_outer, secondary: sleeve_inner}
""",
)

_add(
    "out_of_plane_stress",
    r"""
``out_of_plane_stress`` is the axial equation of generalized plane strain, on
the uniform strain ``strain_zz``: the integral of the axial stress
:math:`\sigma_{zz}` over the section balances the axial force, which a
``body_force`` of :math:`F/A` on the same variable gives, with the force
:math:`F` and the area :math:`A` of the section.  In the input,
``solid_mechanics`` adds it for ``formulation: generalized_plane_strain``, and
the key ``axial_force`` of ``loads`` gives :math:`F`:

.. code-block:: python

   problem.add_kernel("out_of_plane_stress", variable="strain_zz")
""",
)

_add(
    "uniform_field",
    """
``uniform_field`` makes a variable one unknown on the whole mesh, as the
uniform axial strain of generalized plane strain is.  Every node becomes a
copy of the first, and the equations of all are added into one:

.. code-block:: python

   problem.add_boundary_condition("uniform_field", variable="strain_zz")
""",
)

_add(
    "mortar_contact",
    r"""
``mortar_contact`` keeps two surfaces of a two-dimensional problem from
passing through each other.  The contact pressure :math:`p_c`, a variable on
the nodes of the secondary surface, and the weighted gap :math:`g` satisfy
the complementarity conditions :math:`g \ge 0`, :math:`p_c \ge 0` and
:math:`p_c g = 0`, which Newton's method solves with an active set.  With a
``friction_coefficient`` the tangential traction, a second variable, follows
Coulomb's law.  The surfaces need not match, and they may slide.
``stiffness_scale``, of the order of :math:`E/h` with Young's modulus
:math:`E` and the element size :math:`h`, changes the convergence and leaves
the solution unchanged.  In the input, a contact interface of
``solid_mechanics`` adds it, such as
``joint: {contact: {friction_coefficient: 0.3}, primary: punch_face, secondary: block_top}``
in ``interfaces``:

.. code-block:: python

   problem.add_variable("contact_pressure")
   problem.add_boundary_condition("mortar_contact", variable="contact_pressure", primary="punch_face", secondary=["block_top"], displacement=["displacement_x", "displacement_y"], stiffness_scale=1e13)
""",
)

_add(
    "truss",
    r"""
``truss`` is the axial force of the bars of a line mesh in a space of one,
two or three dimensions, :math:`N = E A\, \mathbf{t} \cdot \partial
\mathbf{u}/\partial s`, with no bending.  Here :math:`N` is the axial force in
:math:`\mathrm{N}`, :math:`E` Young's modulus, :math:`A` the area of the bar,
:math:`\mathbf{t}` the unit tangent of the bar, :math:`\mathbf{u}` the
displacement and :math:`s` the length along the bar.  One call adds the
equation of every displacement.  In the input, ``solid_mechanics`` adds it for
``formulation: truss``, with ``cross_section: {area: ...}``:

.. code-block:: python

   problem.add_kernel("truss", displacement=["displacement_x", "displacement_y", "displacement_z"], Young_modulus=2e11, area=1e-4)
""",
)

_add(
    "shell",
    """
``shell`` is a shell of flat facets on a quadrilateral surface mesh in three
dimensions: membrane, Mindlin bending and transverse shear in the axes of
each facet, with the rotation about the normal tied to the rotation of the
membrane.  The unknowns are the displacements and the rotations about the
global axes.  The section is that of ``plate_first_order`` given by its
material, so a ``Young_modulus`` that is an expression of the height ``z``
gives a graded section, and ``temperature``, ``linear_expansion_coefficient``
and ``stress_free_temperature`` give a thermal strain.  The second instance
integrates the transverse shear alone at the centre of the element, which
removes shear locking.  In the input, ``solid_mechanics`` adds both for
``formulation: shell``, with its ``thickness``:

.. code-block:: python

   options = dict(displacement=["displacement_x", "displacement_y", "displacement_z"], rotation=["rotation_x", "rotation_y", "rotation_z"], Young_modulus=4.32e8, Poisson_ratio=0.0, thickness=0.25)
   problem.add_kernel("shell", shear_treatment="exclude", **options)
   problem.add_kernel("shell", shear_treatment="only", quadrature="midpoint", integration="reduced", **options)
""",
)

_add(
    "cohesive_zone",
    r"""
``cohesive_zone`` bonds two surfaces of a two-dimensional problem that
coincide at the start, by a bilinear traction-separation law.  The traction
rises with the stiffness :math:`K` in :math:`\mathrm{Pa/m}` to the
``cohesive_strength``, then softens to zero, so that the work of separation
per unit area is the ``fracture_energy``.  The damage does not heal, and a closing zone
keeps its full stiffness.  The surfaces need not match.  In the input, a
cohesive zone interface adds it, such as
``glue: {cohesive_zone: {cohesive_strength: 3 MPa, fracture_energy: 100 J/m^2}, primary: lower_top, secondary: upper_bottom}``
in ``interfaces``, with :math:`K = 50 E/h`, Young's modulus :math:`E` and the
mean length :math:`h` of the sides of the secondary surface:

.. code-block:: python

   problem.add_boundary_condition("cohesive_zone", variable="displacement_x", primary="lower_top", secondary=["upper_bottom"], displacement=["displacement_x", "displacement_y"], cohesive_strength=3e6, fracture_energy=100.0, cohesive_stiffness=2.5e13)
""",
)

_add(
    "phase_field_damage",
    r"""
``phase_field_damage`` is the damage equation of phase-field fracture (AT2),
:math:`-G_c l \nabla^2 d + (G_c/l + 2H)\, d = 2H`, with the damage :math:`d`,
0 intact and 1 broken, the fracture energy :math:`G_c` in
:math:`\mathrm{J/m^2}`, the length scale :math:`l` in :math:`\mathrm{m}` and
the history :math:`H` in :math:`\mathrm{J/m^3}` of the tensile elastic
energy, which the stress object stores as ``fracture_driving_energy``.  The
stress object degrades the tensile energy by :math:`(1 - d)^2`.  In the input,
``solid_mechanics`` adds it for the properties ``fracture_energy`` and
``phase_field_length``, such as ``fracture_energy: 2.7 kJ/m^2`` and
``phase_field_length: 10 mm``:

.. code-block:: python

   problem.add_kernel("phase_field_damage", variable="damage", fracture_energy=2.7e3, phase_field_length=0.01)
""",
)

_add(
    "thermal_expansion_eigenstrain",
    r"""
``thermal_expansion_eigenstrain`` is the thermal strain of an isotropic
material,
:math:`\boldsymbol{\varepsilon}_{\mathrm{th}} = \alpha(T) (T - T_0) \mathbf{I}`,
with the linear expansion coefficient :math:`\alpha` in :math:`\mathrm{1/K}`,
the temperature :math:`T` in K, the stress-free temperature :math:`T_0` in K
and the identity :math:`\mathbf{I}`.  The coefficient is the secant (mean)
coefficient between :math:`T_0` and :math:`T`: a constant, a function, or an
expression of the temperature, the other fields and the coordinates.  It is
stored as a property under ``property_name``, so that
``small_strain_stress`` subtracts it from the total strain:

.. code-block:: python

   problem.add_property("thermal_expansion_eigenstrain", temperature="T", linear_expansion_coefficient=1.0e-5, stress_free_temperature=293.15, property_name="thermal_strain")

   # A coefficient that grows with the temperature.
   problem.add_property("thermal_expansion_eigenstrain", temperature="T", linear_expansion_coefficient="1.0e-5 + 4.0e-9*T", stress_free_temperature=293.15, property_name="hot_strain")
""",
)

_add(
    "small_strain_stress",
    r"""
``small_strain_stress`` computes the stress of an isotropic elastic solid
from the total strain minus the listed eigenstrains and, if a creep law is
given, the creep strain.  It integrates the creep strain by a backward Euler
radial return and stores it between time steps.  It provides the property
that ``stress_divergence`` reads, and one instance supplies the stress to the
equations of every displacement:

.. code-block:: python

   for name in ("displacement_x", "displacement_y"):
       problem.add_variable(name)
   problem.add_property("small_strain_stress", displacement=["displacement_x", "displacement_y"], formulation="plane_stress", Young_modulus=200.0e9, Poisson_ratio=0.3)
   problem.add_kernel("stress_divergence", displacement=["displacement_x", "displacement_y"])

``formulation`` selects plane stress, plane strain, axisymmetric
:math:`(r, z)`, three-dimensional, or ``axisymmetric_1d``, the radial slice of
a long body with a uniform ``strain_zz`` (generalized plane strain).
Young's modulus and Poisson's ratio are numbers, expressions or the
properties of another property object.  A thermal strain is an eigenstrain of
``thermal_expansion_eigenstrain``.  A creep law is an expression of
``von_Mises_stress``, ``temperature``, ``grain_size`` and named constants:

.. code-block:: python

   creep_law = "A * von_Mises_stress^n * exp(-Q / temperature)"
   problem.add_property("small_strain_stress", displacement=["displacement_x", "displacement_y"], formulation="plane_strain", Young_modulus=2.0e11, Poisson_ratio=0.3, eigenstrain_names=["thermal_strain"], creep_rate=creep_law, constants={"A": 1e-30, "n": 3.0, "Q": 2.0e4}, temperature="T")
""",
)

_add(
    "parsed",
    r"""
``parsed`` declares a scalar property given by an expression of the fields,
the functions, the element fields and the properties added before it.  It
adds a correlation, such as a conductivity :math:`k(T)`, without C++ code,
and Newton's method receives its exact derivative with respect to the
fields:

.. code-block:: python

   problem.add_property("parsed", property_name="thermal_conductivity", expression="k0*(1 + b*(temperature - 300))", constants={"k0": 20.0, "b": 1.0e-3})

The ``heat_conduction`` physics then reads the property
``thermal_conductivity``.  In the input, the same conductivity is a formula of
the property, ``thermal_conductivity: "[20 W/(m*K)]*(1 + [1e-3 1/K]*(temperature - [300 K]))"``.

``parsed`` is also the counterpart of ``constant`` for a property that varies
through the body only, as a formula of :math:`x`, :math:`y`, :math:`z` and
:math:`t` or the name of a registered function of them:

.. code-block:: python

   problem.add_function("k_of_x", lambda x, y, z, t: 50.0 * (1.0 + x))
   problem.add_property("parsed", property_name="conductivity", expression="k_of_x")
""",
)

_add(
    "parsed_eigenstrain",
    """
``parsed_eigenstrain`` is an eigenstrain, a stress-free strain such as
swelling or a measured thermal strain curve, given by an expression, for the
``eigenstrain_names`` of ``small_strain_stress``.  A thermal strain given by
its expansion coefficient is ``thermal_expansion_eigenstrain``.  A volumetric
swelling that grows with the temperature, zero at 293.15 K:

.. code-block:: python

   problem.add_property("parsed_eigenstrain", property_name="swelling", expression="2.0e-5*(temperature - 293.15)", strain_type="volumetric", formulation="plane_strain")
   problem.add_property("small_strain_stress", displacement=["displacement_x", "displacement_y"], formulation="plane_strain", Young_modulus=2.0e11, Poisson_ratio=0.3, eigenstrain_names=["swelling"])

With ``stress_free_state={"temperature": 293.15}`` the expression is shifted
so that it vanishes in that state, which avoids repeating the reference
value.
""",
)

_add(
    "parsed_tensor",
    """
``parsed_tensor`` declares a property of several components, each an
expression of the fields and their gradients.  The heat flux
:math:`-k \\nabla T` of a conductivity :math:`k = 45\\ \\mathrm{W/(m\\,K)}` on
a plane mesh, with :math:`T` the temperature in K, as a property of two
components that a postprocessor reads:

.. code-block:: python

   problem.add_property("parsed_tensor", property_name="heat_flux", components=["-45*grad_x(temperature)", "-45*grad_y(temperature)"])
""",
)

_add(
    "finite_strain_stress",
    """
``finite_strain_stress`` is the stress at large strain, for equations written
on the undeformed mesh.  It provides the first Piola-Kirchhoff stress
``first_Piola_Kirchhoff_stress``, which ``stress_divergence`` reads with
``stress_property``.  Its material laws are those of
``small_strain_stress``, creep included, carried to finite rotation, or a
hyperelastic law given by ``strain_energy``: ``neo-Hookean``,
``Saint_Venant_Kirchhoff`` or the energy as an expression.  A neo-Hookean solid in
plane strain:

.. code-block:: python

   problem.add_property("finite_strain_stress", displacement=["displacement_x", "displacement_y"], formulation="plane_strain", Young_modulus=1.0e6, Poisson_ratio=0.45, strain_energy="neo-Hookean")
   problem.add_kernel("stress_divergence", displacement=["displacement_x", "displacement_y"], stress_property="first_Piola_Kirchhoff_stress")

A plate in plane stress with an energy of your own, whose stretch of the
thickness the code finds at each point:

.. code-block:: python

   energy = "shear_modulus/2*(I_C - 3) - shear_modulus*log(J) + first_Lame_parameter/4*(J^2 - 1 - 2*log(J))"
   problem.add_property("finite_strain_stress", displacement=["displacement_x", "displacement_y"], formulation="plane_stress", Young_modulus=1.0e6, Poisson_ratio=0.45, strain_energy=energy)
""",
)

_add(
    "table",
    """
``table`` gives a scalar property by its values at the rows of one argument,
linear between them, such as a Young modulus that falls with the temperature:

.. code-block:: python

   problem.add_property("table", property_name="Young_modulus", argument="temperature", argument_values=[300.0, 600.0], values=[96.0e9, 83.0e9])

In the input, a table of a property lowers onto this object (see
:ref:`input-tables`):

.. code-block:: yaml

   properties:
     Young_modulus:
       table:
         temperature: {unit: K, values: [300, 600]}
         Young_modulus: {unit: GPa, values: [96, 83]}
""",
)

_add(
    "property_scaling",
    """
``property_scaling`` multiplies the properties computed by the property
objects added before it by constant factors, so that a parameter study
scales a correlation without a change to the object that computes it:

.. code-block:: python

   problem.add_property("property_scaling", property_factors={"thermal_conductivity": 1.1}, block=["fuel"])
""",
)

# ---------------------------------------------------------------------------
# Physics and couplings
# ---------------------------------------------------------------------------
_add(
    "symmetry",
    """
``symmetry`` models a plane of symmetry of the body and of its loads, so that
only one side of the plane is meshed.  The displacement normal to the plane
is zero and the tangential displacements are free.  The side set must lie in
a plane normal to a coordinate axis, which the condition finds from the
coordinates of its nodes:

.. code-block:: python

   # One condition per plane, each normal to a coordinate axis.
   for side in ("left", "bottom"):
       problem.add_boundary_condition("symmetry", side, variable=["displacement_x", "displacement_y"])

In the input, the word ``symmetry`` takes the place of the conditions of a
boundary, and each physics applies its own condition there:

.. code-block:: yaml

   boundary_conditions:
     left: symmetry
     bottom: symmetry
""",
)

_add(
    "heat_conduction",
    r"""
The bus bar of Example 5.4.3 of [Reddy2024]_ generates
:math:`1\,\mathrm{MW/m^3}`, has its left and right sides held at
:math:`40` and :math:`10\,^\circ\mathrm{C}`, and loses heat by convection
through its top side (``examples/bus_bar.py``).  In Python, the input reads:

.. code-block:: python

   import dualmesh

   bar = dualmesh.Problem(
       {"mesh": {"rectangle": {"size": ["0.1 m", "0.05 m"], "cells": [10, 5]}}, "method": "DMCDM"}
   )
   bar.physics("heat_conduction")
   bar.properties(thermal_conductivity="20 W/(m*K)", volumetric_heat_source="1 MW/m^3")
   bar.boundary_conditions("left", temperature="40 degC")
   bar.boundary_conditions("right", temperature="10 degC")
   bar.boundary_conditions(
       "top",
       convection={"heat_transfer_coefficient": "75 W/(m^2*K)", "ambient_temperature": "0 degC"},
   )
   bar.postprocessors("temperature_bottom", value="temperature", point=["0.05 m", "0 m"])
   solution = bar.solve()

In a case file it reads:

.. code-block:: yaml

   mesh:
     rectangle: {size: [0.1 m, 0.05 m], cells: [10, 5]}
   method: DMCDM
   physics:
     heat_conduction: {}
   properties:
     thermal_conductivity: 20 W/(m*K)
     volumetric_heat_source: 1 MW/m^3
   boundary_conditions:
     left: {temperature: 40 degC}
     right: {temperature: 10 degC}
     top:
       convection: {heat_transfer_coefficient: 75 W/(m^2*K), ambient_temperature: 0 degC}
   postprocessors:
     temperature_bottom: {value: temperature, point: [0.05 m, 0 m]}

The temperature at the middle of the bottom edge is
:math:`83.142\,^\circ\mathrm{C}`, the value of the book.  The key
``heat_flux`` of a boundary prescribes the outward heat flux
:math:`\mathbf{n} \cdot \mathbf{q}` in :math:`\mathrm{W/m^2}`, with
:math:`\mathbf{q}` the heat flux and :math:`\mathbf{n}` the outward unit
normal, so a heater is a negative ``heat_flux``.  The key ``radiation`` takes
``emissivity`` and ``ambient_temperature``, as in
``radiation: {emissivity: 0.8, ambient_temperature: 293 K}``.  A transient run
takes ``density``, ``specific_heat_capacity`` and an initial ``temperature``,
and a conductivity that differs between blocks is a mapping of the blocks to
values (see :ref:`input-properties`).

At the developer layer,
``problem.add_physics("heat_conduction", thermal_conductivity=20.0)`` adds the
physics with the parameters of the tables above, and its
``add_boundary_condition`` takes a condition as text, such as
``"temperature = 313.15"``.
""",
)

_add(
    "general_form_PDE",
    r"""
``general_form_PDE`` solves equations written as they are printed.  The
fields are named in ``variables`` and the equations in ``equations``, with
:math:`\partial u / \partial t` written ``du/dt``, :math:`\nabla u` written
``grad(u)``, the divergence :math:`\nabla \cdot` written ``div`` and the
Laplacian :math:`\nabla^2` written ``laplacian``.  A nonlinear diffusion
equation coupled to a Poisson equation for the fields :math:`u` and
:math:`w`, with the constant :math:`k = 2`,

.. math::

   \frac{\partial u}{\partial t} - \nabla \cdot \left[ \left( 1 + |\nabla u|^2 \right) \nabla u \right] = w - u^3 ,
   \qquad
   -\nabla \cdot \left( k \nabla w \right) = 1 ,

reads:

.. code-block:: python

   pde = problem.add_physics(
       "general_form_PDE",
       variables=["u", "w"],
       k=2.0,
       grad_u_squared="dot(grad(u), grad(u))",
       equations=[
           "du/dt - div((1 + grad_u_squared)*grad(u)) = w - u^3",
           "-div(k*grad(w)) = 1",
       ],
   )
   pde.add_boundary_condition("u = 0", boundary=["left", "right"])
   pde.add_boundary_condition("-k*dw/dn = 2*(w - 1)", boundary="top")

Every keyword that is not a parameter is a definition: ``k`` is a named
constant and ``grad_u_squared`` a named expression.  Each equation is matched
to the field it governs.  Everything inside ``div`` is the flux
:math:`\mathbf{F}`, which a boundary condition prescribes as
:math:`\mathbf{n} \cdot \mathbf{F}` along the outward unit normal
:math:`\mathbf{n}`, written out (``-k*dw/dn``) or as ``normal_flux``.

An equation of a scalar field may instead be given by its coefficients, in

.. math::

   m \frac{\partial^2 u}{\partial t^2} + d \frac{\partial u}{\partial t} + \nabla \cdot \left( -c \nabla u - \boldsymbol{\alpha} u + \boldsymbol{\gamma} \right) + \boldsymbol{\beta} \cdot \nabla u + a u = f ,

with :math:`m` the mass coefficient, :math:`d` the damping (or mass)
coefficient, :math:`c` the diffusion coefficient, :math:`\boldsymbol{\alpha}`
the conservative flux convection coefficient, :math:`\boldsymbol{\gamma}` the
conservative flux source, :math:`\boldsymbol{\beta}` the convection
coefficient, :math:`a` the absorption coefficient and :math:`f` the source
term.  These symbols name the parameters of this physics only:

.. code-block:: python

   pde = problem.add_physics("general_form_PDE", variables="u", c="1 + 0.5*u", beta=[1.0, 0.5], a=2.0, f="sin(pi*y)")

With several fields, each coefficient is a dict keyed by the field of the
equation, and a value that is itself a dict couples the equation to other
fields: ``a={"u": {"u": 2.0, "w": -1.0}}`` is the term :math:`2u - w` of the
equation of :math:`u`.
""",
)

_add(
    "parsed_kernel",
    r"""
``parsed_kernel`` adds one term to the equation of ``variable`` in the form
:math:`\nabla \cdot \mathbf{F} = s`, with the flux :math:`\mathbf{F}`
(``flux``) and the source :math:`s` (``source``) given as expressions of the
fields and their gradients.  ``general_form_PDE`` generates it from the
equations.  A nonlinear diffusion term:

.. code-block:: python

   problem.add_kernel("parsed_kernel", variable="u", flux=["-(1 + u^2)*grad_x(u)", "-(1 + u^2)*grad_y(u)"], source="sin(x)")
""",
)

_add(
    "solid_mechanics",
    r"""
A steel wrench held at its jaws and pulled at its grip by a hand force of
:math:`150\,\mathrm{N}`, spread as a traction of :math:`250\,\mathrm{kPa}`
over the :math:`600\,\mathrm{mm^2}` of the grip (``examples/wrench``), on a
mesh file in m:

.. code-block:: python

   import dualmesh

   tool = dualmesh.Problem({"mesh": {"file": "wrench.msh", "length_unit": "m"}})
   tool.physics("solid_mechanics")
   tool.properties(Young_modulus="200 GPa", Poisson_ratio=0.3)
   tool.boundary_conditions("jaws", displacement=["0 m", "0 m", "0 m"])
   tool.boundary_conditions("grip", traction=["0 Pa", "-250 kPa", "0 Pa"])
   tool.postprocessors("reaction", flow="traction_y", boundary="jaws")
   solution = tool.solve()

The mesh of three dimensions sets the formulation ``three_dimensional``, and
the fields are ``displacement``, with ``displacement_x``, ``displacement_y``
and ``displacement_z``.  A plane mesh takes ``formulation: plane_stress`` or
``formulation: plane_strain``.  A boundary takes ``traction``, the traction
:math:`\boldsymbol{\sigma} \mathbf{n}` in Pa, with the Cauchy stress
:math:`\boldsymbol{\sigma}` and the outward unit normal :math:`\mathbf{n}`,
``total_force`` in N, spread over the boundary, ``surface_pressure`` in Pa,
``fixed: true``, or the word ``symmetry`` (see
:ref:`input-boundary-conditions`).

The structural formulations reduce a thin body to its mid-surface or its
axis, and take their loads in the section ``loads``.  A cantilever
Timoshenko beam of length :math:`2\,\mathrm{m}` under a line load:

.. code-block:: yaml

   mesh:
     segment: {length: 2 m, cells: 64}
   physics:
     solid_mechanics:
       formulation: beam
       theory: Timoshenko
       cross_section: {width: 0.1 m, height: 0.2 m}
   properties:
     Young_modulus: 200 GPa
     Poisson_ratio: 0.3
   boundary_conditions:
     left: {fixed: true}
   loads:
     line_load: 10 kN/m
   postprocessors:
     tip: {value: displacement_z, point: [2 m]}

A beam has the fields ``displacement``, with ``displacement_x`` and
``displacement_z``, and ``bending_moment``, or ``section_rotation_x`` with
``beam_formulation: displacement``.  A plate has ``displacement``, with three
components, and ``section_rotation``.  A circular plate has
``displacement_r``, ``displacement_z`` and ``section_rotation_r`` (first-order
theory) or ``radial_bending_moment`` (classical theory).  The section follows
from the material at every point, by integration of its law through the
thickness, so a graded ``Young_modulus`` is a formula of ``z``, the height
above the mid-surface, such as ``"[200 GPa]*(1 + 0.5*z/[0.01 m])"``.

At the developer layer, the physics object that
:meth:`dualmesh.engine.Problem.add_physics` returns gives the stress of a
structure at a height through its section:

.. code-block:: python

   top = plate.stress(z="top")        # sigma_xx, sigma_yy, sigma_xy at the element centres
   bottom = beam.stress(z=-0.05)      # sigma_xx at 5 cm below the axis
""",
)

_add(
    "fluid_dynamics",
    r"""
The lid-driven cavity on a square of side :math:`L = 1\,\mathrm{m}` at the
Reynolds number :math:`Re = \rho U L / \mu = 1000`, with the density
:math:`\rho = 1000\,\mathrm{kg/m^3}`, the lid speed
:math:`U = 1\,\mathrm{m/s}` and the dynamic viscosity
:math:`\mu = 1\,\mathrm{Pa\,s}`.  The walls come after the lid, so that the
two top corners take the velocity of the walls:

.. code-block:: python

   import dualmesh

   cavity = dualmesh.Problem({"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [32, 32]}}})
   cavity.physics("fluid_dynamics")
   cavity.properties(density="1000 kg/m^3", dynamic_viscosity="1 Pa*s")
   cavity.boundary_conditions("top", velocity=["1 m/s", "0 m/s"])
   for wall in ("left", "right", "bottom"):
       cavity.boundary_conditions(wall, velocity=["0 m/s", "0 m/s"])
   cavity.postprocessors(
       "centreline", value="velocity_x", line={"from": ["0.5 m", "0 m"], "to": ["0.5 m", "1 m"], "count": 101}
   )
   cavity.output(file="cavity", fields=["velocity", "pressure"])
   solution = cavity.solve()

In a case file it reads:

.. code-block:: yaml

   mesh:
     rectangle: {size: [1 m, 1 m], cells: [32, 32]}
   physics:
     fluid_dynamics: {}
   properties:
     density: 1000 kg/m^3
     dynamic_viscosity: 1 Pa*s
   boundary_conditions:
     top: {velocity: [1 m/s, 0 m/s]}
     left: {velocity: [0 m/s, 0 m/s]}
     right: {velocity: [0 m/s, 0 m/s]}
     bottom: {velocity: [0 m/s, 0 m/s]}
   postprocessors:
     centreline: {value: velocity_x, line: {from: [0.5 m, 0 m], to: [0.5 m, 1 m], count: 101}}
   output:
     file: cavity
     fields: [velocity, pressure]

The flow takes the formulation ``equal_order`` on the linear cells of a
generated mesh, and so the method DMCDM.  The solve ramps the speed of the lid
up from rest when Newton's method needs it.  An enclosed flow has its pressure
up to a constant, which the solve fixes by a mean of zero.
""",
)

_add(
    "thermal_expansion",
    r"""
A problem with ``heat_conduction`` and ``solid_mechanics`` takes this coupling
when its properties hold ``linear_expansion_coefficient`` and
``stress_free_temperature``.  A steel plate heated inside, held at
:math:`300\,\mathrm{K}` and clamped on its left side, and cooled by air on its
top side:

.. literalinclude:: ../../examples/heated_plate.yaml
   :language: yaml

In Python, ``dualmesh.Problem("examples/heated_plate.yaml").solve()`` reads
and solves the case file.  The thermal strain is
:math:`\alpha(T)\,(T - T_0)` in every direction, with :math:`\alpha` the
secant linear expansion coefficient in :math:`\mathrm{1/K}`, :math:`T` the
temperature in K and :math:`T_0` the stress-free temperature in K.
""",
)

_add(
    "nonisothermal_flow",
    r"""
A problem with ``fluid_dynamics`` and ``heat_conduction`` takes this coupling,
so the flow carries the heat.  With the section ``gravity`` and the properties
``volumetric_expansion_coefficient`` and ``reference_temperature``, it also
takes the Boussinesq buoyancy.  Air in a square cavity of side
:math:`0.1\,\mathrm{m}`, whose left wall is :math:`0.1\,\mathrm{K}` warmer
than its right wall:

.. code-block:: python

   import dualmesh

   air = dualmesh.Problem({"mesh": {"rectangle": {"size": ["0.1 m", "0.1 m"], "cells": [32, 32]}}})
   air.physics("fluid_dynamics")
   air.physics("heat_conduction")
   air.properties(
       thermal_conductivity="0.0263 W/(m*K)",
       density="1.177 kg/m^3",
       specific_heat_capacity="1007 J/(kg*K)",
       dynamic_viscosity="1.854e-5 Pa*s",
       volumetric_expansion_coefficient="0.003333 1/K",
       reference_temperature="300 K",
   )
   air.gravity(["0 m/s^2", "-9.81 m/s^2"])
   for wall in ("left", "right", "bottom", "top"):
       air.boundary_conditions(wall, velocity=["0 m/s", "0 m/s"])
   air.boundary_conditions("left", temperature="300.05 K")
   air.boundary_conditions("right", temperature="299.95 K")
   air.postprocessors("heat_in", flow="heat_flux", boundary="left")
   solution = air.solve()

The example ``examples/natural_convection`` solves the benchmark of
[DeVahlDavis1983]_ in the same way, on a mesh file whose cells cluster at the
walls.
""",
)

_add(
    "parsed_state",
    """
``parsed_state`` keeps internal states at each integration point, each with
its rate law, and declares each as a property of its name. The trapped
concentration ``trapped`` of a solute ``c`` in mol/m^3, with the trapping rate
2 1/s and the release rate 0.5 1/s, starting empty:

.. code-block:: python

   states = problem.add_property("parsed_state", states=["trapped"], rates=["2*c - 0.5*trapped"], rate_derivatives=["-0.5"], initial_values=[0.0])
""",
)
