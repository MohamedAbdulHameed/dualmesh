Physics and couplings
=====================

.. currentmodule:: dualmesh.physics

A physics is a set of equations named in physical terms.  The physics and the
couplings of this page belong to the developer layer.  The input names a
physics in its ``physics`` section and adds the couplings by itself (see
:ref:`input-physics`).  At the developer layer,
:meth:`dualmesh.engine.Problem.add_physics` adds a physics and returns its
object, whose methods add boundary conditions and extra terms to its
equations.  A coupling joins two physics, and
:meth:`dualmesh.engine.Problem.add_coupling` adds it.  :doc:`/syntax/index`
lists the parameters of each physics and coupling type.

The physics object
------------------

.. autosummary::
   :toctree: generated/
   :template: class.rst

   Physics
   Coupling

Physics types
-------------

.. autosummary::
   :toctree: generated/
   :template: class_alone.rst

   HeatConduction
   SolidMechanics
   FluidDynamics
   GeneralFormPDE

Coupling types
--------------

.. autosummary::
   :toctree: generated/
   :template: class_alone.rst

   ThermalExpansion
   NonisothermalFlow

The registry
------------

.. autosummary::
   :toctree: generated/

   registered
   describe
   create
