Lid-driven cavity at Re = 1000
==============================

This page compares the centerline velocities of the lid-driven cavity with the
fine-grid solution of Erturk, Corke and Gokcol [Erturk2005]_.  It uses the
finite element method (FEM) and the dual mesh control domain method (DMCDM).

The problem
-----------

The square of side :math:`1\ \mathrm{m}` holds a fluid whose top side, the
lid, slides at :math:`1\ \mathrm{m/s}`, while the other sides are at rest.
With the density :math:`\rho = 1000\ \mathrm{kg/m^3}` and the dynamic
viscosity :math:`\mu = 1\ \mathrm{Pa\,s}`, the Reynolds number
:math:`Re = \rho U L / \mu`, with the lid speed :math:`U` and the side
:math:`L`, is 1000.  The steady flow is one large vortex with two smaller ones
in the lower corners.  [Erturk2005]_ solved it on a :math:`601 \times 601` grid
and tabulated the velocity :math:`v_x` along the vertical centerline
:math:`x = 0.5` and :math:`v_y` along the horizontal centerline
:math:`y = 0.5` (their Tables 6 and 7).  Every method is compared with these
23 values of each profile, by the largest difference, on uniform meshes of
:math:`n \times n` ``Quad4`` elements.

The setup
---------

The steady flow of the equal-order formulation on the :math:`128 \times 128`
mesh, with the velocity :math:`v_x` along the vertical centerline as a line
postprocessor:

.. code-block:: python

   import dualmesh

   flow = dualmesh.Problem()
   flow.mesh(rectangle={"size": ["1 m", "1 m"], "cells": [128, 128]})
   flow.method("DMCDM")  # Or "FEM"
   flow.physics("fluid_dynamics", formulation="equal_order")
   flow.properties(density="1000 kg/m^3", dynamic_viscosity="1 Pa*s")
   flow.boundary_conditions("top", velocity=["1 m/s", "0 m/s"])
   # Given last, so that the two top corners belong to the walls
   for wall in ("left", "right", "bottom"):
       flow.boundary_conditions(wall, velocity=["0 m/s", "0 m/s"])
   flow.postprocessors(
       "vertical_centerline", value="velocity_x", line={"from": ["0.5 m", "0 m"], "to": ["0.5 m", "1 m"], "count": 101}
   )
   flow.output(file="cavity", fields=["velocity"])
   solution = flow.solve()
   profile = solution.line("vertical_centerline")

The same input as a case file reads:

.. code-block:: yaml

   mesh:
     rectangle: {size: [1 m, 1 m], cells: [128, 128]}
   method: DMCDM
   physics:
     fluid_dynamics: {formulation: equal_order}
   properties:
     density: 1000 kg/m^3
     dynamic_viscosity: 1 Pa*s
   boundary_conditions:
     top: {velocity: [1 m/s, 0 m/s]}
     left: {velocity: [0 m/s, 0 m/s]}
     right: {velocity: [0 m/s, 0 m/s]}
     bottom: {velocity: [0 m/s, 0 m/s]}
   postprocessors:
     vertical_centerline: {value: velocity_x, line: {from: [0.5 m, 0 m], to: [0.5 m, 1 m], count: 101}}
   output:
     file: cavity
     fields: [velocity]

Where Newton's method does not converge from the Stokes start, the solve
raises the lid speed from rest in steps.  The Taylor-Hood element, with a
quadratic velocity and a linear pressure, takes ``formulation="Taylor-Hood"``
and FEM on ``Quad9`` elements, half as many per side.  The projection time
integration (``time_integration="projection"``) marches the flow from rest on
the :math:`64 \times 64` mesh, with each time step set by the Courant number 0.5 (the distance the flow
travels in a step over the element size), until the velocity changes by less
than :math:`10^{-7}\ \mathrm{m/s}` per second.  It reaches that state by
:math:`t = 150\ \mathrm{s}` with FEM and :math:`t = 160\ \mathrm{s}` with
DMCDM.  The script builds these two runs at the developer layer,
:class:`dualmesh.engine.Problem`, because a generated mesh of the input has
linear cells and a transient run of the input stops at its end time.

Results
-------

.. list-table:: Largest difference from the centerline velocities of
   [Erturk2005]_ (Taylor-Hood: :math:`n/2 \times n/2` ``Quad9`` elements)
   :header-rows: 1
   :widths: 30 14 14 14 14 14

   * - Method
     - :math:`v_x`, :math:`n = 32`
     - :math:`v_x`, 64
     - :math:`v_x`, 128
     - :math:`v_y`, 64
     - :math:`v_y`, 128
   * - DMCDM
     - 0.0382
     - 0.0091
     - 0.0020
     - 0.0106
     - 0.0029
   * - FEM
     - 0.0348
     - 0.0078
     - 0.0015
     - 0.0116
     - 0.0030
   * - FEM, Taylor-Hood
     - 0.0251
     - 0.0052
     - 0.0012
     - 0.0042
     - 0.0011
   * - DMCDM, projection
     -
     - 0.0164
     -
     - 0.0167
     -
   * - FEM, projection
     -
     - 0.0082
     -
     - 0.0128
     -

Both methods converge to the reference at second order.  The difference falls
by a factor of 3.6 to 5.0 each time :math:`n` doubles, and it is below 0.004 on
the :math:`128 \times 128` mesh.  On the same nodes, the Taylor-Hood element
is 1.3 to 1.8 times closer in :math:`v_x` and 2.5 to 2.8 times closer in
:math:`v_y` than the equal-order elements.  On the :math:`64 \times 64` mesh,
the difference of the projection time integration exceeds the difference of
the steady solve by 5 to 10 % with FEM and by a factor of 1.6 to 1.8 with
DMCDM.

.. figure:: ../_static/figures/fluids/cavity_re1000_u.png
   :width: 85%

   Velocity :math:`v_x` along the vertical centerline on the finest mesh of
   every method, with the values of [Erturk2005]_ as circles.

.. figure:: ../_static/figures/fluids/cavity_re1000_v.png
   :width: 85%

   Velocity :math:`v_y` along the horizontal centerline on the finest mesh of
   every method, with the values of [Erturk2005]_ as circles.

.. figure:: ../_static/figures/fluids/cavity_re1000_difference.png
   :width: 85%

   Largest difference from [Erturk2005]_ in either velocity against the
   element size :math:`h`.  For the Taylor-Hood element, :math:`h` is half
   its element.

Reproduce the results
---------------------

1. Run the script:

   .. code-block:: console

      python verification/benchmarks/fluids/run_cavity.py

2. Redraw the figures from the cache:

   .. code-block:: console

      python verification/benchmarks/fluids/run_cavity.py --plot-only
