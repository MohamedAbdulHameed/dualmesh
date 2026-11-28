.. _input:

The input
=========

The input describes a whole simulation as data: the mesh, the physics, the
material properties, the initial and boundary conditions, the time span, the
mesh adaptivity, the quantities to report and the solver settings. You write
it in Python with :class:`dualmesh.Problem`, or as a case file in YAML (YAML
Ain't Markup Language) or TOML (Tom's Obvious Minimal Language). All three
build the same input tree, and the same checks apply to each.

This page is the reference of that tree. It first shows the three ways to write
an input and how to run it. It then describes the values that every section
uses: quantities with units, the standard names, formulas, tables and blocks.
The last part takes the top-level sections in the order of the tree and gives,
for each key, its meaning, its unit, its allowed values and its default.

.. contents::
   :local:
   :depth: 2

.. _input-write-and-run:

Write and run an input
----------------------

The example is a slab of thickness :math:`L = 0.1\,\mathrm{m}` with a thermal
conductivity :math:`k = 45\,\mathrm{W/(m\,K)}` and a uniform volumetric heat
source :math:`s = 1\,\mathrm{MW/m^3}`. Both faces stay at
:math:`300\,\mathrm{K}`. The test ``tests/python/test_front_end.py`` solves
this slab and checks it against the exact temperature
:math:`T(x) = 300\,\mathrm{K} + s\,x\,(L - x)/(2k)`, with :math:`x` the
position across the slab in m.

In Python
~~~~~~~~~

:class:`dualmesh.Problem` holds the tree. ``dualmesh.Problem()`` starts from
nothing, ``dualmesh.Problem(tree)`` takes the tree as a dictionary with the
sections as keys, and ``dualmesh.Problem("case.yaml")`` reads a case file. Each
method sets the section of its name:

.. code-block:: python

   import dualmesh

   slab = dualmesh.Problem()
   slab.mesh(segment={"length": "0.1 m", "cells": 20})
   slab.physics("heat_conduction")
   slab.properties(thermal_conductivity="45 W/(m*K)", volumetric_heat_source="1 MW/m^3")
   slab.boundary_conditions("left", temperature="300 K")
   slab.boundary_conditions("right", temperature="300 K")
   solution = slab.solve()
   temperature = solution.field("temperature")[:, 0]
   x = solution.coordinates("temperature")[:, 0]

:meth:`~dualmesh.Problem.solve` returns a :class:`dualmesh.results` object
with the fields, their node coordinates in m and the postprocessors.
Its argument ``report`` chooses what the solve prints: ``"summary"`` (the
default), ``"full"`` or ``"none"``. :doc:`/user_guide/output` describes the
results.

.. list-table:: The methods of :class:`dualmesh.Problem` and the sections they set
   :header-rows: 1
   :widths: 30 70

   * - Section
     - Python
   * - ``mesh``
     - ``mesh(**entry)``, such as ``mesh(segment={...})``
   * - ``method``
     - ``method(name)``
   * - ``physics``
     - ``physics(name, **options)``, once per physics
   * - ``functions``
     - ``functions(head, formula=..., unit=...)``, once per function
   * - ``properties``
     - ``properties(**values)``
   * - ``gravity``
     - ``gravity([...])``
   * - ``models``
     - ``models(name, **entry)``, once per model
   * - ``initial_conditions``
     - ``initial_conditions(**values)``
   * - ``boundary_conditions``
     - ``boundary_conditions(boundary, **values)``, once per boundary, or
       ``boundary_conditions(boundary, "symmetry")``
   * - ``interfaces``
     - ``interfaces(name, **entry)``, once per interface
   * - ``loads``
     - ``loads(**values)``
   * - ``time``
     - ``time(end_time=..., time_step=..., step_control={...})``
   * - ``eigenvalues``
     - ``eigenvalues(count=..., near=..., relative_tolerance=...)``
   * - ``buckling``
     - ``buckling(count=...)``
   * - ``sensitivities``
     - ``sensitivities(objective=..., parameters=[...])``
   * - ``mesh_adaptivity``
     - ``mesh_adaptivity(**values)``
   * - ``postprocessors``
     - ``postprocessors(name, **definition)``, once per postprocessor. The key
       ``from`` of a line is ``from_``, since ``from`` is a word of Python.
   * - ``output``
     - ``output(file, fields, step_interval)``
   * - ``solver``
     - ``solver(**values)``

A second call of ``physics``, ``functions``, ``properties``, ``models``,
``initial_conditions``, ``interfaces``, ``loads``, ``postprocessors`` or
``solver`` adds its keys to those of the first, and a key given again replaces
its earlier value. A second call of ``boundary_conditions`` for the same
boundary adds its keys to that boundary. A second call of ``mesh``,
``method``, ``gravity``, ``time``, ``eigenvalues``, ``buckling``,
``sensitivities``, ``mesh_adaptivity`` or ``output`` replaces the whole
section.

Each call checks its own section at once, so a wrong key stops the script at
the line that gives it, and the problem keeps its earlier state. The checks
that join several sections, such as a property that a physics needs, run in
:meth:`~dualmesh.Problem.solve`. The checks of most sections read the
boundaries, the blocks or the coordinates of the mesh, so the mesh comes
before them, and a call such as ``properties`` before the mesh stops with a
message that names the call. Only ``method``, ``time``, ``eigenvalues``,
``buckling``, ``sensitivities`` and ``solver`` may come before the mesh. A
tree given to ``dualmesh.Problem(tree)`` is checked section by section, as the
calls are.

In a case file
~~~~~~~~~~~~~~

A case file holds the same tree, with one top-level key per section. In YAML
the slab reads:

.. code-block:: yaml

   mesh:
     segment:
       length: 0.1 m
       cells: 20
   physics:
     heat_conduction: {}
   properties:
     thermal_conductivity: 45 W/(m*K)
     volumetric_heat_source: 1 MW/m^3
   boundary_conditions:
     left:
       temperature: 300 K
     right:
       temperature: 300 K

In TOML it reads:

.. code-block:: toml

   [mesh.segment]
   length = "0.1 m"
   cells = 20

   [physics.heat_conduction]

   [properties]
   thermal_conductivity = "45 W/(m*K)"
   volumetric_heat_source = "1 MW/m^3"

   [boundary_conditions.left]
   temperature = "300 K"

   [boundary_conditions.right]
   temperature = "300 K"

A physics without options is an empty mapping: ``{}`` in YAML and a table
header alone in TOML.

The file name ends in ``.yaml``, ``.yml`` or ``.toml``. The file holds one
mapping of sections. The input reads YAML by the rules of YAML 1.2:
``true`` and ``false`` are the only Booleans, ``1e-3`` is a number, and a word
such as ``yes`` or a number such as ``010`` stays a text. In YAML, put every
formula in quotes, because an unquoted text that starts with ``[`` reads as a
list.

Run a case file
~~~~~~~~~~~~~~~

Run a case file from the command line:

.. code-block:: console

   dualmesh run case.yaml
   mpirun -n 4 dualmesh run case.yaml

The second command runs the case on four processes with MPI (the Message
Passing Interface).

The file ``examples/heated_plate.yaml`` is a case file of a steel plate that
is heated inside, held at :math:`300\,\mathrm{K}` and clamped on its left
side, and cooled by air on its top side. It couples ``heat_conduction`` with
``solid_mechanics`` through a thermal expansion:

.. literalinclude:: ../../examples/heated_plate.yaml
   :language: yaml

The test ``tests/python/test_front_end.py`` runs it and checks that the
:math:`2000\,\mathrm{W/m}` generated in the plate, per unit depth, leaves
through the left and the top sides.

In Python, :class:`dualmesh.Problem` reads a case file from its path and
checks the whole tree at once:

.. code-block:: python

   import dualmesh

   solution = dualmesh.Problem("case.yaml").solve()

A problem writes its tree to a file with ``to_YAML(path)`` or
``to_TOML(path)``, and returns it as a Python dictionary with ``to_tree()``.
The file holds the values as you wrote them, with their units, in the order of
the sections. The test ``tests/python/test_front_end.py`` writes the slab with
``to_YAML``, reads it back with ``dualmesh.Problem`` and checks that both give
the same temperatures.

A relative path in a case file, for a mesh file or a table, resolves against
the folder of the case file. A relative path in Python resolves against the
working directory. ``to_YAML`` and ``to_TOML`` rewrite each relative path so
that it resolves against the folder of the file they write.

Messages
~~~~~~~~

Every key is checked before the solve starts. A wrong input raises
``dualmesh.InputError`` with a message that starts with the path of the key,
such as ``properties.thermal_conductivity``. A misspelled key or name comes
with the nearest valid one.

.. _input-values:

Values
------

.. _input-units:

Quantities and units
~~~~~~~~~~~~~~~~~~~~

A quantity is a text that holds a number, a space and a unit, such as
``"7850 kg/m^3"`` or ``"200 GPa"``. The input converts every quantity to the
International System of Units (SI) when it reads it, and checks its dimension
against that of its key. A bare number, such as ``0.3`` or ``"0.3"``, is a
value in SI units of the dimension of its key, so ``15`` for a thermal
conductivity is :math:`15\ \mathrm{W/(m\,K)}`.

A unit is a product of unit symbols:

- ``*`` multiplies and ``/`` divides, from left to right, so ``J/mol/K`` is
  ``J/(mol*K)``.
- ``^`` raises a symbol or a parenthesis to an integer power, such as ``m^3``
  or ``s^-1``, or to a fraction in parentheses, such as ``m^(1/2)``.
- ``1`` is the unit of a dimensionless quantity, as in ``1/K``.
- Spaces between the parts of a unit are allowed.

.. list-table:: The unit symbols
   :header-rows: 1
   :widths: 30 70

   * - Kind
     - Symbols
   * - SI base units
     - ``m``, ``kg``, ``g``, ``s``, ``A``, ``K``, ``mol``, ``cd``
   * - SI derived units
     - ``rad``, ``sr``, ``Hz``, ``N``, ``Pa``, ``J``, ``W``, ``C``, ``V``,
       ``F``, ``ohm``, ``S``, ``Wb``, ``T``, ``H``, ``lm``, ``lx``, ``Bq``,
       ``Gy``, ``Sv``, ``kat``
   * - Other units
     - ``deg`` (the degree of angle), ``L`` (the litre), ``min``, ``h``,
       ``d`` (the day), ``bar``, ``eV``
   * - Temperature scales
     - ``degC``, ``degF``

A symbol takes one of the SI prefixes ``p``, ``n``, ``u`` (micro), ``m``,
``c``, ``d``, ``da``, ``h``, ``k``, ``M`` and ``G``, as in ``mm``, ``kPa`` or
``MW``. The symbols ``kg``, ``deg``, ``min``, ``h`` and ``d`` take no prefix.
A symbol of the table wins over a prefixed reading, so ``min`` is the minute
and ``cd`` the candela.

The scales ``degC`` and ``degF`` have an offset from the kelvin. They give a
temperature only alone, as in ``"40 degC"``, which reads as
:math:`313.15\,\mathrm{K}`. A temperature difference and a compound unit
use ``K``, as in ``W/(m*K)``.

.. _input-standard-names:

Standard names
~~~~~~~~~~~~~~

Every field, property and boundary quantity has a standard name with a fixed
unit and shape. The input takes the unit of a name from this vocabulary, so a
property is written ``density: 7850 kg/m^3`` without a separate unit key. The
vocabulary is the file ``python/dualmesh/standard_names.toml``.

.. list-table:: The standard names
   :header-rows: 1
   :widths: 34 20 14 32

   * - Name
     - SI unit
     - Shape
     - Meaning
   * - ``temperature``
     - ``K``
     - scalar
     - thermodynamic temperature
   * - ``displacement``
     - ``m``
     - vector
     - displacement of a material point
   * - ``velocity``
     - ``m/s``
     - vector
     - flow velocity
   * - ``pressure``
     - ``Pa``
     - scalar
     - pressure of a fluid
   * - ``concentration``
     - ``mol/m^3``
     - scalar
     - amount of a species per volume
   * - ``damage``
     - ``1``
     - scalar
     - crack indicator from 0 (intact) to 1 (broken)
   * - ``heat_flux``
     - ``W/m^2``
     - vector
     - heat flow per area
   * - ``stress``
     - ``Pa``
     - tensor
     - Cauchy stress
   * - ``strain``
     - ``1``
     - tensor
     - small or logarithmic strain
   * - ``von_Mises_stress``
     - ``Pa``
     - scalar
     - equivalent stress of the stress deviator
   * - ``plastic_strain``
     - ``1``
     - tensor
     - plastic part of the strain
   * - ``equivalent_plastic_strain``
     - ``1``
     - scalar
     - accumulated plastic strain
   * - ``density``
     - ``kg/m^3``
     - scalar
     - mass per volume
   * - ``specific_heat_capacity``
     - ``J/(kg*K)``
     - scalar
     - heat capacity per mass at constant pressure
   * - ``thermal_conductivity``
     - ``W/(m*K)``
     - scalar or tensor
     - coefficient of Fourier's law
   * - ``linear_expansion_coefficient``
     - ``1/K``
     - scalar
     - relative change of length per change of temperature
   * - ``volumetric_expansion_coefficient``
     - ``1/K``
     - scalar
     - relative change of volume per change of temperature
   * - ``reference_temperature``
     - ``K``
     - scalar
     - temperature at which the density of a heated fluid holds
   * - ``stress_free_temperature``
     - ``K``
     - scalar
     - temperature of zero thermal strain
   * - ``Young_modulus``
     - ``Pa``
     - scalar
     - uniaxial elastic modulus
   * - ``Poisson_ratio``
     - ``1``
     - scalar
     - lateral contraction per axial extension
   * - ``shear_modulus``
     - ``Pa``
     - scalar
     - elastic modulus in shear
   * - ``yield_stress``
     - ``Pa``
     - scalar
     - equivalent stress at the onset of plastic flow
   * - ``dynamic_viscosity``
     - ``Pa*s``
     - scalar
     - Newtonian viscosity
   * - ``diffusivity``
     - ``m^2/s``
     - scalar or tensor
     - coefficient of Fick's law
   * - ``burnup``
     - ``J/kg``
     - scalar
     - fission energy released per mass of initial heavy metal
   * - ``volumetric_heat_source``
     - ``W/m^3``
     - scalar
     - heat produced per volume and time
   * - ``body_force_density``
     - ``N/m^3``
     - vector
     - force per volume
   * - ``traction``
     - ``Pa``
     - vector
     - force per area on a surface
   * - ``heat_transfer_coefficient``
     - ``W/(m^2*K)``
     - scalar
     - convective heat flux per temperature difference
   * - ``ambient_temperature``
     - ``K``
     - scalar
     - temperature of the surroundings
   * - ``emissivity``
     - ``1``
     - scalar
     - radiative emissivity of a surface
   * - ``total_force``
     - ``N``
     - vector
     - resultant force on a boundary
   * - ``normal_displacement``
     - ``m``
     - scalar
     - displacement along the outward normal of a boundary
   * - ``angle``
     - ``rad``
     - scalar
     - angle of a rigid rotation about an axis
   * - ``torque``
     - ``N*m``
     - scalar
     - moment about an axis
   * - ``force``
     - ``N``
     - vector
     - concentrated force at a point
   * - ``moment``
     - ``N*m``
     - vector
     - concentrated moment at a point, a couple about each axis
   * - ``heat_flow``
     - ``W``
     - scalar
     - heat per time that enters the body at a point
   * - ``thickness``
     - ``m``
     - scalar
     - out-of-plane thickness of a plane problem or a shell
   * - ``time``
     - ``s``
     - scalar
     - time
   * - ``time_step``
     - ``s``
     - scalar
     - step of a transient run

A component of a vector takes the suffix of its direction, as in
``displacement_x``, ``velocity_y`` or ``heat_flux_z``. A component of a tensor
takes two suffixes, as in ``stress_xy``. In axisymmetric coordinates the
suffixes are ``r`` for the radius and ``z`` for the axis, as in
``displacement_r`` and ``stress_rz``, and the hoop component of a tensor, the
direction around the axis, is ``thetatheta``, as in ``stress_thetatheta``.

The vocabulary also holds five physical constants, which a formula reads by
name and no input can set: ``Boltzmann_constant``, ``Avogadro_constant``,
``elementary_charge``, ``molar_gas_constant`` and
``Stefan_Boltzmann_constant``. Their values are those of the table of the
National Institute of Standards and Technology (NIST).

.. _input-formulas:

Formulas
~~~~~~~~

A property or a boundary value can be a formula: a text that computes the
value from the fields, the position and the time. The conductivity of a
material that falls with the temperature reads:

.. code-block:: yaml

   properties:
     thermal_conductivity: "1/([0.0375 m*K/W] + [2.165e-4 m/W]*temperature)"

You write formulas in one language everywhere: in the input, in the models of
your own and in the equations of ``general_form_PDE``
(:doc:`/user_guide/equations`). A formula holds these parts:

- A quantity in square brackets, a number and its unit such as
  ``[0.0375 m*K/W]`` or ``[2.77 eV]``, is a number converted to SI.
- A bare number, such as ``2`` or ``1.5e-3``, is a value in SI units. It
  takes the unit that its term needs, so ``300 + 50*x`` for a temperature is
  :math:`300\ \mathrm{K}` plus :math:`50\ \mathrm{K/m}` times :math:`x`, and
  equals ``[300 K] + [50 K/m]*x``.
- Square brackets around anything else, such as ``[1, 0]``, hold the items of
  a vector, one per direction of space. A list of vectors holds the rows of a
  tensor.
- The operators are ``+``, ``-``, ``*``, ``/`` and ``^``, or ``**`` for the
  power. A product needs ``*``. The power binds tightest and groups from the
  right, so ``2^3^2`` is :math:`2^9`, and a unary minus binds less tightly than
  the power, so ``-a^2`` is :math:`-(a^2)`. Parentheses group as usual.
- The comparisons ``<``, ``>``, ``<=``, ``>=``, ``==`` and ``!=`` give 1 where
  they hold and 0 elsewhere. ``and`` and ``or`` join two conditions, each of
  which holds where it is not 0.
- A field by its standard name, such as ``temperature`` or ``pressure``, or a
  component of one, such as ``displacement_x``.
- The position in m: ``x``, ``y`` and ``z`` in Cartesian coordinates, and
  ``r`` and ``z`` in axisymmetric coordinates.
- ``time``, the time in s.
- A physical constant by name, such as ``Stefan_Boltzmann_constant``.

A formula of a property or of a boundary value calls these functions:

.. list-table:: The functions of a formula
   :header-rows: 1
   :widths: 35 65

   * - Function
     - Value
   * - ``exp``, ``log``, ``log10``, ``sin``, ``cos``, ``tan``, ``asin``,
       ``acos``, ``atan``, ``sinh``, ``cosh``, ``tanh``, ``erf``, ``floor``,
       ``ceil``
     - the function of one dimensionless argument, with ``log`` the natural
       logarithm and ``log10`` the logarithm to base 10
   * - ``sqrt(a)``, ``abs(a)``, ``sign(a)``
     - the square root, the absolute value, and 1, 0 or -1 by the sign of
       ``a``
   * - ``max(a, b)``, ``min(a, b)``, ``hypot(a, b)``
     - the larger and the smaller of two values of the same dimension, and
       :math:`\sqrt{a^2 + b^2}`
   * - ``atan2(a, b)``, ``pow(a, b)``
     - the angle of the point :math:`(b, a)` in rad, and :math:`a^b`
   * - ``less(a, b)``, ``greater(a, b)``
     - the conditions :math:`a < b` and :math:`a > b`, for two values of
       the same dimension
   * - ``conditional(c, a, b)``
     - ``a`` where the condition ``c`` holds and ``b`` elsewhere, with ``a``
       and ``b`` of the same dimension

The input checks the dimension of every formula against the unit of its key.
A sum, ``max``, ``min``, ``hypot``, ``atan2``, a comparison and the two
branches of ``conditional`` need operands of the same dimension. A power of a
quantity with a dimension needs a number as its exponent. A term with a bare
number takes the unit it needs, so the check falls on the terms without one:
``exp(temperature)``, ``sin(x)`` and ``temperature + x`` are refused, and so
is a formula whose dimension differs from the unit of its key. The message of
a formula of the wrong dimension names the unit that the formula gives.

The formula language also parses ``time_step``, ``cell_size``, ``grad`` and
the tensor functions. The solve refuses them in a property or a boundary
value, which is a function of the fields, the position and the time.

A formula also calls the functions of your own, which the section
``functions`` defines (see :ref:`input-functions`), such as
``k(temperature)``.

.. _input-tables:

Tables
~~~~~~

A table gives a property as its values at the rows of one input, such as the
temperature, and the solve interpolates linearly between the rows. It is a
mapping with the one key ``table``, which holds the columns inline or names a
file of comma-separated values (CSV):

.. code-block:: yaml

   properties:
     Young_modulus:
       table:
         temperature: {unit: K, values: [300, 600]}
         Young_modulus: {unit: GPa, values: [96, 83]}

.. code-block:: yaml

   properties:
     thermal_conductivity:
       table: {file: zircaloy_conductivity.csv}

The first line of a CSV file names each column with its unit in square
brackets, as in ``temperature [K], thermal_conductivity [W/(m*K)]``. A
dimensionless column may leave out the brackets. Each further line holds one
number per column. Blank lines are skipped. In Python, :func:`dualmesh.table`
builds both forms:

.. code-block:: python

   import dualmesh

   bar = dualmesh.Problem({"mesh": {"rectangle": {"size": ["2 m", "0.5 m"], "cells": [8, 2]}}})
   bar.properties(
       Young_modulus=dualmesh.table(temperature=("K", [300, 600]), Young_modulus=("GPa", [96, 83]))
   )
   # The file zircaloy_conductivity.csv sits in the working directory.
   bar.properties(thermal_conductivity=dualmesh.table("zircaloy_conductivity.csv"))

The input checks a table against these rules:

- The output column has the name of the property. The other column is the
  input, a field, the time or a coordinate, such as ``temperature``, ``time``
  or ``x``.
- The table has one input.
- Every column holds the same number of values.
- The unit of each column has the dimension of its name.
- The input holds at least two values, and no value twice. The rows may come
  in any order.

Between two rows, the property is the straight line through them. The solve
takes the derivative of that line with respect to the input, so Newton's
method converges on a table of a field as on a formula. A table read outside
its range stops the run with a message that names the property, the block and
the value, for example:

.. code-block:: text

   the table of the property thermal_conductivity in the block cladding reads
   temperature = 1300, outside the range of the table, from 300 to 1200.

The solve first tries smaller steps, since a Newton iterate can leave the range
on the way to a solution inside it. The properties that a physics reads as a
field, such as ``thermal_conductivity`` and ``Young_modulus``, take a table.
The properties that a physics takes as one number, such as the
``dynamic_viscosity`` of a flow, take a constant, and a boundary condition
takes a constant or a formula.

.. _input-blocks:

Blocks
~~~~~~~

A property can take one value per block of the mesh. The value is then a
mapping of block names to values, here for a mesh file with the blocks
``fuel`` and ``cladding``:

.. code-block:: yaml

   properties:
     thermal_conductivity:
       fuel: 3 W/(m*K)
       cladding: 16 W/(m*K)

A generated mesh has the one block ``domain``. The blocks of a mesh file are
its named element blocks, whose names the solve checks. A block cannot take the
name ``table``, ``unit`` or ``value``. :ref:`input-properties` lists the
properties that take a value per block.

.. _input-sections:

The sections
------------

The tree holds these top-level sections, in this order: ``mesh``, ``method``,
``physics``, ``functions``, ``properties``, ``gravity``, ``models``,
``initial_conditions``, ``boundary_conditions``, ``interfaces``, ``loads``,
``time``, ``eigenvalues``, ``buckling``, ``sensitivities``, ``mesh_adaptivity``,
``postprocessors``, ``output`` and ``solver``. Only ``mesh`` is required by the check of the
tree, and the solve also needs ``physics``.

A problem without a study section is a steady solve. The four study sections
``time``, ``eigenvalues``, ``buckling`` and ``sensitivities`` each make the
problem one study, so a problem takes at most one of them, and the input
refuses a second one at its key.

.. _input-mesh:

mesh
~~~~

The section ``mesh`` holds exactly one of ``segment``, ``rectangle``, ``box``
and ``file``, and the optional key ``coordinate_system``.

A generated mesh has one block, ``domain``. Each form takes three optional
keys besides those of the table:

``origin``
   The corner with the smallest coordinates: one length for a segment, and
   one length per axis for a rectangle or a box. Default :math:`0\,\mathrm{m}`
   on every axis. In axisymmetric coordinates the first coordinate is the
   radius, so it is :math:`0\,\mathrm{m}` or more.

``grading``
   The ratio of the length of each cell to the one before it, along each axis:
   one number for a segment, and one per axis for a rectangle or a box.
   Positive numbers. Default 1 on every axis, a uniform mesh. A ratio
   :math:`g` above 1 makes the cells grow from the start of the axis to its
   end, and a ratio below 1 makes them shrink. Along an axis of length
   :math:`\ell` with :math:`n` cells, cell :math:`i` (from 0) has the length
   :math:`\ell\, g^{i} (g - 1)/(g^{n} - 1)`.

``order``
   The polynomial order of the cells: 1 for linear cells, or 2 for the
   quadratic Lagrange cells of the same shape, which add a node at the middle
   of each edge, and at the centre of each face and cell of a quadrilateral
   and a hexahedron. A segment then has ``Edge3`` cells, a rectangle ``Quad9``
   or ``Tri6`` cells, and a box ``Hex27`` or ``Tet10`` cells. Default 1. A flow
   with the ``Taylor-Hood`` formulation needs order 2. A beam, a circular
   plate, a plate and a truss take linear cells, so they refuse order 2.

.. list-table:: The keys of a generated mesh
   :header-rows: 1
   :widths: 18 22 60

   * - Form
     - Key
     - Value
   * - ``segment``
     - ``length``
     - The length :math:`\ell` of the interval along :math:`x`, in m. A
       positive length. Required.
   * -
     - ``cells``
     - The number of cells. An integer of at least 1. Required.
   * - ``rectangle``
     - ``size``
     - The width and the height, ``[width, height]``. Positive lengths.
       Required.
   * -
     - ``cells``
     - The number of cells along :math:`x` and :math:`y`, ``[columns,
       rows]``. Integers of at least 1. Required.
   * -
     - ``cell_type``
     - ``quadrilateral`` or ``triangle``. Default ``quadrilateral``.
   * - ``box``
     - ``size``
     - The lengths along :math:`x`, :math:`y` and :math:`z`. Positive
       lengths. Required.
   * -
     - ``cells``
     - The number of cells along :math:`x`, :math:`y` and :math:`z`.
       Integers of at least 1. Required.
   * -
     - ``cell_type``
     - ``hexahedron`` or ``tetrahedron``. Default ``hexahedron``.

The boundaries of a generated mesh are ``left`` and ``right`` at the smallest
and the largest :math:`x`, ``bottom`` and ``top`` at the smallest and the
largest :math:`y`, and ``back`` and ``front`` at the smallest and the largest
:math:`z`. A segment has ``left`` and ``right``, a rectangle adds ``bottom``
and ``top``, and a box has all six.

.. code-block:: yaml

   mesh:
     rectangle:
       size: [0.1 m, 0.05 m]
       cells: [10, 5]
       cell_type: triangle

A channel of quadratic cells for a ``Taylor-Hood`` flow:

.. code-block:: yaml

   mesh:
     rectangle: {size: [4 m, 1 m], cells: [16, 4], order: 2}

A tube of inner radius :math:`0.1\,\mathrm{m}` in axisymmetric coordinates,
with rows that shrink towards its top:

.. code-block:: yaml

   mesh:
     rectangle: {origin: [0.1 m, 0 m], size: [0.05 m, 0.3 m], cells: [10, 60], grading: [1, 0.98]}
     coordinate_system: axisymmetric

A mesh file takes these keys:

``file``
   The path of the mesh file, in a format that meshio reads, such as a Gmsh
   ``.msh`` file. Required for this form.

``length_unit``
   The unit of the coordinates of the file, a unit of length such as ``m`` or
   ``mm``. Required with ``file``, because a mesh file does not state the unit
   of its coordinates. A generated mesh refuses it, because its sizes carry
   their units.

The physical groups of a Gmsh file, or the element blocks of an Exodus file,
are the blocks of the mesh. Its lower-dimensional groups are the boundaries, named
after their physical names, or ``boundary_<id>`` when they have none. The
command ``dualmesh mesh FILE`` lists the side sets of a mesh file.
:doc:`/user_guide/meshes` describes mesh files.

.. code-block:: yaml

   mesh:
     file: wrench.msh
     length_unit: mm

``coordinate_system``
   ``cartesian`` or ``axisymmetric``. Default ``cartesian``. In axisymmetric
   coordinates a plane mesh describes a body of revolution: its first
   coordinate is the radius :math:`r` and its second the axial coordinate
   :math:`z`. Axisymmetric coordinates need a mesh of space dimension 2, a
   rectangle or a plane mesh file, so a box refuses them. A segment takes them
   for a ``circular_plate`` alone, whose segment is the radius of its
   mid-surface, from :math:`r = 0\,\mathrm{m}` or beyond.

.. _input-method:

method
~~~~~~

The section ``method`` names the discretisation of the problem: ``FEM``, the
finite element method, or ``DMCDM``, the dual mesh control domain method.
A physics or a model can also name it with its own key ``method``. A problem
takes one method, so the input refuses two different methods at the second.

Without a method, a problem with a ``fluid_dynamics`` of the ``equal_order``
formulation takes DMCDM, with any solid or heat conduction beside the flow,
and every other problem takes FEM.

.. code-block:: yaml

   method: DMCDM

.. _input-physics:

physics
~~~~~~~

The section ``physics`` holds one entry per physics, each a mapping of its
options. An unknown physics or option is refused with the nearest valid name.
Each physics solves for its fields and reads the properties listed under
:ref:`input-properties`.

.. list-table:: The physics
   :header-rows: 1
   :widths: 22 28 50

   * - Physics
     - Fields
     - Options
   * - ``heat_conduction``
     - ``temperature``
     - ``advection_scheme``, ``method``
   * - ``solid_mechanics``
     - ``displacement``, and by formulation ``section_rotation``,
       ``bending_moment``, ``radial_bending_moment``, ``rotation``,
       ``damage`` and ``strain_zz``
     - ``formulation``, ``kinematics``, ``inertia``, ``strain_energy``, ``theory``,
       ``beam_formulation``, ``thickness``, ``cross_section``,
       ``orientation``, ``method``
   * - ``fluid_dynamics``
     - ``velocity``, ``pressure``
     - ``formulation``, ``penalty_parameter``, ``viscous_form``,
       ``time_integration``, ``time_order``, ``method``

.. rubric:: heat_conduction

``heat_conduction`` solves the energy balance for the temperature :math:`T`
in K,

.. math::

   \rho c_p \frac{\partial T}{\partial t} + \nabla\cdot\mathbf{q} = s,
   \qquad \mathbf{q} = -k\nabla T,

with :math:`\rho` the density in :math:`\mathrm{kg/m^3}`, :math:`c_p` the
specific heat capacity in :math:`\mathrm{J/(kg\,K)}`, :math:`t` the time in s,
:math:`\mathbf{q}` the heat flux in :math:`\mathrm{W/m^2}`, :math:`k` the
thermal conductivity in :math:`\mathrm{W/(m\,K)}` and :math:`s` the
volumetric heat source in :math:`\mathrm{W/m^3}`. A steady body at rest reads
neither :math:`\rho` nor :math:`c_p`. With ``fluid_dynamics`` the flow carries
the heat, so the problem reads both, steady or transient.

``advection_scheme``
   How the input discretizes the heat that a flow carries, so it needs
   ``fluid_dynamics``. ``SUPG`` (streamline upwind Petrov-Galerkin) adds a
   diffusion along the streamlines alone, and ``central`` adds none and
   oscillates where the advection dominates on a coarse mesh. ``upwind``,
   ``linear_upwind`` and ``limited`` are face fluxes of DMCDM: the upstream
   value (first order and bounded), its linear correction (second order) and
   the upstream value blended towards the central one by the van Albada
   limiter (second order and bounded). With FEM the input refuses the face
   fluxes. Default ``SUPG``.

.. code-block:: yaml

   physics:
     heat_conduction: {advection_scheme: limited}

.. rubric:: solid_mechanics

``solid_mechanics`` solves the balance of momentum of a solid for its
displacement :math:`\mathbf{u}` in m. It describes the body as a continuum,
as a structure reduced to its mid-surface or its axis, or as a member in
space. Its options describe the model, and its material data are properties
(see :ref:`input-properties`).

``formulation``
   The idealization of the body. The mesh sets the formulation of a continuum
   in three dimensions (``three_dimensional``) and in axisymmetric coordinates
   (``axisymmetric``), so leave the key out there. Every other mesh needs one
   of these:

   - ``plane_strain``, ``plane_stress`` or ``generalized_plane_strain`` on a
     plane mesh in Cartesian coordinates. A generalized plane strain body is
     long along :math:`z`. Its uniform axial strain, the field ``strain_zz``,
     follows from the axial force of its section (see :ref:`input-loads`).
   - ``beam`` on a segment along :math:`x`. Its fields are ``displacement``,
     with the components ``displacement_x`` and ``displacement_z``, and
     ``bending_moment`` in :math:`\mathrm{N\,m}` or ``section_rotation_x`` in
     rad.
   - ``plate`` on a rectangle of the mid-plane. Its fields are
     ``displacement``, with three components, and ``section_rotation``, with
     ``section_rotation_x`` and ``section_rotation_y``, the rotations of the
     normal in the :math:`x`-:math:`z` and :math:`y`-:math:`z` planes.
   - ``circular_plate`` on a segment along the radius in axisymmetric
     coordinates. Its fields are ``displacement``, with ``displacement_r`` and
     ``displacement_z``, and ``radial_bending_moment`` in N, a moment per unit
     length of the circumference, or ``section_rotation_r`` in rad.
   - ``truss`` on a segment or on a mesh file of bars in space. Its bars
     carry the axial force alone.
   - ``shell`` on a mesh file of a surface of quadrilaterals in three
     dimensions. Its fields are ``displacement`` and ``rotation``, the
     rotations about the axes :math:`x`, :math:`y` and :math:`z` in rad.

   A formulation that differs from the one the mesh sets is refused.

``kinematics``
   ``small``, ``finite`` or ``von_Karman``. Default ``small``, the linear
   elasticity of small strains and rotations. ``finite`` takes the finite
   strains and rotations of a continuum other than
   ``generalized_plane_strain``. ``von_Karman`` takes the moderate rotations
   of a plate, a beam or a circular plate, whose deflection stretches its
   mid-surface.

``inertia``
   ``included`` or ``neglected``. Default ``included``: a solid in a
   transient run has the inertia of its ``density``. ``neglected`` makes the
   run quasi-static, and a problem without the ``time`` section refuses it.
   An eigenvalue study always takes the inertia.

``strain_energy``
   The strain energy per undeformed volume :math:`\psi` in
   :math:`\mathrm{J/m^3}` of an elastic solid at finite strain:
   ``neo-Hookean``, ``Saint_Venant_Kirchhoff`` or a formula. Default
   ``neo-Hookean``. A solid at small strain refuses this key, because every
   energy has linear elasticity with the Young modulus :math:`E` in Pa and
   the Poisson ratio :math:`\nu` as its small-strain limit. A plastic,
   creeping or viscoelastic solid refuses it too, because a hyperelastic law
   has none of these.

``theory``
   The theory of a structure: ``Euler-Bernoulli`` or ``Timoshenko`` for a
   beam, ``first_order`` or ``classical`` for a circular plate, and
   ``first_order`` for a plate. Default ``Timoshenko`` for a beam and
   ``first_order`` for the plates, the theories with the transverse shear,
   which hold for thick and slender members alike. ``Euler-Bernoulli`` and
   ``classical`` are their slender limits, which neglect the shear. A
   Timoshenko beam reads the ``Poisson_ratio`` for its shear modulus. A
   continuum and a member refuse the key.

``beam_formulation``
   The unknowns of a Timoshenko beam: ``mixed``, with the bending moment, or
   ``displacement``, with the section rotation. Default ``mixed``, which is
   free of shear locking. Every other formulation refuses it.

``thickness``
   The thickness in m of a plate, a circular plate or a shell given by its
   material, where it is required, or of a body in ``plane_stress`` or
   ``plane_strain``, whose equations it multiplies. A plane body without it
   has the thickness :math:`1\,\mathrm{m}`, so that its forces are per unit
   thickness. The other formulations refuse it.

``cross_section``
   The section of a beam given by its material: ``{width, height}``, a
   rectangle through whose height the material law is integrated, or
   ``{area, second_moment_of_area}``, a homogeneous section. Each takes an
   optional ``shear_correction_factor``, default 5/6. A Timoshenko beam of a
   section given by its area needs the factor, because it depends on the
   shape of the section. A truss takes ``{area}``, the area of its bars. Each
   value is a positive quantity in its unit, such as ``area: 1 cm^2``.

``orientation``
   The material axes 1, 2 and 3 of an anisotropic continuum. On a plane mesh
   it is the angle of axis 1 from :math:`x` about :math:`z`, such as
   ``30 deg``, and axis 3 is :math:`z`. In three dimensions it is
   ``[a1, a2]``, the axes 1 and 2 as two vectors of three numbers, and axis 3
   is their cross product. Default the axes of the mesh.

A formula of ``strain_energy`` reads the invariants of the right
Cauchy-Green tensor :math:`\mathbf{C} = \mathbf{F}_d^T\mathbf{F}_d`, with
:math:`\mathbf{F}_d` the deformation gradient:

- ``I_C``, the trace of :math:`\mathbf{C}`,
- ``trace_C_squared``, the trace of :math:`\mathbf{C}^2`,
- ``J``, the determinant of :math:`\mathbf{F}_d`, the ratio of the deformed
  volume to the undeformed one,
- ``shear_modulus`` :math:`G = E/(2(1+\nu))` and ``first_Lame_parameter``
  :math:`\lambda = E\nu/((1+\nu)(1-2\nu))`, both in Pa.

The two named energies are

.. math::

   \psi_\text{neo-Hookean} = \frac{G}{2}(I_C - 3) - G\ln J
   + \frac{\lambda}{2}(\ln J)^2,

.. math::

   \psi_\text{Saint Venant-Kirchhoff} = \frac{\lambda}{8}(I_C - 3)^2
   + \frac{G}{4}\left(\operatorname{tr}(\mathbf{C}^2) - 2 I_C + 3\right),

with :math:`I_C = \operatorname{tr}\mathbf{C}`. The code differentiates the
energy into the first Piola-Kirchhoff stress
:math:`\mathbf{P} = \partial\psi/\partial\mathbf{F}_d` in Pa, and into the
derivative of :math:`\mathbf{P}` that Newton's method needs.

At finite strain the density, the surface pressure and the thermal expansion take
the meaning of a body that deforms:

- ``density`` is the density :math:`\rho_0` in :math:`\mathrm{kg/m^3}` per
  undeformed volume. The inertia
  :math:`\rho_0\,\partial^2\mathbf{u}/\partial t^2` and the weight
  :math:`\rho_0\mathbf{g}` act per undeformed volume, with :math:`t` the time
  in s and :math:`\mathbf{g}` the gravitational acceleration in
  :math:`\mathrm{m/s^2}`.
- A ``surface_pressure`` :math:`p` in Pa follows the deformed boundary. Per undeformed
  area its traction is :math:`-p\,J\,\mathbf{F}_d^{-T}\mathbf{N}`, with
  :math:`\mathbf{N}` the outward unit normal of the undeformed boundary.
- A thermal expansion stretches the material by the thermal stretch
  :math:`\vartheta = 1 + \alpha(T - T_0)` in every direction, with
  :math:`\alpha` the ``linear_expansion_coefficient`` in
  :math:`\mathrm{K^{-1}}`, :math:`T` the temperature in K and :math:`T_0` the
  ``stress_free_temperature`` in K. The formula of ``strain_energy`` then
  gives the energy :math:`\psi` per volume of the heated material free of
  stress, as a function of the elastic part :math:`\mathbf{F}_d/\vartheta` of
  the deformation gradient, and the energy per undeformed volume is
  :math:`\vartheta^3\psi`.

An elastic solid at finite strain takes every continuum formulation other
than ``generalized_plane_strain``. In ``plane_stress`` the code finds, at each point, the stretch of the thickness :math:`\lambda_3`
(dimensionless) at which the stress across the thickness is zero. The
stretch enters :math:`\mathbf{F}_d`, so a ``surface_pressure`` acts on the deformed
thickness. A state without such a stretch is inadmissible: Newton's method
shortens its step there, or the step is cut. With ``Saint_Venant_Kirchhoff``
and no thermal expansion this happens once
:math:`C_{11} + C_{22} \ge 3 + 2G/\lambda`, with :math:`C_{11}` and
:math:`C_{22}` the in-plane diagonal components of :math:`\mathbf{C}`. At
:math:`\nu = 0.3` the limit is an equibiaxial stretch of about 1.47.

.. code-block:: yaml

   physics:
     solid_mechanics:
       formulation: plane_strain
       kinematics: finite
       strain_energy: "shear_modulus/2*(I_C - 3) - shear_modulus*log(J) + first_Lame_parameter/2*log(J)^2"

The properties of a continuum choose its material law:

- An isotropic elastic material takes ``Young_modulus`` and
  ``Poisson_ratio``, each one value or one value per block.
- An orthotropic material takes three of each in its material axes:
  ``Young_modulus`` :math:`[E_1, E_2, E_3]` in Pa, ``Poisson_ratio``
  :math:`[\nu_{12}, \nu_{13}, \nu_{23}]` and ``shear_modulus``
  :math:`[G_{12}, G_{13}, G_{23}]` in Pa.
- A fully anisotropic material takes ``elastic_stiffness``, its
  :math:`6 \times 6` stiffness matrix in Pa in the material axes, in the
  Voigt order 11, 22, 33, 23, 13, 12 with engineering shear strains, in place
  of the moduli.
- A ``yield_stress`` :math:`\sigma_y` in Pa makes the material plastic. The
  plastic flow follows the J2 theory: the strain splits into an elastic and a
  plastic part, the plastic part grows along the deviator of the stress and
  keeps the volume, and the von Mises stress stays at most :math:`\sigma_y`.
  The yield stress is a constant or a formula of
  ``equivalent_plastic_strain``, the accumulated plastic strain
  :math:`\bar\varepsilon_p` (dimensionless), and of ``temperature`` when the
  problem has ``heat_conduction``. The formula is the isotropic hardening of
  the material.
- ``kinematic_hardening_moduli`` :math:`[C_1, C_2, \ldots]` in Pa and
  ``dynamic_recovery`` :math:`[\gamma_1, \gamma_2, \ldots]`
  (dimensionless) give a plastic material back stresses
  :math:`\mathbf{X}_k` in Pa, which grow as
  :math:`d\mathbf{X}_k = \tfrac{2}{3} C_k\, d\boldsymbol{\varepsilon}_p - \gamma_k \mathbf{X}_k\, d\bar\varepsilon_p`,
  with :math:`\boldsymbol{\varepsilon}_p` the plastic strain. A recovery of 0,
  the default, is the linear hardening of Prager, and positive recoveries
  give the laws of Armstrong-Frederick and Chaboche.
- ``creep_rate`` :math:`\dot{\bar\varepsilon}_c` in
  :math:`\mathrm{s^{-1}}` makes the material creep. It is a formula of
  ``von_Mises_stress`` in Pa, ``temperature``, ``equivalent_creep_strain``
  (dimensionless), ``grain_size`` in m and ``time``, such as
  ``"[1e-20 1/s]*(von_Mises_stress/[1 MPa])^5"``. The solid module takes
  creep with the temperature field, so a creeping solid needs
  ``heat_conduction``. ``grain_size`` is one constant.
- ``Hill_coefficients``, the six numbers :math:`F`, :math:`G`, :math:`H`,
  :math:`L`, :math:`M` and :math:`N` in the material axes, replace the von
  Mises stress of plasticity and creep by the equivalent stress of Hill. The
  von Mises stress is :math:`F = G = H = 1/2` and :math:`L = M = N = 3/2`.
- ``viscous_shear_moduli`` and ``viscous_bulk_moduli`` in Pa, with
  ``viscous_shear_times`` and ``viscous_bulk_times`` in s, make the material
  viscoelastic by the generalized Maxwell law. Each branch of modulus
  :math:`G_i` or :math:`K_i` relaxes as :math:`e^{-t/\tau_i}`, with
  :math:`\tau_i` its time, beside the long-term moduli :math:`E` and
  :math:`\nu`, which a steady solve takes alone. Viscoelasticity acts without
  plasticity and creep, and refuses ``plane_stress``.
- ``fracture_energy`` :math:`G_c` in :math:`\mathrm{J/m^2}` and
  ``phase_field_length`` :math:`\ell` in m, given together, add phase-field
  fracture by the AT2 functional. The field ``damage`` :math:`d` runs from 0
  (intact) to 1 (broken), degrades the tensile part of the elastic energy by
  :math:`(1 - d)^2` and does not heal. It is available for an elastic
  isotropic material at small strain in ``plane_strain``,
  ``generalized_plane_strain`` and ``axisymmetric`` problems.

Each law takes one value of each property, the same in every block. At
finite strain a plastic or creeping solid takes the rotated small-strain
update of Hughes and Winget, in ``plane_strain``, ``axisymmetric`` and
``three_dimensional`` problems. Anisotropy, viscoelasticity and phase-field
fracture are available at small strain.

.. code-block:: yaml

   physics:
     solid_mechanics: {formulation: plane_stress}
   properties:
     Young_modulus: 200 GPa
     Poisson_ratio: 0.3
     yield_stress: "[250 MPa] + [1 GPa]*equivalent_plastic_strain"

In uniaxial tension by :math:`\sigma = 300\,\mathrm{MPa}`, this material
reaches :math:`\bar\varepsilon_p = 0.05`, so its axial strain is
:math:`\sigma/E + \bar\varepsilon_p`. The test
``test_a_bar_beyond_yield_has_the_strain_of_its_hardening`` in
``tests/python/test_input_capabilities.py`` checks it. The tests of each law,
such as ``tests/python/test_plasticity.py``,
``tests/python/test_viscoelasticity.py``, ``tests/python/test_fracture.py``
and ``tests/python/test_case_solids.py``, check the other laws against their
closed forms.

A structure takes its section by its material or by its stiffnesses:

- By its material: ``Young_modulus`` and ``Poisson_ratio``, with the
  ``cross_section`` of a beam or the ``thickness`` of a plate.
  ``Young_modulus`` is one constant or one formula of the height ``z`` above
  the mid-surface, the section of a graded material, and so is the
  ``linear_expansion_coefficient`` of a heated structure. The ``z`` of a
  circular plate is this height too, although its axisymmetric coordinates
  name the axial coordinate ``z`` elsewhere. An Euler-Bernoulli beam does not
  read ``Poisson_ratio``.
- By the stiffnesses of a beam section: ``axial_stiffness`` in N,
  ``coupling_stiffness`` in :math:`\mathrm{N\,m}`, ``bending_stiffness`` in
  :math:`\mathrm{N\,m^2}` and ``shear_stiffness`` in N.
- By the stiffnesses of a plate section per unit width:
  ``membrane_stiffness`` in :math:`\mathrm{N/m}`,
  ``membrane_bending_coupling`` in N, ``flexural_rigidity`` in
  :math:`\mathrm{N\,m}` and ``transverse_shear_stiffness`` in
  :math:`\mathrm{N/m}`.

A section given by its stiffnesses needs the axial and the bending
stiffness, and the shear stiffness for the Timoshenko and first-order
theories. The coupling stiffness may be left out, since it is 0 for a section
symmetric about its mid-surface. Such a section has no geometry, so it takes
no ``thickness``, no ``cross_section`` and no inertia. An elastic foundation
under the structure is ``foundation_stiffness`` in
:math:`\mathrm{N/m^2}` under a beam, the force per unit length and unit
deflection, or ``foundation_modulus`` in :math:`\mathrm{N/m^3}` under a
plate, the pressure per unit deflection. The distributed loads of a
structure are in :ref:`input-loads`.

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

The tip of this cantilever deflects by
:math:`w(L) = q L^4/(8 E I) + q L^2/(2 k G A)`, with :math:`L` the length in
m, :math:`q` the line load in :math:`\mathrm{N/m}`, :math:`I` the second
moment of area in :math:`\mathrm{m^4}`, :math:`k = 5/6` the shear correction
factor, :math:`G = E/(2(1+\nu))` the shear modulus in Pa and :math:`A` the
area in :math:`\mathrm{m^2}`.

A truss takes ``Young_modulus``, one constant, and a shell takes
``Young_modulus`` and ``Poisson_ratio``. Both are linear elastic, take a
``body_force_density`` of constants, and have inertia as every solid has.

The solid has inertia in an eigenvalue study and in a transient run. Its
inertia is :math:`\rho\,\partial^2\mathbf{u}/\partial t^2`, with
:math:`\rho` the ``density`` in :math:`\mathrm{kg/m^3}` and :math:`t` the
time in s, which the solve integrates by the generalized-alpha method. For a
quasi-static run, such as slow creep or a body heated in time, set
``inertia: neglected``. A quasi-static solid reads the density only for its
weight under gravity.

.. code-block:: yaml

   physics:
     heat_conduction: {}
     solid_mechanics:
       inertia: neglected

A solid with inertia takes Rayleigh damping
:math:`a\mathbf{M} + b\mathbf{K}`, with :math:`\mathbf{M}` the mass matrix,
:math:`\mathbf{K}` the elastic stiffness at small strain,
``Rayleigh_mass_coefficient`` :math:`a` in :math:`\mathrm{s^{-1}}` and
``Rayleigh_stiffness_coefficient`` :math:`b` in s. A structure takes the mass
term alone.

.. rubric:: fluid_dynamics

``fluid_dynamics`` solves the balance of mass and momentum of an
incompressible Newtonian fluid for its velocity :math:`\mathbf{v}` in :math:`\mathrm{m/s}` and
its pressure :math:`p` in Pa.

``formulation``
   ``equal_order``, ``Taylor-Hood`` or ``penalty``. ``equal_order`` takes
   the velocity and the pressure of the same order with a pressure
   stabilisation, and runs with both methods and on the linear cells of a
   generated mesh. ``Taylor-Hood`` takes a quadratic velocity and a linear
   pressure. It needs ``method: FEM`` and a mesh file of quadratic cells.
   ``penalty`` eliminates the pressure by a penalty on the divergence of the
   velocity. Default ``Taylor-Hood`` with ``method: FEM`` on a mesh of
   quadratic cells, since it needs no stabilisation, and ``equal_order``
   otherwise.

``penalty_parameter``
   The penalty parameter :math:`\gamma` of the formulation ``penalty``, in
   :math:`\mathrm{Pa\,s}`, which sets the pressure :math:`p = -\gamma\,\nabla
   \cdot \mathbf{v}`. The formulation ``penalty`` needs it, and the input
   refuses it with another formulation. No value suits every flow: the
   divergence :math:`-p/\gamma` stays small against the velocity gradient
   when :math:`\gamma` is large against the pressure over that gradient, such
   as :math:`10^{8}\ \mathrm{Pa\,s}` for a flow of viscosity
   :math:`1\ \mathrm{Pa\,s}`.

``viscous_form``
   The form of the viscous term. ``stress``, :math:`\mu(\nabla\mathbf{v} +
   \nabla\mathbf{v}^{\mathsf{T}})` with :math:`\mu` the dynamic viscosity in
   :math:`\mathrm{Pa\,s}`, holds for a viscosity that varies, and its natural
   condition on an open end is zero traction. ``laplacian``,
   :math:`\mu\nabla\mathbf{v}`, gives the same equations for a constant
   viscosity, and its natural condition is the outflow
   :math:`\mu\,\partial\mathbf{v}/\partial n - p\,\mathbf{n} = 0`, with
   :math:`\mathbf{n}` the outward unit normal. Default ``stress``, and
   ``laplacian`` with the projection.

``time_integration``
   How a transient run advances the flow. ``monolithic`` takes Newton's method
   on the velocity and the pressure together with the time scheme of the
   ``time`` section. ``projection`` splits each step into a pressure Poisson
   equation and the equations of the velocity, with the backward
   differentiation formula (BDF) of order ``time_order``. The projection
   takes the formulation ``equal_order`` or ``Taylor-Hood`` and needs the
   ``time`` section. Default ``monolithic``.

``time_order``
   The order of the BDF and of the extrapolation of the advection of the
   projection, 1, 2 or 3. The input refuses it without ``time_integration:
   projection``. Default 2.

.. code-block:: yaml

   physics:
     fluid_dynamics:
       formulation: equal_order
       time_integration: projection
       time_order: 2

.. rubric:: Couplings

The input couples its physics from the physics and the properties it holds:

- ``heat_conduction`` with ``solid_mechanics`` and the properties
  ``linear_expansion_coefficient`` and ``stress_free_temperature`` gives a
  thermal expansion of the solid. The solve takes the two properties
  together, and refuses them without ``heat_conduction``. The thermal strain
  is :math:`\alpha(T)\,(T - T_0)` in every direction, with :math:`\alpha` the
  ``linear_expansion_coefficient`` in :math:`\mathrm{K^{-1}}`, :math:`T` the
  temperature in K and :math:`T_0` the ``stress_free_temperature`` in K.
  :math:`\alpha(T)` is the secant (mean) coefficient between :math:`T_0` and
  :math:`T`, so a formula such as
  ``"[1.0e-5 1/K] + [4.0e-9 1/K^2]*temperature"`` gives the strain of a
  coefficient that grows with the temperature.
- ``heat_conduction`` with ``fluid_dynamics`` gives a heated flow, which
  carries the heat.
- A heated flow under gravity takes the Boussinesq buoyancy
  :math:`-\rho\beta(T - T_0)\mathbf{g}` on top of its weight
  :math:`\rho\mathbf{g}`, with :math:`\beta` the volumetric expansion
  coefficient in :math:`\mathrm{K^{-1}}`, :math:`T_0` the reference temperature in K and
  :math:`\mathbf{g}` the gravitational acceleration in
  :math:`\mathrm{m/s^2}`.

.. _input-functions:

functions
~~~~~~~~~

The section ``functions`` defines functions of your own, which every formula
of the tree calls by name. A function is defined like a variable: its key is
its head, its name and its arguments in parentheses, and its entry gives its
``formula`` and its ``unit``. Both keys are required.

.. code-block:: yaml

   functions:
     k(T): {formula: 15 + 0.01*T, unit: W/(m*K)}
   properties:
     thermal_conductivity: k(temperature)

``formula``
   The value of the function. It reads its arguments, the position, the time
   and the physical constants, and calls the other functions of the section.
   Its bare numbers are SI values that take the unit their term needs, and its
   quantities in square brackets are converted to SI, as in every formula. An
   argument takes any dimension, so ``q(s)`` called as ``q(x)`` is a
   function of the position. A function without arguments, such as ``q()``,
   reads the position and the time by their names.

``unit``
   The SI unit of the value, with the factor 1, such as ``W/(m*K)`` or ``1``.
   The bare numbers of the formula are SI values, so a unit with another
   factor, such as ``kW/(m*K)``, is refused. Write such a value in brackets,
   as ``[15 kW/(m*K)]``.

The parser of the formulas reads a call as the formula of the function, with
each argument in the place of its name, so a message about a call quotes the
formula you wrote. The call has the dimension of the unit of the function,
so the input checks the formula that holds it as it checks a quantity of
that unit, and it checks the formula of the function with the arguments of
the call against the unit. In Python, ``problem.functions("k(T)",
formula="15 + 0.01*T", unit="W/(m*K)")`` defines the function. Give a
function before the formulas and the functions that call it.

The input refuses, at the key of the formula that holds the call, a call of an
unknown function, a call with the wrong number of arguments and a call of
the wrong unit. At the key of the function it refuses a head that is not a
name and its arguments, an argument that appears twice or is the position,
the time or a physical constant, a name of a quantity or of a function of
the formulas, a formula that reads a field or a property that is not an
argument, a formula that calls itself, directly or through other functions,
and a formula of the wrong unit.

A slab of 1 m between 300 K and 400 K whose conductivity is the function
above has a Kirchhoff transform :math:`F(T) = 15\,T + 0.005\,T^2` linear in
:math:`x`. The test
``test_a_conductivity_that_a_function_gives_follows_the_Kirchhoff_transform`` in
``tests/python/test_case_studies.py`` checks the temperature against it.

.. _input-properties:

properties
~~~~~~~~~~

The section ``properties`` maps each property by its standard name to its
value. The value is a constant, a formula, a table or a mapping of blocks to
values (see :ref:`input-values`). A property takes its unit from the
vocabulary, so a ``unit`` key on a standard name is refused.

.. list-table:: The properties that the physics read
   :header-rows: 1
   :widths: 30 14 30 26

   * - Property
     - Unit
     - Read by
     - Value
   * - ``thermal_conductivity``
     - ``W/(m*K)``
     - ``heat_conduction``, always
     - scalar, per block
   * - ``density``
     - ``kg/m^3``
     - ``heat_conduction`` with time terms or with a flow,
       ``solid_mechanics`` with inertia or under gravity,
       ``fluid_dynamics`` always
     - per block for ``heat_conduction``, one constant for
       ``solid_mechanics`` and ``fluid_dynamics``
   * - ``specific_heat_capacity``
     - ``J/(kg*K)``
     - ``heat_conduction`` with time terms or with a flow
     - per block
   * - ``volumetric_heat_source``
     - ``W/m^3``
     - ``heat_conduction``, when given
     - per block
   * - ``Young_modulus``
     - ``Pa``
     - ``solid_mechanics``, unless the elastic_stiffness or the section
       stiffnesses describe the material
     - per block for an isotropic continuum, three constants of an
       orthotropic one, one constant or one formula of ``z`` for a structure
       or a shell, one constant for a truss
   * - ``Poisson_ratio``
     - ``1``
     - ``solid_mechanics``, unless the elastic_stiffness describes the
       material. An Euler-Bernoulli beam does not need it, and a truss
       refuses it.
     - per block for an isotropic continuum, three constants of an
       orthotropic one, one constant otherwise
   * - ``linear_expansion_coefficient``
     - ``1/K``
     - ``solid_mechanics`` with ``heat_conduction``, when given
     - one constant or one formula of ``temperature``, the other fields
       and the coordinates
   * - ``stress_free_temperature``
     - ``K``
     - ``solid_mechanics`` with ``heat_conduction``, when given
     - one constant
   * - ``dynamic_viscosity``
     - ``Pa*s``
     - ``fluid_dynamics``, always
     - one constant
   * - ``volumetric_expansion_coefficient``
     - ``1/K``
     - ``fluid_dynamics`` with ``heat_conduction`` under gravity
     - one constant
   * - ``reference_temperature``
     - ``K``
     - ``fluid_dynamics`` with ``heat_conduction`` under gravity
     - one constant
   * - ``yield_stress``
     - ``Pa``
     - a continuum of ``solid_mechanics``, when given
     - one constant or one formula of ``equivalent_plastic_strain`` and
       ``temperature``
   * - ``shear_modulus``, ``elastic_stiffness``
     - ``Pa``
     - an anisotropic continuum
     - three constants, and a :math:`6 \times 6` matrix of constants
   * - ``kinematic_hardening_moduli``, ``dynamic_recovery``
     - ``Pa``, ``1``
     - a plastic continuum, when given
     - a list of constants each, one per back stress
   * - ``Hill_coefficients``
     - ``1``
     - a plastic or creeping continuum, when given
     - six constants
   * - ``creep_rate``
     - ``1/s``
     - a continuum with ``heat_conduction``, when given
     - one constant or one formula of ``von_Mises_stress``, ``temperature``,
       ``equivalent_creep_strain``, ``grain_size`` and ``time``
   * - ``grain_size``
     - ``m``
     - a creeping continuum, when given
     - one constant
   * - ``viscous_shear_moduli``, ``viscous_bulk_moduli``
     - ``Pa``
     - a continuum, when given
     - a list of constants, one per branch
   * - ``viscous_shear_times``, ``viscous_bulk_times``
     - ``s``
     - a continuum, with the moduli of the same branches
     - a list of constants, one per branch
   * - ``fracture_energy``, ``phase_field_length``
     - ``J/m^2``, ``m``
     - a continuum, when given together
     - one constant each
   * - ``Rayleigh_mass_coefficient``
     - ``1/s``
     - ``solid_mechanics`` with inertia, when given
     - one constant
   * - ``Rayleigh_stiffness_coefficient``
     - ``s``
     - a continuum with inertia, when given
     - one constant
   * - ``body_force_density``
     - ``N/m^3``
     - a continuum, a truss, a shell or ``fluid_dynamics``, when given
     - one constant or formula per component, the same in every block, and
       constants for a truss or a shell
   * - ``axial_stiffness``, ``coupling_stiffness``, ``bending_stiffness``,
       ``shear_stiffness``
     - ``N``, ``N*m``, ``N*m^2``, ``N``
     - a beam given by its section stiffnesses
     - one constant each
   * - ``membrane_stiffness``, ``membrane_bending_coupling``,
       ``flexural_rigidity``, ``transverse_shear_stiffness``
     - ``N/m``, ``N``, ``N*m``, ``N/m``
     - a plate or a circular plate given by its section stiffnesses
     - one constant each
   * - ``foundation_stiffness``
     - ``N/m^2``
     - a beam, when given
     - one constant
   * - ``foundation_modulus``
     - ``N/m^3``
     - a plate or a circular plate, when given
     - one constant

A problem has time terms in a transient run and in an eigenvalue study. A
solid has inertia in both, unless a transient solid takes
``inertia: neglected`` (see :ref:`input-physics`).
"Per block" means a constant, a formula or a table, in every block or one per
block.
"One constant" means the same constant in every block. The heat source can
read the fields, as the source :math:`-\gamma k (T - T_a)` of the cooling fin
of ``examples/cooling_fin.py`` does, with
:math:`\gamma = 400\,\mathrm{m^{-2}}` the ratio of the convection over the
perimeter of the fin to the conduction along it, and
:math:`T_a = 293\,\mathrm{K}` the ambient temperature:

.. code-block:: yaml

   properties:
     thermal_conductivity: 200 W/(m*K)
     volumetric_heat_source: "-[400 1/m^2]*[200 W/(m*K)]*(temperature - [293 K])"

The solve checks the properties against the physics:

- A property that a physics needs and the input leaves out is asked for by
  name, such as ``heat_conduction needs the property thermal_conductivity``.
- A property that no physics of the problem reads is refused, such as a
  ``density`` in a steady ``heat_conduction``.
- ``body_force_density`` is a load of a solid or a fluid, beside the weight
  that ``gravity`` gives it. A flow that a mean pressure gradient
  :math:`G` in :math:`\mathrm{Pa/m}` drives through a periodic channel takes
  it as the body force :math:`G` along the channel:

  .. code-block:: yaml

     properties:
       density: 1000 kg/m^3
       dynamic_viscosity: 1e-3 Pa*s
       body_force_density: [3 N/m^3, 0 N/m^3]
- A property takes the whole quantity, so a component name such as
  ``thermal_conductivity_xx`` is refused.
- ``thermal_conductivity`` takes a scalar.
- The names ``x``, ``y``, ``z``, ``r``, ``time``, ``time_step`` and
  ``cell_size`` are refused, because a formula reads them as the position,
  the time and the cell size. A physical constant is refused, because its
  value is fixed.

.. code-block:: yaml

   properties:
     Young_modulus: 200 GPa
     Poisson_ratio: 0.3
     density: 7850 kg/m^3

.. _input-gravity:

gravity
~~~~~~~

The section ``gravity`` is the gravitational acceleration :math:`\mathbf{g}`
in :math:`\mathrm{m/s^2}`, a list of one quantity per direction of space. A
solid and a flow take its force :math:`\rho\mathbf{g}` per volume, so a
problem with gravity needs ``density``. A solid at finite strain takes the
force per undeformed volume, which stays the same as the body deforms.

The solve refuses gravity on a problem without ``solid_mechanics`` or
``fluid_dynamics``, and a list whose length differs from the dimension of the
mesh. In axisymmetric coordinates gravity acts along the axis :math:`z`, so
its radial component is 0.

.. code-block:: yaml

   gravity: [0 m/s^2, -9.81 m/s^2]

.. _input-models:

models
~~~~~~

The section ``models`` holds balance laws of your own, one entry per law. A
problem takes its equations from ``physics``, from ``models`` or from both.

Each entry states the balance law

.. math::

   \frac{\partial m}{\partial t} + \nabla\cdot\mathbf{F} = s

for one scalar unknown :math:`u`, at each point of the domain. Here :math:`t`
is the time in s, :math:`m` the storage, the amount of the balanced quantity
per volume, :math:`\mathbf{F}` its flux and :math:`s` its source per volume.
:math:`\mathbf{F}` takes the unit of :math:`m` times m/s, and :math:`s` the
unit of :math:`m` per s, so the three terms agree. Each internal state :math:`q` follows its own
rate law

.. math::

   \frac{\mathrm{d}q}{\mathrm{d}t} = g

at each point, with :math:`g` its rate. A state has no flux: it changes only
where it is. The terms and the rates are formulas of the unknown, its gradient
``grad(...)``, the states, the fields of the other physics and models, the
properties, the position and the time.

The model of a hydrogen concentration :math:`c` in :math:`\mathrm{mol/m^3}` that
diffuses and fills traps of density :math:`N` in :math:`\mathrm{mol/m^3}`,
with :math:`\theta` the dimensionless occupancy of the traps:

.. code-block:: yaml

   models:
     hydrogen_trapping:
       unknown: {hydrogen_concentration: {unit: mol/m^3}}
       states:
         trap_occupancy:
           unit: "1"
           initial: 0
           rate: "trapping_rate*hydrogen_concentration*(1 - trap_occupancy) - release_rate*trap_occupancy"
       storage: "hydrogen_concentration + trap_density*trap_occupancy"
       flux: "-diffusivity*grad(hydrogen_concentration)"
       flux_name: hydrogen_flux

   properties:
     trap_density: {unit: mol/m^3, value: 10 mol/m^3}
     trapping_rate: {unit: m^3/(mol*s), value: "[1e3 m^3/(mol*s)]*exp(-[5.7 kJ/mol]/(molar_gas_constant*temperature))"}
     release_rate: {unit: 1/s, value: "[1e7 1/s]*exp(-[60 kJ/mol]/(molar_gas_constant*temperature))"}
     diffusivity: {unit: m^2/s, value: "[1e-7 m^2/s]*exp(-[5.7 kJ/mol]/(molar_gas_constant*temperature))"}

   initial_conditions:
     hydrogen_concentration: 0 mol/m^3

   boundary_conditions:
     left: {hydrogen_concentration: 1 mol/m^3}
     right: {hydrogen_flux: 0 mol/(m^2*s)}

A property outside the vocabulary, such as ``trap_density``, declares its unit
once with ``{unit: ..., value: ...}``. The unit is the SI unit of its
dimension, because a bare number is an SI value. A value in another unit is
written with its unit, as in ``trap_density: {unit: mol/m^3, value: 0.01
mol/L}``, which is :math:`10\ \mathrm{mol/m^3}`.

The storage is :math:`c + N\theta`, so the traps hold part of the hydrogen.
The occupancy rises at the rate :math:`k c (1 - \theta)` and falls at the rate
:math:`p\theta`, with the trapping rate :math:`k` in
:math:`\mathrm{m^3/(mol\,s)}` and the release rate :math:`p` in
:math:`\mathrm{1/s}`. The properties read the ``temperature``, so the problem
also needs ``heat_conduction`` or another model with the unknown
``temperature``.

The keys of an entry are:

``unknown``
   The field that the law solves for: a standard name, such as
   ``temperature``, or a mapping of one name to its ``unit``. Required. A name
   outside the vocabulary needs its unit.

``states``
   The internal states, each a mapping of its ``unit``, its ``initial`` value
   at every point and its ``rate``, the formula of :math:`g`. ``rate`` is
   required. A transient run integrates each state in time, so it needs
   ``initial`` too. A steady solve holds each state at the root of its rate
   and starts Newton's method from ``initial``, 0 when you leave it out.

``storage``, ``flux``, ``source``
   The formulas of :math:`m`, :math:`\mathbf{F}` and :math:`s`. A term you
   leave out is zero.

``expressions``
   Named formulas, each of the form ``{unit: ..., value: ...}``, that the terms,
   the rates and the later expressions read by name. A postprocessor reads an
   expression too.

``flux_name``
   The name of :math:`\mathbf{F}`, which ``boundary_conditions`` and a
   ``flow`` postprocessor take. A name outside the vocabulary takes
   the unit of :math:`\mathbf{F}`.

``method``
   ``FEM`` or ``DMCDM``. One problem takes one method.

Write the formulas of a model as the :ref:`formulas <input-formulas>` of a
property. A model reads a property by its name, so the property section holds
the numbers of the model, as it holds those of a physics. The check refuses a
model whose terms disagree in unit, whose rate has a unit other than that of
its state per s, or whose formula names a quantity that the problem does not
hold. The message names the key, as in ``models.hydrogen_trapping: ... the
terms disagree in dimension``.

In an :ref:`eigenvalue study <input-eigenvalues>`, the source of a model may
read the symbol ``eigenvalue``, the eigenvalue :math:`\lambda` of the study.
Its unit follows the problem. A problem with a time derivative, the time terms
of a physics or the storage of a model, has :math:`\lambda` in
:math:`\mathrm{1/s}`. A problem without one has a dimensionless
:math:`\lambda`, which the source alone defines. The fast group of a reactor
writes its fission source this way, with :math:`\lambda = 1/k` and the
effective multiplication factor :math:`k`:

.. code-block:: yaml

   models:
     fast_group:
       unknown: {fast_flux: {unit: 1/(m^2*s)}}
       flux: "-fast_diffusion_coefficient*grad(fast_flux)"
       source: "-(fast_absorption + fast_to_thermal_scattering)*fast_flux + eigenvalue*thermal_fission_production*thermal_flux"

   eigenvalues: {count: 1}

The fluxes :math:`\phi_1` of ``fast_flux`` and :math:`\phi_2` of
``thermal_flux`` are in :math:`\mathrm{1/(m^2\,s)}`, and the cross sections
in :math:`\mathrm{1/m}`, so the source holds no factor of one second.
:doc:`/tutorials/criticality` solves the whole core.

The other sections take the names of a model:

- ``initial_conditions`` takes the unknown. A transient model with a storage
  needs it. A state takes its initial value in its ``initial`` key, which a
  transient run needs.
- ``boundary_conditions`` takes the unknown, whose value it holds on the
  boundary, and the ``flux_name``, whose value is the outward normal flux
  :math:`\mathbf{F}\cdot\mathbf{n}`, with :math:`\mathbf{n}` the outward unit
  normal. A positive value leaves the body. Both take a constant or a
  formula, such as a flux that grows with the concentration at the surface. A
  boundary without a condition on the model has no flux through it.
- ``postprocessors`` take the unknown, the states and the expressions, and
  ``flow`` takes the ``flux_name``. A state and an expression live
  at the integration points, so they take ``integral``, ``average``,
  ``maximum`` and ``minimum``, each over the averages of the points of each
  cell.
- ``output`` writes the unknown, and ``mesh_adaptivity`` reads it.

In Python, ``models(name, **entry)`` adds an entry. Give the model before the
properties whose formulas read its unknown or its states.

The solve has these limits:

- The unknown and the states are scalars, and a model holds no ``inertia``.
- Only the source reads ``eigenvalue``, and only in a problem with the
  ``eigenvalues`` section, since every other run has no eigenvalue.
- A model reads constants and formulas, so a property that it reads takes no
  table.
- A flux through a boundary goes in ``boundary_conditions`` under the
  ``flux_name``, so the solve refuses the key ``boundary_fluxes``.
- A steady problem holds each state at the root of its rate, where the state
  stops changing, so it refuses a rate that reads no state.
- A transient problem with states takes no ``mesh_adaptivity``, since a new
  mesh does not keep the history of the integration points.
- The step control of a transient run measures the change of the unknowns,
  and not that of the states.

:ref:`theory-user-models` describes how the solve discretises a model.

.. _input-initial-conditions:

initial_conditions
~~~~~~~~~~~~~~~~~~

The section ``initial_conditions`` gives the value of each field at the start
of a run, by its standard name. A scalar field takes one constant or one
formula of the coordinates. A vector field takes a list of them, one per
direction. A formula reads the position, as ``x``, ``y`` and ``z``, or ``r``
and ``z`` in axisymmetric coordinates, and constants. It refuses the fields,
the properties and the time. A table is refused.

A transient run integrates in time every field with a time derivative, and no
start suits every problem, so it needs the initial value of each such field.
The run is refused at ``initial_conditions`` with the field and the physics
that needs it:

- A transient ``heat_conduction`` needs the initial ``temperature``.
- A transient ``solid_mechanics`` with inertia, a continuum, a beam, a plate
  or a circular plate, needs the initial ``displacement`` and
  ``displacement_rate``, in :math:`\mathrm{m}` and :math:`\mathrm{m/s}`. A
  solid at rest in its unloaded shape starts from 0 in every component. A
  beam, a plate or a circular plate takes one value per component of its
  displacement, such as two for the ``displacement_x`` and
  ``displacement_z`` of a beam. A quasi-static solid, with ``inertia:
  neglected``, has no time derivative of its displacement, so it refuses
  both. A truss has the inertia :math:`\rho A` of its section of area
  :math:`A` in :math:`\mathrm{m^2}`, and a shell :math:`\rho h` for its
  displacements and :math:`\rho h^3/12` for its three rotations, with
  :math:`h` its thickness in m. The rotary inertia of a shell is the same about
  every axis, its rotation about the normal included, so it does not depend on
  how the shell lies in space.
- A transient ``fluid_dynamics`` needs the initial ``velocity``, such as
  ``[0 m/s, 0 m/s]`` for a fluid at rest. The pressure follows from the
  velocity, so its initial value is optional.
- A transient model with a storage needs the initial value of its unknown,
  and each of its states needs its ``initial`` key (see
  :ref:`input-models`).

A steady solve starts Newton's method from the values of this section. A field
that the section leaves out starts from 0, except the temperature, which is
absolute and positive: it starts from the mean of the constant temperatures
that the boundary conditions give, the temperatures held on boundaries and at
points and the ambient temperatures of convection and radiation, and from
0 K when they give none. A conductivity, a table or a law of the temperature
then starts inside the range of the problem. A conductivity proportional to
the temperature vanishes at 0 K, where Newton's method could not start.

- A field that no physics or model of the problem solves for is refused, and so is a
  component name such as ``displacement_x``.
- An eigenvalue study refuses the section, because it finds the modes of the
  problem from no starting state.

.. code-block:: yaml

   initial_conditions:
     temperature: 573 K

A slab whose faces are at :math:`300\,\mathrm{K}` and
:math:`305\,\mathrm{K}`, :math:`0.1\,\mathrm{m}` apart, starts at its steady
temperature, which rises by :math:`50\,\mathrm{K/m}` along :math:`x`:

.. code-block:: yaml

   initial_conditions:
     temperature: "[300 K] + [50 K/m]*x"

A solid at finite strain that starts rotated by :math:`0.5\,\mathrm{rad}` as
a rigid body, at rest and free of load, stays free of stress. The test
``test_a_rigid_rotation_leaves_a_solid_at_finite_strain_free_of_stress`` in
``tests/python/test_input_capabilities.py`` gives it this start:

.. code-block:: yaml

   initial_conditions:
     displacement: ["(cos(0.5) - 1)*x - sin(0.5)*y", "sin(0.5)*x + (cos(0.5) - 1)*y"]
     displacement_rate: [0 m/s, 0 m/s]

A bar along :math:`x`, fixed at :math:`x = 0`, starts in place and moves in
its first axial mode with the rate :math:`v_0 \sin(\pi x / (2 L))`, with
:math:`v_0 = 1\,\mathrm{m/s}` and :math:`L = 1\,\mathrm{m}` its length:

.. code-block:: yaml

   initial_conditions:
     displacement: [0 m, 0 m]
     displacement_rate: ["[1 m/s]*sin(pi*x/[2 m])", 0 m/s]

.. _input-boundary-conditions:

boundary_conditions
~~~~~~~~~~~~~~~~~~~

The section ``boundary_conditions`` maps each boundary to the conditions on
it, or to the word ``symmetry``, and each value at a point, by a name of your
own, to its point and its fields. Each key sets a field or a flux through the
boundary. A boundary of a
generated mesh that does not exist is refused with the nearest valid name. A
boundary that the input leaves out, or a physics without a condition on it,
takes the natural condition: no heat flux for ``heat_conduction``, and no
traction for ``solid_mechanics`` and ``fluid_dynamics``.

.. list-table:: The keys of a boundary
   :header-rows: 1
   :widths: 26 22 52

   * - Key
     - Physics
     - Value
   * - ``temperature``
     - ``heat_conduction``
     - The temperature in K.
   * - ``heat_flux``
     - ``heat_conduction``
     - The outward heat flux :math:`\mathbf{q}\cdot\mathbf{n}` in
       :math:`\mathrm{W/m^2}`, positive when heat leaves the body.
   * - ``convection``
     - ``heat_conduction``
     - A mapping of ``heat_transfer_coefficient`` and
       ``ambient_temperature``. The outward heat flux is
       :math:`h_c(T - T_a)`.
   * - ``radiation``
     - ``heat_conduction``
     - A mapping of ``emissivity`` and ``ambient_temperature``. The outward
       heat flux is :math:`\sigma_\mathrm{SB}\,\epsilon\,(T^4 - T_a^4)`.
   * - ``displacement``
     - ``solid_mechanics``
     - A list of one value per direction, in m.
   * - ``displacement_x``, ``displacement_y``, ``displacement_z``
     - ``solid_mechanics``
     - One component in m. The other components stay free.
   * - ``fixed``
     - ``solid_mechanics``
     - ``true``, a support that holds every displacement and rotation of the
       boundary at zero, such as the clamped end of a beam, or ``false``,
       which adds nothing.
   * - ``section_rotation_x``, ``section_rotation_y``,
       ``section_rotation_r``
     - ``solid_mechanics``
     - The rotation in rad of the normal of a plate or of the section of a
       beam or a circular plate in the displacement form.
   * - ``bending_moment``, ``radial_bending_moment``
     - ``solid_mechanics``
     - The bending moment of a mixed beam in :math:`\mathrm{N\,m}`, and the
       radial moment of a classical circular plate in N. An end without a
       condition is free of moment.
   * - ``rotation_x``, ``rotation_y``, ``rotation_z``
     - ``solid_mechanics``
     - The rotation in rad of a shell about an axis.
   * - ``traction``
     - ``solid_mechanics``
     - The force per area, a list of one value per direction, in Pa. At
       finite strain it is :math:`\mathbf{P}\mathbf{N}` per undeformed area,
       with :math:`\mathbf{N}` the outward unit normal of the undeformed
       boundary.
   * - ``surface_pressure``
     - ``solid_mechanics``
     - The pressure :math:`p` in Pa that a load applies to the surface, positive
       inward, the traction :math:`-p\,\mathbf{n}`. At
       finite strain it acts on the deformed boundary.
   * - ``total_force``
     - ``solid_mechanics``
     - The resultant force on the boundary, a list of one value per direction,
       in N, spread as a uniform traction over the boundary.
   * - ``normal_displacement``
     - ``solid_mechanics``
     - The displacement along the outward normal in m, with the tangential
       displacement free: a roller on an inclined or curved face of a
       continuum.
   * - ``angle``
     - ``solid_mechanics``
     - The angle in rad by which the boundary turns rigidly about the axis
       through ``center``.
   * - ``torque``
     - ``solid_mechanics``
     - The torque in :math:`\mathrm{N\,m}` on the boundary about the axis
       through ``center``.
   * - ``center``, ``axis``
     - ``solid_mechanics``
     - The axis of ``angle`` or ``torque``: ``center`` is a point of the axis,
       one length per direction, and ``axis`` its direction, three numbers, in
       three dimensions only.
   * - ``velocity``
     - ``fluid_dynamics``
     - A list of one value per direction, in :math:`\mathrm{m/s}`.
   * - ``velocity_x``, ``velocity_y``, ``velocity_z``
     - ``fluid_dynamics``
     - One component in :math:`\mathrm{m/s}`.
   * - ``pressure``
     - ``fluid_dynamics``
     - The pressure in Pa.

In the table, :math:`h_c` is the heat transfer coefficient in
:math:`\mathrm{W/(m^2\,K)}`, :math:`\epsilon` the dimensionless emissivity
and :math:`\sigma_\mathrm{SB} = 5.670374419 \times 10^{-8}\,\mathrm{W/(m^2\,K^4)}`
the Stefan-Boltzmann constant, the physical constant ``Stefan_Boltzmann_constant``.
Both conditions prescribe the heat flux of the row through the one route of a
prescribed flux. In axisymmetric coordinates the components are
``displacement_r``, ``displacement_z``, ``velocity_r`` and ``velocity_z``.

A scalar value, each entry of a list, and each constant of ``convection`` and
``radiation``, is a constant or a formula. The input refuses a table and a
mapping of blocks as a boundary value, since a condition holds one constant
or formula along its boundary. The traction of a remote stress
:math:`\sigma_\infty` along :math:`x` on an arc of radius :math:`r` reads:

.. code-block:: yaml

   boundary_conditions:
     outer:
       traction: ["[100 MPa]*x/sqrt(x^2 + y^2)", "0 Pa"]

The solve refuses a key whose physics the problem does not have, such as a
``heat_flux`` without ``heat_conduction`` or a ``traction`` without
``solid_mechanics``. A beam, a plate and a circular plate refuse
``traction`` and ``surface_pressure``, since they take their loads in
:ref:`input-loads`, and a component that the formulation does not have, such
as the ``displacement_y`` of a beam. ``convection`` and ``radiation`` refuse a missing or an
unknown constant. A list of the wrong length is refused.

The boundary conditions of ``examples/bus_bar.py`` read:

.. code-block:: yaml

   boundary_conditions:
     left:
       temperature: 40 degC
     right:
       temperature: 10 degC
     top:
       convection:
         heat_transfer_coefficient: 75 W/(m^2*K)
         ambient_temperature: 0 degC

A boundary takes several keys, one per physics, as a heated and clamped edge
does:

.. code-block:: yaml

   boundary_conditions:
     left:
       temperature: 400 K
       displacement_x: 0 m

A boundary turns about an axis by ``angle``, a prescribed rotation, or under
``torque``, a prescribed moment, never both. On a plane mesh the axis is
parallel to :math:`z` through ``center``, so the boundary takes no ``axis``.
In three dimensions it needs ``axis``, a direction that the solve
normalizes. At small strain the rotation by the angle :math:`\theta` (rad) about
the unit axis :math:`\mathbf{k}` through the center :math:`\mathbf{c}` (m) is the
displacement :math:`\theta\,\mathbf{k}\times(\mathbf{x}-\mathbf{c})` of each
point :math:`\mathbf{x}` (m), and at finite strain it is the exact rotation. The
torque :math:`M_t` (:math:`\mathrm{N\,m}`) is the traction
:math:`M_t\,\mathbf{k}\times\mathbf{r}/J_p` of the torsion of a circular
shaft, with :math:`\mathbf{r} = \mathbf{x}-\mathbf{c}` and :math:`J_p` the polar
moment of the boundary in :math:`\mathrm{m^4}`. Both act in ``plane_strain``,
``plane_stress`` and ``three_dimensional`` problems. The input refuses a
``center`` or an ``axis`` without ``angle`` or ``torque``. A box turned by
0.3 rad about a skew axis, and an inner edge loaded by a torque, read:

.. code-block:: yaml

   boundary_conditions:
     left: {angle: 0.3 rad, axis: [1, 2, 2], center: [0.5 m, -1 m, 2 m]}
     inner: {torque: 1 MN*m, center: [0 m, 0 m]}

A roller adds the variable ``normal_force``, the reaction in N at each of
its nodes, and the output and the postprocessors read it by that name.

The word ``symmetry`` takes the place of the mapping of a boundary, and makes
the boundary a plane of symmetry. Each physics of the problem applies its own
condition there:

- ``solid_mechanics``: the displacement normal to the boundary is zero, and
  the tangential traction is zero. The end of a beam holds its axial
  displacement and its slope, and its moment stays free. A plate, a circular
  plate, a truss and a shell refuse the word, so give their components.
- ``fluid_dynamics``: the velocity normal to the boundary is zero, and so is
  the tangential traction.
- ``heat_conduction`` and a model: the flux through the boundary is zero.

A plane of symmetry is normal to a coordinate axis, so the coordinate across
it is the same at all of its nodes. The input refuses another key on a
boundary of symmetry.

.. code-block:: yaml

   boundary_conditions:
     left: symmetry
     bottom: symmetry

An entry whose name is not a boundary and that holds the key ``point`` sets
the values of fields at a point: the field holds its value at the node of the
mesh at that point. The point is a list of one length per direction of the
mesh, as the point of a postprocessor. The other keys are fields or their
components, each a constant or a formula of the time, such as ``pressure`` or
``displacement_y``. The pressure of an enclosed flow is set only up to a
constant by its equations, so one point fixes its level. A plate in plane
stress, held along :math:`x` on its left side, takes one point that holds it
along :math:`y` against its rigid motion:

.. code-block:: yaml

   boundary_conditions:
     reference_pressure: {point: [0.5 m, 0 m], pressure: 0 Pa}
     corner: {point: [0 m, 0 m], displacement_y: 0 m}

The input refuses a point condition named after a boundary, a point without
a field, and a flux, a load or a support at a point, such as ``heat_flux`` or
``fixed``. The solve refuses a point away from the nodes and names the
nearest node. A variable of the first order on quadratic cells, the pressure
of a ``Taylor-Hood`` flow, has its unknowns at the corner nodes, so its point
is a corner node.

.. _input-interfaces:

interfaces
~~~~~~~~~~

The section ``interfaces`` holds the conditions that join two boundaries. Each
entry has a name of your choice and holds one kind with the mapping of its
parameters, and the two sides ``primary`` and ``secondary``, each the name of
a boundary. The two sides are different boundaries, and a boundary of a
generated mesh that does not exist is refused with the nearest valid name.

.. list-table:: The kinds of an interface
   :header-rows: 1
   :widths: 22 20 58

   * - Kind
     - Physics
     - Parameters
   * - ``contact``
     - ``solid_mechanics``
     - ``friction_coefficient``, the Coulomb coefficient :math:`\mu`,
       required, 0 for a contact without friction. The two bodies may
       separate and may not overlap.
   * - ``cohesive_zone``
     - ``solid_mechanics``
     - ``cohesive_strength`` in Pa, the largest traction, and
       ``fracture_energy`` in :math:`\mathrm{J/m^2}`, the work of separation.
       The two sides coincide at the start.
   * - ``gap_heat_transfer``
     - ``heat_conduction``
     - ``gap_conductance`` :math:`h_g` in :math:`\mathrm{W/(m^2\,K)}`, and
       ``primary_emissivity`` and ``secondary_emissivity``, the dimensionless
       emissivities :math:`e_p` and :math:`e_s` of the two sides, given together.
   * - ``periodic``
     - every physics
     - None, so its mapping is empty. Each node of the secondary side is a copy
       of the node of the primary side that a translation carries onto it, for
       every field of the problem.

A contact acts on the nodes of the secondary side, and adds the variable
``contact_pressure`` in Pa, and with friction ``tangential_traction`` in Pa,
which the output and the postprocessors read by these names. A cohesive zone
is :math:`50 E/h` stiff before it opens, with :math:`E` the Young modulus in Pa
and :math:`h` the side of the cells of the secondary side in m, so its solid
takes one constant ``Young_modulus``. Its traction follows the bilinear law of
:doc:`/theory/solid_mechanics`. The heat that enters the primary side per
unit area of a gap is

.. math::

   q_g = h_g\,(T_s - T_p) + \frac{\sigma_\mathrm{SB}\,(T_s^4 - T_p^4)}{1/e_p + 1/e_s - 1},

with :math:`T_p` and :math:`T_s` the temperatures of the primary and the
secondary side in K and :math:`\sigma_\mathrm{SB}` the Stefan-Boltzmann constant
in :math:`\mathrm{W/(m^2\,K^4)}`. The secondary side loses the same heat. A gap needs
``gap_conductance``, the two emissivities, or both. The conductance is a
constant or a formula of the coordinates and the time. Contact and cohesive
zones act between two surfaces of a plane or axisymmetric continuum meshed
with linear cells, and a box, a beam, a plate, a circular plate, a truss and
a shell refuse them.

.. code-block:: yaml

   interfaces:
     joint: {contact: {friction_coefficient: 0.3}, primary: top_of_base, secondary: bottom_of_block}
     glue: {cohesive_zone: {cohesive_strength: 20 MPa, fracture_energy: 300 J/m^2}, primary: lower, secondary: upper}
     gap: {gap_heat_transfer: {gap_conductance: 5 kW/(m^2*K)}, primary: pellet, secondary: clad}
     ends: {periodic: {}, primary: left, secondary: right}

In Python, ``problem.interfaces`` takes the name and the entry, as
``boundary_conditions`` takes a boundary and its conditions:

.. code-block:: python

   problem.interfaces(
       "joint",
       contact={"friction_coefficient": 0.3},
       primary="top_of_base",
       secondary="bottom_of_block",
   )

.. _input-loads:

loads
~~~~~

The section ``loads`` holds the distributed loads of a structure, the
axial force of a generalized plane strain body and the loads at points. Each formulation of
``solid_mechanics`` takes its own loads, and refuses the others at their key.
Each load is a constant or a formula, such as a load that varies along the
axis or in time. A table and a mapping of blocks are refused.

.. list-table:: The loads
   :header-rows: 1
   :widths: 22 18 18 42

   * - Key
     - Unit
     - Formulation
     - Load
   * - ``line_load``
     - ``N/m``
     - ``beam``
     - Along the deflection ``displacement_z``, per unit length.
   * - ``axial_line_load``
     - ``N/m``
     - ``beam``
     - Along the axis, per unit length.
   * - ``surface_load``
     - ``N/m^2``
     - ``plate``, ``circular_plate``
     - Along the deflection ``displacement_z``, per unit area.
   * - ``in_plane_load``
     - ``N/m^2``
     - ``plate``, ``circular_plate``
     - In the plane of the mid-surface, per unit area: ``[f_x, f_y]`` on a
       plate, and the radial load :math:`f_r` alone on a circular plate.
   * - ``axial_force``
     - ``N``
     - ``generalized_plane_strain``
     - Along :math:`z`, the force that the section carries. Default 0, a body
       free along its axis.

A continuum takes its loads as ``boundary_conditions`` and as the property
``body_force_density``. A structure takes no ``traction``, no
``surface_pressure`` and no ``gravity``, since its loads are those of this
section.

.. code-block:: yaml

   physics:
     solid_mechanics: {formulation: plate, thickness: 1 cm}
   loads:
     surface_load: -1 kPa
     in_plane_load: [100 kPa, 0 kPa]

The list ``point_loads`` holds the loads at points. Each entry gives
``point``, one length per direction of the mesh, and the quantities that act
there, each balanced by a physics of the problem:

.. list-table:: The quantities of a point load
   :header-rows: 1
   :widths: 26 12 22 40

   * - Key
     - Unit
     - Physics
     - Load
   * - ``force``, or ``force_x``, ``force_y``, ``force_z``
     - ``N``
     - ``solid_mechanics``
     - A list of one value per component of the displacement, as
       ``traction`` takes, or one component.
   * - ``moment_y``
     - ``N*m``
     - ``solid_mechanics``
     - The couple about :math:`y`, positive from :math:`z` towards :math:`x`, on a
       ``beam`` of the ``Timoshenko`` theory with ``beam_formulation:
       displacement``, whose section rotation it turns.
   * - ``heat_flow``
     - ``W``
     - ``heat_conduction``
     - The heat that enters the body at the point, positive when it heats.

Each value is a constant or a formula of the coordinates and the time. A
load acts at a node of the mesh, so the input refuses a point outside the
mesh and a point away from every node, and names the nearest node. In
axisymmetric coordinates a point off the axis is a ring, and the value is
the total over the ring. A point of a plane body is a line through its
thickness, so a force there needs the ``thickness`` of ``solid_mechanics``
and is the total along that line, and a ``generalized_plane_strain`` body
takes no point force. A plane mesh and a segment of ``heat_conduction`` hold
one unit of depth or of area, so ``heat_flow`` acts on three-dimensional and
axisymmetric meshes only. The input refuses a quantity whose physics the
problem does not have. A load of 10 kN down at the tip of a truss reads:

.. code-block:: yaml

   loads:
     point_loads:
       - {point: [0 m, 0 m, 1 m], force: [0 N, 0 N, -10 kN]}

.. _input-time:

time
~~~~

The section ``time`` makes the run transient. Without it the run is steady.
The run starts at the time 0 s.

``end_time``
   The time at which the run ends, a positive time. Required.

``time_step``
   The first time step :math:`\Delta t`, a positive time. Required.

``step_control``
   How the run chooses each step after the first. A mapping whose key ``by``
   names the controller, with the optional settings of that controller.
   Without it, the step follows the estimated error of each step with the
   relative tolerance :math:`10^{-3}`, as ``{by: error}`` does.

``time_scheme``
   The time scheme. A problem whose fields have a first time derivative at
   most takes ``backward_Euler`` (first order, stable for every step),
   ``Crank-Nicolson`` (second order, stable for every step, and it can
   oscillate after a sharp change) or ``forward_Euler`` (explicit, stable
   below a critical step). A problem with inertia, a solid whose inertia is
   included or a model with an inertia, takes ``generalized_alpha`` (second
   order, with a damping of the highest frequencies) [ChungHulbert1993]_ or
   ``Newmark`` (the average acceleration rule, second order and without
   damping). A scheme of the other kind is refused. Default
   ``backward_Euler``, and ``generalized_alpha`` with inertia.

``spectral_radius``
   The damping of ``generalized_alpha``: its spectral radius at infinite
   frequency, from 0, which damps the highest frequency in one step, to 1,
   which damps none. The input refuses it with another scheme. Default 0.75.

``maximum_steps``
   The run stops after this many accepted steps, an integer of at least 1.
   Default: no limit.

.. list-table:: The step controllers
   :header-rows: 1
   :widths: 16 34 50

   * - ``by``
     - Setting and default
     - Step
   * - ``error``
     - ``error_tolerance``, a number above 0 and at most 1. Default
       :math:`10^{-3}`.
     - The step that keeps the estimated local error of each variable,
       against its scale (:doc:`solving`), at the tolerance. A step whose
       error exceeds it is repeated with a smaller step.
   * - ``iterations``
     - ``target_iterations``, an integer of at least 1. Default 4.
     - A larger step after a step that took fewer nonlinear iterations than
       the target, and a smaller step after one that took more.
   * - ``iterations``
     - ``iteration_window``, an integer of at least 0. Default 2.
     - The half-width of the band of iterations around
       ``target_iterations`` inside which the step stays.
   * - ``fixed``
     - no setting
     - The initial time step throughout, with the last step shortened so
       that the run ends at ``end_time``.
   * - ``Courant``
     - ``Courant_number``, a positive number. Default 0.5.
     - The step that gives this Courant number,
       :math:`\Delta t \max_e |\mathbf{v}|/h_e` with :math:`h_e` the size of
       the cell :math:`e` in m, at the velocity of the step before. It needs
       ``fluid_dynamics`` with ``time_integration: projection``.

Every controller also takes these settings:

``minimum_time_step``, ``maximum_time_step``
   The bounds of the step, positive times. A run that would go below the
   smallest step stops as a failure. ``by: fixed`` never grows beyond
   ``time_step``, so it refuses ``maximum_time_step``. Default
   ``time_step`` divided by :math:`10^{6}`, and the whole run.

``growth_factor``
   The most that the step grows from one accepted step to the next, a number
   of at least 1. Default 2.

``cutback_factor``
   The factor of the step after a step whose nonlinear solve fails, above 0
   and at most 1. Default 0.5.

``maximum_rejected_steps``
   The number of rejected steps in a row that stops the run as a failure, an
   integer of at least 1. Default 10.

The defaults are those of :meth:`~dualmesh.engine.Problem.solve_transient`, which the
input leaves to it. A setting of another controller is refused, such as
``error_tolerance`` with ``by: fixed``.
:doc:`/user_guide/solving` describes the transient solve.

.. code-block:: yaml

   time:
     end_time: 40 s
     time_step: 0.1 s
     time_scheme: Crank-Nicolson
     step_control: {by: error, error_tolerance: 1e-4, maximum_time_step: 5 s}

.. _input-eigenvalues:

eigenvalues
~~~~~~~~~~~

The section ``eigenvalues`` makes the problem an eigenvalue study, in place of
a steady or a transient run. Every field varies in time as
:math:`\hat{u}\, e^{-\lambda t}`, with :math:`\hat{u}` the mode, :math:`t`
the time in s and :math:`\lambda` the eigenvalue in :math:`\mathrm{1/s}`.
The time terms of the problem then define :math:`\lambda`: a storage
:math:`c\,\partial u/\partial t` becomes :math:`-\lambda c\,\hat{u}`, and an
inertia :math:`\rho\,\partial^2 u/\partial t^2` becomes
:math:`\lambda^2 \rho\,\hat{u}`. The source of a model may also read
:math:`\lambda` as the symbol ``eigenvalue`` (see :ref:`input-models`). A
problem without a time derivative takes :math:`\lambda` from that source
alone, and :math:`\lambda` is then dimensionless. The prescribed values of the
boundary conditions are zero in a mode. Every key is optional.

``count``
   The number of eigenvalues, an integer of at least 1. Default 1.

``near``
   The value that the eigenvalues are closest to, in the unit of
   :math:`\lambda`, or the angular frequency :math:`\omega` in
   :math:`\mathrm{rad/s}` that the modes of a vibration are closest to.
   Default 0, so the study finds the slowest modes, or the smallest
   :math:`|\lambda|`.

``relative_tolerance``
   The relative tolerance of the Arnoldi iteration, a positive number.
   Default :math:`10^{-10}`.

The eigenvalues of a cooling body, whose time term is the storage of heat,
are its rates of decay. A vibration is a problem whose only time term is an
inertia. Its eigenvalues are :math:`\lambda = i\omega`, with :math:`\omega`
the angular frequency in :math:`\mathrm{rad/s}`, and the study also gives its
natural frequencies :math:`f = |\operatorname{Im}\lambda|/(2\pi)` in Hz.

A problem with ``eigenvalues`` refuses the sections ``time``,
``mesh_adaptivity``, ``initial_conditions`` and ``postprocessors``, since a
mode has no scale of its own. The results hold the eigenvalues, closest to
``near`` first, and the fields of the first mode. The output writes each mode,
with its largest value 1, as ``<file>_mode_<number>.vtu``.

.. code-block:: yaml

   eigenvalues: {count: 6, near: 0 1/s}

A bar of steel of length :math:`L = 1\,\mathrm{m}`, fixed at one end and free
at the other, vibrates along its axis at :math:`f_n = (2n - 1)\,c/(4L)` for
:math:`n = 1, 2, \ldots`, with the wave speed :math:`c = \sqrt{E/\rho}` in
:math:`\mathrm{m/s}`. The test
``test_the_natural_frequencies_of_a_bar_are_those_of_its_axial_waves`` in
``tests/python/test_input_capabilities.py`` checks the first two to
:math:`10^{-3}`.

A bare reactor core has no time derivative in its two-group diffusion
equations, so its eigenvalue :math:`\lambda = 1/k` is a number, and the
smallest :math:`\lambda` gives the largest multiplication factor :math:`k`.
:doc:`/tutorials/criticality` computes it.

.. _input-buckling:

buckling
~~~~~~~~

The section ``buckling`` makes the problem a linear buckling study about its
steady solve. The study solves
:math:`(\mathbf{K} + \lambda\,\mathbf{K}_\sigma)\,\mathbf{x} = 0`, with
:math:`\mathbf{K}` the stiffness matrix of the undeformed solid,
:math:`\mathbf{K}_\sigma` the geometric stiffness matrix of the stresses of
the steady solve, :math:`\mathbf{x}` the buckling mode and :math:`\lambda`
the load factor, the dimensionless multiple of the loads of the problem at
which the solid buckles. The geometric stiffness is that of the geometrically
nonlinear equations, so the solid takes ``kinematics: finite`` (a continuum)
or ``kinematics: von_Karman`` (a beam, a plate or a circular plate). A truss
and a shell are refused.

``count``
   The number of load factors, an integer of at least 1. Default 1.

The results hold the load factors, smallest first, in ``load_factors``, and
the fields and the postprocessors of the steady solve. The output writes the
steady fields and each mode, with its largest value 1, as
``<file>_mode_<number>.vtu``. A load that stretches the solid has no
positive load factor, and the solve stops with a message.

.. code-block:: yaml

   physics:
     solid_mechanics:
       formulation: beam
       kinematics: von_Karman
       cross_section: {width: 20 mm, height: 10 mm}
   loads:
     point_loads: [{point: [1 m], force: [-1 kN, 0 N]}]
   buckling: {count: 2}

A pinned column of length :math:`L` buckles at the Euler loads
:math:`P_k = k^2\pi^2 E I/L^2`, with :math:`E` the Young modulus in Pa and
:math:`I` the second moment of area in :math:`\mathrm{m^4}`. The test
``test_a_pinned_column_buckles_at_the_Euler_load`` in
``tests/python/test_case_studies.py`` checks the first two load factors and
their second-order convergence.

.. _input-sensitivities:

sensitivities
~~~~~~~~~~~~~

The section ``sensitivities`` gives the derivatives of an objective of the
steady solve with respect to properties, by one adjoint solve after it. With
:math:`\mathbf{R}(\mathbf{U}, p) = 0` the equations of the solve,
:math:`\mathbf{U}` the unknowns, :math:`p` a parameter and :math:`g` the
objective, the adjoint :math:`\boldsymbol{\lambda}` solves
:math:`\mathbf{J}^{\mathsf{T}}\boldsymbol{\lambda} = (\partial
g/\partial\mathbf{U})^{\mathsf{T}}`, with :math:`\mathbf{J}` the Jacobian
matrix, and :math:`\mathrm{d}g/\mathrm{d}p = -\boldsymbol{\lambda}^{\mathsf{T}}
\partial\mathbf{R}/\partial p`. The study costs one linear solve and one
assembly of the equations per parameter. Both keys are required.

``objective``
   The name of a postprocessor of the integral of a field over the domain,
   such as ``stored: {integral: temperature}``.

``parameters``
   The list of the properties of the derivatives, each of one constant value.
   A parameter is a property that the kernels read by name: the
   ``thermal_conductivity``, ``volumetric_heat_source``, ``density`` and
   ``specific_heat_capacity`` of ``heat_conduction``, or a property that a
   model reads. A property that a physics takes as a number of its own, such
   as the Young modulus of a solid, is refused.

The results hold the derivatives in ``sensitivities``, a mapping from each
parameter to its derivative in SI, the unit of the objective over the unit
of the property, and the fields and the postprocessors of the steady solve.
The adjoint differentiates a steady solve alone, so the input refuses the
section with another study.

.. code-block:: yaml

   postprocessors:
     stored: {integral: temperature}
   sensitivities:
     objective: stored
     parameters: [thermal_conductivity, volumetric_heat_source]

The test ``test_the_sensitivities_of_conduction_match_the_solves`` in
``tests/python/test_case_studies.py`` checks each derivative against the
central difference of two solves to :math:`10^{-5}`.

.. _input-mesh-adaptivity:

mesh_adaptivity
~~~~~~~~~~~~~~~

The section ``mesh_adaptivity`` refines the mesh where the error indicator of
a field is large, and coarsens it where the indicator is small. The indicator
is that of Zienkiewicz and Zhu [ZienkiewiczZhu1987]_, from the difference
between the gradient of the field and its recovered gradient on each cell. For
a vector field the squared indicators of its components add up. Every key is
required, and ``step_interval`` is read in a transient run only.

``field``
   The field whose indicator drives the adaptivity: a field that a physics
   of the problem solves for, such as ``temperature``.

``refine_fraction``
   A number above 0 and at most 1. The cells refined are the smallest set
   whose squared indicators add up to this fraction of their total, the
   largest first [Dorfler1996]_.

``coarsen_fraction``
   A number from 0 to 1. The cells coarsened are the largest set of refined
   cells, outside those marked for refining, whose squared indicators add up
   to at most this fraction of the total, the smallest first.

``maximum_refinement_level``
   The number of times a cell of the starting mesh can be refined. An
   integer of at least 0.

``step_interval``
   The number of accepted time steps between two adaptations of a transient
   run. An integer of at least 1. A steady run adapts after each solve, so
   the input refuses a step interval there.

A steady run solves, marks and adapts in cycles through
:func:`~dualmesh.solve_with_adaptive_refinement`. Each solve starts from the
solution of the last mesh. The cycles stop when no marked cell can be refined
further, or after :math:`4 d\,n_\mathrm{max} + 1` cycles, with :math:`d` the
dimension of the mesh and :math:`n_\mathrm{max}` the maximum refinement
level. A transient run adapts the mesh through
:func:`~dualmesh.solve_transient_with_adaptive_refinement` after every
``step_interval`` accepted steps, and goes on from the time reached, with the
solution carried to the new mesh and the step that the controller chose. :doc:`/user_guide/adaptivity`
describes adaptive refinement.

.. code-block:: yaml

   mesh_adaptivity:
     field: temperature
     refine_fraction: 0.5
     coarsen_fraction: 0.05
     maximum_refinement_level: 3

The test ``tests/python/test_parallel.py`` runs this adaptivity on a plate
whose boundary temperature jumps at a corner.

.. _input-postprocessors:

postprocessors
~~~~~~~~~~~~~~

The section ``postprocessors`` maps each name you choose to one reduction of a
quantity and its place, ``{reduction: quantity, place}``. The reduction is
exactly one of the keys ``integral``, ``average``, ``maximum``, ``minimum``,
``value`` and ``flow``, and its value is the quantity it reduces. The place is
one of the keys ``block``, ``boundary``, ``point`` and ``line``, and each
reduction takes the places of this table:

.. list-table:: The reductions and their places
   :header-rows: 1
   :widths: 16 34 50

   * - Reduction
     - Places
     - Value and unit
   * - ``integral``
     - None, the whole domain, or ``block`` or ``boundary``.
     - The integral of the field over the domain or the cells of the blocks,
       in the unit of the field times :math:`\mathrm{m^3}` in three dimensions
       and in axisymmetric coordinates, :math:`\mathrm{m^2}` in a plane
       problem and :math:`\mathrm{m}` on a segment. Over a boundary, the
       integral of a number or a formula, in its unit times
       :math:`\mathrm{m^2}` in three dimensions and in axisymmetric
       coordinates, :math:`\mathrm{m}` in a plane problem and 1 at the end of
       a segment.
   * - ``average``
     - None, ``block`` or ``boundary``.
     - The integral divided by the volume of the domain or the blocks, or by
       the area of the boundary, in the unit of the field.
   * - ``maximum``
     - None, ``block`` or ``boundary``.
     - The largest value of the field at the nodes of the domain, of the
       cells of the blocks or of the boundary.
   * - ``minimum``
     - None, ``block`` or ``boundary``.
     - The smallest value of the field at those nodes.
   * - ``value``
     - ``point`` or ``line``. Required.
     - The value of the field at the point, or at the points of the line,
       in the unit of the field.
   * - ``flow``
     - ``boundary``. Required.
     - The flow of ``heat_flux`` out through the boundary, in W in three
       dimensions and in axisymmetric coordinates, :math:`\mathrm{W/m}` in a
       plane problem and :math:`\mathrm{W/m^2}` on a segment. Or the
       integral of ``traction`` over the boundary, the force on the solid
       through it or the force of the fluid on it, in N, or in
       :math:`\mathrm{N/m}` in a plane problem without a thickness. Or the
       flow of ``velocity``, the volume of fluid that leaves through the
       boundary per unit time, in :math:`\mathrm{m^3/s}`, or in
       :math:`\mathrm{m^2/s}` in a plane flow.

The places take these values:

``block``
   A block name or a list of them. The one block of a generated mesh is
   ``domain``, the whole domain.

``boundary``
   A boundary name or a list of them.

``point``
   A list of one length per direction, such as ``[0.05 m, 0 m]``.

``line``
   A mapping of ``from`` and ``to``, two points, and ``count``, an integer of
   at least 2. All three are required. The line holds ``count`` evenly
   spaced points from ``from`` to ``to``, both ends included.

A place that the reduction does not take is refused at its key, with the
places that the reduction takes, as in ``postprocessors.peak.point: a maximum
takes the whole domain, a block or a boundary, so it takes no point.``

In axisymmetric coordinates an integral spans the body of revolution. The
field of a reduction is a scalar field, such as ``temperature`` or
``pressure``, or a component, such as ``displacement_x``. A ``flow`` of
``heat_flux`` is positive when the heat leaves the body.

The reductions have these rules:

- ``flow`` takes ``heat_flux`` in a problem with
  ``heat_conduction``, or the ``flux_name`` of a model, in the unit of its
  flux times the measure of the boundary.
- ``flow`` takes ``traction``, or one of its components
  ``traction_x``, ``traction_y`` and ``traction_z`` (``traction_r`` and
  ``traction_z`` in axisymmetric coordinates), in a problem with
  ``solid_mechanics``. It is the integral of the traction
  :math:`\boldsymbol{\sigma}\mathbf{n}` over the boundary, with
  :math:`\boldsymbol{\sigma}` the Cauchy stress in Pa and :math:`\mathbf{n}`
  the outward unit normal: the force of the surroundings on the body. On a
  boundary that prescribes the displacement it is the reaction of the
  support, the residual of the equations at the nodes of the boundary, which
  balances the loads to the tolerance of the solve. On a loaded boundary it is
  the load. An axisymmetric integral spans the surface of revolution, and a
  plane one is per unit depth. ``traction`` alone gives one postprocessor per
  component of the displacement, named ``<name>_x``, ``<name>_y`` and
  ``<name>_z``, or ``<name>_x`` and ``<name>_z`` for a beam.
- ``flow`` takes ``traction`` and its components in a problem with
  ``fluid_dynamics`` too. It is then the force of the fluid on the boundary,
  the integral of :math:`-\boldsymbol{\sigma}\mathbf{n}` with
  :math:`\boldsymbol{\sigma}` the stress of the fluid, from the residual of
  the momentum equations, such as the drag and the lift of a cylinder in a
  channel. ``flow`` takes ``velocity`` in a problem with ``fluid_dynamics``:
  the flow of the mass equation, which the flow conserves exactly, positive
  when the fluid leaves. A mass flow is the density times this volume flow.
- A ``flow`` through a list of boundaries counts each node once: a corner
  node that two of the boundaries hold carries its reaction once, and the
  fluxes of the conditions of each boundary add to it. The flow through the
  four sides of a closed cavity is then the whole reaction of its walls.
- An ``integral`` or an ``average`` over a ``boundary`` integrates a number,
  such as 1 for the area of the boundary, or a scalar formula of the fields,
  their components, the position and the time over each side of the
  boundaries once. A formula that reads a gradient, a state, the normal or
  the cell size is refused. The Robin flux of a convection condition,
  :math:`h_c (T - T_a)`, integrated over the top of a plate, reads
  ``{integral: "[25 W/(m^2*K)]*(temperature - [293 K])", boundary: top}``.
- A reduction over a ``block`` of a mesh file reads the block of each cell,
  which a distributed run does not give, so it runs on one process.
- A stress is a ``value`` of one component, such as ``stress_yy``, or of
  ``von_Mises_stress``. It is the Cauchy stress in Pa that the solid computes
  in the cell that holds the point, at small or finite strain, with the
  thermal strain of a thermal expansion. Its value at a point outside the mesh
  is NaN. The von Mises stress is
  :math:`\sigma_\mathrm{v} = \sqrt{\tfrac{3}{2}\,\mathbf{s}:\mathbf{s}}`,
  with :math:`\mathbf{s}` the deviator of :math:`\boldsymbol{\sigma}`, and it
  holds the out-of-plane stress of a plane strain problem. A structure and a
  member compute their stresses through their section, so they refuse a
  stress at a point.
- A state or an expression of a model lives at the integration points, so it
  takes an ``integral``, an ``average``, a ``maximum`` or a ``minimum`` over
  the whole domain or a block, each over the averages of the points of each
  cell.
- A ``value`` along a ``line`` writes ``<file>_<name>.csv``, with ``<file>``
  the base name of ``output``, so it needs the ``output`` section. The columns
  are ``distance [m]``, the distance along the line from ``from``, then the
  coordinates, such as ``x [m]`` and ``y [m]``, and the field with its unit,
  as in ``velocity_x [m/s]``. A steady run writes the line once, at its end.
  A transient run writes it at each output time, with the column ``time [s]``
  first and the rows of every output time so far. The results give the same
  table with ``solution.line(name)``.

.. code-block:: yaml

   postprocessors:
     heat_through_left: {flow: heat_flux, boundary: left}
     temperature_bottom: {value: temperature, point: [0.05 m, 0 m]}
     hottest: {maximum: temperature}
     hottest_fuel: {maximum: temperature, block: fuel}
     mean_top: {average: temperature, boundary: top}
     reaction: {flow: traction_y, boundary: jaws}
     walls: {flow: traction, boundary: [left, right, bottom, top]}
     inflow: {flow: velocity, boundary: inlet}
     top_area: {integral: 1, boundary: top}
     edge: {value: von_Mises_stress, point: [60 mm, 6 mm, 0 mm]}
     centreline:
       value: velocity_x
       line: {from: [0.5 m, 0 m], to: [0.5 m, 1 m], count: 101}

In Python a line is a dict, since ``from`` is a word of Python:
``postprocessors("centreline", value="velocity_x", line={"from": ["0.5 m",
"0 m"], "to": ["0.5 m", "1 m"], "count": 101})``.

.. _input-output:

output
~~~~~~

The section ``output`` writes the fields and the postprocessors to files. The
keys ``file`` and ``fields`` are required, and ``step_interval`` belongs to a
transient run.

``file``
   The base name of the files, relative to the folder of the case file, or
   to the working directory in Python.

``step_interval``
   A transient run writes the fields at its start, every ``step_interval``-th
   accepted time step and at its end. An integer of at least 1, and 1 when it
   is left out. A steady run writes the fields once, at its end, and refuses a
   ``step_interval``.

``fields``
   The list of fields to write: ``temperature``, ``displacement``,
   ``velocity``, ``pressure`` and the unknowns of the models, those of the
   problem.

The section lowers onto the :class:`~dualmesh.Output` group of the solve, with
the same ``file`` and ``step_interval``, so the input and Python write the same
files:

- ``<file>.vtu`` in a steady run, and ``<file>_00000.vtu``,
  ``<file>_00001.vtu`` and so on in a transient run, one VTK (Visualization
  Toolkit) unstructured grid file per output time. A run on several processes
  writes one piece per process and a parallel VTU (PVTU) index of the pieces
  in their place.
- ``<file>.pvd`` in a transient run, a collection of those files, which
  ParaView opens as one time series. The files of a transient run that adapts
  its mesh go on in one numbering and one collection.
- ``<file>.csv``, the postprocessors, one column per postprocessor after the
  column ``time [s]``, with the unit in each header, as in ``peak [K]``. The
  run writes it when the input has postprocessors other than lines.
- ``<file>_<name>.csv`` for each ``value`` along a ``line``.
- ``<file>_mode_<number>.vtu`` for each mode of an eigenvalue study.

The first process writes the collection and the table.

.. code-block:: yaml

   output:
     file: bus_bar
     fields: [temperature]

.. _input-solver:

solver
~~~~~~

The section ``solver`` sets the nonlinear solve. Every key is optional.

``nonlinear_solver``
   ``Newton``, Newton's method with the exact Jacobian, ``Picard``, direct
   iteration with lagged coefficients, or ``linear``, one linear solve for a
   linear problem. Default ``Newton``.

``relative_tolerance``
   The tolerance of the nonlinear solve, a positive number. Each equation
   converges when its residual is at most this fraction of the size of its
   own terms, so the test holds in any unit. Default :math:`10^{-10}`.

``maximum_iterations``
   The most iterations of one nonlinear solve, an integer of at least 1.
   Default 50.

``line_search``
   ``automatic``, ``none`` or ``backtracking``. ``backtracking`` halves a
   Newton step until the residual falls, at most
   ``maximum_line_search_steps`` times (default 10). ``automatic`` takes it
   where the limiter of an advection scheme needs it, and none elsewhere.
   Default ``automatic``.

``relaxation``
   The relaxation :math:`\gamma` of an iteration without a line search,
   from 0 to below 1: each iterate keeps the fraction :math:`\gamma` of the
   one before. The input refuses it with ``line_search: backtracking``.
   Default 0.

``linear_tolerance``
   The relative tolerance of an iterative linear solve that you choose with
   ``PETSc_options``, and of the linear solves outside Newton's method.
   Default :math:`10^{-12}`.

``error_on_divergence``
   Whether a nonlinear solve that does not converge stops the run with an
   error, ``true`` or ``false``. Default ``true``.

``PETSc_options``
   A mapping of options of PETSc (the Portable, Extensible Toolkit for
   Scientific Computation), without their leading dash, to texts or numbers.
   ``true`` gives the option as a flag without a value, and ``false`` gives
   it the value ``false``, as in Python. Options that start with ``snes_`` go
   to the nonlinear solver of PETSc, and the others replace the choice of the
   linear solver. A leading dash is refused.

The solve refuses ``PETSc_options.snes_rtol``, ``snes_atol`` and
``snes_stol``, which the convergence test does not read. Give
``relative_tolerance`` instead. :doc:`/user_guide/solving` describes the options and
the choice of the linear solver.

.. code-block:: yaml

   solver:
     relative_tolerance: 1e-8
     maximum_iterations: 20
     PETSc_options:
       ksp_type: preonly
       pc_type: lu

.. _input-example:

A whole input
-------------

The bus bar of Example 5.4.3 of [Reddy2024]_ is a plate of
:math:`0.1\,\mathrm{m}` by :math:`0.05\,\mathrm{m}` with a conductivity of
:math:`20\,\mathrm{W/(m\,K)}` and a heat source of
:math:`1\,\mathrm{MW/m^3}`. Its left and right sides are held at
:math:`40` and :math:`10\,^\circ\mathrm{C}`, its bottom is insulated, and its
top loses heat by convection with
:math:`h_c = 75\,\mathrm{W/(m^2\,K)}` to air at :math:`0\,^\circ\mathrm{C}`.
The file ``examples/bus_bar.py`` builds it in Python:

.. literalinclude:: ../../examples/bus_bar.py
   :language: python
   :pyobject: bus_bar

The same input as a case file reads:

.. code-block:: yaml

   mesh:
     rectangle:
       size: [0.1 m, 0.05 m]
       cells: [10, 5]
   method: DMCDM
   physics:
     heat_conduction: {}
   properties:
     thermal_conductivity: 20 W/(m*K)
     volumetric_heat_source: 1 MW/m^3
   boundary_conditions:
     left:
       temperature: 40 degC
     right:
       temperature: 10 degC
     top:
       convection:
         heat_transfer_coefficient: 75 W/(m^2*K)
         ambient_temperature: 0 degC
   postprocessors:
     heat_through_left: {flow: heat_flux, boundary: left}
     heat_through_right: {flow: heat_flux, boundary: right}
     temperature_bottom: {value: temperature, point: [0.05 m, 0 m]}
     temperature_top: {value: temperature, point: [0.05 m, 0.05 m]}
     hottest: {maximum: temperature}
   output:
     file: bus_bar
     fields: [temperature]

The test ``tests/python/test_front_end.py`` checks that the temperature at the
middle of the bottom edge is :math:`83.142\,^\circ\mathrm{C}`, the value of
the book to three decimals.
