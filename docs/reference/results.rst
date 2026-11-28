Results, tables and output files
================================

.. currentmodule:: dualmesh

Every solve and every study of a :class:`dualmesh.engine.Problem`, the
developer layer, returns a result object.  Its ``summary()`` method returns a
report as text, its ``tables`` attribute holds its numbers as :class:`Table`
objects, and its ``write_json`` and ``write_csv`` methods write them to JSON
(JavaScript Object Notation) and CSV (comma-separated values) files.
:meth:`dualmesh.engine.Problem.sensitivities` returns a
:class:`~dualmesh.engine.SensitivityResult`.  An :class:`Output` group sets
the files of the fields that a study writes.  The result of the input,
:class:`results`, is on :doc:`input`.

.. currentmodule:: dualmesh.engine

.. autosummary::
   :toctree: generated/
   :template: class.rst

   SolveResult
   SensitivityResult

.. currentmodule:: dualmesh

.. autosummary::
   :toctree: generated/
   :template: class.rst

   Table
   Output

Post-processors
---------------

A post-processor computes one number after every solve and every time step,
and the problem keeps the numbers as a history
(:meth:`dualmesh.engine.Problem.add_postprocessor`).  The types are:

.. currentmodule:: dualmesh.postprocessors

.. autosummary::
   :toctree: generated/
   :template: class_alone.rst

   PointValue
   Maximum
   Minimum
   Integral
   Average
   PropertyPointValue
   PropertyMaximum
   PropertyMinimum
   PropertyIntegral
   PropertyAverage
   VonMisesStressPointValue
   HeatFlow
   ReactionForce
   Force
   FlowRate
   BoundaryFlux
   KernelBoundaryFlux
