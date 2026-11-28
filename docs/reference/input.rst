The input
=========

.. currentmodule:: dualmesh

A :class:`Problem` holds the input of one simulation as a tree of sections:
the mesh, the physics, the properties, the conditions, the time span or the
eigenvalue study, the postprocessors and the settings of the solve.
:class:`Problem` takes the tree as a dictionary, reads it from a case file in
YAML (YAML Ain't Markup Language) or TOML (Tom's Obvious Minimal Language), or
starts from nothing.  Each method of :class:`Problem` sets the section of its
name.  :meth:`Problem.solve` solves the problem and returns a
:class:`results` object.  :doc:`/user_guide/input` describes every section
and key.

.. autosummary::
   :toctree: generated/
   :template: class.rst

   Problem
   results

.. autosummary::
   :toctree: generated/

   table
