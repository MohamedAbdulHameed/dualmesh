# SPDX-License-Identifier: LGPL-2.1-or-later
"""The formulas of the physics level, read by the model language of the case files.

A text given to a parameter of a physics or a coupling, or to the right side of a boundary
condition written as text, is a formula of the model language (:mod:`dualmesh.model`), as in a
case file.  A bare number is a value in SI units, which takes the unit that its term needs, and
a number in square brackets with its unit, such as ``[250 MPa]``, is converted to SI.  A
formula reads:

- the position ``x``, ``y`` and ``z`` in m, the names of the engine, so in axisymmetric
  coordinates ``x`` is the radius and ``y`` the axial coordinate,
- the time ``t`` (or ``time``) in s, and ``pi``,
- the physical constants of the registry, such as ``molar_gas_constant``,
- the fields by their standard names, such as ``temperature`` or ``displacement_x`` (in
  axisymmetric coordinates ``displacement_x`` is the radial component),
- the variables of the problem by their names, such as ``bending_moment``, each in its unit.

:func:`~dualmesh.model.engine_form.engine_formula`, the lowering of the case files, checks that
the dimension of the formula agrees with the unit of the parameter and writes it in the
engine's expression language.  A term without a bare number to take a unit is checked, so
``exp(temperature)``, ``sin(x)`` and ``temperature + x`` are refused, as is a formula whose
dimension differs from the unit of the parameter.  A Python number stays a number in SI units, the name of a function
registered with :meth:`~dualmesh.engine.Problem.add_function` passes as it is, and a text that the
lowering wrote before (an :class:`~dualmesh.model.engine_form.engine_text`) passes unchanged.
"""

from __future__ import annotations

import dataclasses
import math
import re

from .. import units
from ..model import graph
from ..model.engine_form import engine_formula, engine_text, write_expression
from ..model.syntax import parse
from ..parameters import InputError


def model_unit(unit: str) -> str:
    """The unit of a declaration in the syntax of the model language, where a product takes
    ``*``: ``W/(m K)`` becomes ``W/(m*K)``.  No unit is ``1``."""
    return re.sub(r"(?<=[\w)])\s+(?=[\w(])", "*", unit.strip()) or "1"


@dataclasses.dataclass(frozen=True)
class formula_context:
    """What the formulas of one problem read: the coordinate system of the parser, the engine's
    names of the variables of each standard field, the symbols of the variables of the problem,
    and the names of its registered functions."""

    coordinate_system: str
    variables: dict
    symbols: dict
    functions: frozenset = frozenset()

    def lower(self, value, unit: str, where: str, name: str, symbols: dict | None = None):
        """The value of the parameter ``name`` in ``unit`` as the engine takes it: a number, or
        the text of a formula lowered by the model language.  ``where`` names the physics in a
        message, and ``symbols`` adds names that this formula alone reads."""
        if not isinstance(value, str) or isinstance(value, engine_text):
            return value
        if value.strip() in self.functions:
            return engine_text(value.strip())
        unit = model_unit(unit)
        names = self.symbols if symbols is None else {**self.symbols, **symbols}
        path = f"{where}, {name} in {unit}"
        return engine_formula(
            value, unit, path, self.coordinate_system, self.variables, names, taker=name
        )

    def lower_all(self, value, unit: str, where: str, name: str, symbols: dict | None = None):
        """:meth:`lower` of a value or of each item of a list of values."""
        if isinstance(value, (list, tuple)):
            return [self.lower(item, unit, where, name, symbols) for item in value]
        return self.lower(value, unit, where, name, symbols)


def field_variables(physics, coordinates: str) -> dict:
    """The engine's names of the variables of the standard fields that ``physics`` solve for,
    one per component: by the letters x, y and z, or, in axisymmetric ``coordinates``, the
    radial and the axial component."""
    letters = ("r", "z") if coordinates == "axisymmetric" else ("x", "y", "z")
    result = {}
    for item in physics:
        if item.type_name == "heat_conduction":
            result["temperature"] = [item.temperature]
        elif item.type_name == "solid_mechanics":
            # The vector fields of a solid: its displacement, the section rotation of a plate
            # or a beam and the rotation of a shell.
            for name in ("displacement", "section_rotation", "rotation"):
                result[name] = [f"{name}_{letter}" for letter in letters]
        elif item.type_name == "fluid_dynamics":
            result["velocity"] = [f"{item.velocity}_{letter}" for letter in letters]
            if item._pressure_formulation:
                result["pressure"] = [item.pressure]
    return result


def variable_symbols(units_of: dict, coordinate_system: str) -> dict:
    """The symbols of a formula: ``t`` and ``pi``, and each variable of ``units_of`` (name ->
    SI unit) that is not a standard name or a component of one, as a field in its unit."""
    symbols = {"t": graph.time(), "pi": graph.number(math.pi)}
    registry = units.standard_names()
    reserved = {*units.position_names[coordinate_system], *symbols}
    for name, unit in units_of.items():
        component = units.split_component(name, coordinate_system)
        if name in reserved or name in registry or (component and component[0] in registry):
            continue
        try:
            symbols[name] = graph.field(name, model_unit(unit))
        except InputError:
            # A unit that is not a coherent SI unit leaves the variable out of the formulas.
            continue
    return symbols


def problem_context(problem, physics=()) -> formula_context:
    """The context of the formulas of ``problem``, with the physics of the problem and
    ``physics``, which may not be part of it yet.  The parser reads the position by the
    Cartesian names of the engine in every coordinate system."""
    every = list(problem._physics.values())
    every += [item for item in physics if all(item is not other for other in every)]
    units_of = {name: problem.variable_unit(name) for name in problem._problem.variable_names()}
    for item in physics:
        units_of.update(item._variable_units())
    return formula_context(
        "cartesian",
        field_variables(every, problem.coordinate_system),
        variable_symbols(units_of, "cartesian"),
        frozenset(getattr(problem, "_function_names", ())),
    )


def physics_context(physics, coordinates: str) -> formula_context:
    """The context of the formulas of one physics without a problem, as a manufactured solution
    reads them."""
    return formula_context(
        "cartesian",
        field_variables([physics], coordinates),
        variable_symbols(physics._variable_units(), "cartesian"),
    )


def declared_units(instance) -> dict:
    """The parameters of a physics or a coupling that declare a unit, with the unit of each."""
    return {
        field.name: field.metadata["unit"]
        for field in dataclasses.fields(instance)
        if field.metadata.get("unit")
    }


def lower_parameters(instance, context: formula_context, declared: dict, where: str) -> None:
    """Replace each parameter of ``declared`` (name -> unit) of ``instance`` by its value as the
    engine takes it: a number as it is, and a text, or each text of a list, lowered."""
    for name, unit in declared.items():
        value = getattr(instance, name)
        if isinstance(value, (str, list, tuple)):
            setattr(instance, name, context.lower_all(value, unit, where, name))


def constant_symbols(constants, path: str) -> dict:
    """The named constants of a material law, ``{name: value}``, as symbols: a number is a
    value in SI units, which takes the unit that its term needs, and a quantity in square
    brackets, such as ``[250 MPa]``, has its unit."""
    symbols = {}
    for name, value in (constants or {}).items():
        if isinstance(value, str):
            try:
                node = parse(value)
            except InputError as error:
                raise InputError(f"{path}, constant {name}: {error}") from None
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            node = graph.number(float(value), units.free)
        else:
            node = None
        if node is None or node.kind != "number":
            raise InputError(
                f"{path}: the constant {name} = {value!r} is a number or a quantity such as '[250 MPa]'."
            )
        symbols[name] = node
    return symbols


def strain_energy_formula(text: str, path: str, functions=None) -> engine_text:
    """The engine's text of a strain energy per unit volume of the stress-free state, in J/m^3,
    written in the invariants I_C, trace_C_squared and J of the elastic part of the deformation
    (dimensionless) and the moduli shear_modulus and first_Lame_parameter (Pa). The text calls the
    functions of your own of `functions`, by name."""
    if isinstance(text, engine_text):
        return text
    pressure = units.parse_unit("Pa")[1]
    leaves = {
        "I_C": units.dimensionless,
        "trace_C_squared": units.dimensionless,
        "J": units.dimensionless,
        "shear_modulus": pressure,
        "first_Lame_parameter": pressure,
    }
    symbols = {
        name: graph.field_component(name, (), dimension) for name, dimension in leaves.items()
    }
    try:
        energy = parse(text, symbols, functions=functions)
    except InputError as error:
        raise InputError(f"{path}: {error}") from None
    if energy.rank != 0 or not units.agrees(energy.dimension, pressure):
        units.fail(
            path,
            f"the strain energy '{text}' must be a scalar in J/m^3, "
            f"and it is in {units.SI_unit_text(energy.dimension)}.",
        )
    return write_expression(energy, path)
