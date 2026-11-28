"""The functions of your own of the input tree.

A function is defined like a variable: its head names it and its arguments, and its entry gives
its formula and its unit, as in `k(T): {formula: 15 + 0.01*T, unit: W/(m*K)}`. The formula reads
the arguments, the position, the time and the physical constants. Its bare numbers are SI values
that take the unit that their term needs, and its quantities in square brackets are converted to
SI, as in every formula of the tree. The unit states the dimension of the result, so it is a unit
of SI with the factor 1, such as W/(m*K).

This module reads and checks the section. A formula of the tree calls a function by its name, as
in `thermal_conductivity: k(temperature)`, and the parser of the formulas reads the call
(`dualmesh.model.syntax`): the schema passes it the checked functions, as `user_function`
records by name, with every formula of the tree.
"""

import collections
import re

from dualmesh._core import InputError
from dualmesh.model import graph, parse
from dualmesh.model.syntax import calls, space_calls, user_function
from dualmesh.parameters import suggestion
from dualmesh.units import (
    SI_unit_text,
    agrees,
    fail,
    free,
    parse_unit,
    position_names,
    standard_names,
)

head_pattern = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(([^()]*)\)\s*")
word_pattern = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# The leaves that the formula of a function may read besides its arguments: numbers, the
# position, the time and the physical constants.
function_leaves = {"number", "constant", "position", "position_component", "identity", "time"}
example = "k(T): {formula: 15 + 0.01*T, unit: W/(m*K)}"


def reserved_words() -> set:
    """The names that a formula reads by themselves, which no function and no argument takes."""
    from dualmesh.input.schema import reserved_names

    positions = {name for names in position_names.values() for name in names}
    return {*positions, *reserved_names, "pi"}


def read_head(head, path: str) -> tuple[str, list]:
    """The name and the arguments of a head such as k(T)."""
    match = head_pattern.fullmatch(head) if isinstance(head, str) else None
    if match is None:
        fail(
            path,
            f"a function is named by its head, its name and its arguments in parentheses, as in "
            f"{example}, got {head!r}.",
        )
    listed = match.group(2).strip()
    return match.group(1), [entry.strip() for entry in listed.split(",")] if listed else []


def check_names(name: str, arguments: list, path: str, tree_context, functions) -> None:
    """Refuses a name or an argument that a formula reads otherwise: a standard name, a declared
    name, a function of the language, the position, the time or a physical constant."""
    reserved = reserved_words()
    registry = standard_names()
    if (
        name in registry
        or name in reserved
        or name in calls
        or name in space_calls
        or name in tree_context.declared
    ):
        fail(
            path,
            f"'{name}' names a quantity, a declared name or a function of the formulas, so a "
            "function of your own takes another name.",
        )
    for index, argument in enumerate(arguments):
        if word_pattern.fullmatch(argument) is None:
            fail(path, f"the argument {index + 1} of {name} is not a name, got {argument!r}.")
        entry = registry.get(argument)
        if argument in reserved or (entry is not None and entry.value is not None):
            fail(
                path,
                f"the argument '{argument}' is the position, the time or a physical constant, "
                "which the formula of a function reads by itself. Name the argument otherwise.",
            )
        if argument in functions or argument in calls:
            fail(path, f"the argument '{argument}' names a function.")
    repeated = [argument for argument, count in collections.Counter(arguments).items() if count > 1]
    if repeated:
        fail(path, f"the argument '{repeated[0]}' appears twice.")


def check(value, path: str, tree_context) -> dict:
    """The functions section, {head: {formula, unit}}, with each function checked, in the form the
    user wrote it."""
    return {
        function.head: {"formula": function.formula, "unit": function.unit}
        for function in definitions(value, tree_context, path).values()
    }


def definitions(value, tree_context, path: str = "functions") -> dict:
    """The functions of the section, by name, each a `user_function` checked: its head, its
    formula, the names it reads, its rank, its unit against the dimension of its formula, and no
    call of itself."""
    if not isinstance(value, dict):
        fail(path, f"expects a mapping of heads, such as {example}, to entries, got {value!r}.")
    given = {}
    names = {}
    for head, entry in value.items():
        head_path = f"{path}.{head}"
        name, arguments = read_head(head, head_path)
        if name in names:
            fail(head_path, f"the function {name} is defined twice, by {names[name]} and {head}.")
        names[name] = head
        given[name] = (head, arguments, entry)
    for name, (head, arguments, _) in given.items():
        check_names(name, arguments, f"{path}.{head}", tree_context, given)
    functions = {}
    for name, (head, arguments, entry) in given.items():
        head_path = f"{path}.{head}"
        if not isinstance(entry, dict):
            fail(head_path, f"expects a mapping {{formula, unit}}, as in {example}, got {entry!r}.")
        for key in entry:
            if key not in ("formula", "unit"):
                fail(head_path, f"unknown key '{key}'." + suggestion(key, ("formula", "unit")))
        for key in ("formula", "unit"):
            if key not in entry:
                fail(head_path, f"the key '{key}' is missing.")
        formula, unit = entry["formula"], entry["unit"]
        if isinstance(formula, bool) or not isinstance(formula, (str, int, float)):
            fail(f"{head_path}.formula", f"expects a formula, got {formula!r}.")
        unit_path = f"{head_path}.unit"
        if not isinstance(unit, str):
            fail(unit_path, f"expects a unit, such as W/(m*K), got {unit!r}.")
        try:
            factor, unit_dimension = parse_unit(unit)
        except InputError as error:
            fail(unit_path, str(error))
        if abs(factor - 1.0) > 1e-12:
            fail(
                unit_path,
                f"the bare numbers of a formula are SI values, so the unit of a function is the "
                f"SI unit of its dimension, {SI_unit_text(unit_dimension)}, and '{unit}' is "
                f"{factor:g} of it. Write a value of another unit in brackets, as [15 {unit}].",
            )
        functions[name] = user_function(
            name, head, tuple(arguments), str(formula), unit, unit_dimension
        )
    for function in functions.values():
        check_formula(function, functions, f"{path}.{function.head}.formula", tree_context)
    return functions


def check_formula(function: user_function, functions: dict, path: str, tree_context) -> None:
    """Parses the formula of a function with each argument a bare number, which takes any unit,
    and refuses a formula that reads a field, that is not a scalar, whose unit is not that of the
    function, or that calls the function again, directly or through the other functions."""
    placeholders = {argument: graph.number(1.0, free) for argument in function.arguments}
    try:
        node = parse(
            function.formula,
            placeholders,
            tree_context.coordinate_system,
            functions,
            expanding=(function.name,),
        )
    except InputError as error:
        fail(path, str(error))
    read = sorted(
        {
            leaf.name or leaf.kind
            for leaf in graph.leaves(node)
            if leaf.kind not in function_leaves or (leaf.kind == "constant" and leaf.value is None)
        }
    )
    if read:
        fail(
            path,
            "the formula of a function reads its arguments, the position, the time and the "
            f"physical constants, and this one reads {', '.join(read)}. Give it as an argument, "
            f"as in {function.name}({', '.join([*function.arguments, read[0]])}).",
        )
    if node.rank != 0:
        fail(path, f"a function gives a scalar, and this formula has rank {node.rank}.")
    if not agrees(node.dimension, function.dimension):
        fail(
            path,
            f"the formula gives the unit {SI_unit_text(node.dimension)}, and the function has "
            f"the unit {function.unit}.",
        )
