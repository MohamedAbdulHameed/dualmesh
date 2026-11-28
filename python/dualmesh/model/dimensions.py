"""The dimension of every expression node, checked as the graph is built.

`expression` calls `dimension_of` in its constructor, so a node with
inconsistent dimensions never exists. The function reads only the attributes
`kind`, `value` and `dimension` of the operands, so this module does not
import `graph`. It also holds the set of leaf kinds, the length dimension
and the zero test, which `graph` and `calculus` import from here.

The rules:

- A bare number of a formula has the free dimension `units.free`: it is a value in SI units,
  and it takes the dimension that its term needs. A product or a quotient with a free factor,
  and a power or a root of a free base, is free, and an operand that needs equal dimensions
  takes the dimension of the others. So a term with a bare number agrees with any unit, and a
  term without one, such as `exp(temperature)` or `temperature + x`, is checked. Where an
  expected unit exists, a free result agrees with it. Where none does, as for the flux of a
  model declared from its formula, `resolved_dimension` takes each bare number that no term
  constrains as a pure number.
- Sums, `maximum`, `minimum`, `hypot`, the comparisons, the items of a
  `list` and both branches of `conditional` need operands of equal
  dimension. A dimensionless zero, such as the Python number 0, matches every
  dimension, since zero is zero in every unit.
- The functions of `dimensionless_functions`, such as `exp` and `sin`, need a
  dimensionless operand. `atan2` needs two operands of equal dimension.
- A comparison, `sign` and `atan2` give a dimensionless result.
- The condition of a `conditional` is dimensionless: a comparison, or a
  number that holds where it is not zero.
- A power of an operand with a dimension needs a `number` exponent. The
  exponent becomes a `Fraction` with a denominator of at most 12.
- `determinant` needs a dimensionless operand, since the dimension of the
  result depends on the space dimension, which the graph does not know.
- An `interpolation` carries the dimension of its values, divided by the
  dimension of each input by which it is differentiated. A `rate` and a
  `divergence`, the terms of an equation, carry the dimension that their
  builder gives.
- An `antiderivative` has the dimension of its integrand times that of its
  variable.
"""

from fractions import Fraction

from dualmesh._core import InputError
from dualmesh.units import base, dimension, dimensionless, free_dimension


class dimension_error(InputError):
    """An expression whose dimensions do not agree."""


largest_exponent_denominator = 12

length = base("length")

# Kinds whose dimension is the dimension of their first operand.
same_as_first_operand = frozenset(
    {
        "negate",
        "component",
        "abs",
        "transpose",
        "trace",
        "symmetric",
        "deviatoric",
        "norm",
    }
)

# Kinds that need a dimensionless operand and give a dimensionless result.
dimensionless_functions = frozenset(
    {
        "exp",
        "log",
        "log10",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "sinh",
        "cosh",
        "tanh",
        "erf",
        "floor",
        "ceil",
    }
)

# The comparisons, each with its operator in the text of a formula.
comparisons = {
    "less": "<",
    "greater": ">",
    "less_equal": "<=",
    "greater_equal": ">=",
    "equal": "==",
    "not_equal": "!=",
}

# Kinds whose operands need equal dimensions.
equal_dimension_kinds = frozenset({"add", "maximum", "minimum", "hypot", "atan2", *comparisons})

# Kinds that give a dimensionless result whatever the dimension of their operands.
dimensionless_results = frozenset({"sign", "atan2", *comparisons})

# Kinds whose builder passes their dimension.
given_dimension_kinds = frozenset({"interpolation", "rate", "divergence"})

# Leaves carry their dimension as an attribute.
leaf_kinds = frozenset(
    {
        "field",
        "state",
        "constant",
        "number",
        "position",
        "time",
        "time_step",
        "cell_size",
        "normal",
        "identity",
        "field_component",
        "gradient_component",
        "state_component",
        "position_component",
        "normal_component",
    }
)


def is_zero(node, dimensionless_only: bool = False) -> bool:
    """Return whether node is a `number` of value 0.

    With dimensionless_only, the number must also be dimensionless.
    """
    if node.kind != "number" or node.value != 0.0:
        return False
    return not dimensionless_only or node.dimension.is_dimensionless()


def describe(node) -> str:
    """Return the text of node with its dimension, for error messages."""
    unit = "1" if node.dimension.is_dimensionless() else str(node.dimension)
    return f"'{node}' [{unit}]"


def is_free(node) -> bool:
    """Return whether node has the free dimension of a bare number, which absorbs a unit."""
    return isinstance(node.dimension, free_dimension)


def common_dimension(kind: str, first, second) -> dimension:
    """Return the dimension that two operands share, or raise dimension_error. A free operand
    takes the dimension of the other."""
    if is_free(first):
        return second.dimension
    if first.dimension == second.dimension or is_free(second):
        return first.dimension
    if is_zero(second, dimensionless_only=True):
        return first.dimension
    if is_zero(first, dimensionless_only=True):
        return second.dimension
    raise dimension_error(
        f"{kind} needs operands of equal dimension, got {describe(first)} and {describe(second)}"
    )


def exponent_fraction(exponent) -> Fraction:
    """Return the exponent of a power of a quantity with a dimension as a Fraction."""
    if exponent.kind != "number":
        raise dimension_error(
            f"power of a quantity with a dimension needs a number exponent, got {describe(exponent)}"
        )
    fraction = Fraction(exponent.value).limit_denominator(largest_exponent_denominator)
    if abs(float(fraction) - exponent.value) > 1.0e-12 * max(1.0, abs(exponent.value)):
        raise dimension_error(
            f"power of a quantity with a dimension needs an exponent that is a fraction with a "
            f"denominator of at most {largest_exponent_denominator}, got {exponent.value!r}"
        )
    return fraction


def resolved_dimension(node, memo: dict | None = None) -> dimension:
    """Return the dimension of node where no expected unit fixes it: a node whose dimension is
    not free keeps it, and a free node takes the dimension of its operands, with each bare
    number dimensionless. A sum, a `maximum`, a `minimum`, a `hypot`, a `list` and the branches
    of a `conditional` take the first operand whose resolved dimension is not dimensionless, so a
    bare number added to a constrained term takes its unit. So
    `axial_stiffness*(1 + 1.5*strain_xx)*grad(axial_displacement)` is in N."""
    if not is_free(node):
        return node.dimension
    memo = {} if memo is None else memo
    if node in memo:
        return memo[node]
    kind, operands = node.kind, node.operands

    def resolved(operand):
        return resolved_dimension(operand, memo)

    if kind in leaf_kinds:
        result = dimensionless
    elif kind in ("multiply", "dot", "inner", "outer", "antiderivative"):
        result = resolved(operands[0]) * resolved(operands[1])
    elif kind == "divide":
        result = resolved(operands[0]) / resolved(operands[1])
    elif kind == "power":
        base_dimension = resolved(operands[0])
        result = (
            dimensionless
            if base_dimension.is_dimensionless()
            else base_dimension ** exponent_fraction(operands[1])
        )
    elif kind == "sqrt":
        result = resolved(operands[0]) ** Fraction(1, 2)
    elif kind == "inverse":
        result = resolved(operands[0]) ** -1
    elif kind == "grad":
        result = resolved(operands[0]) / length
    elif kind in same_as_first_operand:
        result = resolved(operands[0])
    else:
        candidates = operands[1:] if kind == "conditional" else operands
        found = (resolved(operand) for operand in candidates)
        result = next((d for d in found if not d.is_dimensionless()), dimensionless)
    memo[node] = result
    return result


def dimension_of(kind: str, operands: tuple, **attributes) -> dimension:
    """Return the dimension of a node of kind with operands, or raise dimension_error.

    A leaf or an interpolation passes its dimension in the attribute `physical_dimension`.
    """
    if kind in leaf_kinds:
        leaf_dimension = attributes.get("physical_dimension")
        return dimensionless if leaf_dimension is None else leaf_dimension
    if kind in same_as_first_operand:
        return operands[0].dimension
    if kind in equal_dimension_kinds:
        result = common_dimension(kind, operands[0], operands[1])
        return dimensionless if kind in dimensionless_results else result
    if kind == "sign":
        return dimensionless
    if kind == "list":
        # The first item that is not a dimensionless zero or free gives the dimension of the list.
        leading = operands[0]
        for item in operands[1:]:
            common_dimension(kind, leading, item)
            if is_zero(leading, dimensionless_only=True) or is_free(leading):
                leading = item
        return leading.dimension
    if kind in dimensionless_functions:
        if not operands[0].dimension.is_dimensionless():
            raise dimension_error(
                f"{kind} needs a dimensionless argument, got {describe(operands[0])}"
            )
        return dimensionless
    if kind in ("multiply", "dot", "inner", "outer"):
        return operands[0].dimension * operands[1].dimension
    if kind == "divide":
        return operands[0].dimension / operands[1].dimension
    if kind == "power":
        base_operand, exponent = operands
        if not exponent.dimension.is_dimensionless():
            raise dimension_error(f"power needs a dimensionless exponent, got {describe(exponent)}")
        if is_free(base_operand):
            return base_operand.dimension
        if base_operand.dimension.is_dimensionless():
            return dimensionless
        return base_operand.dimension ** exponent_fraction(exponent)
    if kind == "sqrt":
        return operands[0].dimension ** Fraction(1, 2)
    if kind == "grad":
        return operands[0].dimension / length
    if kind in given_dimension_kinds:
        if attributes.get("physical_dimension") is None:
            raise dimension_error(f"a {kind} needs the dimension of its value")
        return attributes["physical_dimension"]
    if kind == "antiderivative":
        return operands[0].dimension * operands[1].dimension
    if kind == "conditional":
        condition, if_true, if_false = operands
        if not condition.dimension.is_dimensionless():
            raise dimension_error(
                f"conditional needs a dimensionless condition, such as a comparison, "
                f"got {describe(condition)}"
            )
        return common_dimension(kind, if_true, if_false)
    if kind == "inverse":
        return operands[0].dimension ** -1
    if kind == "determinant":
        if not operands[0].dimension.is_dimensionless():
            raise dimension_error(
                f"determinant needs a dimensionless operand, got {describe(operands[0])}. "
                f"Divide the operand by a scale with its dimension first"
            )
        return dimensionless
    raise dimension_error(f"unknown expression kind '{kind}'")
