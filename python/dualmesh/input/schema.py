"""The one schema of the input tree.

`validate` checks every key of a tree, names the nearest valid key for a
misspelled one, converts every quantity to SI with `units.to_SI`, checks the
dimension of every formula and table, reads the CSV tables and fills the
defaults. It returns a new tree in `section_order`. It accepts only what the
build lowers onto the engine, and refuses the rest at its own key. An option
whose choice the engine owns, such as the formulation of a flow or the step
control, passes through unset, so the engine's default holds.

Each part of the schema is a check function `check(value, path, tree_context)`
that returns the validated value. `path` names the key in error messages, for
example "properties.thermal_conductivity.fuel". `tree_context` gives access to
the whole tree, for the names that one section takes from another.
"""

import collections
import copy
import inspect
import itertools
import math
import os
import re
from pathlib import Path

from dualmesh._core import InputError
from dualmesh.input import functions as user_functions
from dualmesh.input.physics_options import (
    inelastic_properties,
    option_choices,
    physics_functions,
    read_only_with,
)
from dualmesh.input.read import read_table
from dualmesh.model import conservation_law_from_input, field, graph, parse
from dualmesh.model.dimensions import resolved_dimension
from dualmesh.model.syntax import formula_text, model_keys
from dualmesh.parameters import suggestion
from dualmesh.physics import (
    HYPERELASTIC,
    MEMBERS,
    STRUCTURAL,
    THEORIES,
    flow_formulation,
    problem_method,
)
from dualmesh.physics.formulas import strain_energy_formula
from dualmesh.tables import is_number
from dualmesh.units import (
    SI_unit_text,
    agrees,
    dimensionless,
    fail,
    lookup,
    parse_unit,
    position_names,
    standard_names,
    to_SI,
)
from dualmesh.units import option_choices as vocabulary_choices

section_order = (
    "mesh",
    "method",
    "physics",
    "functions",
    "properties",
    "gravity",
    "models",
    "initial_conditions",
    "boundary_conditions",
    "interfaces",
    "loads",
    "time",
    "eigenvalues",
    "buckling",
    "sensitivities",
    "mesh_adaptivity",
    "postprocessors",
    "output",
    "solver",
)
# Without a method, a problem with a flow of the equal-order formulation takes DMCDM, any other FEM.
methods = vocabulary_choices("method")
mesh_forms = vocabulary_choices("mesh_form")
generated_dimensions = {"segment": 1, "rectangle": 2, "box": 3}
generated_boundaries = {
    "segment": ("left", "right"),
    "rectangle": ("left", "right", "bottom", "top"),
    "box": ("left", "right", "bottom", "top", "back", "front"),
}
generated_block = "domain"
default_cell_types = {"rectangle": "quadrilateral", "box": "hexahedron"}
reductions = vocabulary_choices("reduction")
# The places of a postprocessor, and those that each reduction takes: the whole domain (no
# place), a block or a boundary for the four reductions of a region, a point or the points of a
# line for a value, and a boundary for a flow.
places = ("block", "boundary", "point", "line")
region_reductions = ("integral", "average", "maximum", "minimum")
reduction_places = {
    **dict.fromkeys(region_reductions, ("block", "boundary")),
    "value": ("point", "line"),
    "flow": ("boundary",),
}
# The word that takes the place of the mapping of a boundary: a plane of symmetry.
symmetry = "symmetry"
# The symbol of the eigenvalue of an eigenvalue study, which the source of a model may read.
eigenvalue_symbol = "eigenvalue"
# Names that a formula reads as the position, the time, the cell size or the eigenvalue, so no
# property takes them.
reserved_names = {
    *itertools.chain(*position_names.values()),
    "time",
    "time_step",
    "cell_size",
    eigenvalue_symbol,
}
ranks_of_shape = {
    "scalar": (0,),
    "vector": (1,),
    "tensor": (2,),
    "scalar_or_tensor": (0, 2),
    "list": (1,),
    "scalar_or_list": (0, 1),
}
declaration_example = "{unit: mol/m^3, value: 10 mol/m^3}"
# The components of the displacement of the structures and the shell: a beam has u_x and u_z on
# a segment, a circular plate u_r and u_z on a segment, and a plate or a shell u_x, u_y and u_z.
structural_components = {"beam": 2, "circular_plate": 2, "plate": 3, "shell": 3}
# The properties that take a list of constants, with its length (None: one constant or more) or
# its shape, and whether they also take one value. Three moduli, three Poisson ratios and three
# shear moduli describe an orthotropic material in its axes, the six coefficients F, G, H, L, M
# and N give Hill's equivalent stress, and each back stress or viscous branch has one entry of
# each of its lists.
listed_properties = {
    "Young_modulus": (3, True),
    "Poisson_ratio": (3, True),
    "shear_modulus": (3, False),
    "Hill_coefficients": (6, False),
    "kinematic_hardening_moduli": (None, False),
    "dynamic_recovery": (None, False),
    "viscous_shear_moduli": (None, False),
    "viscous_shear_times": (None, False),
    "viscous_bulk_moduli": (None, False),
    "viscous_bulk_times": (None, False),
    "elastic_stiffness": ((6, 6), False),
}
# The distributed loads of the loads section, and the formulations of solid_mechanics that take
# each: the line loads of a beam, the surface and in-plane loads of a plate and a circular plate,
# and the axial force of the section of a generalized plane strain body.
formulation_loads = {
    "beam": ("line_load", "axial_line_load"),
    "plate": ("surface_load", "in_plane_load"),
    "circular_plate": ("surface_load", "in_plane_load"),
    "generalized_plane_strain": ("axial_force",),
}
load_names = ("line_load", "axial_line_load", "surface_load", "in_plane_load", "axial_force")
# The key of the loads section that lists the loads at points, and the quantities that a point
# load gives, by the physics that balances each: a force and a moment of a solid, and the heat
# that enters heat_conduction.
point_loads_key = "point_loads"
point_quantities = {
    "force": "solid_mechanics",
    "moment": "solid_mechanics",
    "heat_flow": "heat_conduction",
}
# The word of a support that holds every displacement and rotation of a boundary at zero.
fixed = "fixed"
# The conditions of a boundary that turn it about an axis, its rotation angle or the torque on it,
# and the keys that place the axis: a point on it (center), and its direction in three dimensions.
axial_conditions = ("angle", "torque")
axis_keys = ("center", "axis")
# The kinds of an interface between two boundaries, each with the physics that it joins (None:
# every physics), and its parameters by standard name with their checks.
interface_physics = {
    "contact": "solid_mechanics",
    "cohesive_zone": "solid_mechanics",
    "gap_heat_transfer": "heat_conduction",
    "periodic": None,
}
interface_sides = ("primary", "secondary")

required = object()  # Marks a key without a default that must be present
optional = object()  # Marks a key without a default that may be absent


# Messages


def join(path: str, key) -> str:
    return f"{path}.{key}" if path else str(key)


# Context: what one section needs to know about the others


def _mapping_or_empty(value) -> dict:
    return value if isinstance(value, dict) else {}


name_pattern = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class context:
    """The raw tree under validation, the folder of its files and the names it declares.

    `declared` maps each name outside the vocabulary that the tree declares with a
    unit to its dimension, its shape and the factor of its unit to SI: a property
    in the form {unit: ..., value: ...}, and the unknown, the states and the
    expressions of a model. `symbols` maps the same names to field nodes of that
    dimension and rank, so that formulas that read them parse and check. The flux_name of a
    model outside the vocabulary is declared too, with the dimension of the flux of the model,
    so that a boundary condition gives its normal part. Unreadable declarations are left out
    here and reported by the check of their own section.

    `functions` maps the name of each function of the functions section to its `user_function`,
    which every formula of the tree may call. A section of functions that does not check is left
    out here and reported by the check of its own section.

    `complete` is true for the whole tree, and false for one section of a tree that the Python
    API builds section by section, in which a model may name properties that come later.
    """

    def __init__(self, tree: dict, directory: str | Path = ".", complete: bool = False):
        self.tree = _mapping_or_empty(tree)
        self.directory = Path(directory)
        self.complete = complete
        mesh = _mapping_or_empty(self.tree.get("mesh"))
        coordinate_system = mesh.get("coordinate_system", "cartesian")
        self.coordinate_system = (
            coordinate_system if coordinate_system in position_names else "cartesian"
        )
        forms = [form for form in mesh_forms if form in mesh]
        self.mesh_form = forms[0] if len(forms) == 1 else None
        self.declared = {}
        for name, entry in _mapping_or_empty(self.tree.get("properties")).items():
            if isinstance(entry, dict) and "unit" in entry:
                self._declare(name, entry["unit"], "scalar")
        for entry in _mapping_or_empty(self.tree.get("models")).values():
            entry = _mapping_or_empty(entry)
            for section in ("unknown", "states", "expressions"):
                for name, declaration in _mapping_or_empty(entry.get(section)).items():
                    declaration = _mapping_or_empty(declaration)
                    self._declare(name, declaration.get("unit"), declaration.get("shape", "scalar"))
        self.symbols = {
            name: field(name, unit=SI_unit_text(physical_dimension), shape=shape)
            for name, (physical_dimension, shape) in self.declared.items()
        }
        # The models read the eigenvalue besides the declared names, as a constant that the
        # engine sets in an eigenvalue study.
        self.model_symbols = collections.ChainMap(
            {eigenvalue_symbol: graph.constant(eigenvalue_symbol, unit=self.eigenvalue_unit())},
            self.symbols,
        )
        try:
            self.functions = user_functions.definitions(self.tree.get("functions", {}), self)
        except InputError:
            self.functions = {}
        for name, entry in _mapping_or_empty(self.tree.get("models")).items():
            self._declare_flux(name, _mapping_or_empty(entry))

    def eigenvalue_unit(self) -> str:
        """The unit of the eigenvalue: 1/s when the problem has a time derivative, the time terms
        of a physics or the storage of a model, and 1 when it has none. A field varies in time as
        u e^(-lambda t), so lambda is a rate when time derivatives define it, and a number when
        it only appears in the source of a model, as 1/k does in a criticality problem."""
        if _mapping_or_empty(self.tree.get("physics")):
            return "1/s"
        for entry in _mapping_or_empty(self.tree.get("models")).values():
            for key in ("storage", "inertia"):
                term = _mapping_or_empty(entry).get(key)
                if term is not None and not (is_number(term) and float(term) == 0.0):
                    return "1/s"
        return "1"

    def _declare_flux(self, name, entry: dict) -> None:
        """Declares the flux_name of a model outside the vocabulary with the dimension of the
        flux of its law (`conservation_law.flux_dimension`): the rate that its storage, inertia
        or source fixes times a length, or its flux formula with each unconstrained bare number a
        pure number when no term fixes the rate. When the rest of the model cannot be read yet,
        as in a tree that the Python API builds section by section, the flux formula alone takes
        the last of these rules."""
        flux_name, flux = entry.get("flux_name"), entry.get("flux")
        if (
            not isinstance(flux_name, str)
            or not isinstance(flux, str)
            or name_pattern.fullmatch(flux_name) is None
            or flux_name in standard_names()
            or flux_name in reserved_names
            or flux_name in self.declared
        ):
            return
        try:
            law = conservation_law_from_input(
                str(name), entry, self.model_symbols, self.coordinate_system, self.functions
            )
            flux_dimension = law.flux_dimension()
        except InputError:
            try:
                node = parse(flux, self.model_symbols, self.coordinate_system, self.functions)
            except InputError:
                return
            flux_dimension = resolved_dimension(node)
        self.declared[flux_name] = (flux_dimension, "vector")
        self.symbols[flux_name] = field(
            flux_name, unit=SI_unit_text(flux_dimension), shape="vector"
        )

    def _declare(self, name, unit, shape) -> None:
        if (
            not isinstance(name, str)
            or name_pattern.fullmatch(name) is None
            or name in standard_names()
            or name in reserved_names
            or not isinstance(unit, str)
            or shape not in ("scalar", "vector", "tensor")
        ):
            return
        try:
            factor, physical_dimension = parse_unit(unit)
        except InputError:
            return
        # A unit that is not the SI unit of its dimension is refused where it is given.
        if abs(factor - 1.0) > 1e-12:
            return
        self.declared[name] = (physical_dimension, shape)

    def boundary_names(self) -> tuple[str, ...] | None:
        """The boundaries of a generated mesh, or None for a mesh file."""
        return generated_boundaries.get(self.mesh_form)

    def block_names(self) -> tuple[str, ...] | None:
        """The one block of a generated mesh, or None for a mesh file."""
        return (generated_block,) if self.mesh_form in generated_dimensions else None

    def space_dimension(self) -> int | None:
        return generated_dimensions.get(self.mesh_form)

    def solid(self) -> dict | None:
        """The entry of solid_mechanics in the physics of the tree, or None."""
        entry = _mapping_or_empty(self.tree.get("physics")).get("solid_mechanics")
        return _mapping_or_empty(entry) if entry is not None else None

    def solid_formulation(self) -> str | None:
        """The formulation that the tree gives solid_mechanics, or None."""
        return (self.solid() or {}).get("formulation")

    def component_count(self, name: str) -> int | None:
        """The number of components of the vector name, or None when the mesh does not say. The
        displacement of a beam, a plate, a circular plate or a shell has more components than its
        mesh has dimensions, and every other vector has one per dimension of the mesh."""
        if name in ("displacement", "displacement_rate", "body_force_density"):
            count = structural_components.get(self.solid_formulation())
            if count is not None:
                return count
        return self.space_dimension()

    def flux_names(self) -> list[str]:
        """The names of the fluxes that a flow postprocessor can name: the heat flux, the
        traction of a solid or a fluid and its components, the velocity, whose flow is the
        volume of fluid through a boundary, and the flux names of the models."""
        # A structure has more components of its displacement than its mesh has dimensions.
        count = (
            None if self.solid_formulation() in structural_components else self.space_dimension()
        )
        letters = position_names[self.coordinate_system][:count]
        names = {"heat_flux", "traction", "velocity"}
        names |= {f"traction_{letter}" for letter in letters}
        for entry in _mapping_or_empty(self.tree.get("models")).values():
            flux_name = _mapping_or_empty(entry).get("flux_name")
            if isinstance(flux_name, str):
                names.add(flux_name)
        return sorted(names)

    def quantity_of(self, name: str, path: str) -> tuple:
        """The dimension, the unit text and the ranks of a standard name, a component of one or a declared name."""
        if name in self.declared:
            physical_dimension, shape = self.declared[name]
            return physical_dimension, SI_unit_text(physical_dimension), ranks_of_shape[shape]
        try:
            entry, component = lookup(name, self.coordinate_system)
        except InputError as error:
            fail(
                path,
                f"{error} A name outside the vocabulary declares its unit once in properties, "
                f"as in {name}: {declaration_example}.",
            )
        if entry.value is not None:
            fail(
                path,
                f"'{name}' is a physical constant with a fixed value, so the input cannot set it.",
            )
        return (
            entry.physical_dimension,
            entry.unit,
            (0,) if component else ranks_of_shape[entry.shape],
        )

    def path_of(self, file) -> str:
        """The absolute path of a file named relative to the folder of the input."""
        return os.path.abspath(os.path.join(self.directory, file))


# Check functions


def mapping(value, path: str) -> dict:
    """Checks that value is a mapping with text keys."""
    if not isinstance(value, dict):
        fail(path, f"expects a mapping of keys to values, got {value!r}.")
    for key in value:
        if not isinstance(key, str):
            fail(path, f"expects text keys, got the key {key!r}.")
    return value


def quantity(unit: str, positive: bool = False):
    """A value with the dimension of unit, converted to SI."""
    expected = parse_unit(unit)[1]

    def check(value, path, tree_context):
        result = to_SI(value, expected, path)
        if positive and not result > 0.0:
            fail(path, f"expects a positive value, got {value!r}.")
        return result

    return check


def number(minimum: float | None = None, maximum: float | None = None, positive: bool = False):
    """A dimensionless number. A numeric text passes too."""
    bounds = [
        *(["greater than 0"] if positive else []),
        *([f"at least {minimum}"] if minimum is not None else []),
        *([f"at most {maximum}"] if maximum is not None else []),
    ]

    def check(value, path, tree_context):
        result = to_SI(value, dimensionless, path)
        if (
            (positive and not result > 0.0)
            or (minimum is not None and result < minimum)
            or (maximum is not None and result > maximum)
        ):
            fail(path, f"expects a number {' and '.join(bounds)}, got {value!r}.")
        return result

    return check


def integer(minimum: int, maximum: int | None = None):
    def check(value, path, tree_context):
        if isinstance(value, bool) or not isinstance(value, int):
            fail(path, f"expects an integer, got {value!r}.")
        if value < minimum or (maximum is not None and value > maximum):
            bound = (
                f"from {minimum} to {maximum}" if maximum is not None else f"of at least {minimum}"
            )
            fail(path, f"expects an integer {bound}, got {value}.")
        return value

    return check


def text(choices=None):
    """A text, one of choices when choices is not None."""

    def check(value, path, tree_context):
        if not isinstance(value, str):
            fail(path, f"expects a text, got {value!r}.")
        if choices is not None and value not in choices:
            fail(path, f"unknown value '{value}'." + suggestion(value, choices))
        return value

    return check


def sequence(item, length: int | None = None):
    def check(value, path, tree_context):
        if not isinstance(value, (list, tuple)):
            fail(path, f"expects a list, got {value!r}.")
        if length is not None and len(value) != length:
            fail(path, f"expects a list of {length} entries, got {len(value)}.")
        return [item(entry, f"{path}[{index}]", tree_context) for index, entry in enumerate(value)]

    return check


def table(keys: dict):
    """A mapping with fixed keys. keys maps each key to (check, default)."""

    def check(value, path, tree_context):
        given = mapping(value, path)
        for key in given:
            if key not in keys:
                fail(path, f"unknown key '{key}'." + suggestion(key, keys))
        result = {}
        for key, (check_key, default) in keys.items():
            if key in given:
                result[key] = check_key(given[key], join(path, key), tree_context)
            elif default is required:
                fail(path, f"the key '{key}' is missing.")
            elif default is not optional:
                result[key] = copy.deepcopy(default)
        return result

    return check


def named(item):
    """A mapping from names that the user chooses, such as postprocessor names, to entries."""

    def check(value, path, tree_context):
        return {
            name: item(entry, join(path, name), tree_context)
            for name, entry in mapping(value, path).items()
        }

    return check


def field_name(value, path, tree_context):
    """The name of a field, a component of one or another standard or declared name."""
    text()(value, path, tree_context)
    tree_context.quantity_of(value, path)
    return value


def anything(value, path, tree_context):
    return value


# Property values: a constant, a formula, an inline table or a CSV table

unit_pattern = re.compile(r"[A-Za-z1(][A-Za-z0-9*/^()\s-]*")


def is_quantity_text(value: str) -> bool:
    """True when value reads as a number with an optional unit, as "45 W/(m*K)" and "200 Gpa" do.

    The unit starts with a letter, "1" or "(", holds only the characters of a unit and
    names no standard name. So "2 temperature" and "2 * densty" read as formulas,
    and "200 Gpa" as a quantity whose unit is misspelled.
    """
    parts = value.split(None, 1)
    try:
        float(parts[0])
    except (ValueError, IndexError):
        return False
    if len(parts) == 1:
        return True
    return unit_pattern.fullmatch(parts[1]) is not None and not any(
        name in standard_names() for name in name_pattern.findall(parts[1])
    )


def check_formula(
    formula: str, name: str, expected, unit: str, ranks, path: str, tree_context
) -> str:
    """Parses a formula and checks its dimension and rank against those of name.

    Returns the text with its graph, which the build lowers without a second parse.
    """
    try:
        node = parse(
            formula, tree_context.symbols, tree_context.coordinate_system, tree_context.functions
        )
    except InputError as error:
        fail(path, str(error))
    if not agrees(node.dimension, expected):
        fail(
            path,
            f"the formula gives the unit {SI_unit_text(node.dimension)}, but {name} needs the unit "
            f"{unit} or another unit of dimension {expected}.",
        )
    if node.rank not in ranks:
        fail(
            path,
            f"the formula has rank {node.rank}, but {name} takes rank "
            + " or ".join(map(str, ranks))
            + ".",
        )
    return formula_text(formula, node)


def table_columns(value, path, tree_context) -> tuple[dict, str]:
    """The columns of a table, from a CSV file or inline, and the path that names them in messages."""
    given = mapping(value, path)
    if "file" in given:
        if len(given) != 1:
            fail(path, "a table from a file holds the key 'file' alone.")
        file_path = join(path, "file")
        file = text()(given["file"], file_path, tree_context)
        try:
            return read_table(tree_context.path_of(file)), file_path
        except InputError as error:
            fail(file_path, str(error))
    column = table({"unit": (text(), "1"), "values": (sequence(numeric_value), required)})
    return {
        name: column(entry, join(path, name), tree_context) for name, entry in given.items()
    }, path


def numeric_value(value, path, tree_context) -> float:
    if not is_number(value):
        fail(path, f"expects a number, got {value!r}.")
    return to_SI(value, dimensionless, path)


def table_value(value, name: str, expected, path: str, tree_context) -> dict:
    """A table of one input in the validated form, with SI values sorted by its input values.

    The column `name` is the output. The other column is the input, whose name parses as a
    scalar, such as temperature, time or x. The engine interpolates linearly between the rows.
    """
    columns, columns_path = table_columns(value, path, tree_context)
    if name not in columns:
        fail(
            columns_path,
            f"has no column '{name}'. The output column of a table has the name of its quantity.",
        )
    inputs = [column_name for column_name in columns if column_name != name]
    if len(inputs) != 1:
        fail(
            columns_path,
            f"a table interpolates in one input, so it takes one column besides '{name}', "
            f"and it has {len(inputs)}.",
        )
    lengths = {len(column["values"]) for column in columns.values()}
    if len(lengths) != 1:
        fail(
            columns_path,
            "expects the same number of values in every column, got "
            + ", ".join(
                f"{len(column['values'])} for '{column_name}'"
                for column_name, column in columns.items()
            )
            + ".",
        )
    converted = {}
    for column_name, column in columns.items():
        column_path = join(columns_path, column_name)
        if column_name == name:
            column_dimension = expected
        else:
            try:
                node = parse(column_name, tree_context.symbols, tree_context.coordinate_system)
            except InputError as error:
                fail(column_path, str(error))
            if node.rank != 0:
                fail(
                    column_path,
                    f"an input of a table is a scalar, but '{column_name}' has rank {node.rank}.",
                )
            column_dimension = node.dimension
        try:
            factor, unit_dimension = parse_unit(column["unit"])
        except InputError as error:
            fail(column_path, str(error))
        if not agrees(column_dimension, unit_dimension):
            fail(
                column_path,
                f"the unit '{column['unit']}' has the dimension {unit_dimension}, but '{column_name}' "
                f"needs the unit {SI_unit_text(column_dimension)} or another unit of dimension "
                f"{column_dimension}.",
            )
        converted[column_name] = [entry * factor for entry in column["values"]]
    rows = sorted(zip(converted[inputs[0]], converted[name], strict=True))
    points = [point for point, _ in rows]
    input_path = join(columns_path, inputs[0])
    if len(points) < 2:
        fail(input_path, f"expects at least 2 values, got {len(points)}.")
    for earlier, later in zip(points, points[1:]):
        if later == earlier:
            fail(input_path, f"the value {later:g} appears twice.")
    return {
        "inputs": [{"name": inputs[0], "values": points}],
        "values": [output for _, output in rows],
    }


def property_value(value, name: str, path: str, tree_context, expected_quantity: tuple):
    """One value of the four forms, for name of expected_quantity, a tuple (dimension, unit text, ranks).

    A text is a quantity or a formula. A constant has rank 0, so a name of another
    rank takes a formula or a table.
    """
    expected, unit, ranks = expected_quantity
    if name in listed_properties:
        length, single = listed_properties[name]
        if isinstance(value, (list, tuple)) or not single:
            return listed_value(value, name, length, path, tree_context, expected, unit)
    if ranks == (1,) and isinstance(value, (list, tuple)):
        # A vector property, such as body_force_density, takes one value per component.
        count = tree_context.component_count(name)
        if count is not None and len(value) != count:
            fail(path, f"{name} takes a list of {count} values, one per component, got {value!r}.")
        return [
            property_value(entry, name, f"{path}[{index}]", tree_context, (expected, unit, (0,)))
            for index, entry in enumerate(value)
        ]
    if isinstance(value, dict):
        if "table" not in value:
            fail(
                path,
                f"expects a number, a quantity, a formula or a table, got the mapping {value!r}.",
            )
        if len(value) != 1:
            fail(
                path,
                "a mapping with the key 'table' is a table and holds no other key. "
                "The block names table, unit and value are invalid.",
            )
        return {
            "table": table_value(value["table"], name, expected, join(path, "table"), tree_context)
        }
    if isinstance(value, str) and not is_quantity_text(value):
        return check_formula(value, name, expected, unit, ranks, path, tree_context)
    if isinstance(value, (list, tuple)):
        fail(path, f"expects one value, got the list {value!r}.")
    if 0 not in ranks:
        fail(
            path,
            f"{name} takes rank "
            + " or ".join(map(str, ranks))
            + ", so it takes a formula of that rank. "
            "A constant has rank 0.",
        )
    return constant(value, name, path, tree_context, expected, unit)


def listed_value(value, name: str, length, path: str, tree_context, expected, unit: str) -> list:
    """A list of constants of name in SI, of `length` entries (None: one or more), or a matrix of
    the shape `length`, a list of rows."""
    shape = length if isinstance(length, tuple) else (length,)
    words = {None: "one constant or more", 3: "three constants", 6: "six constants"}
    description = (
        f"a {shape[0]} x {shape[1]} matrix, a list of {shape[0]} rows of {shape[1]} constants"
        if len(shape) == 2
        else f"a list of {words.get(shape[0], f'{shape[0]} constants')}"
    )

    def rows(given, row_path, sizes):
        if not isinstance(given, (list, tuple)) or not given:
            fail(row_path, f"{name} takes {description}, got {given!r}.")
        if sizes[0] is not None and len(given) != sizes[0]:
            fail(row_path, f"{name} takes {description}, got {len(given)} entries.")
        if len(sizes) > 1:
            return [
                rows(entry, f"{row_path}[{index}]", sizes[1:]) for index, entry in enumerate(given)
            ]
        result = []
        for index, entry in enumerate(given):
            entry_path = f"{row_path}[{index}]"
            if isinstance(entry, (dict, list, tuple)) or (
                isinstance(entry, str) and not is_quantity_text(entry)
            ):
                fail(entry_path, f"{name} takes {description}, got {entry!r}.")
            result.append(constant(entry, name, entry_path, tree_context, expected, unit))
        return result

    return rows(value, path, shape)


def constant(value, name: str, path: str, tree_context, expected, unit: str) -> float:
    """A number or a quantity text of name, in SI. A bare number is the value in SI units."""
    return to_SI(value, expected, path, expected_unit=unit)


def block_values(value, path: str, tree_context, read) -> dict:
    """A mapping of blocks to values, each value read by read(value, path)."""
    known = tree_context.block_names()
    blocks = {}
    for block, block_value in mapping(value, path).items():
        if block in ("table", "unit", "value"):
            fail(
                path,
                f"the block names table, unit and value are invalid, got the block '{block}'.",
            )
        if known is not None and block not in known:
            fail(path, f"unknown block '{block}'." + suggestion(block, known))
        blocks[block] = read(block_value, join(path, block))
    if not blocks:
        fail(path, "expects a value or a mapping of blocks to values, got an empty mapping.")
    return blocks


# Sections

property_name_message = (
    "the name of a property is a word of letters, digits and underscores, other than "
    + ", ".join(sorted(reserved_names))
    + "."
)


def properties(value, path, tree_context):
    """One entry per property: {"unit", "value", "blocks"} with exactly one of value and blocks set.

    A standard name takes its unit from the vocabulary. A name outside it declares its
    unit once, in the form {unit: ..., value: ...}, whose value takes every form of a
    property value, a mapping of blocks included. The unit is the SI unit of its dimension, since a
    bare number is an SI value.
    """
    result = {}
    for name, given in mapping(value, path).items():
        name_path = join(path, name)
        if name in reserved_names:
            fail(name_path, property_name_message)
        entry = standard_names().get(name)
        if isinstance(given, dict) and ("unit" in given or "value" in given):
            if entry is not None:
                fail(
                    name_path,
                    f"'{name}' is a standard name with the unit {entry.unit}, so it takes no unit. "
                    "Give its value alone.",
                )
            if name_pattern.fullmatch(name) is None:
                fail(name_path, property_name_message)
            declaration = table({"unit": (text(), required), "value": (anything, required)})(
                given, name_path, tree_context
            )
            unit_path = join(name_path, "unit")
            try:
                factor, unit_dimension = parse_unit(declaration["unit"])
            except InputError as error:
                fail(unit_path, str(error))
            if abs(factor - 1.0) > 1e-12:
                fail(
                    unit_path,
                    "the bare numbers of a value are SI values, so a property declares the SI "
                    f"unit of its dimension, {SI_unit_text(unit_dimension)}, and "
                    f"'{declaration['unit']}' is {factor:g} of it. Write a value of another unit "
                    f"with its unit, as '1 {declaration['unit']}'.",
                )
            given, name_path = declaration["value"], join(name_path, "value")
        elif entry is None:
            try:
                entry, _ = lookup(name, tree_context.coordinate_system)
            except InputError as error:
                fail(
                    name_path,
                    f"{error} A name outside the vocabulary declares its unit once, "
                    f"as in {name}: {declaration_example}.",
                )
            fail(
                name_path,
                f"a property takes the whole quantity {entry.name}, not one component of it.",
            )
        expected_quantity = tree_context.quantity_of(name, name_path)

        def read(property_given, property_path, name=name, expected_quantity=expected_quantity):
            return property_value(
                property_given, name, property_path, tree_context, expected_quantity
            )

        if isinstance(given, dict) and "table" not in given:
            result[name] = {
                "unit": expected_quantity[1],
                "value": None,
                "blocks": block_values(given, name_path, tree_context, read),
            }
        else:
            result[name] = {
                "unit": expected_quantity[1],
                "value": read(given, name_path),
                "blocks": {},
            }
    return result


def initial_conditions(value, path, tree_context):
    """A constant or a formula of the coordinates per field, or a list of them for a vector field."""
    if "eigenvalues" in tree_context.tree:
        fail(
            path,
            "an eigenvalue study finds the modes of the problem from no starting state, so it "
            "takes no initial_conditions.",
        )
    return {
        name: initial_value(entry, name, join(path, name), tree_context)
        for name, entry in mapping(value, path).items()
    }


# The leaves of a formula of the coordinates: numbers, constants with a value and the position.
coordinate_leaves = {"number", "constant", "position", "position_component", "identity"}


def initial_value(value, name: str, path: str, tree_context):
    """The value of a field at the start: a constant or a formula of the coordinates for a scalar,
    and a list of them, one per component, for a vector."""
    expected, unit, ranks = tree_context.quantity_of(name, path)
    if 0 in ranks:
        if isinstance(value, (list, tuple)):
            fail(path, f"{name} is a scalar, so it takes one value, got the list {value!r}.")
        return initial_component(value, name, path, tree_context, expected, unit)
    if ranks != (1,):
        fail(path, f"{name} is a tensor. An initial value of a tensor is not available.")
    count = tree_context.component_count(name)
    if not isinstance(value, (list, tuple)) or (count is not None and len(value) != count):
        fail(
            path,
            f"{name} is a vector, so it takes a list of "
            + (f"{count} values" if count is not None else "one value per component")
            + f", got {value!r}.",
        )
    return [
        initial_component(entry, name, f"{path}[{index}]", tree_context, expected, unit)
        for index, entry in enumerate(value)
    ]


def initial_component(value, name: str, path: str, tree_context, expected, unit: str):
    """One constant or one formula of the coordinates, in the unit of name."""
    if isinstance(value, (dict, list, tuple)):
        fail(path, "an initial value is a constant or a formula of the coordinates.")
    if isinstance(value, str) and not is_quantity_text(value):
        formula = check_formula(value, name, expected, unit, (0,), path, tree_context)
        others = sorted(
            {
                leaf.name if leaf.name else leaf.kind
                for leaf in graph.leaves(formula.node)
                if leaf.kind not in coordinate_leaves
                or (leaf.kind == "constant" and leaf.value is None)
            }
        )
        if others:
            fail(
                path,
                "an initial value is a formula of the coordinates, and this one reads "
                + ", ".join(others)
                + ".",
            )
        return formula
    return constant(value, name, path, tree_context, expected, unit)


def boundary_conditions(value, path, tree_context):
    """One entry per boundary: the word symmetry, or a mapping in which each key sets a field
    value or a boundary flux.

    A key with a standard name, such as heat_flux, is a field or a boundary flux with
    one constant, which takes a boundary value. convection and radiation are boundary fluxes with
    several constants and take a mapping of them, each a boundary value (condition_blocks).
    The laws of the problem decide which keys are fields, so the constant-only rule of a fixed
    value applies there. The word symmetry makes the boundary a plane of symmetry, where each
    physics applies its own condition.
    """
    known = tree_context.boundary_names()
    result = {}
    for boundary, entries in mapping(value, path).items():
        boundary_path = join(path, boundary)
        if isinstance(entries, dict) and "point" in entries:
            if known is not None and boundary in known:
                fail(
                    boundary_path,
                    f"'{boundary}' is a boundary, and the entry holds a point. A value at a point "
                    "takes a name of its own, such as reference_pressure.",
                )
            result[boundary] = point_condition(entries, boundary_path, tree_context)
            continue
        if known is not None and boundary not in known:
            fail(path, f"unknown boundary '{boundary}'." + suggestion(boundary, known))
        if isinstance(entries, str):
            if entries != symmetry:
                fail(
                    boundary_path,
                    f"a boundary takes a mapping of its conditions or the word {symmetry}, got "
                    f"'{entries}'." + suggestion(entries, [symmetry]),
                )
            result[boundary] = symmetry
            continue
        result[boundary] = {}
        for key, entry in mapping(entries, boundary_path).items():
            key_path = join(boundary_path, key)
            if key == fixed:
                if not isinstance(entry, bool):
                    fail(
                        key_path,
                        f"{fixed} is true, a support that holds every displacement and rotation of "
                        f"the boundary at zero, or false, got {entry!r}.",
                    )
                result[boundary][key] = entry
                continue
            if key in axis_keys:
                result[boundary][key] = axis_value(key, entry, key_path, tree_context)
                continue
            if key in condition_blocks or (
                isinstance(entry, dict) and "table" not in entry and key not in standard_names()
            ):
                result[boundary][key] = condition_block(key, entry, key_path, tree_context)
            else:
                result[boundary][key] = boundary_value(entry, key, key_path, tree_context)
        check_axis(result[boundary], boundary_path, tree_context)
    return result


# The conditions that take a mapping of their constants, each with the constants it takes.
condition_blocks = {
    "convection": ("heat_transfer_coefficient", "ambient_temperature"),
    "radiation": ("emissivity", "ambient_temperature"),
}


def condition_block(key: str, entry, path: str, tree_context) -> dict:
    """A condition with several constants, convection or radiation, with its constants."""
    expected = condition_blocks.get(key)
    if expected is None:
        fail(
            path,
            f"unknown condition '{key}'. A condition with several constants is convection or "
            "radiation." + suggestion(key, condition_blocks),
        )
    if not isinstance(entry, dict):
        example = ", ".join(f"{name}: ..." for name in expected)
        fail(path, f"{key} takes a mapping of its constants, as {{{example}}}, got {entry!r}.")
    values = {}
    for name, given in entry.items():
        if name not in expected:
            fail(
                join(path, name),
                f"{key} takes {' and '.join(expected)}, got '{name}'.",
            )
        values[name] = boundary_value(given, name, join(path, name), tree_context)
    for name in expected:
        if name not in values:
            fail(path, f"{key} needs {name}.")
    return values


# The keys of a boundary that prescribe a flux, a load or a support, which a value at a point
# does not take.
boundary_only_keys = (
    "heat_flux",
    "convection",
    "radiation",
    "traction",
    "surface_pressure",
    "total_force",
    "normal_displacement",
    fixed,
    *axial_conditions,
    *axis_keys,
)


def point_condition(value: dict, path: str, tree_context) -> dict:
    """A value at a point: the point, one length per direction of the mesh, and the values of
    fields there, such as {point: [0.5 m, 0 m], pressure: 0 Pa}, each a constant or a formula of
    the time. It holds the node of the mesh at the point, as the level of the pressure of an
    enclosed flow."""
    result = {
        "point": sequence(quantity("m"), tree_context.space_dimension())(
            value["point"], join(path, "point"), tree_context
        )
    }
    fields = [key for key in value if key != "point"]
    if not fields:
        fail(path, "a value at a point needs the value of a field there, such as pressure: 0 Pa.")
    for key in fields:
        key_path = join(path, key)
        if key in boundary_only_keys or (
            isinstance(value[key], dict) and key not in standard_names()
        ):
            fail(
                key_path,
                f"a point holds the value of a field, such as pressure or displacement_x, and "
                f"{key} acts on a boundary.",
            )
        result[key] = boundary_value(value[key], key, key_path, tree_context)
    return result


def axis_value(key: str, value, path: str, tree_context) -> list:
    """The center of a rotation or a torque, a point of one length per direction of the mesh, or
    the direction of its axis, three numbers that are not all zero."""
    if key == "center":
        return sequence(quantity("m"), tree_context.space_dimension())(value, path, tree_context)
    direction = sequence(number(), 3)(value, path, tree_context)
    if not any(direction):
        fail(path, "the axis is a direction, three numbers that are not all zero.")
    return direction


def check_axis(entries: dict, path: str, tree_context) -> None:
    """A boundary turned by an angle or loaded by a torque turns about an axis through its
    center: the axis z of a plane mesh, and the axis of the input in three dimensions. A center or
    an axis without an angle or a torque is refused, and so are an angle and a torque together,
    since the angle prescribes the displacement and the torque the traction."""
    turning = [key for key in axial_conditions if key in entries]
    placed = [key for key in axis_keys if key in entries]
    if len(turning) == 2:
        fail(
            join(path, "torque"),
            "a boundary takes an angle, which prescribes its displacement, or a torque, which "
            "prescribes its traction, not both.",
        )
    if not turning:
        if placed:
            fail(
                join(path, placed[0]),
                f"the {placed[0]} places the axis of an angle or a torque, and the boundary has "
                "neither.",
            )
        return
    if "center" not in entries:
        fail(
            path,
            f"the {turning[0]} turns about an axis through a point, so the boundary needs center, "
            "the point of the axis.",
        )
    # A mesh file gives its dimension to the build, which checks the axis there.
    dimension = tree_context.space_dimension()
    if dimension is not None:
        check_axis_dimension(entries, path, dimension, turning[0])


def check_axis_dimension(entries: dict, path: str, dimension: int, condition: str) -> None:
    """The axis of an angle or a torque: given in three dimensions, and the axis z of a plane
    problem, which takes the center alone."""
    if dimension == 3 and "axis" not in entries:
        fail(
            path,
            f"in three dimensions the {condition} needs axis, the direction of its axis, such as "
            "[0, 0, 1].",
        )
    if dimension == 2 and "axis" in entries:
        fail(join(path, "axis"), "a plane problem turns about z, so it takes center alone.")


def boundary_value(value, name: str, path: str, tree_context):
    """A constant or a formula, or a list of them for a vector, one per component: a condition
    holds one value along its boundary, which the engine takes as an expression."""
    if isinstance(value, dict):
        fail(
            path,
            "a boundary condition takes a constant or a formula, so it takes no table and no "
            "value per block.",
        )
    expected, unit, ranks = tree_context.quantity_of(name, path)
    if not isinstance(value, (list, tuple)):
        # A boundary value is scalar: a component, or the normal part of a flux.
        return property_value(value, name, path, tree_context, (expected, unit, (0,)))
    if 0 in ranks:
        fail(path, f"{name} is a scalar, so it takes one value, got the list {value!r}.")
    if ranks != (1,):
        fail(path, f"{name} is a tensor. A boundary value of a tensor is not available.")
    count = tree_context.component_count(name)
    if count is not None and len(value) != count:
        fail(path, f"{name} is a vector, so it takes a list of {count} values, got {value!r}.")
    return [
        property_value(entry, name, f"{path}[{index}]", tree_context, (expected, unit, (0,)))
        for index, entry in enumerate(value)
    ]


def loads(value, path, tree_context):
    """The distributed loads of a structure, or the axial force of a generalized plane strain
    body, each a constant or a formula in its unit. Each formulation of solid_mechanics takes its
    own loads (formulation_loads), and the in-plane load is [f_x, f_y] on a plate and the radial
    load f_r on a circular plate. The list point_loads holds the loads at points."""
    given = mapping(value, path)
    for key in given:
        if key not in (*load_names, point_loads_key):
            fail(path, f"unknown key '{key}'." + suggestion(key, (*load_names, point_loads_key)))
    result = {}
    if point_loads_key in given:
        result[point_loads_key] = point_loads(
            given[point_loads_key], join(path, point_loads_key), tree_context
        )
        given = {key: entry for key, entry in given.items() if key != point_loads_key}
        if not given:
            return result
    solid = tree_context.solid()
    formulation = tree_context.solid_formulation()
    if solid is None and (tree_context.complete or "physics" in tree_context.tree):
        fail(path, "the distributed loads act on solid_mechanics, which the problem does not have.")
    if solid is not None:
        taken = formulation_loads.get(formulation, ())
        for key in given:
            if key not in taken:
                called = (
                    f"formulation {formulation}" if formulation else "the formulation of its mesh"
                )
                takes = (
                    "the loads " + " and ".join(taken)
                    if taken
                    else "its loads as boundary_conditions and the property body_force_density"
                )
                fail(
                    join(path, key),
                    f"{key} is the {standard_names()[key].description}, and solid_mechanics "
                    f"with {called} takes {takes}.",
                )
    for key, entry in given.items():
        key_path = join(path, key)
        expected, unit, _ = tree_context.quantity_of(key, key_path)
        if isinstance(entry, dict):
            fail(
                key_path,
                "a load takes a constant or a formula, so it takes no table and no value per block.",
            )
        if key == "in_plane_load" and formulation == "plate":
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                fail(
                    key_path,
                    "the in_plane_load of a plate is [f_x, f_y], one value per direction of "
                    f"its plane, got {entry!r}.",
                )
        elif isinstance(entry, (list, tuple)):
            what = "the radial load f_r" if key == "in_plane_load" else key
            fail(key_path, f"{what} takes one value, got the list {entry!r}.")
        if isinstance(entry, (list, tuple)):
            result[key] = [
                property_value(
                    item, key, f"{key_path}[{index}]", tree_context, (expected, unit, (0,))
                )
                for index, item in enumerate(entry)
            ]
        else:
            result[key] = property_value(entry, key, key_path, tree_context, (expected, unit, (0,)))
    return result


# The leaves of a formula of the place and the time: those of a formula of the coordinates and the
# time.
place_and_time_leaves = coordinate_leaves | {"time"}


def place_and_time_value(value, name: str, path: str, tree_context):
    """A constant or a formula of the coordinates and the time in the unit of name, the value of a
    point load and of a gap conductance, which the engine evaluates at a place and a time."""
    expected, unit, _ = tree_context.quantity_of(name, path)
    if isinstance(value, (dict, list, tuple)):
        fail(path, f"{name} takes a constant or a formula of the coordinates and the time.")
    result = property_value(value, name, path, tree_context, (expected, unit, (0,)))
    node = getattr(result, "node", None)
    if node is not None:
        others = sorted(
            {
                leaf.name if leaf.name else leaf.kind
                for leaf in graph.leaves(node)
                if leaf.kind not in place_and_time_leaves
                or (leaf.kind == "constant" and leaf.value is None)
            }
        )
        if others:
            fail(
                path,
                f"{name} is a constant or a formula of the coordinates and the time, and this "
                "formula reads " + ", ".join(others) + ".",
            )
    return result


def point_loads(value, path, tree_context) -> list:
    """The loads at points, a list of entries {point, quantities}: the point, one length per
    direction of the mesh, and the quantities that act there, each balanced by a physics of the
    problem (point_quantities)."""
    if not isinstance(value, (list, tuple)) or not value:
        fail(
            path,
            "expects a list of point loads, each a point and its quantities, such as "
            "[{point: [1 m, 0 m], force: [0 N, -10 kN]}], got " + repr(value) + ".",
        )
    return [
        point_load(entry, f"{path}[{index}]", tree_context) for index, entry in enumerate(value)
    ]


def point_load(value, path: str, tree_context) -> dict:
    """One point load: its point, and a force (a list of one value per component of the
    displacement, or components such as force_x), a component of a moment, such as moment_y, or
    a heat_flow, each a constant or a formula of the coordinates and the time."""
    given = mapping(value, path)
    if "point" not in given:
        fail(path, "the key 'point' is missing.")
    result = {
        "point": sequence(quantity("m"), tree_context.space_dimension())(
            given["point"], join(path, "point"), tree_context
        )
    }
    quantities = [key for key in given if key != "point"]
    if not quantities:
        fail(
            path,
            "a point load needs a quantity at its point: force or one of its components such as "
            "force_x, a component of a moment such as moment_y, or heat_flow.",
        )
    physics_known = tree_context.complete or "physics" in tree_context.tree
    present = _mapping_or_empty(tree_context.tree.get("physics"))
    whole, components = set(), set()
    for key in quantities:
        key_path = join(path, key)
        try:
            entry, component = lookup(key, tree_context.coordinate_system)
        except InputError:
            fail(path, f"unknown key '{key}'." + suggestion(key, ["point", *point_quantities]))
        if entry.name not in point_quantities:
            fail(
                key_path,
                f"'{key}' is not a load at a point. A point load takes force, a component of "
                "moment or heat_flow.",
            )
        balance = point_quantities[entry.name]
        if physics_known and balance not in present:
            fail(
                key_path,
                f"{entry.name} is a {entry.description}, which {balance} balances, and the "
                f"problem has no {balance}.",
            )
        if entry.name == "moment" and not component:
            fail(
                key_path,
                "a moment acts about the axes about which the structure turns, so give its "
                "components, such as moment_y.",
            )
        if (entry.name in whole) or (entry.name in components and not component):
            fail(key_path, f"the point load gives {entry.name} twice.")
        (components if component else whole).add(entry.name)
        if entry.shape == "vector" and not component:
            count = tree_context.component_count("displacement") if physics_known else None
            listed = given[key]
            if not isinstance(listed, (list, tuple)) or (
                count is not None and len(listed) != count
            ):
                fail(
                    key_path,
                    f"{key} takes a list of one value per component of the displacement"
                    + (f", {count} values" if count is not None else "")
                    + f", got {listed!r}.",
                )
            result[key] = [
                place_and_time_value(item, key, f"{key_path}[{index}]", tree_context)
                for index, item in enumerate(listed)
            ]
        else:
            result[key] = place_and_time_value(given[key], key, key_path, tree_context)
    return result


def interface_parameters(kind: str) -> dict:
    """The parameters of an interface of `kind` by standard name, with their checks: the friction
    coefficient of a contact, 0 for a contact without friction, the strength and the fracture
    energy of a cohesive zone, and the conductance and the emissivities of the two sides of a
    gap."""
    if kind == "contact":
        return {"friction_coefficient": (number(minimum=0.0), required)}
    if kind == "cohesive_zone":
        return {
            "cohesive_strength": (quantity("Pa", positive=True), required),
            "fracture_energy": (quantity("J/m^2", positive=True), required),
        }
    if kind == "gap_heat_transfer":
        emissivity = number(maximum=1.0, positive=True)
        return {
            "gap_conductance": (gap_conductance, optional),
            "primary_emissivity": (emissivity, optional),
            "secondary_emissivity": (emissivity, optional),
        }
    return {}


def gap_conductance(value, path, tree_context):
    """The conductance of a gap, a constant of at least 0 or a formula of the place and time."""
    result = place_and_time_value(value, "gap_conductance", path, tree_context)
    if isinstance(result, float) and result < 0.0:
        fail(path, f"expects a conductance of at least 0, got {value!r}.")
    return result


def interface(value, path, tree_context) -> dict:
    """One interface between two boundaries, the primary and the secondary side: a contact, a
    cohesive zone, a gap that transfers heat, or a periodic pair, whose block holds its
    parameters by standard name."""
    given = mapping(value, path)
    keys = [*interface_physics, *interface_sides]
    for key in given:
        if key not in keys:
            fail(path, f"unknown key '{key}'." + suggestion(key, keys))
    kinds = [key for key in interface_physics if key in given]
    if len(kinds) != 1:
        fail(
            path,
            "expects exactly one of " + ", ".join(f"'{kind}'" for kind in interface_physics) + ".",
        )
    kind = kinds[0]
    sides = {}
    for side in interface_sides:
        if side not in given:
            fail(
                path,
                f"the key '{side}' is missing. An interface joins the boundary primary to the "
                "boundary secondary.",
            )
        sides[side] = text(tree_context.boundary_names())(
            given[side], join(path, side), tree_context
        )
    if sides["primary"] == sides["secondary"]:
        fail(join(path, "secondary"), "an interface joins two different boundaries.")
    kind_path = join(path, kind)
    block = {} if given[kind] is None else given[kind]
    if kind == "contact" and isinstance(block, dict) and "friction_coefficient" not in block:
        fail(
            kind_path,
            "a contact needs its friction_coefficient, the Coulomb coefficient of the two "
            "surfaces, such as {friction_coefficient: 0.3}, or 0 for a contact without friction.",
        )
    parameters = table(interface_parameters(kind))(block, kind_path, tree_context)
    if kind == "gap_heat_transfer":
        emissivities = [key for key in parameters if key.endswith("emissivity")]
        if len(emissivities) == 1:
            fail(
                kind_path,
                "the radiation across a gap takes primary_emissivity and secondary_emissivity "
                f"together, and the gap gives only {emissivities[0]}.",
            )
        if not parameters:
            fail(
                kind_path,
                "a gap transfers heat by its gap_conductance, by the radiation of its two "
                "sides, with primary_emissivity and secondary_emissivity, or by both.",
            )
    physics_known = tree_context.complete or "physics" in tree_context.tree
    present = _mapping_or_empty(tree_context.tree.get("physics"))
    needed = interface_physics[kind]
    if needed is not None and physics_known and needed not in present:
        fail(kind_path, f"a {kind} acts on {needed}, which the problem does not have.")
    formulation = tree_context.solid_formulation()
    if needed == "solid_mechanics" and formulation in (*STRUCTURAL, *MEMBERS):
        fail(
            kind_path,
            f"a {kind} acts between continua, and the solid has formulation {formulation}.",
        )
    if needed == "solid_mechanics" and tree_context.space_dimension() == 3:
        fail(
            kind_path,
            f"a {kind} acts between two surfaces of a two-dimensional problem, plane or "
            "axisymmetric, and the mesh is a box.",
        )
    if (
        kind == "periodic"
        and tree_context.complete
        and not present
        and not tree_context.tree.get("models")
    ):
        fail(kind_path, "a periodic pair joins the fields of the problem, which has none.")
    return {kind: parameters, **sides}


def physics(value, path, tree_context):
    """One entry per built-in physics.

    The keys of an entry are the parameters of its physics function after properties, and
    method. The value of a parameter with a standard name is converted to SI.
    """
    result = {}
    for name, entry in mapping(value, path).items():
        entry_path = join(path, name)
        if name not in physics_functions:
            fail(path, f"unknown physics '{name}'." + suggestion(name, physics_functions))
        given = mapping(entry, entry_path)
        parameters = list(inspect.signature(physics_functions[name]).parameters.values())[1:]
        allowed = [parameter.name for parameter in parameters]
        for key in given:
            if key not in allowed:
                fail(entry_path, f"unknown key '{key}'." + suggestion(key, allowed))
        checked = {}
        for key, option in given.items():
            key_path = join(entry_path, key)
            if key in option_choices.get(name, {}):
                checked[key] = text(option_choices[name][key])(option, key_path, tree_context)
            elif key in option_checks:
                checked[key] = option_checks[key](option, key_path, tree_context)
            else:
                checked[key] = option
        # The defaults of the options, from the signature of the physics function. An option
        # whose default is None is the engine's choice and stays unset.
        for parameter in parameters:
            if parameter.name in checked or parameter.default is None:
                continue
            if parameter.default is inspect.Parameter.empty:
                fail(entry_path, f"the key '{parameter.name}' is missing.")
            checked[parameter.name] = parameter.default
        for key, (other, value, reason) in read_only_with.get(name, {}).items():
            if key in given and checked[other] != value:
                fail(
                    join(entry_path, key),
                    f"{reason}, so {name} with {other} {checked[other]} takes no {key}.",
                )
        if name == "solid_mechanics":
            check_solid_options(given, checked, entry_path, tree_context)
        if name == "fluid_dynamics":
            check_flow_options(checked, entry_path, tree_context)
        if name == "heat_conduction":
            check_heat_options(checked, entry_path, tree_context)
        result[name] = checked
    return result


def thickness(value, path, tree_context) -> float:
    """The thickness of a plate, a shell or a plane body, a positive length in SI."""
    return quantity("m", positive=True)(value, path, tree_context)


def cross_section(value, path, tree_context) -> dict:
    """The cross-section of a beam or a truss: its width and height, or its area and second moment
    of area, and the shear correction factor, each a positive quantity in SI."""
    keys = vocabulary_choices("cross_section")
    given = mapping(value, path)
    for key in given:
        if key not in keys:
            fail(path, f"unknown key '{key}'." + suggestion(key, keys))
    return {
        key: quantity(standard_names()[key].unit, positive=True)(
            entry, join(path, key), tree_context
        )
        for key, entry in given.items()
    }


def orientation(value, path, tree_context):
    """The material axes of an anisotropic continuum: the angle of axis 1 from x about z on a plane
    mesh, converted to degrees for the engine, or the axes 1 and 2 as two vectors of three
    numbers in three dimensions."""
    if not isinstance(value, (list, tuple)):
        return math.degrees(to_SI(value, dimensionless, path))
    if len(value) != 2:
        fail(path, f"orientation takes an angle, or two vectors of three numbers, got {value!r}.")
    return [
        sequence(number(), 3)(axis, f"{path}[{index}]", tree_context)
        for index, axis in enumerate(value)
    ]


# The options of a physics that take a check of their own: a quantity, a block, the axes or an
# order.
option_checks = {
    "thickness": thickness,
    "cross_section": cross_section,
    "orientation": orientation,
    "penalty_parameter": quantity("Pa*s", positive=True),
    "time_order": integer(1, 3),
}
# The theory of each structure without the key theory: the theory with the transverse shear, which
# holds for thick and slender members alike. Euler-Bernoulli and classical are its slender limits.
default_theories = {"beam": "Timoshenko", "plate": "first_order", "circular_plate": "first_order"}
# The formulations that take a thickness: the plates and the shell, given by their material, and a
# plane body, whose equations it multiplies.
thickness_formulations = ("plane_stress", "plane_strain", "plate", "circular_plate", "shell")


def check_solid_options(given: dict, checked: dict, path: str, tree_context) -> None:
    """Refuses an option of solid_mechanics that its formulation does not take: a theory, a
    beam_formulation, a cross_section, a thickness or an orientation of another formulation, and
    a kinematics that the formulation does not have. A strain_energy names a hyperelastic law,
    which has no plasticity, creep or viscoelasticity."""
    formulation = checked.get("formulation")
    called = f"formulation {formulation}" if formulation else "the formulation of its mesh"

    def refuse(key: str, message: str):
        fail(join(path, key), message)

    kinematics = checked["kinematics"]
    if kinematics == "von_Karman" and formulation not in STRUCTURAL:
        refuse(
            "kinematics",
            "von_Karman is the kinematics of the moderate rotations of a plate, a beam or a "
            f"circular_plate, and the solid has {called}.",
        )
    if kinematics == "finite" and formulation in (
        *STRUCTURAL,
        *MEMBERS,
        "generalized_plane_strain",
    ):
        refuse(
            "kinematics",
            f"finite strain is available for the continua other than generalized_plane_strain, "
            f"and the solid has {called}. A plate, a beam or a circular_plate takes von_Karman "
            "for its moderate rotations.",
        )
    if "theory" in given:
        theories = THEORIES.get(formulation)
        if theories is None:
            refuse(
                "theory",
                "a theory belongs to a plate, a beam or a circular_plate, and the solid has "
                f"{called}.",
            )
        if checked["theory"] not in theories:
            refuse("theory", f"the {formulation} takes the theory {' or '.join(theories)}.")
    elif formulation in default_theories:
        checked["theory"] = default_theories[formulation]
    if "beam_formulation" in given and not (
        formulation == "beam" and checked.get("theory") == "Timoshenko"
    ):
        refuse(
            "beam_formulation",
            "the beam_formulation (mixed or displacement) belongs to a beam of theory Timoshenko.",
        )
    if "cross_section" in given:
        check_cross_section(
            checked["cross_section"],
            formulation,
            checked.get("theory"),
            join(path, "cross_section"),
        )
    if "thickness" in given and formulation not in thickness_formulations:
        refuse(
            "thickness",
            "a thickness belongs to a plate, a circular_plate, a shell or a plane body in "
            f"plane_stress or plane_strain, and the solid has {called}.",
        )
    if "orientation" in given and formulation in (*STRUCTURAL, *MEMBERS):
        refuse(
            "orientation",
            f"the material axes belong to an anisotropic continuum, and the solid has {called}.",
        )
    mesh = _mapping_or_empty(tree_context.tree.get("mesh"))
    form = tree_context.mesh_form
    generated = _mapping_or_empty(mesh.get(form)) if form in generated_dimensions else {}
    if generated.get("order", 1) == 2 and formulation in (*STRUCTURAL, *MEMBERS):
        fail(
            join(join("mesh", form), "order"),
            f"a {formulation} takes linear cells, so its mesh takes order 1.",
        )
    properties = _mapping_or_empty(tree_context.tree.get("properties"))
    inelastic = [name for name in inelastic_properties if name in properties]
    if "strain_energy" in given and inelastic:
        refuse(
            "strain_energy",
            "a hyperelastic law has no plasticity, creep or viscoelasticity, and the properties "
            f"give {', '.join(inelastic)}. At finite strain such a solid takes the rotated "
            "small-strain update, so leave strain_energy out.",
        )
    if "strain_energy" in given:
        check_strain_energy(given["strain_energy"], join(path, "strain_energy"), tree_context)


def check_strain_energy(value, path: str, tree_context) -> None:
    """A strain_energy names a hyperelastic law or writes the energy per unit volume as a formula.
    A single word is a name, so a misspelled law is refused with the closest name. A formula may
    call a function of a later section, so it is parsed once the tree is complete."""
    if not isinstance(value, str):
        fail(path, f"expects the name of a hyperelastic law or a formula, got {value!r}.")
    if value in HYPERELASTIC:
        return
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", value.strip()):
        fail(
            path,
            f"unknown hyperelastic law '{value}'. The laws are {', '.join(HYPERELASTIC)}, and a "
            "formula of the invariants writes another." + suggestion(value, HYPERELASTIC),
        )
    if tree_context.complete:
        strain_energy_formula(value, path, tree_context.functions)


def tree_method(tree_context) -> str:
    """The method of the problem: the one given, and otherwise the engine's default
    (dualmesh.physics.problem_method) for the formulation of its flow."""
    tree = tree_context.tree
    if tree.get("method") is not None:
        return str(tree["method"])
    physics = _mapping_or_empty(tree.get("physics"))
    if "fluid_dynamics" not in physics:
        return problem_method(())
    # No method is given, so a flow that leaves out its formulation takes the engine's default.
    given = _mapping_or_empty(physics["fluid_dynamics"]).get("formulation")
    return problem_method([flow_formulation(given, FEM_given_on_quadratic_mesh=False)])


def check_flow_options(checked: dict, path: str, tree_context) -> None:
    """Refuses an option of fluid_dynamics that its other options make void: a penalty_parameter
    without the penalty formulation, a time_order without the projection time integration, the
    projection of the penalty formulation, which has no pressure to project, and the projection
    of a problem without a transient run."""
    formulation = checked.get("formulation")
    integration = checked.get("time_integration")
    if formulation == "penalty" and "penalty_parameter" not in checked:
        fail(
            path,
            "the formulation penalty needs its penalty_parameter gamma in Pa*s, which sets the "
            "pressure p = -gamma div v. No value suits every flow: gamma is large against the "
            "pressure over the velocity gradient, such as 1e8 Pa*s for a flow of viscosity "
            "1 Pa*s.",
        )
    if "penalty_parameter" in checked and formulation != "penalty":
        fail(
            join(path, "penalty_parameter"),
            "the penalty_parameter belongs to the formulation penalty, which eliminates the "
            f"pressure by p = -gamma div v, and the flow has formulation {formulation or 'left out'}.",
        )
    if "time_order" in checked and integration != "projection":
        fail(
            join(path, "time_order"),
            "the time_order is that of the backward differentiation formula of the "
            "projection, so it needs time_integration: projection.",
        )
    if integration == "projection":
        if formulation == "penalty":
            fail(
                join(path, "time_integration"),
                "the projection solves for the pressure, which the formulation penalty "
                "eliminates, so it takes the formulation equal_order or Taylor-Hood.",
            )
        if tree_context.complete and "time" not in tree_context.tree:
            fail(
                join(path, "time_integration"),
                "the projection advances a transient flow, so it needs the time section.",
            )


def check_heat_options(checked: dict, path: str, tree_context) -> None:
    """The advection_scheme discretizes the heat that a flow carries, so it needs fluid_dynamics,
    and its face fluxes upwind, linear_upwind and limited are those of DMCDM."""
    scheme = checked.get("advection_scheme")
    if scheme is None:
        return
    scheme_path = join(path, "advection_scheme")
    if "fluid_dynamics" not in _mapping_or_empty(tree_context.tree.get("physics")):
        fail(
            scheme_path,
            "the advection_scheme discretizes the heat that a flow carries, and the problem has "
            "no fluid_dynamics.",
        )
    if scheme in ("upwind", "linear_upwind", "limited") and tree_method(tree_context) == "FEM":
        fail(
            scheme_path,
            f"{scheme} is a face flux of the dual mesh control domain method, DMCDM, and the "
            "problem takes FEM. With FEM the heat takes SUPG or central.",
        )


def check_cross_section(section: dict, formulation, theory, path: str) -> None:
    """A truss takes the area of its bars. A beam takes a rectangle of width and height, through
    whose height the material law is integrated, or a homogeneous section of area and second
    moment of area, with the shear correction factor, which a Timoshenko beam of a section given
    by its area needs."""
    keys = set(section)
    if formulation == "truss":
        if keys != {"area"}:
            fail(path, "a truss takes the area of its bars alone, as {area: 1 cm^2}.")
        return
    if formulation != "beam":
        fail(
            path,
            "a cross_section belongs to a beam or a truss, and the solid has formulation "
            f"{formulation}.",
        )
    shape = keys - {"shear_correction_factor"}
    if shape not in ({"width", "height"}, {"area", "second_moment_of_area"}):
        fail(
            path,
            "a beam takes {width, height}, a rectangle, or {area, second_moment_of_area}, a "
            "homogeneous section, each with an optional shear_correction_factor.",
        )
    if theory == "Timoshenko" and "area" in keys and "shear_correction_factor" not in keys:
        fail(
            path,
            "a Timoshenko beam of a section given by its area needs its shear_correction_factor, "
            "which depends on the shape of the section (5/6 for a rectangle, 0.9 for a circle).",
        )


def check_model_units(entry: dict, path: str) -> None:
    """The declared units of the unknown, the states and the expressions of a model: SI units of
    factor 1, since the values inside a model are SI (graph.SI_dimension). They are checked when
    the model is given, before a later section reads the names that the model declares."""
    for section in ("unknown", "states", "expressions"):
        declarations = entry.get(section)
        if not isinstance(declarations, dict):
            continue
        for name, declaration in declarations.items():
            if isinstance(declaration, dict) and isinstance(declaration.get("unit"), str):
                unit_path = join(join(join(path, section), str(name)), "unit")
                graph.SI_dimension(declaration["unit"], unit_path)


def models(value, path, tree_context):
    """User models keep their strings, which model.syntax reads and checks.

    The whole tree parses each model into its conservation law and checks the dimensions of its
    terms, of its state rates and of its flux_name. One section alone checks the keys only,
    since the properties that a model reads may come in a later section.
    """
    result = {}
    for name, entry in mapping(value, path).items():
        entry_path = join(path, name)
        keys = dict.fromkeys(model_keys, (anything, optional))
        keys["unknown"] = (anything, required)
        result[name] = table(keys)(entry, entry_path, tree_context)
        check_model_units(result[name], entry_path)
        if tree_context.complete:
            check_model(name, result[name], entry_path, tree_context)
    return result


def check_model(name: str, entry: dict, path: str, tree_context) -> None:
    """Parses a model with the names of the tree and checks the dimensions of its law."""
    law = conservation_law_from_input(
        name,
        entry,
        tree_context.model_symbols,
        tree_context.coordinate_system,
        tree_context.functions,
    )
    try:
        law.check()
    except InputError as error:
        raise type(error)(f"{path}: {error}") from None
    check_eigenvalue(law, path, tree_context)
    flux_name = entry.get("flux_name")
    if flux_name is None:
        return
    flux_path = join(path, "flux_name")
    if not isinstance(flux_name, str) or name_pattern.fullmatch(flux_name) is None:
        fail(flux_path, f"expects a word of letters, digits and underscores, got {flux_name!r}.")
    if flux_name == law.unknown.name or flux_name in reserved_names:
        fail(flux_path, f"'{flux_name}' names the unknown or a reserved name, not a flux.")
    standard = standard_names().get(flux_name)
    if standard is not None:
        # A flux is a vector. On a line it has one component, along the line, so a scalar
        # quantity such as the axial force of a bar names it too.
        line = tree_context.space_dimension() == 1
        if standard.shape != "vector" and not (line and standard.shape == "scalar"):
            fail(
                flux_path,
                f"'{flux_name}' is a standard {standard.shape} quantity, and the flux of a model is "
                "a vector (a scalar quantity names it on a one-dimensional mesh only).",
            )
        if not agrees(law.flux_dimension(), standard.physical_dimension):
            fail(
                flux_path,
                f"'{flux_name}' is a standard name of the unit {standard.unit}, and the flux of "
                f"the model has the unit {SI_unit_text(law.flux_dimension())}.",
            )


def reads_eigenvalue(node) -> bool:
    return node is not None and any(
        leaf.kind == "constant" and leaf.name == eigenvalue_symbol for leaf in graph.leaves(node)
    )


def check_eigenvalue(law, path: str, tree_context) -> None:
    """The eigenvalue of an eigenvalue study appears in the source of a model only, and only in
    a problem with the eigenvalues section, since every other run has no eigenvalue."""
    terms = {"storage": law.storage, "inertia": law.inertia, "flux": law.flux}
    terms |= {f"states.{node.name}.rate": rate for node, rate in law.state_rates.items()}
    for key, node in terms.items():
        if reads_eigenvalue(node):
            fail(
                join(path, key),
                f"the {eigenvalue_symbol} of an eigenvalue study appears in the source of a model "
                "only.",
            )
    if reads_eigenvalue(law.source) and "eigenvalues" not in tree_context.tree:
        fail(
            join(path, "source"),
            f"the source reads the {eigenvalue_symbol}, which exists in an eigenvalue study only, "
            "so the problem needs the eigenvalues section.",
        )


# The step controls of the engine that the input selects, each with the key of its one setting:
# the error of the step, the Newton iterations it takes, a fixed step, or the Courant number of a
# flow. A setting left out takes the engine's default.
step_control_settings = {
    "error": ("error_tolerance", number(maximum=1.0, positive=True)),
    "iterations": ("target_iterations", integer(1)),
    "fixed": None,
    "Courant": ("Courant_number", number(positive=True)),
}
step_controls = {by: step_control_settings[by] for by in vocabulary_choices("by")}
# The settings that every step control takes: the bounds of the step, its growth after an accepted
# step, its cut after a failed solve and the number of rejected steps in a row that ends the run. A
# fixed step never grows beyond time_step, so it takes no maximum_time_step. The iterations
# control also takes the half-width of its band of iterations.
common_step_settings = {
    "minimum_time_step": quantity("s", positive=True),
    "maximum_time_step": quantity("s", positive=True),
    "growth_factor": number(minimum=1.0),
    "cutback_factor": number(maximum=1.0, positive=True),
    "maximum_rejected_steps": integer(1),
}


def step_control(value, path, tree_context):
    """By error with error_tolerance, by iterations with target_iterations and iteration_window,
    fixed, or by Courant with Courant_number, each with the bounds of the step, its growth and
    cutback factors and the number of rejected steps in a row that ends the run."""
    given = mapping(value, path)
    if "by" not in given:
        fail(path, "the key 'by' is missing.")
    by = text(step_controls)(given["by"], join(path, "by"), tree_context)
    flow = tree_context.tree.get("physics", {}).get("fluid_dynamics")
    if by == "Courant" and not (
        isinstance(flow, dict) and flow.get("time_integration") == "projection"
    ):
        fail(
            join(path, "by"),
            "the Courant number is that of a flow advanced by the projection time integration, "
            "so 'Courant' needs fluid_dynamics with time_integration: projection.",
        )
    keys = {"by": (text(step_controls), required)}
    if step_controls[by] is not None:
        setting, check = step_controls[by]
        keys[setting] = (check, optional)
    if by == "iterations":
        keys["iteration_window"] = (integer(0), optional)
    keys |= {key: (check, optional) for key, check in common_step_settings.items()}
    if by == "fixed" and "maximum_time_step" in given:
        fail(
            join(path, "maximum_time_step"),
            "a fixed step never grows beyond time_step, so it takes no maximum_time_step.",
        )
    result = table(keys)(value, path, tree_context)
    if result.get("minimum_time_step", 0.0) > result.get("maximum_time_step", math.inf):
        fail(join(path, "minimum_time_step"), "the smallest step exceeds the largest one.")
    return result


def boundary_or_boundaries(value, path, tree_context):
    """One boundary, or a list of different boundaries, as a flow or a boundary integral takes
    them."""
    known = tree_context.boundary_names()
    if not isinstance(value, (list, tuple)):
        return text(known)(value, path, tree_context)
    if not value:
        fail(path, "expects a boundary or a list of boundaries, got an empty list.")
    names = [
        text(known)(entry, f"{path}[{index}]", tree_context) for index, entry in enumerate(value)
    ]
    repeated = [name for name, count in collections.Counter(names).items() if count > 1]
    if repeated:
        fail(path, f"the boundary '{repeated[0]}' appears twice.")
    return names


# The kinds of the nodes that a boundary integrand may not read: the derivatives, the states of
# the integration points, the normal and the cell size, which a value at a point of a boundary
# does not have.
unsampled_kinds = {
    "grad",
    "gradient_component",
    "divergence",
    "rate",
    "state",
    "state_component",
    "normal",
    "normal_component",
    "cell_size",
    "time_step",
    "antiderivative",
    "interpolation",
}


def boundary_integrand(value, path, tree_context):
    """The integrand of an integral over a boundary: a number, 1 for the area of the boundary, or a
    scalar formula of the fields, their components, the position and the time, such as
    temperature or [2 W/(m^2*K)]*(temperature - [293 K]). A quantity text such as 2 W/m^2 is
    a constant formula. The formula is returned with its graph."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        fail(path, f"expects a number or a formula, got {value!r}.")
    if not isinstance(value, str):
        return float(value)
    formula = f"[{value}]" if is_quantity_text(value) and len(value.split()) > 1 else value
    try:
        node = parse(
            formula, tree_context.symbols, tree_context.coordinate_system, tree_context.functions
        )
    except InputError as error:
        fail(path, str(error))
    if node.rank != 0:
        fail(path, f"the integrand is a scalar, and '{value}' has rank {node.rank}.")
    pending, seen = [node], set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        if current.kind in unsampled_kinds:
            fail(
                path,
                f"the integrand over a boundary is a formula of the fields, their components, the "
                f"position and the time, and '{value}' reads {current.kind.replace('_', ' ')}.",
            )
        pending.extend(current.operands)
    return formula_text(formula, node)


def block_or_blocks(value, path, tree_context):
    """One block, or a list of different blocks, as a reduction over blocks takes them."""
    known = tree_context.block_names()
    if not isinstance(value, (list, tuple)):
        return text(known)(value, path, tree_context)
    if not value:
        fail(path, "expects a block or a list of blocks, got an empty list.")
    names = [
        text(known)(entry, f"{path}[{index}]", tree_context) for index, entry in enumerate(value)
    ]
    repeated = [name for name, count in collections.Counter(names).items() if count > 1]
    if repeated:
        fail(path, f"the block '{repeated[0]}' appears twice.")
    return names


def place_words(taken: tuple) -> str:
    """The places of a reduction in words, as the messages give them."""
    words = {
        "block": "a block",
        "boundary": "a boundary",
        "point": "a point",
        "line": "the points of a line",
    }
    listed = [words[place] for place in taken]
    if taken == reduction_places["integral"]:
        listed.insert(0, "the whole domain")
    return " or ".join(listed) if len(listed) < 3 else ", ".join(listed[:-1]) + " or " + listed[-1]


def postprocessor(value, path, tree_context):
    """One reduction of a quantity with its place, {reduction: quantity, place}: the integral,
    the average, the maximum or the minimum of a field over the whole domain, a block or a
    boundary, the value of a field at a point or at the points of a line, or the flow of a flux
    through a boundary."""
    given = mapping(value, path)
    present = [key for key in reductions if key in given]
    if len(present) != 1:
        fail(
            path,
            "expects exactly one reduction, one of "
            + ", ".join(f"'{key}'" for key in reductions)
            + ", with the quantity it reduces.",
        )
    reduction = present[0]
    if "eigenvalues" in tree_context.tree:
        fail(
            path,
            "the modes of an eigenvalue study have no scale of their own, so an eigenvalue study "
            "takes no postprocessors.",
        )
    taken = reduction_places[reduction]
    for place in places:
        if place in given and place not in taken:
            fail(
                join(path, place),
                f"a {reduction} takes {place_words(taken)}, so it takes no {place}.",
            )
    chosen = [place for place in taken if place in given]
    if len(chosen) > 1:
        fail(
            join(path, chosen[1]),
            f"a {reduction} takes one place, {place_words(taken)}, and the postprocessor gives "
            f"{' and '.join(chosen)}.",
        )
    if reduction in ("value", "flow") and not chosen:
        fail(path, f"a {reduction} needs its place, {place_words(taken)}.")
    place = chosen[0] if chosen else None
    quantity_check = field_name
    if reduction == "flow":
        quantity_check = text(tree_context.flux_names())
    elif reduction in ("integral", "average") and place == "boundary":
        quantity_check = boundary_integrand
    keys = {reduction: (quantity_check, required)}
    point = sequence(quantity("m"), tree_context.space_dimension())
    line = table(
        {"from": (point, required), "to": (point, required), "count": (integer(2), required)}
    )
    place_checks = {
        "block": block_or_blocks,
        "boundary": boundary_or_boundaries,
        "point": point,
        "line": line,
    }
    if place is not None:
        keys[place] = (place_checks[place], required)
    result = table(keys)(given, path, tree_context)
    if place == "line":
        if result["line"]["from"] == result["line"]["to"]:
            fail(join(join(path, "line"), "to"), "a line runs between two different points.")
        if tree_context.complete and "output" not in tree_context.tree:
            fail(
                join(path, "line"),
                "the values along a line go to <output file>_<name>.csv, so they need the output "
                "section.",
            )
    return result


def PETSc_options(value, path, tree_context):
    """PETSc option names without the leading dash, mapped to their values as text, or to true
    for a flag without a value and false, as the engine's PETSc_options take them."""
    result = {}
    for key, option in mapping(value, path).items():
        if key.startswith("-"):
            fail(path, f"write the option '{key}' without the leading dash.")
        if isinstance(option, bool):
            result[key] = option
        elif isinstance(option, (int, float, str)):
            result[key] = str(option)
        else:
            fail(join(path, key), f"expects a text or a number, got {option!r}.")
    return result


def on_or_off(value, path, tree_context) -> bool:
    if not isinstance(value, bool):
        fail(path, f"expects true or false, got {value!r}.")
    return value


def solver(value, path, tree_context):
    """The options of the nonlinear solve, which are the engine's keywords of them: the nonlinear
    solver, its tolerance, its iterations, its line search and the relaxation of direct
    iteration, the tolerance of an iterative linear solve, whether a solve that does not converge
    stops the run, and the options of PETSc."""
    result = table(
        {
            "nonlinear_solver": (text(vocabulary_choices("nonlinear_solver")), optional),
            "relative_tolerance": (number(positive=True), optional),
            "maximum_iterations": (integer(1), optional),
            "line_search": (text(vocabulary_choices("line_search")), optional),
            "maximum_line_search_steps": (integer(1), optional),
            "relaxation": (number(minimum=0.0, maximum=1.0), optional),
            "linear_tolerance": (number(positive=True), optional),
            "error_on_divergence": (on_or_off, optional),
            "PETSc_options": (PETSc_options, optional),
        }
    )(value, path, tree_context)
    if result.get("relaxation", 0.0) >= 1.0:
        fail(
            join(path, "relaxation"),
            "the relaxation gamma keeps the fraction gamma of the last iterate, from 0 to below "
            "1, and 1 would keep the iterate unchanged.",
        )
    if "relaxation" in result and result.get("line_search") == "backtracking":
        fail(
            join(path, "relaxation"),
            "the relaxation acts on an iteration without a line search, and line_search is "
            "backtracking.",
        )
    return result


def generated_mesh(form: str):
    """A generated mesh: its size, its cells, the corner with the smallest coordinates (origin,
    default 0 m), the ratio of the length of each cell to the one before it along each axis
    (grading, default 1, a uniform mesh) and the polynomial order of its cells (order, 1 for
    linear cells and 2 for the quadratic Lagrange cells of the same shape, default 1)."""
    count = generated_dimensions[form]
    order = (integer(1, 2), 1)
    if form == "segment":
        return table(
            {
                "length": (quantity("m", positive=True), required),
                "cells": (integer(1), required),
                "origin": (quantity("m"), 0.0),
                "grading": (number(positive=True), 1.0),
                "order": order,
            }
        )
    cell_types = (
        ("quadrilateral", "triangle") if form == "rectangle" else ("hexahedron", "tetrahedron")
    )
    return table(
        {
            "size": (sequence(quantity("m", positive=True), count), required),
            "cells": (sequence(integer(1), count), required),
            "cell_type": (text(cell_types), default_cell_types[form]),
            "origin": (sequence(quantity("m"), count), [0.0] * count),
            "grading": (sequence(number(positive=True), count), [1.0] * count),
            "order": order,
        }
    )


def mesh_file(value, path, tree_context):
    return tree_context.path_of(text()(value, path, tree_context))


def length_unit(value, path, tree_context):
    """The unit of the coordinates of a mesh file, which the file does not state."""
    unit = text()(value, path, tree_context)
    try:
        factor, unit_dimension = parse_unit(unit)
    except InputError as error:
        fail(path, str(error))
    if unit_dimension != parse_unit("m")[1]:
        fail(path, f"expects a unit of length, such as m or mm, got '{unit}'.")
    return factor


def mesh(value, path, tree_context):
    """Exactly one of segment, rectangle, box and file, plus the coordinate system."""
    keys = {form: (generated_mesh(form), optional) for form in generated_dimensions}
    keys["file"] = (mesh_file, optional)
    keys["length_unit"] = (length_unit, optional)
    keys["coordinate_system"] = (text(vocabulary_choices("coordinate_system")), "cartesian")
    result = table(keys)(value, path, tree_context)
    forms = [form for form in mesh_forms if form in result]
    if len(forms) != 1:
        fail(path, "expects exactly one of " + ", ".join(f"'{form}'" for form in mesh_forms) + ".")
    form = forms[0]
    if form == "file" and "length_unit" not in result:
        fail(
            path,
            "a mesh file does not state the unit of its coordinates. Give it as length_unit, "
            "such as length_unit: mm.",
        )
    if form != "file" and "length_unit" in result:
        fail(
            join(path, "length_unit"),
            "a generated mesh takes its sizes with their units, so it takes no length_unit.",
        )
    # A circular plate reduces a body of revolution to the radius of its mid-surface, a segment.
    # The Python API gives the mesh before the physics, so a segment waits for them.
    undecided = not tree_context.complete and "physics" not in tree_context.tree
    radial = form == "segment" and (
        undecided or tree_context.solid_formulation() == "circular_plate"
    )
    if result["coordinate_system"] == "axisymmetric" and form in ("segment", "box") and not radial:
        fail(
            join(path, "coordinate_system"),
            f"axisymmetric coordinates need a mesh of space dimension 2, or a segment for a "
            f"circular_plate, but a {form} has space dimension {generated_dimensions[form]}.",
        )
    axisymmetric = result["coordinate_system"] == "axisymmetric"
    if radial and axisymmetric and result[form]["origin"] < 0.0:
        fail(
            join(join(path, form), "origin"),
            "in axisymmetric coordinates the segment of a circular_plate is the radius r, so the "
            "mesh starts at r = 0 m or beyond.",
        )
    if axisymmetric and form == "rectangle" and result[form]["origin"][0] < 0.0:
        fail(
            join(join(path, form), "origin"),
            "in axisymmetric coordinates the first coordinate is the radius r, so the mesh "
            "starts at r = 0 m or beyond.",
        )
    return result


def gravity(value, path, tree_context):
    """The gravitational acceleration: one quantity in m/s^2 per direction of space."""
    count = tree_context.space_dimension()
    if not isinstance(value, (list, tuple)) or (count is not None and len(value) != count):
        examples = {1: '["-9.81 m/s^2"]', 3: '["0 m/s^2", "0 m/s^2", "-9.81 m/s^2"]'}
        example = examples.get(count, '["0 m/s^2", "-9.81 m/s^2"]')
        fail(
            path,
            "gravity is a list of "
            + (f"{count} accelerations" if count is not None else "one acceleration per direction")
            + f", such as {example}, got {value!r}.",
        )
    return [
        quantity("m/s^2")(entry, f"{path}[{index}]", tree_context)
        for index, entry in enumerate(value)
    ]


# The studies, each a section of its own. A problem without one is a steady solve, and a problem
# takes at most one, since each study is a run of its own: a transient run, an eigenvalue study,
# a buckling study about a steady solve, or the sensitivities of a steady solve.
studies = ("time", "eigenvalues", "buckling", "sensitivities")


def one_study(path: str, tree_context) -> None:
    """Refuses a study section beside another one."""
    others = [study for study in studies if study != path and study in tree_context.tree]
    if others:
        fail(
            path,
            f"a problem takes one study, and the input gives {path} and {others[0]}. Each study "
            "is a run of its own: time a transient run, eigenvalues the modes of the problem, "
            "buckling the critical loads about a steady solve and sensitivities the derivatives "
            "of a steady solve.",
        )


# The time schemes of a problem whose fields have a first time derivative at most (theta methods),
# and of one with inertia, a second time derivative.
first_order_schemes = ("backward_Euler", "Crank-Nicolson", "forward_Euler")
second_order_schemes = ("generalized_alpha", "Newmark")


def has_inertia(tree_context) -> bool | None:
    """Whether a transient problem has a second time derivative: a solid that keeps its inertia
    (every continuum and structure unless inertia is neglected), or a model with an inertia.
    None when the physics are not known yet."""
    physics_entries = tree_context.tree.get("physics")
    if not tree_context.complete and physics_entries is None and "models" not in tree_context.tree:
        return None
    solid = tree_context.solid()
    if solid is not None and solid.get("inertia", "included") == "included":
        return True
    for entry in _mapping_or_empty(tree_context.tree.get("models")).values():
        term = _mapping_or_empty(entry).get("inertia")
        if term is not None and not (is_number(term) and float(term) == 0.0):
            return True
    return False


def time(value, path, tree_context):
    """The end of a transient run, its first step, the step control, the time scheme, the
    damping of the generalized-alpha scheme and a limit on the number of steps."""
    one_study(path, tree_context)
    result = table(
        {
            "end_time": (quantity("s", positive=True), required),
            "time_step": (quantity("s", positive=True), required),
            "step_control": (step_control, optional),
            "time_scheme": (text(vocabulary_choices("time_scheme")), optional),
            "spectral_radius": (number(minimum=0.0, maximum=1.0), optional),
            "maximum_steps": (integer(1), optional),
        }
    )(value, path, tree_context)
    inertia = has_inertia(tree_context)
    scheme = result.get("time_scheme")
    if inertia is not None and scheme is not None:
        schemes = second_order_schemes if inertia else first_order_schemes
        if scheme not in schemes:
            what = (
                "has inertia, a second time derivative"
                if inertia
                else "has no second time derivative"
            )
            fail(
                join(path, "time_scheme"),
                f"the problem {what}, so it takes the time_scheme " + " or ".join(schemes) + ".",
            )
    if "spectral_radius" in result and (
        scheme not in (None, "generalized_alpha") or inertia is False
    ):
        fail(
            join(path, "spectral_radius"),
            "spectral_radius is the damping of the time_scheme generalized_alpha of a problem "
            "with inertia.",
        )
    return result


def eigenvalues(value, path, tree_context):
    """The eigenvalue study: the count eigenvalues closest to near, to the relative_tolerance of
    the Arnoldi iteration. Every field varies in time as u e^(-lambda t), so the time terms of the
    problem define the eigenvalue lambda in 1/s. A problem without a time derivative defines it
    by the source of a model, where it is a number. A vibration has lambda = i omega, and near is
    then the angular frequency omega."""
    one_study(path, tree_context)
    if "mesh_adaptivity" in tree_context.tree:
        fail(
            path,
            "an eigenvalue study takes the place of a steady or transient run, so a problem with "
            "eigenvalues has no mesh_adaptivity section.",
        )
    tree = tree_context.tree
    near = quantity(tree_context.eigenvalue_unit())
    if not tree_context.complete and not (tree.get("physics") or tree.get("models")):
        # The physics and the models, which set the unit of near, may come in a later call.
        near = anything
    return table(
        {
            "count": (integer(1), 1),
            "near": (near, 0.0),
            "relative_tolerance": (number(positive=True), optional),
        }
    )(value, path, tree_context)


def buckling(value, path, tree_context):
    """The linear buckling study about the steady solve of the problem: the count smallest load
    factors, the multiples of the loads of the solve at which the solid buckles. The geometric
    stiffness of the stresses is that of the geometrically nonlinear equations, so the solid takes
    the kinematics finite (a continuum) or von_Karman (a beam, a plate or a circular plate)."""
    one_study(path, tree_context)
    physics_known = tree_context.complete or "physics" in tree_context.tree
    solid = tree_context.solid()
    if physics_known and solid is None:
        fail(
            path,
            "a buckling study finds the critical loads of solid_mechanics, which the problem does not have.",
        )
    if solid is not None:
        formulation = solid.get("formulation")
        kinematics = solid.get("kinematics", "small")
        needed = "von_Karman" if formulation in STRUCTURAL else "finite"
        if formulation in MEMBERS:
            fail(
                path,
                f"a buckling study takes the geometric stiffness of a continuum, a beam, a plate or "
                f"a circular plate, and the solid has formulation {formulation}.",
            )
        if kinematics != needed:
            fail(
                path,
                "a buckling study takes the geometric stiffness of the geometrically nonlinear "
                f"equations, so the solid takes kinematics: {needed}, and it has {kinematics}.",
            )
    return table({"count": (integer(1), 1)})(value, path, tree_context)


def sensitivities(value, path, tree_context):
    """The derivatives of the objective, a postprocessor of the integral of a field over the
    domain, with respect to the parameters, properties of one constant value, by one adjoint solve
    after the steady solve of the problem."""
    one_study(path, tree_context)
    result = table(
        {
            "objective": (text(), required),
            "parameters": (sequence(text()), required),
        }
    )(value, path, tree_context)
    objective_path = join(path, "objective")
    parameters_path = join(path, "parameters")
    if not result["parameters"]:
        fail(parameters_path, "expects the names of one property or more.")
    repeated = [
        name for name, count in collections.Counter(result["parameters"]).items() if count > 1
    ]
    if repeated:
        fail(parameters_path, f"the parameter '{repeated[0]}' appears twice.")
    postprocessors = _mapping_or_empty(tree_context.tree.get("postprocessors"))
    if tree_context.complete or postprocessors:
        objective = result["objective"]
        if objective not in postprocessors:
            fail(
                objective_path,
                f"unknown postprocessor '{objective}'. The objective is a postprocessor of the "
                "integral of a field, such as stored: {integral: temperature}."
                + suggestion(objective, postprocessors),
            )
        definition = _mapping_or_empty(postprocessors[objective])
        if "integral" not in definition or "block" in definition or "boundary" in definition:
            fail(
                objective_path,
                f"the objective is the integral of a field over the domain, and the postprocessor "
                f"'{objective}' is not an integral.",
            )
    properties = _mapping_or_empty(tree_context.tree.get("properties"))
    if tree_context.complete or properties:
        for index, name in enumerate(result["parameters"]):
            entry_path = f"{parameters_path}[{index}]"
            if name not in properties:
                fail(
                    entry_path,
                    f"unknown property '{name}'. A parameter is a property of the problem."
                    + suggestion(name, properties),
                )
            given = properties[name]
            if isinstance(given, dict) and "value" in given:
                given = given["value"]
            if isinstance(given, (dict, list, tuple)) or (
                isinstance(given, str) and not is_quantity_text(given)
            ):
                fail(
                    entry_path,
                    f"a parameter is a property of one constant value, which the derivative "
                    f"varies, and the property {name} is a formula, a table or a value per block.",
                )
    return result


def mesh_adaptivity(value, path, tree_context):
    """The loop that adapts the mesh to the error indicator of a field: after each solve of a
    steady run, and every step_interval accepted steps of a transient one."""
    transient = "time" in tree_context.tree
    keys = {
        "field": (field_name, required),
        "refine_fraction": (number(maximum=1.0, positive=True), required),
        "coarsen_fraction": (number(minimum=0.0, maximum=1.0), required),
        "maximum_refinement_level": (integer(0), required),
    }
    keys["step_interval"] = (integer(1), required if transient else optional)
    if not transient and tree_context.complete and "step_interval" in mapping(value, path):
        fail(
            join(path, "step_interval"),
            "a steady run adapts the mesh after each solve, so it takes no step_interval.",
        )
    return table(keys)(value, path, tree_context)


def output(value, path, tree_context):
    """The files of the fields: once at the end of a steady run, and at the start, every
    step_interval accepted steps and the end of a transient one.  The step_interval counts
    accepted steps, so a steady run takes none."""
    transient = "time" in tree_context.tree
    keys = {
        "file": (text(), required),
        "step_interval": (integer(1), 1 if transient else optional),
        "fields": (sequence(field_name), required),
    }
    if not transient and tree_context.complete and "step_interval" in mapping(value, path):
        fail(
            join(path, "step_interval"),
            "a steady run writes the fields once, at the end, so it takes no step_interval.",
        )

    return table(keys)(value, path, tree_context)


sections = {
    "mesh": (mesh, required),
    "method": (text(methods), optional),
    "physics": (physics, optional),  # A problem of user models alone has no physics section
    "functions": (user_functions.check, optional),
    "properties": (properties, optional),
    "gravity": (gravity, optional),
    "models": (models, optional),
    "initial_conditions": (initial_conditions, optional),
    "boundary_conditions": (boundary_conditions, optional),
    "interfaces": (named(interface), optional),
    "loads": (loads, optional),
    "time": (time, optional),
    "eigenvalues": (eigenvalues, optional),
    "buckling": (buckling, optional),
    "sensitivities": (sensitivities, optional),
    "mesh_adaptivity": (mesh_adaptivity, optional),
    "postprocessors": (named(postprocessor), optional),
    "output": (output, optional),
    "solver": (solver, optional),
}


def validate(tree: dict, directory: str | Path = ".") -> dict:
    """Validates a whole input tree and returns it with SI values and defaults, in section_order.

    directory is the folder against which relative mesh and table files resolve: the
    folder of the input file, or the working directory for the Python API.
    """
    given = mapping(tree, "")
    return table(sections)(given, "", context(given, directory, complete=True))


def validate_section(tree: dict, key: str, directory: str | Path = "."):
    """Validates one top-level section of a tree that may still be incomplete, and returns it."""
    if key not in sections:
        fail("", f"unknown section '{key}'." + suggestion(key, sections))
    if key not in tree:
        fail(key, "the section is missing from the tree.")
    check_section, _ = sections[key]
    return check_section(tree[key], key, context(tree, directory))
