# SPDX-License-Identifier: LGPL-2.1-or-later
"""The schema of the input: it fills the defaults, converts every quantity to SI, checks the
dimension of every formula and table, and stops at a wrong key or value with the key and,
for a misspelled name, the nearest valid one."""

import copy
import re

import pytest
from dualmesh._core import InputError
from dualmesh.input import schema


def plate() -> dict:
    """A small heated plate on a generated mesh, as a raw input tree."""
    return {
        "mesh": {"rectangle": {"size": ["0.2 m", "0.1 m"], "cells": [4, 2]}},
        "physics": {"heat_conduction": {}},
        "properties": {
            "density": "7850 kg/m^3",
            "specific_heat_capacity": "490 J/(kg*K)",
            "thermal_conductivity": "45 W/(m*K)",
        },
        "initial_conditions": {"temperature": "293 K"},
        "boundary_conditions": {
            "left": {"temperature": "573 K"},
            "right": {
                "convection": {
                    "heat_transfer_coefficient": "25 W/(m^2*K)",
                    "ambient_temperature": "293 K",
                }
            },
        },
        "time": {"end_time": "600 s", "time_step": "1 s"},
    }


deleted = object()


def changed(tree: dict, path: tuple, value) -> dict:
    """A copy of tree with the value at path replaced, or removed when value is deleted."""
    result = copy.deepcopy(tree)
    node = result
    for key in path[:-1]:
        node = node.setdefault(key, {})
    if value is deleted:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return result


def raises_naming(*parts: str):
    """Expects InputError with a message that holds every part."""
    return pytest.raises(
        InputError, match="(?s)" + "".join(f"(?=.*{re.escape(part)})" for part in parts)
    )


def property_of(value, name="thermal_conductivity"):
    return schema.validate(changed(plate(), ("properties", name), value))["properties"][name]


def test_the_defaults_are_filled_and_the_quantities_converted_to_SI():
    validated = schema.validate(plate())
    assert "method" not in validated
    assert validated["mesh"] == {
        "rectangle": {
            "size": [0.2, 0.1],
            "cells": [4, 2],
            "cell_type": "quadrilateral",
            "origin": [0.0, 0.0],
            "grading": [1.0, 1.0],
            "order": 1,
        },
        "coordinate_system": "cartesian",
    }
    # The step control is the engine's choice when the input leaves it out.
    assert "step_control" not in validated["time"]
    assert validated["boundary_conditions"]["right"]["convection"] == {
        "heat_transfer_coefficient": 25.0,
        "ambient_temperature": 293.0,
    }
    assert property_of("4.5 kW/(m*K)")["value"] == pytest.approx(4500.0)


def test_a_mesh_file_states_the_unit_of_its_coordinates(tmp_path):
    tree = changed(plate(), ("mesh",), {"file": "meshes/rod.msh", "length_unit": "mm"})
    assert schema.validate(tree, tmp_path)["mesh"] == {
        "file": str(tmp_path / "meshes" / "rod.msh"),
        "length_unit": pytest.approx(1.0e-3),
        "coordinate_system": "cartesian",
    }
    with raises_naming("mesh", "length_unit"):
        schema.validate(changed(plate(), ("mesh",), {"file": "rod.msh"}), tmp_path)
    with raises_naming("mesh.length_unit", "a unit of length"):
        schema.validate(
            changed(plate(), ("mesh",), {"file": "rod.msh", "length_unit": "s"}), tmp_path
        )
    with raises_naming("mesh.length_unit", "takes no length_unit"):
        schema.validate(changed(plate(), ("mesh", "length_unit"), "mm"))


@pytest.mark.parametrize(
    "mesh, message",
    [
        ({}, "expects exactly one of 'segment', 'rectangle', 'box', 'file'"),
        (
            {"rectangle": {"size": ["0.2 m"], "cells": [4, 2]}},
            "mesh.rectangle.size: expects a list of 2 entries",
        ),
        ({"rectangle": {"size": ["0.2 m", "0 m"], "cells": [4, 2]}}, "expects a positive value"),
        (
            {"segment": {"length": "1 m", "cells": 4}, "coordinate_system": "axisymmetric"},
            "a segment has space dimension 1",
        ),
        (
            {"rectangle": {"size": ["0.2 m", "0.1 m"], "cells": [4, 2], "order": 3}},
            "mesh.rectangle.order: expects an integer from 1 to 2",
        ),
        (
            {"box": {"size": ["1 m"] * 3, "cells": [1] * 3, "order": "quadratic"}},
            "mesh.box.order: expects an integer",
        ),
    ],
)
def test_a_bad_mesh_is_refused_with_its_key(mesh, message):
    with raises_naming(message):
        schema.validate(changed(plate(), ("mesh",), mesh))


@pytest.mark.parametrize(
    "path, value",
    [
        (("properties", "density"), 7850),
        (("initial_conditions", "temperature"), 293),
        (("time", "end_time"), 600),
    ],
)
def test_a_value_without_a_unit_is_the_value_in_SI_units(path, value):
    """A bare number is an SI value, as a number in the Python interface is."""
    schema.validate(changed(plate(), path, value))


@pytest.mark.parametrize(
    "path, value, message",
    [
        (("properties", "density"), "7850 kg/m^2", "kg/m^3"),
        (
            ("boundary_conditions", "right", "convection", "heat_transfer_coefficient"),
            "25 W/m^2",
            "W/(m^2*K)",
        ),
    ],
)
def test_a_value_of_the_wrong_dimension_is_refused_with_its_key(path, value, message):
    with raises_naming(".".join(path), message):
        schema.validate(changed(plate(), path, value))


@pytest.mark.parametrize(
    "value, message",
    [
        ("[45 W/(m*K)]*temperature", "the formula gives the unit"),
        ("2 * densty", "unknown name 'densty'"),
        ("[45 W/(m*K)]*(1 - temperature/[2000 K]", "expected ')'"),
    ],
)
def test_a_bad_formula_is_refused_with_its_key(value, message):
    with raises_naming("properties.thermal_conductivity", message):
        property_of(value)


def test_an_inline_table_sorts_its_rows_and_converts_to_SI():
    value = {
        "table": {
            "temperature": {"unit": "K", "values": [900, 300, 600]},
            "thermal_conductivity": {"unit": "mW/(m*K)", "values": [3600, 7600, 5000]},
        }
    }
    table = property_of(value)["value"]["table"]
    assert table["inputs"] == [{"name": "temperature", "values": [300.0, 600.0, 900.0]}]
    assert table["values"] == pytest.approx([7.6, 5.0, 3.6])


steady_adaptivity = {
    "field": "temperature",
    "refine_fraction": 0.5,
    "coarsen_fraction": 0.0,
    "maximum_refinement_level": 2,
}


@pytest.mark.parametrize(
    "path, value, key, message",
    [
        (
            ("properties", "thermal_conductivity"),
            {
                "table": {
                    "temperature": {"unit": "K", "values": [300, 600]},
                    "time": {"unit": "s", "values": [0, 1]},
                    "thermal_conductivity": {"unit": "W/(m*K)", "values": [7.6, 5.0]},
                }
            },
            "properties.thermal_conductivity.table",
            "one column besides 'thermal_conductivity'",
        ),
        (
            ("boundary_conditions", "left", "temperature"),
            {
                "table": {
                    "time": {"unit": "s", "values": [0, 1]},
                    "temperature": {"unit": "K", "values": [300, 400]},
                }
            },
            "boundary_conditions.left.temperature",
            "takes no table",
        ),
        (
            ("postprocessors", "peak"),
            {"maximum": "temperature", "point": ["0 m", "0 m"]},
            "postprocessors.peak.point",
            "a maximum takes the whole domain, a block or a boundary, so it takes no point",
        ),
        (
            ("physics", "heat_conduction"),
            {"method": "FEM"},
            "physics.heat_conduction",
            "unknown key 'method'",
        ),
        (
            ("physics", "solid_mechanics"),
            {"formulation": "plane_strain", "strain_energy": "neo-Hookean"},
            "physics.solid_mechanics.strain_energy",
            "with kinematics small takes no strain_energy",
        ),
    ],
)
def test_an_input_that_the_engine_does_not_run_is_refused_at_its_key(path, value, key, message):
    tree = changed(changed(plate(), ("method",), "DMCDM"), path, value)
    with raises_naming(key, message):
        schema.validate(tree)


def test_mesh_adaptivity_takes_a_step_interval_in_a_transient_run_only():
    steady = changed(changed(plate(), ("time",), deleted), ("mesh_adaptivity",), steady_adaptivity)
    assert "step_interval" not in schema.validate(steady)["mesh_adaptivity"]
    with raises_naming("mesh_adaptivity.step_interval", "takes no step_interval"):
        schema.validate(changed(steady, ("mesh_adaptivity", "step_interval"), 2))
    transient = changed(plate(), ("mesh_adaptivity",), steady_adaptivity)
    with raises_naming("mesh_adaptivity", "the key 'step_interval' is missing"):
        schema.validate(transient)
    with raises_naming("mesh_adaptivity", "unknown key 'indicator'"):
        schema.validate(changed(steady, ("mesh_adaptivity", "indicator"), "gradient_recovery"))


def test_the_output_takes_a_step_interval_in_a_transient_run_only():
    """The step interval counts accepted steps: a transient run writes every step without one, and a
    steady run, which writes once, refuses one."""
    files = {"file": "plate", "fields": ["temperature"]}
    transient = changed(plate(), ("output",), files)
    assert schema.validate(transient)["output"]["step_interval"] == 1
    assert (
        schema.validate(changed(transient, ("output", "step_interval"), 5))["output"][
            "step_interval"
        ]
        == 5
    )
    steady = changed(transient, ("time",), deleted)
    assert "step_interval" not in schema.validate(steady)["output"]
    with raises_naming("output.step_interval", "takes no step_interval"):
        schema.validate(changed(steady, ("output", "step_interval"), 1))


def test_a_property_per_block_names_the_blocks_of_the_mesh():
    assert property_of({"domain": "45 W/(m*K)"}) == {
        "unit": "W/(m*K)",
        "value": None,
        "blocks": {"domain": 45.0},
    }
    with raises_naming("properties.thermal_conductivity", "unknown block 'domian'", "'domain'"):
        property_of({"domian": "45 W/(m*K)"})


def test_a_physics_takes_its_options_with_their_values():
    tree = changed(
        plate(),
        ("physics", "solid_mechanics"),
        {"formulation": "plane_stress", "kinematics": "finite"},
    )
    assert schema.validate(tree)["physics"]["solid_mechanics"] == {
        "formulation": "plane_stress",
        "kinematics": "finite",
        "strain_energy": "neo-Hookean",
        "inertia": "included",
    }
    with raises_naming("physics.solid_mechanics.kinematics", "'finite'"):
        schema.validate(changed(plate(), ("physics", "solid_mechanics"), {"kinematics": "finit"}))
    with raises_naming("physics.heat_conduction", "unknown key 'thickness'"):
        schema.validate(changed(plate(), ("physics", "heat_conduction"), {"thickness": "5 mm"}))
    with raises_naming("physics", "unknown physics 'heat_conductio'", "'heat_conduction'"):
        schema.validate(changed(plate(), ("physics",), {"heat_conductio": {}}))


@pytest.mark.parametrize(
    "step_control, expected",
    [
        ({"by": "iterations"}, {"by": "iterations"}),
        ({"by": "error", "error_tolerance": 1e-4}, {"by": "error", "error_tolerance": 1e-4}),
        ({"by": "fixed"}, {"by": "fixed"}),
    ],
)
def test_each_step_control_takes_its_own_setting(step_control, expected):
    validated = schema.validate(changed(plate(), ("time", "step_control"), step_control))
    assert validated["time"]["step_control"] == expected
    # The plate has no flow advanced by the projection, whose velocity the Courant number measures.
    with raises_naming("time.step_control.by", "needs fluid_dynamics with time_integration"):
        schema.validate(changed(plate(), ("time", "step_control"), {"by": "Courant"}))
    with raises_naming("time.step_control", "unknown key 'error_tolerance'"):
        schema.validate(
            changed(
                plate(), ("time", "step_control"), {"by": "iterations", "error_tolerance": 1e-3}
            )
        )


@pytest.mark.parametrize(
    "definition, message",
    [
        ({"average": "temperature", "maximum": "temperature"}, "expects exactly one reduction"),
        ({"value": "temperature", "point": ["0.2 m"]}, "expects a list of 2 entries"),
        ({"flow": "heat_flux", "boundary": "rigth"}, "'right'"),
        ({"flow": "heat_flux", "boundary": ["left", "rigth"]}, "boundary[1]: unknown value"),
        ({"flow": "heat_flux", "boundary": ["left", "left"]}, "'left' appears twice"),
        ({"flow": "heat_flux", "boundary": []}, "got an empty list"),
        ({"value": "temperature", "boundary": "left"}, "a value takes a point or the points"),
        ({"maximum": "temperature", "block": "fuel"}, "block: unknown value 'fuel'"),
        ({"value": "temperature"}, "a value needs its place, a point or the points of a line"),
        ({"flow": "heat_flux", "block": "domain"}, "a flow takes a boundary, so it takes no block"),
        ({"integral": "grad(temperature)", "boundary": "left"}, "the integrand is a scalar"),
        ({"integral": "temperature", "boundary": "left", "block": "domain"}, "takes one place"),
        ({"integral": "temperature", "boundary": "left", "point": ["0 m"]}, "takes no point"),
        (
            {"integral": "[1 K/m]*cell_size", "boundary": "left"},
            "of the fields, their components, the position and the time",
        ),
        ({"integral": "[1 kg]*temprature", "boundary": "left"}, "temprature"),
    ],
)
def test_a_bad_postprocessor_is_refused_with_its_key(definition, message):
    with raises_naming("postprocessors.probe", message):
        schema.validate(changed(plate(), ("postprocessors", "probe"), definition))


@pytest.mark.parametrize(
    "integrand, expected",
    [(1, 1.0), ("1", "1"), ("2 W/m^2", "[2 W/m^2]"), ("[2 W/(m^2*K)]*temperature", None)],
)
def test_an_integral_over_a_boundary_takes_a_number_or_a_formula(integrand, expected):
    """The area of a boundary is the integral of 1, a quantity is a constant formula, and a
    formula reads the fields; the boundary is one name or a list of names."""
    definition = {"integral": integrand, "boundary": ["left", "top"]}
    validated = schema.validate(changed(plate(), ("postprocessors", "probe"), definition))
    result = validated["postprocessors"]["probe"]
    assert result["boundary"] == ["left", "top"]
    assert result["integral"] == (integrand if expected is None else expected)


def test_a_value_at_a_point_takes_a_name_of_its_own_and_the_values_of_fields():
    """A boundary_conditions entry with a point holds the values of fields at that point."""
    tree = changed(
        plate(),
        ("boundary_conditions", "reference"),
        {"point": ["0.1 m", "0 m"], "temperature": "300 K"},
    )
    validated = schema.validate(tree)["boundary_conditions"]["reference"]
    assert validated == {"point": [0.1, 0.0], "temperature": 300.0}
    refused = [
        ("left", {"point": ["0 m", "0 m"], "temperature": "300 K"}, "'left' is a boundary"),
        ("reference", {"point": ["0 m"], "temperature": "300 K"}, "point: expects a list of 2"),
        ("reference", {"point": ["0 m", "0 m"]}, "needs the value of a field there"),
        (
            "reference",
            {"point": ["0 m", "0 m"], "heat_flux": "1 W/m^2"},
            "reference.heat_flux: a point holds the value of a field",
        ),
        ("reference", {"point": ["0 m", "0 m"], "temperature": "3 m"}, "reference.temperature"),
    ]
    for name, entry, message in refused:
        with raises_naming(f"boundary_conditions.{name}", message):
            schema.validate(changed(plate(), ("boundary_conditions", name), entry))


def test_the_solver_takes_PETSc_options_without_their_dash():
    solver = {
        "relative_tolerance": "1e-8",
        "PETSc_options": {"ksp_type": "gmres", "snes_monitor": True},
    }
    # The validated solver section holds the keywords of the engine's solve, and a true option
    # is a flag without a value, as in the Python interface.
    assert schema.validate(changed(plate(), ("solver",), solver))["solver"] == {
        "relative_tolerance": 1.0e-8,
        "PETSc_options": {"ksp_type": "gmres", "snes_monitor": True},
    }
    with raises_naming("solver", "without the leading dash"):
        schema.validate(changed(plate(), ("solver",), {"PETSc_options": {"-ksp_type": "gmres"}}))


@pytest.mark.parametrize(
    "path, wrong, right",
    [
        (("boundary_conditions",), "boundary_condition", "boundary_conditions"),
        (("properties", "thermal_conductivity"), "thermal_conductivty", "thermal_conductivity"),
        (("time", "end_time"), "end_tme", "end_time"),
        (("boundary_conditions", "right"), "rigth", "right"),
    ],
)
def test_a_misspelled_key_names_the_nearest_valid_key(path, wrong, right):
    tree = copy.deepcopy(plate())
    node = tree
    for key in path[:-1]:
        node = node[key]
    node[wrong] = node.pop(path[-1])
    with raises_naming(wrong, right):
        schema.validate(tree)


@pytest.mark.parametrize(
    "flow",
    [
        {},
        {"formulation": "equal_order"},
        {"formulation": "penalty", "penalty_parameter": "1e8 Pa*s"},
    ],
)
def test_the_tree_takes_the_method_that_the_engine_takes(flow):
    """A problem without a method takes one from its flow, and the schema, which checks the options
    that the method decides, takes the same method as the engine that solves it, whether the flow
    gives its formulation or leaves it to its default."""
    from dualmesh.input.build import build_problem

    tree = {
        "mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [2, 2]}},
        "physics": {"fluid_dynamics": flow, "heat_conduction": {}},
        "properties": {
            "density": "1 kg/m^3",
            "dynamic_viscosity": "1 Pa*s",
            "thermal_conductivity": "1 W/(m*K)",
            "specific_heat_capacity": "1 J/(kg*K)",
        },
    }
    validated = schema.validate(tree)
    engine, _, _ = build_problem(validated)
    assert schema.tree_method(schema.context(tree, ".")) == engine.method


def test_a_property_of_your_own_declares_the_SI_unit_of_its_dimension():
    """A bare number is an SI value, in a value as in a formula, so a property outside the
    vocabulary declares an SI unit. A unit with another factor would make the value 1 and the
    formula "1*1" differ by that factor."""
    tree = plate()
    tree["properties"]["trap_density"] = {"unit": "mol/m^3", "value": 10}
    assert schema.validate(tree)["properties"]["trap_density"]["value"] == 10.0
    tree["properties"]["trap_density"] = {"unit": "mol/cm^3", "value": 10}
    with raises_naming("properties.trap_density.unit", "the SI unit of its dimension, mol/m^3"):
        schema.validate(tree)


@pytest.mark.parametrize(
    "key, entry, where, message",
    [
        (
            "convektion",
            {"heat_transfer_coefficient": 25, "ambient_temperature": 293},
            "boundary_conditions.top.convektion",
            "Did you mean 'convection'?",
        ),
        (
            "radiation",
            {"heat_transfer_coefficient": 25, "ambient_temperature": 293},
            "boundary_conditions.top.radiation.heat_transfer_coefficient",
            "radiation takes emissivity and ambient_temperature",
        ),
        (
            "convection",
            {"heat_transfer_coefficient": 25},
            "boundary_conditions.top.convection",
            "convection needs ambient_temperature",
        ),
        ("convection", 25, "boundary_conditions.top.convection", "takes a mapping"),
    ],
)
def test_a_condition_of_several_constants_is_checked_at_its_key(key, entry, where, message):
    """convection and radiation take their own constants, and a misspelled condition of several
    constants is answered with the closest name, where the input gives it."""
    tree = plate()
    tree["boundary_conditions"]["top"] = {key: entry}
    with raises_naming(where, message):
        schema.validate(tree)


def test_the_names_of_the_tree_are_those_of_the_vocabulary():
    """The kinds of the interfaces and the conditions of several constants are tables of the
    schema that carry their data, and their names are the choices of the vocabulary."""
    from dualmesh.units import option_choices

    assert tuple(schema.interface_physics) == option_choices("interface")
    assert tuple(schema.condition_blocks) == option_choices("condition_block")
    assert schema.reductions == option_choices("reduction")
    assert schema.mesh_forms == option_choices("mesh_form")
