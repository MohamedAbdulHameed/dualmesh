# SPDX-License-Identifier: LGPL-2.1-or-later
"""dualmesh: a multiphysics framework for heat transfer, solid mechanics and
fluid dynamics.

A problem is any number of fields, each governed by a conservation law in the
canonical form

    -div F(u, grad u, x, t) + S(u, grad u, x, t) = 0,

where ``F`` is the flux and ``S`` the source of each equation and ``u`` stands
for all the fields, so that the equations may be coupled.  All the fields are
solved together by Newton's method with an exact Jacobian from automatic
differentiation.  The same problem definition is discretized with the
Galerkin finite element method (``method="FEM"``) for solids, or the dual mesh
control domain method of J. N. Reddy (``"DMCDM"``) for fluids, which enforces
the balance law over node-centred control domains of a dual mesh.

The input of a problem is a tree of sections: the mesh, the physics, the
properties, the conditions and the outputs.  :class:`Problem` takes the tree as a dict,
reads it from a YAML or TOML file, or builds it call by call, one call per
section.  A cooling fin 50 mm long, held at 593 K at its root, loses heat along
its length to air at 293 K and by convection at its tip::

    import dualmesh

    fin = dualmesh.Problem({"mesh": {"segment": {"length": "50 mm", "cells": 5}}})
    fin.physics("heat_conduction")
    fin.properties(
        thermal_conductivity="200 W/(m*K)",
        volumetric_heat_source="-[400 1/m^2]*[200 W/(m*K)]*(temperature - [293 K])",
    )
    fin.boundary_conditions("left", temperature="593 K")
    fin.boundary_conditions(
        "right",
        convection={"heat_transfer_coefficient": "400 W/(m^2*K)", "ambient_temperature": "293 K"},
    )
    solution = fin.solve()
    print(solution.field("temperature"))

The input lowers onto :class:`dualmesh.engine.Problem`, the developer layer of
variables, kernels, boundary conditions and properties.
"""

from __future__ import annotations

from . import _core as _core  # the compiled extension module
from . import adaptivity, engine, fgm, mms, parallel, parameters, physics
from ._core import (
    ADReal,
    InputError,
    InputParameters,
    IntegratedBC,
    Kernel,
    Mesh,
    NodalBC,
    QpContext,
    SettableFunction,
    describe_object,
    object_category,
    object_module,
    registered_types,
)
from .ad import abs, cos, exp, log, sin, sqrt, tanh
from .adaptivity import (
    AdaptivityResult,
    TransientAdaptivityResult,
    mark_by_error_fraction,
    mark_by_fraction,
    mark_by_threshold,
    refine_marked,
    solve_transient_with_adaptive_refinement,
    solve_with_adaptive_refinement,
)
from .case import Problem, table
from .expressions import Expression, ParsedFunction, parsed_function
from .meshing import (
    generate_annulus_mesh,
    generate_box_mesh,
    generate_line_mesh,
    generate_rectangle_mesh,
    graded_coordinates,
    mesh_from_arrays,
    read_mesh,
    sideset_summary,
    write_mesh,
    write_sidesets,
)
from .objects import (
    PythonBoundaryCondition,
    PythonKernel,
    PythonNodalBoundaryCondition,
    PythonProperty,
)
from .output import Output
from .parallel import (
    have_gslib,
    is_root,
    num_ranks,
    partition_mesh,
    petsc_version,
)
from .solution import results, solve_statistics
from .surfaces import (
    generate_cylinder_surface_mesh,
    generate_spherical_shell_mesh,
    generate_surface_mesh,
)
from .tables import Table

__version__ = "0.2.0"

__all__ = [
    "InputError",
    "Problem",
    "results",
    "solve_statistics",
    "table",
    "SettableFunction",
    "ADReal",
    "InputParameters",
    "IntegratedBC",
    "Kernel",
    "Mesh",
    "NodalBC",
    "Output",
    "Expression",
    "ParsedFunction",
    "PythonBoundaryCondition",
    "PythonKernel",
    "PythonProperty",
    "PythonNodalBoundaryCondition",
    "QpContext",
    "Table",
    "AdaptivityResult",
    "TransientAdaptivityResult",
    "abs",
    "adaptivity",
    "cos",
    "describe_object",
    "engine",
    "exp",
    "fgm",
    "generate_annulus_mesh",
    "generate_cylinder_surface_mesh",
    "generate_spherical_shell_mesh",
    "generate_surface_mesh",
    "generate_box_mesh",
    "generate_line_mesh",
    "generate_rectangle_mesh",
    "have_gslib",
    "petsc_version",
    "is_root",
    "graded_coordinates",
    "log",
    "mark_by_error_fraction",
    "mark_by_fraction",
    "mark_by_threshold",
    "mesh_from_arrays",
    "mms",
    "num_ranks",
    "object_category",
    "object_module",
    "parallel",
    "parsed_function",
    "partition_mesh",
    "physics",
    "read_mesh",
    "refine_marked",
    "solve_transient_with_adaptive_refinement",
    "solve_with_adaptive_refinement",
    "registered_types",
    "sin",
    "sqrt",
    "tanh",
    "sideset_summary",
    "write_mesh",
    "write_sidesets",
]


def describe(object_type: str) -> str:
    """Return the documentation and parameter list of a registered object,
    physics or coupling."""
    if physics.is_registered(object_type):
        return physics.describe(object_type)
    if object_type not in registered_types():
        names = set(registered_types()) | set(physics.registered())
        raise ValueError(
            f"Unknown type '{object_type}'."
            + parameters.suggestion(object_type, names, listing=False)
            + " 'dualmesh list' prints every type."
        )
    return f"{object_type} ({object_category(object_type)}, module {object_module(object_type)})\n{describe_object(object_type)}"


def list_objects(category: str | None = None, module: str | None = None) -> list[str]:
    """List the registered types, optionally filtered by category
    (``physics``, ``coupling``, ``kernel``, ``boundary_condition``,
    ``nodal_boundary_condition``, ``nodal_load``, ``property`` or ``constraint``) or by
    module."""
    categories = {object_category(name) for name in registered_types()} | {"physics", "coupling"}
    if category is not None and category not in categories:
        raise ValueError(
            f"Unknown category '{category}'. Use one of: {', '.join(sorted(categories))}."
        )
    out = []
    for name in physics.registered():
        cls = physics._REGISTRY[name]
        if (category is None or cls.category == category) and (
            module is None or cls.module == module
        ):
            out.append(name)
    for name in registered_types():
        if category is not None and object_category(name) != category:
            continue
        if module is not None and object_module(name) != module:
            continue
        out.append(name)
    return out
