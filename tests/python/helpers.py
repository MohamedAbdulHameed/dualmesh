# SPDX-License-Identifier: LGPL-2.1-or-later
"""Setups that several test files share: the unit square mesh, the lid-driven cavity, and the
Gmsh file of a mesh that no generator of the input makes."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import dualmesh
import numpy
import pytest

_root = Path(__file__).resolve().parents[2]


def unit_square(n, element_type="Quad4"):
    """The unit square with n by n elements of element_type."""
    return dualmesh.generate_rectangle_mesh(
        x_min=0.0,
        x_max=1.0,
        y_min=0.0,
        y_max=1.0,
        num_x_elements=n,
        num_y_elements=n,
        element_type=element_type,
    )


def lid_driven_cavity_conditions(problem):
    """The conditions of the lid-driven cavity on the unit square, as Dirichlet objects: the lid
    (top) moves at velocity_x = 1, and the other walls are at rest.  The walls are added last, so
    that the two top corner nodes of the node based methods belong to the walls: the lid does
    not leak."""
    problem.add_boundary_condition("Dirichlet", "top", variable="velocity_x", value=1.0)
    problem.add_boundary_condition("Dirichlet", "top", variable="velocity_y", value=0.0)
    for variable in ("velocity_x", "velocity_y"):
        problem.add_boundary_condition(
            "Dirichlet",
            ["left", "right", "bottom"],
            variable=variable,
            value=0.0,
        )


def lid_driven_cavity(method, n, element_type="Quad4", **flow):
    """The lid-driven cavity on the unit square with n by n elements of element_type, solved by
    method, with the fluid_dynamics parameters flow.  Not solved."""
    mesh = dualmesh.generate_rectangle_mesh(0, 1, 0, 1, n, n, element_type=element_type)
    problem = dualmesh.engine.Problem(mesh, method=method)
    problem.add_physics("fluid_dynamics", **flow)
    lid_driven_cavity_conditions(problem)
    return problem


def Ghia_differences(problem):
    """The largest differences of velocity_x along the vertical centreline and of velocity_y
    along the horizontal centreline of the cavity from the values of Ghia, Ghia and Shin (1982)
    at Re = 100."""
    spec = importlib.util.spec_from_file_location(
        "compare_cavity", _root / "verification" / "openfoam" / "compare_cavity.py"
    )
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    u = problem.sample(
        "velocity_x", numpy.column_stack([numpy.full_like(reference.ghia_y, 0.5), reference.ghia_y])
    )
    v = problem.sample(
        "velocity_y", numpy.column_stack([reference.ghia_x, numpy.full_like(reference.ghia_x, 0.5)])
    )
    return numpy.max(numpy.abs(u - reference.ghia_u)), numpy.max(numpy.abs(v - reference.ghia_v))


#: The cell type and the order of a generated mesh of the input, by the element of the engine.
generated_cells = {
    "Quad4": ("quadrilateral", 1),
    "Tri3": ("triangle", 1),
    "Quad9": ("quadrilateral", 2),
    "Tri6": ("triangle", 2),
}


def rectangle_mesh(size, cells, element_type="Quad4", origin=(0.0, 0.0)) -> dict:
    """The mesh section of the rectangle of size (width, height) in m from origin, with cells
    (columns, rows) generated with the shape and the order of element_type."""
    cell_type, order = generated_cells[element_type]
    return {
        "rectangle": {
            "origin": [f"{float(value)!r} m" for value in origin],
            "size": [f"{float(value)!r} m" for value in size],
            "cells": list(cells),
            "cell_type": cell_type,
            "order": order,
        }
    }


#: The Gmsh element types of the cells of the engine's meshes.
gmsh_cells = {
    "Edge2": 1,
    "Edge3": 8,
    "Tri3": 2,
    "Tri6": 9,
    "Quad4": 3,
    "Quad9": 10,
    "Tet4": 4,
    "Hex8": 5,
}
#: The Gmsh element types of the sides of a mesh by its dimension and the nodes of a side: the
#: lines of a plane or surface mesh, linear or quadratic, and the faces of a solid mesh.
gmsh_sides = {2: {2: 1, 3: 8}, 3: {3: 2, 4: 3}}


def write_gmsh(mesh, path) -> Path:
    """Writes a mesh of the engine as a Gmsh 2.2 file, for a geometry that no generated mesh of
    the input makes: an annulus, a surface in space, two blocks or named side sets of a special
    shape. The file keeps the order of the nodes, its cells in the physical groups of their
    named blocks (one group domain for a mesh without block names), and each side set as a
    physical group of its sides. A segment has no side groups: the input takes its ends, left
    and right, from its bounding box."""
    path = Path(path)
    points = numpy.zeros((mesh.num_nodes, 3))
    given = numpy.asarray(mesh.points())
    points[:, : given.shape[1]] = given
    sidesets = sorted(mesh.sideset_names()) if mesh.dimension > 1 else []
    named = mesh.block_names()
    blocks = {block: named.get(block, "domain") for block in set(mesh.block_ids())}
    tags = {block: len(sidesets) + k + 1 for k, block in enumerate(sorted(blocks))}
    names = [f'{mesh.dimension - 1} {k + 1} "{name}"' for k, name in enumerate(sidesets)]
    names += [f'{mesh.dimension} {tags[block]} "{blocks[block]}"' for block in sorted(blocks)]
    elements = []
    for k, name in enumerate(sidesets):
        for nodes in mesh.side_nodes(mesh.sideset(name)):
            elements.append((gmsh_sides[mesh.dimension][len(nodes)], k + 1, list(nodes)))
    for element_type, nodes, block in mesh.cells():
        elements.append((gmsh_cells[element_type], tags[block], list(nodes)))
    rows = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat"]
    rows += ["$PhysicalNames", str(len(names)), *names, "$EndPhysicalNames"]
    rows += ["$Nodes", str(len(points))]
    rows += [f"{i + 1} " + " ".join(repr(float(c)) for c in p) for i, p in enumerate(points)]
    rows += ["$EndNodes", "$Elements", str(len(elements))]
    rows += [
        f"{n + 1} {kind} 2 {tag} {tag} " + " ".join(str(node + 1) for node in nodes)
        for n, (kind, tag, nodes) in enumerate(elements)
    ]
    rows.append("$EndElements")
    path.write_text("\n".join(rows) + "\n")
    return path


def on_mesh(mesh, path, coordinate_system="cartesian", **sections):
    """The problem of the input on a mesh of the engine, written to the Gmsh file path
    (write_gmsh), in coordinate_system, with the other sections of the tree, such as method. The
    file keeps the order of the nodes, so a field of the results lists the nodes of mesh."""
    pytest.importorskip("meshio")
    write_gmsh(mesh, path)
    file = {"file": str(path), "length_unit": "m", "coordinate_system": coordinate_system}
    return dualmesh.Problem({"mesh": file, **sections})
