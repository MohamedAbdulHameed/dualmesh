# SPDX-License-Identifier: LGPL-2.1-or-later
"""Consistency of a mesh through promotion, refinement and reading: node sets
keep to their geometry, side sets cover the right faces, and malformed
options are refused where they are given."""

import dualmesh
import numpy
import pytest
from dualmesh._core import InputError


def wall_square():
    # Two triangles whose shared diagonal joins (0, 0) and (1, 1); the node
    # set "wall" holds three boundary corners, so the diagonal is a chord
    # between two of its members.
    mesh = dualmesh.mesh_from_arrays(
        [[0, 0], [1, 0], [1, 1], [0, 1]], [[0, 1, 2], [0, 2, 3]], element_type="Tri3"
    )
    mesh.add_nodeset("wall", [0, 2, 3])
    return mesh


def wall_points(mesh):
    P = numpy.asarray(mesh.points())[:, :2]
    return sorted(tuple(numpy.round(p, 6)) for p in P[mesh.boundary_nodes("wall")])


@pytest.mark.parametrize(
    "grow",
    [
        lambda m: m.second_order(),
        lambda m: m.refined(),
        lambda m: dualmesh.refine_marked(m, [1, 1])[0],
    ],
)
def test_a_boundary_node_set_does_not_take_the_midpoint_of_a_chord(grow):
    # The wall is the two edges x = 0 and y = 1: after any refinement or
    # promotion the set holds exactly the nodes on them, and not the
    # midpoint of the diagonal.
    grown = grow(wall_square())
    P = numpy.asarray(grown.points())[:, :2]
    on_wall = sorted(tuple(numpy.round(p, 6)) for p in P if p[0] == 0.0 or p[1] == 1.0)
    assert wall_points(grown) == on_wall


def test_a_side_set_with_a_face_off_the_boundary_is_not_added():
    mesh = dualmesh.generate_rectangle_mesh(x_min=0, x_max=1, y_min=0, y_max=1, num_elements=[2, 2])
    with pytest.raises(InputError, match="1 of 2 faces"):
        mesh.add_sideset_from_faces("wall", [[0, 1], [0, 8]])
    assert "wall" not in mesh.sideset_names()


def test_a_problem_refuses_an_inverted_element():
    """A mesh whose winding is reversed is not integrated with a positive
    measure: initialize() names the element and asks for fix_orientation().
    The generators and read_mesh fix the orientation themselves, so this is
    reached only by a mesh built node by node."""
    mesh = dualmesh.Mesh(2)
    for node in [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]:
        mesh.add_node(list(node))
    mesh.add_element("Quad4", [0, 3, 2, 1])  # Clockwise: det J < 0
    problem = dualmesh.engine.Problem(mesh, method="fem")
    problem.add_variable("temperature")
    problem.add_kernel("diffusion", variable="temperature", diffusivity=1.0)
    with pytest.raises(ValueError, match="Element 0 of block 0 .* is inverted"):
        problem.initialize()


def test_a_problem_names_a_degenerate_element():
    # The third node of the second triangle lies on the line through the first two.
    mesh = dualmesh.Mesh(2)
    for node in [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (2.0, 0.0, 0.0)]:
        mesh.add_node(list(node))
    mesh.add_element("Tri3", [0, 1, 2])
    mesh.add_element("Tri3", [0, 1, 3])
    problem = dualmesh.engine.Problem(mesh, method="fem")
    problem.add_variable("temperature")
    problem.add_kernel("diffusion", variable="temperature", diffusivity=1.0)
    with pytest.raises(ValueError, match="Element 1 of block 0 is degenerate"):
        problem.initialize()


def test_the_bounds_of_an_axis_are_a_pair_or_a_minimum_and_a_maximum():
    pair = dualmesh.generate_box_mesh(x=[0, 1], y=[0, 2], z=[-1, 1], num_elements=[2, 2, 2])
    named = dualmesh.generate_box_mesh(
        x_min=0, x_max=1, y_min=0, y_max=2, z_min=-1, z_max=1, num_elements=[2, 2, 2]
    )
    assert numpy.array_equal(numpy.asarray(pair.points()), numpy.asarray(named.points()))
    with pytest.raises(ValueError, match="not both"):
        dualmesh.generate_rectangle_mesh(x=[0, 1], x_min=0, y=[0, 1], num_elements=[2, 2])
    with pytest.raises(ValueError, match="with x_max > x_min"):
        dualmesh.generate_rectangle_mesh(x=[1, 0], y=[0, 1], num_elements=[2, 2])
    with pytest.raises(ValueError, match="the coordinates hold the bounds"):
        dualmesh.generate_rectangle_mesh(
            x_coordinates=[0, 1], x_min=0, x_max=1, y=[0, 1], num_y_elements=2
        )


def mesh_record(mesh) -> dict:
    """What a mesh holds: its nodes, its cells with their blocks, the names of its blocks, its
    side sets as their sides, and the nodes that each boundary name selects, a side set or a node
    set (read_mesh keeps the nodes of a side set as a node set of its name too)."""
    return {
        "dimensions": (mesh.dimension, mesh.space_dimension),
        "points": numpy.asarray(mesh.points()).round(12).tolist(),
        "cells": sorted((t, tuple(c), b) for t, c, b in mesh.cells()),
        "block_names": dict(mesh.block_names()),
        "sidesets": {
            name: sorted(tuple(sorted(side)) for side in mesh.side_nodes(mesh.sideset(name)))
            for name in mesh.sideset_names()
        },
        "boundary_nodes": {
            name: sorted(mesh.boundary_nodes(name))
            for name in {*mesh.sideset_names(), *mesh.nodeset_names()}
        },
    }


@pytest.mark.parametrize(
    "build",
    [
        lambda: dualmesh.generate_line_mesh(0.0, 2.0, 4),
        lambda: dualmesh.generate_rectangle_mesh(0.0, 2.0, 0.0, 1.0, 4, 2),
        lambda: dualmesh.generate_rectangle_mesh(0.0, 1.0, 0.0, 1.0, 2, 2, element_type="Tri6"),
        lambda: dualmesh.generate_box_mesh(0, 1, 0, 1, 0, 1, 2, 2, 2, element_type="Hex8"),
    ],
    ids=["line", "rectangle", "quadratic triangles", "box"],
)
def test_a_mesh_goes_through_its_file_whole(tmp_path, build):
    """write_mesh and read_mesh give back the mesh: its nodes, its cells, its blocks with their
    names, its side sets and their node sets."""
    mesh = build()
    blocks = [block for _, _, block in mesh.cells()]
    mesh.set_block_name(blocks[0], "core")
    path = str(tmp_path / "mesh.msh")
    dualmesh.write_mesh(mesh, path)
    again = dualmesh.read_mesh(path)
    assert mesh_record(again) == mesh_record(mesh)


def test_a_mesh_file_that_would_lose_part_of_the_mesh_is_refused(tmp_path):
    """A format that loses the names of the groups, a node set that a mesh file cannot hold, a
    flat shell, which would read back as a plane mesh, a mesh without side sets, which would read
    back with those of its bounding box, and a block and a side set of one name are refused, since
    the file would not give the mesh back."""
    mesh = dualmesh.generate_rectangle_mesh(0.0, 1.0, 0.0, 1.0, 2, 2)
    with pytest.raises(InputError, match=r"'left' names a block and a side set"):
        named = dualmesh.generate_rectangle_mesh(0.0, 1.0, 0.0, 1.0, 2, 2)
        named.set_block_name(0, "left")
        dualmesh.write_mesh(named, str(tmp_path / "named.msh"))
    flat = dualmesh.mesh_from_arrays(
        numpy.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]),
        [("Quad4", numpy.array([[0, 1, 2, 3]]))],
        dimension=3,
    )
    with pytest.raises(InputError, match=r"lies in 3 dimensions and its coordinates span fewer"):
        dualmesh.write_mesh(flat, str(tmp_path / "flat.msh"))
    bare = dualmesh.mesh_from_arrays(
        numpy.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        [("Quad4", numpy.array([[0, 1, 2, 3]]))],
    )
    with pytest.raises(InputError, match=r"has no side sets"):
        dualmesh.write_mesh(bare, str(tmp_path / "bare.msh"))
    for name, file_format in (("mesh.vtu", None), ("mesh.stl", None), ("mesh.vtu", "gmsh")):
        with pytest.raises(InputError, match=r"would lose the names of the blocks"):
            dualmesh.write_mesh(mesh, str(tmp_path / name), file_format=file_format)
    mesh.add_nodeset("corner", [0])
    with pytest.raises(InputError, match=r"node set 'corner' is not the nodes of a side set"):
        dualmesh.write_mesh(mesh, str(tmp_path / "mesh.msh"))
