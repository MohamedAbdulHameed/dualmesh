# SPDX-License-Identifier: LGPL-2.1-or-later
"""Mesh generation and mesh file input/output.

Two ways of getting a mesh:

* **generate** one with the built-in generators (line, rectangle, box,
  annulus), including graded (non-uniform) spacing;
* **read** one written by another tool.  Reading and writing go through
  `meshio <https://github.com/nschloe/meshio>`_, so Gmsh (``.msh``),
  Exodus II (``.e``, ``.exo``), VTK/VTU, Abaqus (``.inp``), MED, and the
  other formats meshio supports are all available.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy

from . import _core
from ._core import InputError

Mesh = _core.Mesh

#: meshio cell names accepted by dualmesh, mapped to dualmesh element types.
#: dualmesh numbers every element as VTK does, which is also meshio's
#: convention, so no reordering is needed in either direction.
_MESHIO_TO_DUALMESH = {
    "line": "Edge2",
    "triangle": "Tri3",
    "quad": "Quad4",
    "tetra": "Tet4",
    "hexahedron": "Hex8",
    "wedge": "Wedge6",
    "pyramid": "Pyramid5",
    "line3": "Edge3",
    "triangle6": "Tri6",
    "quad8": "Quad8",
    "quad9": "Quad9",
    "tetra10": "Tet10",
    "hexahedron20": "Hex20",
    "hexahedron27": "Hex27",
}
_DUALMESH_TO_MESHIO = {v: k for k, v in _MESHIO_TO_DUALMESH.items()}


def _promote(mesh: Mesh, element_type: str) -> Mesh:
    """Promote a linear mesh to second order when a quadratic element type was asked for."""
    if not _core.element_is_quadratic(element_type):
        return mesh
    return mesh.second_order(serendipity=_core.element_is_serendipity(element_type))


def graded_coordinates(
    start: float, end: float, num_elements: int, bias: float = 1.0
) -> list[float]:
    """Node coordinates from ``start`` to ``end`` with a geometric grading.

    ``bias`` is the ratio between the lengths of successive elements: 1.0 gives
    a uniform mesh, values larger than one make the elements grow towards
    ``end``, values smaller than one refine towards ``end``.
    """
    if num_elements < 1:
        raise ValueError("num_elements must be at least 1")
    if bias <= 0:
        raise ValueError("bias must be positive")
    if bias == 1.0:
        return list(numpy.linspace(start, end, num_elements + 1))
    sizes = numpy.array([bias**i for i in range(num_elements)], dtype=float)
    sizes *= (end - start) / sizes.sum()
    return [start] + list(start + numpy.cumsum(sizes))


def coordinates_from_spacings(start: float, spacings: Sequence[float]) -> list[float]:
    """Node coordinates built by accumulating the given element sizes."""
    return [start] + list(start + numpy.cumsum(numpy.asarray(spacings, dtype=float)))


def _axis_coordinates(
    coordinates: Sequence[float] | None,
    minimum: float | None,
    maximum: float | None,
    num_elements: int | None,
    bias: float,
    name: str,
) -> list[float]:
    if coordinates is not None:
        if minimum is not None or maximum is not None:
            raise ValueError(
                f"Give {name}_coordinates or the bounds of {name}, not both: the coordinates hold the bounds."
            )
        if num_elements is not None or bias != 1.0:
            raise ValueError(
                f"Give {name}_coordinates or the element count and bias of {name}, not both: the coordinates hold the elements."
            )
        return [float(c) for c in coordinates]
    if minimum is None or maximum is None or num_elements is None:
        raise ValueError(
            f"Give either {name}_coordinates or ({name}_min, {name}_max, num_{name}_elements)."
        )
    return graded_coordinates(minimum, maximum, num_elements, bias)


def _bounds(pair, minimum, maximum, name: str, where: str) -> tuple:
    """The bounds of an axis from ``x=[x_min, x_max]`` or from ``x_min`` and ``x_max``; giving
    both is refused."""
    if pair is None:
        return minimum, maximum
    if minimum is not None or maximum is not None:
        raise ValueError(
            f"{where}: give {name}=[{name}_min, {name}_max] or {name}_min and {name}_max, not both."
        )
    values = [float(v) for v in pair]
    if len(values) != 2 or not values[1] > values[0]:
        raise ValueError(
            f"{where}: {name} is the pair [{name}_min, {name}_max] with {name}_max > {name}_min, not {list(pair)}."
        )
    return values[0], values[1]


def _element_counts(num_elements, per_axis: tuple, name: str) -> tuple:
    """The element counts from ``num_elements=[n_x, n_y(, n_z)]`` or from the
    per-axis counts; giving both is refused."""
    if num_elements is None:
        return per_axis
    if any(n is not None for n in per_axis):
        raise ValueError(f"{name}: give num_elements or the per-axis counts, not both.")
    counts = [int(n) for n in num_elements]
    if len(counts) != len(per_axis):
        raise ValueError(f"{name}: num_elements needs {len(per_axis)} counts, got {len(counts)}.")
    return tuple(counts)


def generate_line_mesh(
    start: float | None = None,
    end: float | None = None,
    num_elements: int | None = None,
    bias: float = 1.0,
    coordinates: Sequence[float] | None = None,
    element_type: str = "Edge2",
) -> Mesh:
    """One-dimensional mesh of ``Edge2`` or ``Edge3`` elements.

    Side sets and node sets ``"left"`` and ``"right"`` are created
    automatically.  ``num_elements`` always counts elements, so an ``Edge3``
    mesh with ``num_elements=4`` has four elements and nine nodes.
    """
    x = _axis_coordinates(coordinates, start, end, num_elements, bias, "x")
    return _promote(_core.generate_line_mesh(x), element_type)


def generate_rectangle_mesh(
    x_min: float | None = None,
    x_max: float | None = None,
    y_min: float | None = None,
    y_max: float | None = None,
    num_x_elements: int | None = None,
    num_y_elements: int | None = None,
    element_type: str = "Quad4",
    diagonal: str = "alternate",
    x_bias: float = 1.0,
    y_bias: float = 1.0,
    x_coordinates: Sequence[float] | None = None,
    y_coordinates: Sequence[float] | None = None,
    num_elements: Sequence[int] | None = None,
    x: Sequence[float] | None = None,
    y: Sequence[float] | None = None,
) -> Mesh:
    """Structured two-dimensional mesh of ``Quad4``, ``Tri3``, ``Quad8``,
    ``Quad9`` or ``Tri6`` elements.  ``Quad8`` works with ``method="FEM"`` only.

    Side sets ``"left"``, ``"right"``, ``"bottom"`` and ``"top"`` are created
    automatically.  Pass ``x_coordinates``/``y_coordinates`` for a fully
    non-uniform grid, or the bounds (``x=[x_min, x_max]`` and ``y=[y_min,
    y_max]``, or ``x_min``, ``x_max``, ``y_min`` and ``y_max``) together with
    the element counts
    (``num_elements=[n_x, n_y]``, or ``num_x_elements`` and
    ``num_y_elements``) and an optional geometric ``bias``.  The element counts always count elements, so
    asking for a quadratic type gives the same number of elements and more
    nodes, not fewer elements.
    """
    where = "generate_rectangle_mesh"
    num_x_elements, num_y_elements = _element_counts(
        num_elements, (num_x_elements, num_y_elements), where
    )
    x_min, x_max = _bounds(x, x_min, x_max, "x", where)
    y_min, y_max = _bounds(y, y_min, y_max, "y", where)
    x = _axis_coordinates(x_coordinates, x_min, x_max, num_x_elements, x_bias, "x")
    y = _axis_coordinates(y_coordinates, y_min, y_max, num_y_elements, y_bias, "y")
    linear = _core.generate_rectangle_mesh(x, y, _core.element_corner_type(element_type), diagonal)
    return _promote(linear, element_type)


def generate_box_mesh(
    x_min: float | None = None,
    x_max: float | None = None,
    y_min: float | None = None,
    y_max: float | None = None,
    z_min: float | None = None,
    z_max: float | None = None,
    num_x_elements: int | None = None,
    num_y_elements: int | None = None,
    num_z_elements: int | None = None,
    element_type: str = "Hex8",
    x_bias: float = 1.0,
    y_bias: float = 1.0,
    z_bias: float = 1.0,
    x_coordinates: Sequence[float] | None = None,
    y_coordinates: Sequence[float] | None = None,
    z_coordinates: Sequence[float] | None = None,
    num_elements: Sequence[int] | None = None,
    x: Sequence[float] | None = None,
    y: Sequence[float] | None = None,
    z: Sequence[float] | None = None,
) -> Mesh:
    """Structured three-dimensional mesh of ``Hex8``, ``Tet4``, ``Wedge6``,
    ``Pyramid5``, ``Hex20``, ``Hex27`` or ``Tet10`` elements.  A ``Tet4`` mesh
    has six tetrahedra per cell, a ``Wedge6`` mesh two prisms split on the base
    diagonal, and a ``Pyramid5`` mesh six pyramids meeting at an added centre
    node.  ``Pyramid5`` and ``Hex20`` work with ``method="FEM"``
    only.

    Side sets ``"left"``, ``"right"``, ``"bottom"``, ``"top"``, ``"back"`` and
    ``"front"`` are created automatically.  The bounds are ``x=[x_min,
    x_max]``, ``y`` and ``z``, or ``x_min``, ``x_max`` and so on, and the
    element counts are ``num_elements=[n_x, n_y, n_z]``, or
    ``num_x_elements``, ``num_y_elements`` and ``num_z_elements``.
    """
    where = "generate_box_mesh"
    num_x_elements, num_y_elements, num_z_elements = _element_counts(
        num_elements, (num_x_elements, num_y_elements, num_z_elements), where
    )
    x_min, x_max = _bounds(x, x_min, x_max, "x", where)
    y_min, y_max = _bounds(y, y_min, y_max, "y", where)
    z_min, z_max = _bounds(z, z_min, z_max, "z", where)
    x = _axis_coordinates(x_coordinates, x_min, x_max, num_x_elements, x_bias, "x")
    y = _axis_coordinates(y_coordinates, y_min, y_max, num_y_elements, y_bias, "y")
    z = _axis_coordinates(z_coordinates, z_min, z_max, num_z_elements, z_bias, "z")
    linear = _core.generate_box_mesh(x, y, z, _core.element_corner_type(element_type))
    return _promote(linear, element_type)


def generate_annulus_mesh(
    inner_radius: float | None = None,
    outer_radius: float | None = None,
    num_radial_elements: int | None = None,
    num_angular_elements: int | None = None,
    start_angle: float = 0.0,
    end_angle: float = 90.0,
    element_type: str = "Quad4",
    radial_bias: float = 1.0,
    radial_coordinates: Sequence[float] | None = None,
) -> Mesh:
    """Mesh of an annular sector, with the angles in degrees from the x axis.

    The side sets are ``"inner"`` and ``"outer"``, the arcs of radius
    ``inner_radius`` and ``outer_radius``, and ``"start"`` and ``"end"``, the
    straight edges at ``start_angle`` and ``end_angle``.  The radii of the
    nodes are ``radial_coordinates``, or ``inner_radius``, ``outer_radius``,
    ``num_radial_elements`` and ``radial_bias``.  The radii are positive and
    increase, and ``end_angle - start_angle`` is greater than 0 and at most
    360.  A sector of 360 degrees keeps the nodes of its two straight edges
    apart.
    """
    where = "generate_annulus_mesh"
    if radial_coordinates is not None:
        if any(v is not None for v in (inner_radius, outer_radius, num_radial_elements)):
            raise ValueError(
                f"{where}: give radial_coordinates or (inner_radius, outer_radius, num_radial_elements), not both: the coordinates hold the radii and the elements."
            )
        if radial_bias != 1.0:
            raise ValueError(
                f"{where}: radial_bias grades the radii of inner_radius, outer_radius and num_radial_elements, and radial_coordinates hold the radii."
            )
        radii = [float(r) for r in radial_coordinates]
    elif inner_radius is None or outer_radius is None or num_radial_elements is None:
        raise ValueError(
            f"{where}: give radial_coordinates or (inner_radius, outer_radius, num_radial_elements)."
        )
    else:
        radii = graded_coordinates(inner_radius, outer_radius, num_radial_elements, radial_bias)
    if len(radii) < 2 or not radii[0] > 0.0 or any(b <= a for a, b in zip(radii, radii[1:])):
        raise ValueError(
            f"{where}: the radii must be positive and increase, from the inner to the outer radius, got {radii}."
        )
    if num_angular_elements is None or int(num_angular_elements) != num_angular_elements:
        raise ValueError(f"{where}: give num_angular_elements, a whole number of elements.")
    if num_angular_elements < 1:
        raise ValueError(
            f"{where}: num_angular_elements must be at least 1, got {num_angular_elements}."
        )
    if not 0.0 < end_angle - start_angle <= 360.0:
        raise ValueError(
            f"{where}: end_angle - start_angle must be in (0, 360] degrees, got start_angle {start_angle} and end_angle {end_angle}."
        )
    angles = numpy.linspace(
        numpy.radians(start_angle), numpy.radians(end_angle), int(num_angular_elements) + 1
    )
    plane = _core.generate_rectangle_mesh(
        radii, list(angles), _core.element_corner_type(element_type), "right"
    )
    # The promotion happens while the mesh is still a rectangle in the (r, theta) plane, so that
    # the transformation below maps the mid-side nodes onto the circles, which makes a quadratic
    # mesh isoparametric: the element edges follow the boundary.
    plane = _promote(plane, element_type)
    plane.transform_nodes(lambda r, theta, z: [r * numpy.cos(theta), r * numpy.sin(theta), 0.0])
    plane.fix_orientation()
    # The rectangle names its sides by the (r, theta) plane. The sector copies its nodes and
    # elements and names the same sides by the geometry of the annulus.
    sector = Mesh(2)
    for point in plane.points():
        sector.add_node([float(c) for c in point])
    for cell_type, nodes, block in plane.cells():
        sector.add_element(cell_type, list(nodes), block)
    sides = (("left", "inner"), ("right", "outer"), ("bottom", "start"), ("top", "end"))
    for source, name in sides:
        sector.add_sideset_from_faces(name, plane.side_nodes(plane.sideset(source)))
    return sector


def _space_dimension(points, dim: int) -> int:
    """The dimension of the space the nodes occupy: the element dimension,
    raised when the nodes spread along a further axis by more than round-off
    at the size of the mesh (2-D elements whose z varies form a surface in
    3-D space, a shell).  A coordinate that is constant along a further axis,
    zero or not, keeps the mesh in its plane; ``dimension=3`` places a flat
    plate in space."""
    points = numpy.atleast_2d(numpy.asarray(points, dtype=float))
    size = float(numpy.ptp(points, axis=0).max()) if len(points) else 0.0
    space = dim
    for axis in range(dim, min(3, points.shape[1])):
        if numpy.ptp(points[:, axis]) > 1e-12 * size:
            space = axis + 1
    return space


def mesh_from_arrays(
    points, cells, element_type: str | None = None, blocks=None, dimension: int | None = None
) -> Mesh:
    """Build a mesh from a node array and a connectivity array.

    ``points`` has shape ``(num_nodes, 1..3)``.  ``cells`` is either an array of
    shape ``(num_elements, nodes_per_element)`` with a single ``element_type``,
    a list of ``(element_type, connectivity)`` pairs, or the
    ``(element_type, nodes, block)`` triples of :meth:`Mesh.cells`, one per
    element, which carry the blocks themselves.  ``blocks`` optionally gives
    one subdomain id per element.

    The mesh lies in the space its coordinates use: 2-D elements whose z
    varies form a surface in 3-D space (a shell), 1-D elements whose y varies
    a curve in the plane.  A constant coordinate, zero or not, keeps the mesh
    in its plane.  ``dimension`` raises the space dimension
    explicitly, for instance ``dimension=3`` for a flat plate meant as a
    shell.
    """
    points = numpy.atleast_2d(numpy.asarray(points, dtype=float))
    if (
        isinstance(cells, (list, tuple))
        and cells
        and isinstance(cells[0], (tuple, list))
        and len(cells[0]) == 3
        and isinstance(cells[0][0], str)
    ):
        # The triples of Mesh.cells(): one element each, with its block.
        if blocks is not None:
            raise ValueError(
                "mesh_from_arrays: the (element_type, nodes, block) triples carry the blocks, so blocks is not given with them."
            )
        blocks = [int(block) for _, _, block in cells]
        cells = [(element_type_name, [list(nodes)]) for element_type_name, nodes, _ in cells]
    if isinstance(cells, numpy.ndarray) or (cells and not isinstance(cells[0], (tuple, list))):
        if element_type is None:
            raise ValueError("Give element_type when cells is a plain connectivity array.")
        cell_groups = [(element_type, numpy.asarray(cells, dtype=numpy.int64))]
    elif cells and isinstance(cells[0], (tuple, list)) and isinstance(cells[0][0], str):
        cell_groups = [(t, numpy.asarray(c, dtype=numpy.int64)) for t, c in cells]
    else:
        if element_type is None:
            raise ValueError("Give element_type when cells is a plain connectivity array.")
        cell_groups = [(element_type, numpy.asarray(cells, dtype=numpy.int64))]

    dim = max(_core.element_dimension(t) for t, _ in cell_groups)
    space = _space_dimension(points, dim)
    if dimension is not None:
        if not dim <= dimension <= 3:
            raise ValueError(
                f"mesh_from_arrays: dimension (the space the nodes live in) must be between the element dimension {dim} and 3, got {dimension}."
            )
        space = max(space, int(dimension))
    mesh = Mesh(dim, space_dimension=space)
    for p in points:
        coordinates = list(p) + [0.0] * (3 - len(p))
        mesh.add_node([float(coordinates[0]), float(coordinates[1]), float(coordinates[2])])
    index = 0
    for element_type_name, connectivity in cell_groups:
        for row in connectivity:
            block = 0 if blocks is None else int(numpy.asarray(blocks).ravel()[index])
            mesh.add_element(element_type_name, [int(i) for i in row], block)
            index += 1
    mesh.fix_orientation()
    return mesh


def read_mesh(
    filename: str,
    file_format: str | None = None,
    boundary_names: dict | None = None,
    add_bounding_box_sidesets: bool = False,
    length_unit: float = 1.0,
) -> Mesh:
    """Read a mesh file through meshio and convert it to a dualmesh mesh.

    Physical groups (Gmsh) or element blocks (Exodus) become subdomain ids, and
    lower-dimensional cell groups become side sets named after their physical
    name (or ``"boundary_<id>"`` when they are unnamed).  ``boundary_names``
    can rename them, for example ``{"boundary_1": "inlet"}``.  ``length_unit``
    is the length of one unit of the coordinates of the file in m, for example
    ``1e-3`` for a file in mm.
    """
    import meshio  # imported lazily so the core package has no hard dependency

    m = meshio.read(filename, file_format=file_format)
    volume_types = {}
    for block in m.cells:
        if block.type in _MESHIO_TO_DUALMESH:
            volume_types[block.type] = _core.element_dimension(_MESHIO_TO_DUALMESH[block.type])
    if not volume_types:
        raise ValueError(
            f"{filename}: no supported cells found. dualmesh supports "
            + ", ".join(sorted(_MESHIO_TO_DUALMESH))
        )
    dim = max(volume_types.values())

    mesh = Mesh(dim, space_dimension=_space_dimension(m.points, dim))
    for p in m.points:
        coordinates = [length_unit * float(c) for c in p] + [0.0] * (3 - len(p))
        mesh.add_node(coordinates[:3])

    # physical/material tags, if present
    tag_arrays = None
    for key in ("gmsh:physical", "medit:ref", "cell_tags", "material"):
        if key in m.cell_data:
            tag_arrays = m.cell_data[key]
            break

    faces_by_tag: dict[int, list[list[int]]] = {}
    for block_index, block in enumerate(m.cells):
        # A vertex is a side of a mesh of lines, and no element of its own.
        if block.type == "vertex":
            element_type, element_dimension = None, 0
        elif block.type in _MESHIO_TO_DUALMESH:
            element_type = _MESHIO_TO_DUALMESH[block.type]
            element_dimension = _core.element_dimension(element_type)
        else:
            continue
        tags = None
        if tag_arrays is not None and block_index < len(tag_arrays):
            tags = numpy.asarray(tag_arrays[block_index]).ravel()
        if element_dimension == dim:
            for row_index, row in enumerate(block.data):
                block_id = int(tags[row_index]) if tags is not None else 0
                mesh.add_element(element_type, [int(i) for i in row], block_id)
        elif element_dimension == dim - 1:
            for row_index, row in enumerate(block.data):
                tag = int(tags[row_index]) if tags is not None else 0
                # A side is identified by its node set, so its order is
                # immaterial here.
                faces_by_tag.setdefault(tag, []).append([int(i) for i in row])
    mesh.fix_orientation()

    # Gmsh numbers its physical groups per dimension, so a name is found by
    # its tag and its dimension: the element blocks are named from the groups
    # of the mesh's dimension and the side sets from those one below.
    physical_names = {}
    for name, data in getattr(m, "field_data", {}).items():
        data = numpy.atleast_1d(data)
        group_dimension = int(data[1]) if len(data) > 1 else None
        physical_names[(int(data[0]), group_dimension)] = name

    def physical_name(tag: int, dimension: int):
        return physical_names.get((tag, dimension), physical_names.get((tag, None)))

    for block_id in mesh.block_ids():
        block_name = physical_name(block_id, dim)
        if block_name is not None:
            mesh.set_block_name(block_id, block_name)
    for tag, faces in faces_by_tag.items():
        name = physical_name(tag, dim - 1) or f"boundary_{tag}"
        if boundary_names:
            name = boundary_names.get(name, name)
        mesh.add_sideset_from_faces(name, faces)
        mesh.add_nodeset(name, sorted({n for face in faces for n in face}))
    if add_bounding_box_sidesets or not faces_by_tag:
        mesh.add_bounding_box_sidesets()
    return mesh


# The cells of the sides of a mesh of each dimension, by their number of nodes.
_SIDE_TYPES = {
    1: {1: "vertex"},
    2: {2: "line", 3: "line3"},
    3: {3: "triangle", 4: "quad", 6: "triangle6", 8: "quad8", 9: "quad9"},
}
# The format whose files keep the physical groups of Gmsh with their names, which read_mesh reads
# back: Gmsh 2.2.  meshio writes no names into a VTK file, and the Gmsh 4.1 writer of meshio takes
# no physical groups without the entities of the geometry.


def write_mesh(mesh: Mesh, filename: str, file_format: str | None = None, **point_data) -> None:
    """Write a mesh, with optional nodal fields, through meshio, so that read_mesh gives it back:
    its blocks, with their names, and its side sets. The blocks are the physical groups of the
    cells (Gmsh's gmsh:physical), each side set a physical group of the cells of its sides, one
    dimension lower, and the names of both the physical names, in a Gmsh file (.msh, format 2.2),
    which holds the nodal fields too. A file of another format would lose part of the mesh, and a
    node set that is not the nodes of a side set of its name has no place in the file, so both are
    refused. The fields of a solve, for viewing, are written by its output (dualmesh.Output)."""
    import meshio

    if Path(filename).suffix.lower() != ".msh" or file_format not in (None, "gmsh", "gmsh22"):
        raise InputError(
            f"write_mesh: {filename} would lose the names of the blocks and the side sets. Write "
            "a Gmsh file (.msh), which read_mesh reads back whole."
        )
    if _space_dimension(numpy.asarray(mesh.points()), mesh.dimension) != mesh.space_dimension:
        raise InputError(
            f"write_mesh: the mesh lies in {mesh.space_dimension} dimensions and its coordinates "
            "span fewer, as a flat shell does, so read_mesh would read it in fewer dimensions."
        )
    if not mesh.sideset_names():
        raise InputError(
            "write_mesh: the mesh has no side sets, and read_mesh gives a mesh file without side "
            "sets those of its bounding box, so the mesh would not come back as it is."
        )
    clashes = sorted(set(mesh.block_names().values()) & set(mesh.sideset_names()))
    if clashes:
        raise InputError(
            f"write_mesh: '{clashes[0]}' names a block and a side set, and a mesh file gives each "
            "name to one group."
        )
    sides = {name: mesh.side_nodes(mesh.sideset(name)) for name in mesh.sideset_names()}
    for name in mesh.nodeset_names():
        if name not in sides or set(mesh.nodeset(name)) != {
            n for side in sides[name] for n in side
        }:
            raise InputError(
                f"write_mesh: the node set '{name}' is not the nodes of a side set of its name, "
                "and a mesh file holds side sets only, so it would be lost."
            )
    # One cell block per element type and group: the blocks of the mesh, then the side sets.
    cells: list = []
    tags: list = []
    grouped: dict = {}
    for element_type, connectivity, block in mesh.cells():
        key = (_DUALMESH_TO_MESHIO[element_type], int(block))
        grouped.setdefault(key, []).append([int(i) for i in connectivity])
    for (kind, block), rows in grouped.items():
        cells.append((kind, numpy.asarray(rows, dtype=numpy.int64)))
        tags.append(numpy.full(len(rows), block, dtype=numpy.int32))
    side_dimension = mesh.dimension - 1
    field_data = {
        name: numpy.array([block, mesh.dimension]) for block, name in mesh.block_names().items()
    }
    for tag, (name, faces) in enumerate(sides.items(), start=1):
        by_type: dict = {}
        for face in faces:
            kind = _SIDE_TYPES[mesh.dimension].get(len(face))
            if kind is None:
                raise InputError(
                    f"write_mesh: a side of '{name}' has {len(face)} nodes, which no side cell "
                    f"of a mesh of dimension {mesh.dimension} has."
                )
            by_type.setdefault(kind, []).append([int(n) for n in face])
        for kind, rows in by_type.items():
            cells.append((kind, numpy.asarray(rows, dtype=numpy.int64)))
            tags.append(numpy.full(len(rows), tag, dtype=numpy.int32))
        field_data[name] = numpy.array([tag, side_dimension])
    meshio_mesh = meshio.Mesh(
        points=numpy.asarray(mesh.points()),
        cells=cells,
        point_data={k: numpy.asarray(v) for k, v in point_data.items()},
        cell_data={"gmsh:physical": tags, "gmsh:geometrical": tags},
        field_data=field_data,
    )
    meshio.write(filename, meshio_mesh, file_format="gmsh22", binary=False)


def sideset_summary(mesh: Mesh) -> str:
    """A table of the side sets of a mesh: for each one the number of faces, the
    number of nodes, the measure (length in two dimensions, area in three, in the
    units of the coordinates) and the range of the coordinates of its nodes.
    Printing it is the first check of the boundaries of an imported mesh."""
    points = numpy.asarray(mesh.points())
    unit = {1: "", 2: "length", 3: "area"}[mesh.dimension]
    rows = []
    for name in mesh.sideset_names():
        sides = mesh.sideset(name)
        nodes = sorted({n for face in mesh.side_nodes(sides) for n in face})
        lo, hi = points[nodes].min(axis=0), points[nodes].max(axis=0)
        extent = "  ".join(
            f"{'xyz'[k]} {lo[k]:.4g} to {hi[k]:.4g}" for k in range(max(mesh.space_dimension, 1))
        )
        measure = mesh.sideset_measure([name]) if mesh.dimension > 1 else float("nan")
        rows.append((name, len(sides), len(nodes), measure, extent))
    if not rows:
        return "The mesh has no side sets."
    width = max(len("side set"), *(len(r[0]) for r in rows))
    header = (
        f"{'side set':<{width}}  {'faces':>7}  {'nodes':>7}  {unit:>11}  coordinates of the nodes"
    )
    lines = [header, "-" * len(header)]
    for name, faces, nodes, measure, extent in rows:
        lines.append(f"{name:<{width}}  {faces:>7d}  {nodes:>7d}  {measure:>11.5g}  {extent}")
    return "\n".join(lines)


#: VTK cell types of the linear boundary faces, by number of corners.
_MESHIO_FACE_TYPES = {1: "vertex", 2: "line", 3: "triangle", 4: "quad"}


def _face_corners(dimension: int, num_nodes: int) -> int:
    """The number of corner nodes of a side of an element of this dimension."""
    if dimension < 3:
        return dimension
    return 3 if num_nodes in (3, 6) else 4


def write_sidesets(mesh: Mesh, filename: str) -> None:
    """Write the exterior boundary of a mesh as a VTK surface file (``.vtu``)
    for viewing the side sets, e.g., in ParaView.

    Every exterior face is written with its corner nodes.  The cell field
    ``side_set`` holds, for each face, the position of its side set in
    :meth:`~dualmesh.Mesh.sideset_names` plus one (0 for a face that belongs to
    no side set, and the last match for a face in several).  Each side set
    also has a field of its own name, equal to 1 on its faces and 0 elsewhere,
    so that overlapping side sets can be shown one at a time."""
    import meshio

    names = list(mesh.sideset_names())
    exterior = [tuple(side) for side in mesh.exterior_sides()]
    index = {side: k for k, side in enumerate(exterior)}
    membership = numpy.zeros((len(names), len(exterior)), dtype=numpy.int8)
    for k, name in enumerate(names):
        for side in mesh.sideset(name):
            row = index.get(tuple(side))
            if row is not None:
                membership[k, row] = 1
    # The last side set that holds a face, or 0 for none.
    numbered = membership * numpy.arange(1, len(names) + 1)[:, None]
    side_set = numbered.max(axis=0, initial=0).astype(numpy.int32)

    # The corner nodes of each face, in one cell block per face shape.
    faces = [
        nodes[: _face_corners(mesh.dimension, len(nodes))] for nodes in mesh.side_nodes(exterior)
    ]
    used = sorted({n for face in faces for n in face})
    renumber = {n: i for i, n in enumerate(used)}
    points = numpy.asarray(mesh.points())[used]
    cells, cell_data = [], {"side_set": []}
    cell_data.update({name: [] for name in names})
    for corners in sorted({len(face) for face in faces}):
        rows = [r for r, face in enumerate(faces) if len(face) == corners]
        cells.append(
            (
                _MESHIO_FACE_TYPES[corners],
                numpy.array([[renumber[n] for n in faces[r]] for r in rows]),
            )
        )
        cell_data["side_set"].append(side_set[rows])
        for k, name in enumerate(names):
            cell_data[name].append(membership[k, rows])
    meshio.write(filename, meshio.Mesh(points, cells, cell_data=cell_data), file_format="vtu")
