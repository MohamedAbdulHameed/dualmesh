# SPDX-License-Identifier: LGPL-2.1-or-later
"""Post-processors: the scalars computed after every solve and time step."""

from __future__ import annotations

import dualmesh
import numpy
import pytest

#: The rectangle 0 < x < length, 0 < y < height, of area 3, held at u = 0 on the left and at
#: u = top on the right, where u = top x / length = 1.5 x.
length, height, top = 2.0, 1.5, 3.0


def _linear_field_problem():
    """u = 1.5 x on the rectangle: integral top length height / 2 = 4.5, average top / 2 = 1.5,
    maximum top = 3."""
    mesh = dualmesh.generate_rectangle_mesh(0, length, 0, height, 4, 3)
    problem = dualmesh.engine.Problem(mesh, method="fem")
    problem.add_variable("u")
    conduction = problem.add_kernel("diffusion", variable="u")
    problem.add_boundary_condition("Dirichlet", "left", variable="u", value=0.0)
    problem.add_boundary_condition("Dirichlet", "right", variable="u", value=top)
    return problem, conduction


def test_the_scalar_types_give_the_exact_values_of_a_linear_field():
    problem, conduction = _linear_field_problem()
    problem.add_postprocessor("integral", integral="u")
    problem.add_postprocessor("average", average="u")
    problem.add_postprocessor("at_point", value="u", point=[0.3, 0.7])
    problem.add_postprocessor("largest", maximum="u")
    problem.add_postprocessor("smallest", minimum="u")
    problem.add_postprocessor("flux_out_left", flow="u", boundary="left")
    problem.add_postprocessor("flux_out", kernel_boundary_flux=conduction, boundary="right")
    problem.solve()
    values = {k: v[-1] for k, v in problem.postprocessor_values().items()}
    gradient = top / length
    assert values["integral"] == pytest.approx(gradient * length**2 / 2 * height, rel=1e-10)
    assert values["average"] == pytest.approx(top / 2, rel=1e-10)
    assert values["at_point"] == pytest.approx(gradient * 0.3, rel=1e-10)
    assert values["largest"] == pytest.approx(top, rel=1e-10)
    assert values["smallest"] == pytest.approx(0.0, abs=1e-10)
    # The flux of the equation, -grad u = (-1.5, 0), leaves through the left side, of outward
    # normal (-1, 0), at 1.5 per unit length: 1.5 height = 2.25.
    assert values["flux_out_left"] == pytest.approx(gradient * height, rel=1e-10)
    # The flux of the diffusion kernel is the k grad u of its term k grad u . grad v, with k = 1,
    # so over the right side, of outward normal (1, 0), it is +1.5 height = 2.25.
    assert values["flux_out"] == pytest.approx(gradient * height, rel=1e-10)


def test_a_block_or_a_boundary_restricts_the_reductions_of_a_linear_field():
    """u = 1.5 x on the rectangle of two blocks, x < 1 m and x > 1 m. Over the right block, of
    area 1.5, the integral of u is 1.5 (2^2 - 1)/2 1.5 = 3.375, its average 2.25, its maximum 3
    and its minimum 1.5. On the side x = 2 the average and the extremes are 3, and on the bottom,
    of length 2, the average is 1.5 and the integral 3."""
    generated = dualmesh.generate_rectangle_mesh(0, length, 0, height, 4, 3)
    cells = [
        (kind, nodes, 2 if generated.points()[nodes].mean(axis=0)[0] > 1.0 else 1)
        for kind, nodes, _ in generated.cells()
    ]
    mesh = dualmesh.mesh_from_arrays(generated.points(), cells)
    for name in generated.sideset_names():
        mesh.add_sideset_from_faces(name, generated.side_nodes(generated.sideset(name)))
    mesh.set_block_name(1, "left_half")
    mesh.set_block_name(2, "right_half")
    problem = dualmesh.engine.Problem(mesh, method="fem")
    problem.add_variable("u")
    problem.add_kernel("diffusion", variable="u")
    problem.add_boundary_condition("Dirichlet", "left", variable="u", value=0.0)
    problem.add_boundary_condition("Dirichlet", "right", variable="u", value=top)
    problem.add_postprocessor("block_integral", integral="u", block="right_half")
    problem.add_postprocessor("block_average", average="u", block=["right_half"])
    problem.add_postprocessor("block_maximum", maximum="u", block="right_half")
    problem.add_postprocessor("block_minimum", minimum="u", block="right_half")
    problem.add_postprocessor("side_average", average="u", boundary="right")
    problem.add_postprocessor("side_maximum", maximum="u", boundary="right")
    problem.add_postprocessor("bottom_minimum", minimum="u", boundary="bottom")
    problem.add_postprocessor("bottom_average", average="u", boundary="bottom")
    problem.add_postprocessor("bottom_integral", integral="u", boundary="bottom")
    problem.solve()
    values = {k: v[-1] for k, v in problem.postprocessor_values().items()}
    gradient = top / length
    assert values["block_integral"] == pytest.approx(gradient * 3 / 2 * height, rel=1e-10)
    assert values["block_average"] == pytest.approx(gradient * 1.5, rel=1e-10)
    assert values["block_maximum"] == pytest.approx(top, rel=1e-10)
    assert values["block_minimum"] == pytest.approx(gradient, rel=1e-10)
    assert values["side_average"] == pytest.approx(top, rel=1e-10)
    assert values["side_maximum"] == pytest.approx(top, rel=1e-10)
    assert values["bottom_minimum"] == pytest.approx(0.0, abs=1e-12)
    assert values["bottom_average"] == pytest.approx(top / 2, rel=1e-10)
    assert values["bottom_integral"] == pytest.approx(top / 2 * length, rel=1e-10)
    with pytest.raises(dualmesh.InputError, match="no block 'middle'"):
        problem.add_postprocessor("unknown", average="u", block="middle")
        problem.solve()


def _distorted_mesh(dimension, element_type):
    # The unit interval, square or cube with its interior nodes moved by a
    # smooth map that keeps the boundary in place.
    if dimension == 1:
        mesh = dualmesh.generate_line_mesh(0.0, 1.0, 5)
    elif dimension == 2:
        mesh = dualmesh.generate_rectangle_mesh(
            0, 1, 0, 1, num_elements=[4, 3], element_type=element_type
        )
    else:
        mesh = dualmesh.generate_box_mesh(
            0, 1, 0, 1, 0, 1, num_elements=[3, 3, 2], element_type=element_type
        )
    if element_type in ("Edge3", "Quad9", "Hex27", "Tet10"):
        mesh = mesh.second_order()
    bump = 0.06 if dimension == 1 else 0.08

    def move(x, y, z):
        s = numpy.sin(numpy.pi * x) * (numpy.sin(numpy.pi * y) if dimension > 1 else 1.0)
        s *= numpy.sin(numpy.pi * z) if dimension > 2 else 1.0
        shift = [bump * s, 0.5 * bump * s, -0.5 * bump * s][:dimension]
        return list(numpy.add([x, y, z][:dimension], shift)) + [y, z][dimension - 1 :]

    mesh.transform_nodes(move)
    mesh.fix_orientation()
    return mesh


@pytest.mark.parametrize(
    "dimension, element_type",
    [
        (1, "Edge2"),
        (1, "Edge3"),
        (2, "Quad4"),
        (2, "Quad9"),
        (2, "Tri3"),
        (3, "Hex8"),
        (3, "Hex27"),
        (3, "Tet4"),
        (3, "Tet10"),
    ],
)
def test_a_point_value_on_a_distorted_mesh_is_exact_for_a_linear_field(dimension, element_type):
    # The solution of Laplace's equation with a linear boundary value is that
    # linear field, which every isoparametric element holds exactly, so the
    # value at a point between the nodes checks the inverse map of the
    # element that contains the point.
    mesh = _distorted_mesh(dimension, element_type)
    exact = "1 + 2*x + 3*y + 4*z"
    problem = dualmesh.engine.Problem(mesh, method="fem")
    problem.add_variable("u")
    problem.add_kernel("diffusion", variable="u")
    for name in mesh.sideset_names():
        problem.add_boundary_condition("Dirichlet", name, variable="u", value=exact)
    point = [0.37, 0.61, 0.43][:dimension]
    problem.add_postprocessor("at_point", value="u", point=point)
    problem.solve()
    x, y, z = point + [0.0] * (3 - dimension)
    value = problem.postprocessor_values()["at_point"][-1]
    assert value == pytest.approx(1 + 2 * x + 3 * y + 4 * z, rel=1e-10)


def test_a_transient_records_every_accepted_step(tmp_path):
    mesh = dualmesh.generate_line_mesh(0.0, 1.0, 10)
    problem = dualmesh.engine.Problem(mesh, method="fem")
    problem.add_variable("u", initial_condition=1.0)
    problem.add_kernel("time_derivative", variable="u")
    problem.add_kernel("diffusion", variable="u")
    problem.add_postprocessor("mean", average="u")
    problem.solve_transient(end_time=0.3, time_step=0.1, step_control={"by": "fixed"})
    history = problem.postprocessor_values()
    assert history["time"] == pytest.approx([0.0, 0.1, 0.2, 0.3])
    assert len(history["mean"]) == 4
    problem.write_postprocessor_csv(tmp_path / "history.csv")
    lines = (tmp_path / "history.csv").read_text().splitlines()
    assert lines[0] == "time [s],mean" and len(lines) == 5
    # A post-processor given its unit heads its column with it.
    problem.add_postprocessor("peak", maximum="u", unit="K")
    assert problem.postprocessor_table().headers() == ["time [s]", "mean", "peak [K]"]


def test_misuse_is_refused_with_the_valid_choices():
    problem, conduction = _linear_field_problem()
    with pytest.raises(ValueError, match="average"):
        problem.add_postprocessor("a", Average="u")
    with pytest.raises(ValueError, match="takes: average, block, boundary, unit"):
        problem.add_postprocessor("a", average="u", field="u")
    with pytest.raises(ValueError, match="takes: block, boundary, maximum, unit"):
        problem.add_postprocessor("e", maximum="u", value_type="max")
    # A misspelled reduction is answered with the closest one.
    with pytest.raises(ValueError, match="Did you mean 'average'"):
        problem.add_postprocessor("a", averge="u")
    # A flow through a boundary needs its physics, which this problem has not.
    problem.add_postprocessor("q", flow="heat_flux", boundary="left")
    with pytest.raises(ValueError, match="give the heat_conduction physics"):
        problem.solve()
    problem.add_postprocessor("a", average="u")
    with pytest.raises(ValueError, match="already exists"):
        problem.add_postprocessor("a", average="u")


def test_a_flow_post_processor_runs_in_a_transient_run_and_is_undefined_at_its_start():
    """A flow through a boundary is the residual of the equations, which exists only after a
    solve, so the row of the start time records NaN. The slab cools through both ends alike, so
    the heat that leaves on the left equals the heat that leaves on the right at every step."""
    slab = dualmesh.Problem({"mesh": {"segment": {"length": "0.02 m", "cells": 20}}})
    slab.physics("heat_conduction")
    slab.properties(
        thermal_conductivity="50 W/(m*K)",
        density="7800 kg/m^3",
        specific_heat_capacity="470 J/(kg*K)",
    )
    slab.initial_conditions(temperature="400 K")
    slab.boundary_conditions("left", temperature="300 K")
    slab.boundary_conditions("right", temperature="300 K")
    slab.postprocessors("left", flow="heat_flux", boundary="left")
    slab.postprocessors("right", flow="heat_flux", boundary="right")
    slab.postprocessors("hottest", maximum="temperature")
    slab.time(end_time="10 s", time_step="0.5 s")
    solution = slab.solve(report="none")
    left, right = solution.postprocessor("left"), solution.postprocessor("right")
    assert numpy.isnan(left[0]) and numpy.isnan(right[0])
    assert solution.postprocessor("hottest")[0] == pytest.approx(400.0)
    assert numpy.all(left[1:] > 0.0)
    assert left[1:] == pytest.approx(right[1:], rel=1e-9)


def test_a_flow_over_several_boundaries_takes_a_condition_at_a_point():
    """A square pulled by 1 MPa on its right side and held on its left and bottom sides: the
    reaction over the two held sides balances the pull, 1 MN per metre of depth, and a
    condition at a point, which holds a node and names no boundary, leaves the sum as it is."""
    square = dualmesh.Problem({"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [4, 4]}}})
    square.physics("solid_mechanics", formulation="plane_strain")
    square.properties(Young_modulus="1 GPa", Poisson_ratio=0.3)
    square.boundary_conditions("left", displacement_x="0 m")
    square.boundary_conditions("bottom", displacement_y="0 m")
    square.boundary_conditions("right", traction=["1 MPa", "0 Pa"])
    square.boundary_conditions("pin", point=["0 m", "1 m"], displacement_x="0 m")
    square.postprocessors("support", flow="traction_x", boundary=["left", "bottom"])
    support = square.solve(report="none").postprocessor("support")[-1]
    assert support == pytest.approx(-1e6, rel=1e-9)
