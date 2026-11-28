# SPDX-License-Identifier: LGPL-2.1-or-later
"""The Schur complement split of a flow, and the split by physics.

The Jacobian of a pressure-velocity flow is a saddle point matrix
[[F, G], [D, C]] (momentum, pressure gradient, divergence, pressure block).
PETSc's Schur complement field split converges in a number of flexible GMRES
iterations that depends only on how well its approximation of the Schur
complement S = C - D F^{-1} G is: the pressure mass matrix scaled by 1/mu
(``-dualmesh_schur pressure_mass``, exact in the Stokes limit), the pressure
convection-diffusion operator (``pcd``) or the least squares commutator
(``lsc``), see SaddlePointBlocks.h.  The block solves are exact here, so that
the counts measure the approximation alone.  The tests check

* that the iteration count does not grow with the mesh for the Taylor-Hood
  element and for the stabilised equal-order element, for every
  approximation;
* that the counts do not depend on the unit of length;
* that the answer is the one of the direct solver;
* that the split by physics solves a one-way coupling exactly;
* that misuse is refused with a message that says what to do.
"""

from __future__ import annotations

import dualmesh
import numpy
import pytest

direct = {"ksp_type": "preonly", "pc_type": "lu"}


def exact_split(approximation):
    """The Schur split with the given approximation, and exact solves of its blocks: the
    momentum, the Schur complement, and the pressure Laplacian that pcd and lsc solve inside it
    (pressure_mass has none)."""
    options = {
        "dualmesh_schur": approximation,
        "fieldsplit_0_pc_type": "lu",
        "fieldsplit_1_pc_type": "lu",
    }
    if approximation in ("pcd", "lsc"):
        options["fieldsplit_1_laplacian_pc_type"] = "lu"
    return options


# The cell type and the order of the generated mesh of each element.
cells = {"Quad4": ("quadrilateral", 1), "Quad9": ("quadrilateral", 2)}


def _cavity(formulation, element_type, n, PETSc_options):
    """The Stokes flow of the lid-driven cavity on the unit square of n by n cells, with the
    lid at the top moving at 1 m/s. The walls come after the lid, so that the two top corner
    nodes belong to the walls and the lid does not leak."""
    cell_type, order = cells[element_type]
    square = dualmesh.Problem(
        {
            "mesh": {
                "rectangle": {
                    "size": ["1 m", "1 m"],
                    "cells": [n, n],
                    "cell_type": cell_type,
                    "order": order,
                }
            },
            "method": "FEM",
        }
    )
    square.physics("fluid_dynamics", formulation=formulation)
    square.properties(density="0 kg/m^3", dynamic_viscosity="1 Pa*s")
    square.boundary_conditions("top", velocity_x="1 m/s", velocity_y="0 m/s")
    for wall in ("left", "right", "bottom"):
        square.boundary_conditions(wall, velocity_x="0 m/s", velocity_y="0 m/s")
    square.solver(PETSc_options=PETSc_options)
    return square.solve(report="none")


def _relative_difference(solution, reference):
    return max(
        numpy.abs(solution.field(name) - reference.field(name)).max()
        / max(numpy.abs(reference.field(name)).max(), 1e-300)
        for name in ("velocity", "pressure")
    )


# Iterations per Newton step at a relative tolerance of 1e-12 on 8 x 8 to 32 x 32 meshes (the
# Taylor-Hood meshes have half as many elements per side), with some margin, in the norm that
# measures each equation against the size of its terms.  Measured: 17-19 (pressure_mass,
# Taylor-Hood), 17-20 (pressure_mass, equal order), 24-33 (pcd, Taylor-Hood), 15-18 (pcd, equal
# order), 12-19 (lsc, Taylor-Hood) and 17-20 (lsc, equal order).  lsc on Taylor-Hood grows by
# 60 % over two refinements, the others by at most a third.
@pytest.mark.parametrize(
    "formulation, element_type, preconditioner, limit, growth",
    [
        ("Taylor-Hood", "Quad9", "pressure_mass", 22, 1.5),
        ("equal_order", "Quad4", "pressure_mass", 22, 1.5),
        ("Taylor-Hood", "Quad9", "pcd", 36, 1.5),
        ("equal_order", "Quad4", "pcd", 34, 1.5),
        ("Taylor-Hood", "Quad9", "lsc", 22, 1.65),
        ("equal_order", "Quad4", "lsc", 34, 1.5),
    ],
)
def test_iterations_do_not_grow_with_the_mesh(
    formulation, element_type, preconditioner, limit, growth
):
    counts = []
    for n in (8, 16, 32):
        reference = _cavity(formulation, element_type, n, direct)
        solution = _cavity(formulation, element_type, n, exact_split(preconditioner))
        statistics = solution.statistics
        counts.append(statistics.linear_iterations / statistics.total_iterations)
        assert _relative_difference(solution, reference) < 1e-8
    assert max(counts) <= limit, counts
    assert max(counts) <= growth * min(counts), counts


def _pipe(radius, **solver):
    """Developing flow in a pipe of the given radius and four radii long, at Re = 50 whatever the
    radius: rho = 50, U = 1, mu = radius, all in SI."""
    pipe = dualmesh.Problem(
        {
            "mesh": {
                "rectangle": {"size": [f"{radius} m", f"{4 * radius} m"], "cells": [8, 32]},
                "coordinate_system": "axisymmetric",
            },
            "method": "FEM",
        }
    )
    pipe.physics("fluid_dynamics", formulation="equal_order")
    pipe.properties(density="50 kg/m^3", dynamic_viscosity=f"{radius} Pa*s")
    pipe.boundary_conditions("bottom", velocity_r="0 m/s", velocity_z="1 m/s")
    pipe.boundary_conditions("right", velocity_r="0 m/s", velocity_z="0 m/s")
    pipe.boundary_conditions("left", velocity_r="0 m/s")
    pipe.solver(**solver)
    return pipe.solve(report="none")


@pytest.mark.parametrize("preconditioner", ["pcd", "lsc"])
def test_the_iterations_do_not_depend_on_the_unit_of_length(preconditioner):
    """The same axisymmetric pipe flow of radius 1 m and of radius 1 mm, at the same Reynolds
    number.  The element size of the stabilisation is that of the element itself, without the
    factor 2 pi r of the coordinate system, so the counts are the same (measured 40.4 for pcd and
    45.2 for lsc)."""
    counts = []
    for radius in (1.0, 1e-3):
        reference = _pipe(radius, PETSc_options=direct)
        solution = _pipe(radius, PETSc_options=exact_split(preconditioner), linear_tolerance=1e-10)
        statistics = solution.statistics
        counts.append(statistics.linear_iterations / statistics.total_iterations)
        expected = reference.field("velocity")[:, 1]
        assert numpy.abs(solution.field("velocity")[:, 1] - expected).max() < 1e-8
    assert abs(counts[0] - counts[1]) <= 1, counts
    assert max(counts) <= 65, counts


def test_it_needs_a_mass_conservation_equation():
    """The Schur split takes the pressure block of a flow, and a body without one is refused."""
    plate = dualmesh.Problem({"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [4, 4]}}})
    plate.method("FEM")
    plate.physics("heat_conduction")
    plate.properties(thermal_conductivity="1 W/(m*K)", volumetric_heat_source="1 W/m^3")
    plate.boundary_conditions("left", temperature="0 K")
    plate.solver(PETSc_options={"dualmesh_schur": "pressure_mass"})
    with pytest.raises(ValueError, match="mass_conservation"):
        plate.solve(report="none")


def test_the_split_by_physics_is_exact_for_a_one_way_coupling_with_exact_block_solves():
    """The temperature drives the displacements and not the other way, so the block lower
    triangle with the temperature first is the matrix itself.  With exact solves of the two
    blocks, GMRES converges in one iteration."""
    bar = dualmesh.Problem({"mesh": {"rectangle": {"size": ["0.1 m", "0.02 m"], "cells": [10, 2]}}})
    bar.physics("heat_conduction")
    bar.physics("solid_mechanics", formulation="plane_stress", thickness="0.01 m")
    bar.properties(
        thermal_conductivity="20 W/(m*K)",
        volumetric_heat_source="1e6 W/m^3",
        Young_modulus="2e11 Pa",
        Poisson_ratio=1 / 3,
        linear_expansion_coefficient="1.2e-5 1/K",
        stress_free_temperature="293 K",
    )
    bar.boundary_conditions("left", temperature="300 K", fixed=True)
    bar.solver(
        PETSc_options={
            "dualmesh_split": "physics",
            "fieldsplit_0_pc_type": "lu",
            "fieldsplit_1_pc_type": "lu",
        }
    )
    assert bar.solve(report="none").statistics.linear_iterations == 1
