# SPDX-License-Identifier: LGPL-2.1-or-later
"""Compare dualmesh, OpenFOAM and the Ghia data for the lid-driven cavity.

The OpenFOAM side is produced by ``cavity_openfoam.sh`` (icoFoam, Re = 100 on a
uniform mesh, run to steady state and sampled along the two centrelines).  This
script solves the same problem with dualmesh, on the same mesh, and prints the
three sets of profiles together with the differences.

Reference data: U. Ghia, K. N. Ghia and C. T. Shin, "High-Re solutions for
incompressible flow using the Navier-Stokes equations and a multigrid method",
Journal of Computational Physics 48(3):387-411, 1982, Tables I and II for
Re = 100.

Usage::

    ./cavity_openfoam.sh 64
    python compare_cavity.py --resolution 64
"""

from __future__ import annotations

import argparse
from pathlib import Path

import dualmesh
import numpy

# Ghia et al. (1982), Re = 100: u on the vertical centreline (x = 1/2).
ghia_y = numpy.array(
    [
        0.0000,
        0.0547,
        0.0625,
        0.0703,
        0.1016,
        0.1719,
        0.2813,
        0.4531,
        0.5000,
        0.6172,
        0.7344,
        0.8516,
        0.9531,
        0.9609,
        0.9688,
        0.9766,
        1.0000,
    ]
)
ghia_u = numpy.array(
    [
        0.00000,
        -0.03717,
        -0.04192,
        -0.04775,
        -0.06434,
        -0.10150,
        -0.15662,
        -0.21090,
        -0.20581,
        -0.13641,
        0.00332,
        0.23151,
        0.68717,
        0.73722,
        0.78871,
        0.84123,
        1.00000,
    ]
)
# `v` on the horizontal centreline (y = 1/2).
ghia_x = numpy.array(
    [
        0.0000,
        0.0625,
        0.0703,
        0.0781,
        0.0938,
        0.1563,
        0.2266,
        0.2344,
        0.5000,
        0.8047,
        0.8594,
        0.9063,
        0.9453,
        0.9531,
        0.9609,
        0.9688,
        1.0000,
    ]
)
ghia_v = numpy.array(
    [
        0.00000,
        0.09233,
        0.10091,
        0.10890,
        0.12317,
        0.16077,
        0.17507,
        0.17527,
        0.05454,
        -0.24533,
        -0.22445,
        -0.16914,
        -0.10313,
        -0.08864,
        -0.07391,
        -0.05906,
        0.00000,
    ]
)


def solve_with_dualmesh(resolution: int, Reynolds_number: float = 100.0):
    """Lid-driven cavity on the unit square, penalty Navier-Stokes, and its velocities at the
    points of Ghia et al.: u along x = 1/2 and v along y = 1/2."""
    flow = dualmesh.Problem()
    flow.mesh(rectangle={"size": ["1 m", "1 m"], "cells": [resolution, resolution]})
    flow.method("DMCDM")
    flow.physics("fluid_dynamics", formulation="penalty", penalty_parameter="1e8 Pa*s")
    flow.properties(density=Reynolds_number, dynamic_viscosity="1 Pa*s")
    for wall in ("left", "right", "bottom"):
        flow.boundary_conditions(wall, velocity=["0 m/s", "0 m/s"])
    # The lid comes last, so that the two top corners move with it.
    flow.boundary_conditions("top", velocity=["1 m/s", "0 m/s"])
    for index, y in enumerate(ghia_y):
        flow.postprocessors(f"u_{index}", value="velocity_x", point=[0.5, float(y)])
    for index, x in enumerate(ghia_x):
        flow.postprocessors(f"v_{index}", value="velocity_y", point=[float(x), 0.5])
    flow.solver(maximum_iterations=50)
    solution = flow.solve()
    u = [solution.postprocessor(f"u_{index}")[-1] for index in range(len(ghia_y))]
    v = [solution.postprocessor(f"v_{index}")[-1] for index in range(len(ghia_x))]
    return numpy.asarray(u), numpy.asarray(v)


def read_openfoam(path: Path, component: int, length: float = 0.1):
    """Read a sampled OpenFOAM line; returns (normalized coordinate, velocity)."""
    data = numpy.loadtxt(path)
    return data[:, 0] / length, data[:, 1 + component]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, default=64)
    parser.add_argument("--reynolds-number", type=float, default=100.0)
    parser.add_argument("--case", type=Path, default=Path(__file__).parent / "run" / "cavity")
    parser.add_argument("--plot", action="store_true", help="save a comparison figure")
    arguments = parser.parse_args()

    dual_u, dual_v = solve_with_dualmesh(arguments.resolution, arguments.reynolds_number)

    sampled = sorted(arguments.case.glob("postProcessing/sampleDict/*/vertical_U.xy"))
    foam_u = foam_v = None
    if sampled:
        y, u = read_openfoam(sampled[-1], 0)
        foam_u = numpy.interp(ghia_y, y, u)
        horizontal = sampled[-1].with_name("horizontal_U.xy")
        if horizontal.exists():
            x, v = read_openfoam(horizontal, 1)
            foam_v = numpy.interp(ghia_x, x, v)
    else:
        print("No OpenFOAM data found; run ./cavity_openfoam.sh first.\n")

    print(
        f"Lid-driven cavity, Re = {arguments.reynolds_number:g}, {arguments.resolution} x {arguments.resolution} mesh\n"
    )
    print("u along the vertical centreline")
    header = f"{'y':>8}{'dualmesh':>12}{'OpenFOAM':>12}{'Ghia 1982':>12}"
    print(header)
    for index, y in enumerate(ghia_y):
        foam = f"{foam_u[index]:12.5f}" if foam_u is not None else f"{'--':>12}"
        print(f"{y:8.4f}{dual_u[index]:12.5f}{foam}{ghia_u[index]:12.5f}")
    print(f"\nmaximum |dualmesh - Ghia| = {numpy.max(numpy.abs(dual_u - ghia_u)):.4f}")
    if foam_u is not None:
        print(f"maximum |OpenFOAM - Ghia| = {numpy.max(numpy.abs(foam_u - ghia_u)):.4f}")
        print(f"maximum |dualmesh - OpenFOAM| = {numpy.max(numpy.abs(dual_u - foam_u)):.4f}")

    print("\nv along the horizontal centreline")
    print(f"{'x':>8}{'dualmesh':>12}{'OpenFOAM':>12}{'Ghia 1982':>12}")
    for index, x in enumerate(ghia_x):
        foam = f"{foam_v[index]:12.5f}" if foam_v is not None else f"{'--':>12}"
        print(f"{x:8.4f}{dual_v[index]:12.5f}{foam}{ghia_v[index]:12.5f}")
    print(f"\nmaximum |dualmesh - Ghia| = {numpy.max(numpy.abs(dual_v - ghia_v)):.4f}")
    if foam_v is not None:
        print(f"maximum |OpenFOAM - Ghia| = {numpy.max(numpy.abs(foam_v - ghia_v)):.4f}")

    if arguments.plot:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot

        figure, axes = pyplot.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(dual_u, ghia_y, "-", label="dualmesh")
        if foam_u is not None:
            axes[0].plot(foam_u, ghia_y, "--", label="OpenFOAM (icoFoam)")
        axes[0].plot(ghia_u, ghia_y, "o", markersize=4, label="Ghia et al. 1982")
        axes[0].set_xlabel("u"), axes[0].set_ylabel("y"), axes[0].legend()
        axes[1].plot(ghia_x, dual_v, "-", label="dualmesh")
        if foam_v is not None:
            axes[1].plot(ghia_x, foam_v, "--", label="OpenFOAM (icoFoam)")
        axes[1].plot(ghia_x, ghia_v, "o", markersize=4, label="Ghia et al. 1982")
        axes[1].set_xlabel("x"), axes[1].set_ylabel("v"), axes[1].legend()
        figure.suptitle(f"Lid-driven cavity, Re = {arguments.reynolds_number:g}")
        figure.tight_layout()
        figure.savefig(Path(__file__).parent / "cavity_comparison.png", dpi=150)
        print("\nwrote cavity_comparison.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
