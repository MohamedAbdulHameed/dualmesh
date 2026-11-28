# SPDX-License-Identifier: LGPL-2.1-or-later
"""Benchmark F4: the Kovasznay flow, an exact solution of the steady
Navier-Stokes equations [Kovasznay1948].

The flow behind a row of cylinders at the Reynolds number Re = 40 has the velocity
u = 1 - exp(lambda x) cos(2 pi y), v = lambda / (2 pi) exp(lambda x) sin(2 pi y)
and the pressure p = (1 - exp(2 lambda x)) / 2, with
lambda = Re / 2 - sqrt(Re^2 / 4 + 4 pi^2), for the density 1 and the viscosity 1 / Re.
The script checks symbolically that it satisfies the equations without a body
force, solves it on [-0.5, 1] x [-0.5, 1.5] with the exact velocity on three
sides and the exact traction on the outflow side x = 1, and records the errors
of every method on a sequence of meshes:

* the stabilized pressure-velocity formulation with dmcdm and fem,
  by Newton's method;
* the Taylor-Hood element (fem on Quad9 elements);
* the projection time integration (dmcdm, fem), marched from the exact
  field to the steady state of its discretization, with the velocity
  prescribed on all four sides.

    python run_Kovasznay.py [output directory] [--plot-only]
"""

import math
import sys
import time
from pathlib import Path

import numpy

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[0]))
import plotstyle  # noqa: E402

re = 40.0
decay_rate = re / 2 - math.sqrt(re**2 / 4 + 4 * math.pi**2)
fields = {
    "velocity_x": f"1 - exp({decay_rate!r}*x)*cos(2*pi*y)",
    "velocity_y": f"{decay_rate / (2 * math.pi)!r}*exp({decay_rate!r}*x)*sin(2*pi*y)",
    "pressure": f"(1 - exp({2 * decay_rate!r}*x))/2",
}
# Elements across x, and 4/3 as many across y.  The coarsest mesh is 16 across: on 8 x 11 elements the cell-centered method has no converged solution (Newton's method and relaxed direct iteration both fail).
levels = [16, 32, 64, 128]
methods = ["dmcdm", "fem"]
projection_methods = ["dmcdm", "fem"]
default_out = here.parents[2] / "docs" / "_static" / "figures" / "fluids"


def mesh(n, element_type="Quad4"):
    import dualmesh

    return dualmesh.generate_rectangle_mesh(
        -0.5, 1.0, -0.5, 1.5, n, round(4 * n / 3), element_type=element_type
    )


def study(**physics):
    from dualmesh import mms

    s = mms.ManufacturedSolution(fields, dimension=2, flux_boundaries={"right": (1.0, 0.0)})
    s.add_physics(
        "fluid_dynamics",
        density=1.0,
        dynamic_viscosity=1.0 / re,
        **physics,
    )
    return s


def check_exact():
    """The forcing that makes the fields a solution vanishes, to rounding, at points spread over the domain."""
    import sympy

    s = study(formulation="equal_order")
    x, y = sympy.symbols("x y")
    rng = numpy.random.default_rng(1)
    points = rng.uniform([-0.5, -0.5], [1.0, 1.5], size=(200, 2))
    largest = 0.0
    for f in s.forcing().values():
        value = sympy.lambdify((x, y), f, "numpy")
        largest = max(
            largest,
            float(numpy.max(numpy.abs(value(points[:, 0], points[:, 1]) + 0 * points[:, 0]))),
        )
    assert largest < 1e-10, largest
    print(
        f"the Kovasznay fields satisfy the Navier-Stokes equations without a body force (largest forcing {largest:.1e})"
    )


def projection_errors(n, method):
    """The projection time integration, from the exact field to the steady state of its discretization."""
    import dualmesh
    from dualmesh import _core

    grid = mesh(n)
    problem = dualmesh.engine.Problem(grid, method=method.upper(), distributed=False)
    problem.add_physics(
        "fluid_dynamics",
        density=1.0,
        dynamic_viscosity=1.0 / re,
        formulation="equal_order",
        time_integration="projection",
    )
    walls = ["left", "right", "bottom", "top"]
    for variable in ("velocity_x", "velocity_y"):
        problem.add_boundary_condition(
            "Dirichlet",
            walls,
            variable=variable,
            value=fields[variable],
        )
    problem.initialize()
    points = problem.node_coordinates()
    for variable in ("velocity_x", "velocity_y"):
        exact = _core.ParsedFunction(fields[variable])
        problem.set_values(variable, numpy.array([exact(p[0], p[1], p[2], 0.0) for p in points]))
    # Ten time units, about five times the time the flow takes to cross the domain at its mean speed, after which the error of the initial interpolation has decayed.
    problem.solve_transient(
        end_time=10.0,
        time_step=1e-3,
        step_control={"by": "Courant"},
        Courant_number=0.5,
        report="none",
    )
    # The pressure of an enclosed flow is known up to a constant: compare it with the exact one shifted to the same mean.
    volume = problem.domain_volume()
    shift = (problem.integrate("pressure") - exact_pressure_integral()) / volume
    pressure_exact = f"{fields['pressure']} + {shift!r}"
    errors = {}
    for variable, exact in (("velocity_x", fields["velocity_x"]), ("pressure", pressure_exact)):
        errors[variable] = problem.error_norms(variable, exact)[0]
    return errors


def exact_pressure_integral():
    """The integral of the exact pressure over [-0.5, 1] x [-0.5, 1.5]."""
    a, b = -0.5, 1.0
    return 2.0 * (
        (b - a) / 2
        - (math.exp(2 * decay_rate * b) - math.exp(2 * decay_rate * a)) / (4 * decay_rate)
    )


def compute():
    check_exact()
    data = {}
    for method in methods:
        start = time.perf_counter()
        result = study(formulation="equal_order").convergence_study(
            mesh, levels, method=method, report="none"
        )
        data[method] = {
            "h": numpy.asarray(result.sizes),
            "u": numpy.asarray(result.errors[("velocity_x", "l2")]),
            "u_h1": numpy.asarray(result.errors[("velocity_x", "h1")]),
            "pressure": numpy.asarray(result.errors[("pressure", "l2")]),
        }
        print(
            f"{method}: velocity L2 {data[method]['u']}, pressure L2 {data[method]['pressure']}, "
            f"{time.perf_counter() - start:.1f} s",
            flush=True,
        )
    result = study(formulation="Taylor-Hood").convergence_study(
        lambda n: mesh(n, "Quad9"), levels[:-1], method="fem", report="none"
    )
    data["fem, Taylor-Hood"] = {
        "h": numpy.asarray(result.sizes),
        "u": numpy.asarray(result.errors[("velocity_x", "l2")]),
        "u_h1": numpy.asarray(result.errors[("velocity_x", "h1")]),
        "pressure": numpy.asarray(result.errors[("pressure", "l2")]),
    }
    print(f"Taylor-Hood: velocity L2 {data['fem, Taylor-Hood']['u']}", flush=True)
    for method in projection_methods:
        start = time.perf_counter()
        rows = [projection_errors(n, method) for n in levels]
        h = data[method]["h"]
        data[f"projection {method}"] = {
            "h": h,
            "u": numpy.asarray([r["velocity_x"] for r in rows]),
            "pressure": numpy.asarray([r["pressure"] for r in rows]),
        }
        print(
            f"projection {method}: velocity L2 {data[f'projection {method}']['u']}, "
            f"pressure L2 {data[f'projection {method}']['pressure']}, "
            f"{time.perf_counter() - start:.1f} s",
            flush=True,
        )
    return data


def rate(h, e):
    return float(numpy.polyfit(numpy.log(h[-2:]), numpy.log(e[-2:]), 1)[0])


def plot(data, out):
    for variable, label, name in (
        ("u", "L2 error of the velocity u", "kovasznay_velocity_error.png"),
        ("pressure", "L2 error of the pressure", "kovasznay_pressure_error.png"),
    ):
        fig, ax = plotstyle.new_figure()
        for method, (color, marker) in plotstyle.method_style.items():
            if method not in data:
                continue
            d = data[method]
            ax.loglog(
                d["h"],
                d[variable],
                marker + "-",
                color=color,
                lw=2,
                ms=7,
                label=f"{method} (order {rate(d['h'], d[variable]):.2f})",
            )
            projected = data.get(f"projection {method}")
            if projected is not None:
                ax.loglog(
                    projected["h"],
                    projected[variable],
                    marker + "--",
                    color=color,
                    lw=1.5,
                    ms=6,
                    mfc="white",
                    label=f"{method}, projection (order {rate(projected['h'], projected[variable]):.2f})",
                )
        plotstyle.style(ax, "element size h", label)
        plotstyle.legend_below(ax, ncol=2)
        plotstyle.save(fig, out / name)


def table(data):
    """The errors on the finest mesh and the orders, as the rows of the verification page."""
    for method, d in data.items():
        print(
            f"{method:24s} velocity {d['u'][-1]:.3e} (order {rate(d['h'], d['u']):.2f}), "
            f"pressure {d['pressure'][-1]:.3e} (order {rate(d['h'], d['pressure']):.2f})"
        )


if __name__ == "__main__":
    out, plot_only = plotstyle.parse_arguments(sys.argv[1:], default_out)
    cache = plotstyle.cache_path(__file__)
    if plot_only:
        data = plotstyle.load_cache(cache)
    else:
        data = compute()
        plotstyle.save_cache(cache, data)
    table(data)
    plot(data, out)
