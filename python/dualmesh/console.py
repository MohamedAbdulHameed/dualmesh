# SPDX-License-Identifier: LGPL-2.1-or-later
"""Console reports: what was run, with which inputs, and how it went.

Every report is a run of sections. A section has its title on a line of its own, and its lines
are indented by two spaces. A list of values is a table of the quantity, its value and its unit,
and every other table names its units in the column headers, as ``time [s]``. The reports are:

* :func:`header` gives the version, the study, the method, the mesh and the threads and
  processes.
* :func:`input_report` gives the input tree as the user wrote it, in its own words, with each
  default it took marked ``(default)``.
* :func:`problem_report` gives the objects of a developer-level problem,
  ``dualmesh.engine.Problem``, with every parameter, each marked ``(default)`` when it was not set.
* :func:`solve_report` gives the outcome of a solve: convergence, iterations, time steps and the
  wall time.
* :func:`results_report` gives the post-processors at the end of the solve and the files written.

The reports are for reading. The problem and the post-processors write the values themselves,
for post-processing, to CSV files.
"""

from __future__ import annotations

import contextlib
import contextvars
import datetime

from . import _core, units
from ._core import InputError
from .tables import Table, printed_number

#: The levels of the parameter ``report`` of every study.  ``"summary"`` (the default) prints
#: the header, the summary of the solve and its results.  ``"full"`` adds the input and the
#: progress of the solve.  ``"none"`` prints nothing.
REPORT_LEVELS = ("full", "summary", "none")

_INNER_STUDY = contextvars.ContextVar("dualmesh_inner_study", default=False)

_dimension_words = {1: "one dimension", 2: "two dimensions", 3: "three dimensions"}


def report_level(report: str, where: str) -> str:
    """The report level that a study prints at.  A study inside a different
    study (for example, a solve in a convergence study) prints nothing, and
    in a run on several processes only the first one prints."""
    if report not in REPORT_LEVELS:
        raise InputError(
            f"{where}: report must be one of {', '.join(REPORT_LEVELS)}, not '{report}'."
        )
    return "none" if _INNER_STUDY.get() or _core.mpi_rank() != 0 else report


@contextlib.contextmanager
def inner_study():
    """The studies in this context print nothing: a study that runs other
    studies (a convergence study, an adaptive refinement) runs them in it."""
    token = _INNER_STUDY.set(True)
    try:
        yield
    finally:
        _INNER_STUDY.reset(token)


def _count(number: int, word: str, plural: str = "") -> str:
    """A count with its noun, as 1 process or 3 processes."""
    return f"{number} {word if number == 1 else plural or word + 's'}"


def header(study: str, problem=None) -> str:
    """The first lines of a report: the version, the study and the time it started, then the
    method and the unknowns, the mesh, and the processes and threads of the run."""
    # The package sets __version__ after it imports this module, so the import waits for the call.
    from . import __version__

    started = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [f"dualmesh {__version__}, {study}, {started}"]
    if problem is not None:
        # The whole mesh, which a distributed problem keeps beside the part of its process.
        mesh = getattr(problem, "_global_mesh", problem.mesh)
        types = ", ".join(sorted(mesh.element_types()))
        system = {"cartesian": "Cartesian"}.get(
            problem.coordinate_system, problem.coordinate_system
        )
        lines += [
            f"  method     {problem.method}, {_count(problem.num_global_dofs, 'unknown')}",
            f"  mesh       {_count(mesh.num_elements, 'cell')} ({types}), "
            f"{_count(mesh.num_nodes, 'node')}, "
            f"{_dimension_words[mesh.space_dimension]}, {system}",
        ]
    lines.append(
        f"  parallel   {_count(_core.mpi_size(), 'process', 'processes')}, "
        f"{_count(_core.openmp_threads(), 'thread')}"
    )
    return "\n".join(lines)


def seconds(value: float) -> str:
    """A wall time in s without an exponent: 2 significant digits below 10 s (0.0049, 0.42, 7.3),
    and whole seconds from 10 s on (12, 123)."""
    if value >= 10.0:
        return f"{value:.0f}"
    return f"{value:.2g}" if value >= 1e-4 else f"{value:.6f}"


def section(title: str, body: str) -> str:
    """A section: its title on a line of its own, then its body."""
    return f"{title}\n{body}"


def quantities(rows) -> str:
    """A table of single values: the quantity, its value and its unit. A value that is a float
    is printed with 6 significant digits, and one given as a text is printed as it is."""
    cells = [
        [name, printed_number(value, 6) if isinstance(value, float) else value, unit]
        for name, value, unit in rows
    ]
    return Table(["quantity", "value", "unit"], rows=cells).format(indent=2)


def solve_report(result, wall_time: float | None = None) -> str:
    """The outcome of a solve: whether it converged, the Newton and linear iterations, the time
    steps of a transient run, the correction of the initial velocity and the wall time."""
    rows = [
        ["converged", "yes" if result.converged else "no", ""],
        ["Newton iterations", str(int(result.total_iterations)), ""],
        ["linear iterations", str(int(result.linear_iterations)), ""],
    ]
    if result.time_steps:
        rows.append(["time steps accepted", str(int(result.time_steps)), ""])
        rows.append(["time steps rejected", str(int(result.rejected_steps)), ""])
    if result.start_correction is not None:
        correction = printed_number(float(result.start_correction), 2)
        rows.append(["initial velocity correction", correction, ""])
    if wall_time is not None:
        rows.append(["wall time", seconds(wall_time), "s"])
    return section("Solve", quantities(rows))


def results_report(table: Table | None, files=(), steady: bool = True) -> str:
    """The post-processors at the end of the solve, each with its unit, and the files written.
    A transient run gives the end time first. An empty string when there is neither."""
    lines = []
    if table is not None and len(table):
        last = table.rows[-1]
        rows = [
            [name, float(value) if isinstance(value, (int, float)) else value, unit]
            for name, value, unit in zip(table.names, last, table.units)
            if not (steady and name == "time")
        ]
        lines.append(quantities(rows))
    lines += [f"  wrote {path}" for path in files]
    return section("Results", "\n".join(lines)) if lines else ""


def _scalar(value) -> str:
    """A scalar of the input as the input writes it."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return printed_number(value, 6)
    return str(value)


def _flow(value) -> str:
    """A value of the input on one line: a scalar, a list in brackets or a mapping in braces."""
    if isinstance(value, dict):
        return "{" + ", ".join(f"{key}: {_flow(entry)}" for key, entry in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_flow(entry) for entry in value) + "]"
    return _scalar(value)


def _default(key: str, value) -> str:
    """A value that the input took by default, in SI with the unit of its standard name."""
    entry = units.standard_names().get(key)
    if isinstance(value, float) and entry is not None and entry.unit not in ("", "1"):
        return f"{printed_number(value, 6)} {entry.unit}"
    return _flow(value)


def _has_default(given, taken) -> bool:
    """Whether the validated value `taken` holds a key that `given` leaves out."""
    if not isinstance(given, dict) or not isinstance(taken, dict):
        return False
    return any(
        key not in given or _has_default(given[key], entry)
        for key, entry in taken.items()
        if entry is not None
    )


def _tree_lines(given: dict, taken, indent: int) -> list:
    """The lines of a mapping of the input: each key the user gave, on one line when it holds no
    default and fits in 79 characters, and each key that the input took by default, marked so."""
    pad = " " * indent
    lines = []
    for key, value in given.items():
        entry = taken.get(key) if isinstance(taken, dict) else None
        line = f"{pad}{key}: {_flow(value)}"
        if isinstance(value, dict) and value and (_has_default(value, entry) or len(line) > 79):
            lines.append(f"{pad}{key}:")
            lines += _tree_lines(value, entry, indent + 2)
        else:
            lines.append(line)
    for key, value in (taken or {}).items() if isinstance(taken, dict) else ():
        if key not in given and value is not None:
            lines.append(f"{pad}{key}: {_default(key, value)}  (default)")
    return lines


def input_report(given: dict, validated: dict) -> str:
    """The input tree as the user wrote it, section by section, with every default that the
    input took marked (default)."""
    return section("Input", "\n".join(_tree_lines(given, validated, 2)))


def problem_report(problem, parameters: bool = True) -> str:
    """The objects of a developer-level problem, with its variables and, with ``parameters``,
    every parameter of every object with its value, marked ``(default)`` when it was not set."""
    core = problem._problem
    lines = []
    rows = [[name, problem.variable_order(name)] for name in core.variable_names()]
    lines.append(section("Variables", Table(["name", "order"], rows=rows).format(indent=2)))
    objects = []
    for name in core.object_names():
        obj = core.object(name)
        objects.append(f"  {name}  ({obj.type})")
        if not parameters:
            continue
        rows = [
            [row["name"], row["value"] if row["value"] != "" else "(none)"]
            + ["(default)" if row["is_default"] else "given"]
            for row in obj.parameter_rows()
        ]
        if rows:
            objects.append(Table(["parameter", "value", "source"], rows=rows).format(indent=6))
    lines.append(section("Objects", "\n".join(objects)))
    return "\n".join(lines)
