# SPDX-License-Identifier: LGPL-2.1-or-later
"""The terminal output: one format for every report, as a user reads it. Each test reads the
captured output of a solve and checks one rule of the format: sections with titles, units in the
column headers or beside the values, the input in the user's words with its defaults marked,
one row per time step, notes as sentences, and the same report from Python and the
command line."""

from __future__ import annotations

import re

import dualmesh
import pytest
from dualmesh._core import InputError
from dualmesh.cli import main
from dualmesh.tables import Table, printed_number


def slab(cells: int = 10, time: bool = False) -> dualmesh.Problem:
    """A steel slab 0.1 m thick with its faces held at 293 K, quenched from 573 K when it is
    transient, and heated at 1 MW/m^3 when it is steady."""
    quench = dualmesh.Problem({"mesh": {"segment": {"length": "0.1 m", "cells": cells}}})
    quench.physics("heat_conduction")
    quench.properties(thermal_conductivity="45 W/(m*K)")
    quench.boundary_conditions("left", temperature="293 K")
    quench.boundary_conditions("right", temperature="293 K")
    quench.postprocessors("peak", maximum="temperature")
    if time:
        quench.properties(density="7850 kg/m^3", specific_heat_capacity="490 J/(kg*K)")
        quench.initial_conditions(temperature="573 K")
        quench.time(end_time="40 s", time_step="10 s", step_control={"by": "fixed"})
    else:
        quench.properties(volumetric_heat_source="1 MW/m^3")
    return quench


def without_times(text: str) -> list:
    """The text with the start time of the run and the wall time left out, which change from
    one run to the next, and with the spaces of the columns, which the wall time widens,
    collapsed, and the rules under the column headers, which it lengthens, left out."""
    text = re.sub(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", "<started>", text)
    text = re.sub(r"(wall time\s+)\S+", r"\1<seconds>", text)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return [line for line in lines if set(line) - {"-", " "}]


def test_a_number_of_few_digits_is_written_with_its_exponent():
    """A reduction lines up by its exponent, a physical value takes its shortest form, and an
    exact zero is 0 in both."""
    assert printed_number(1.108e-15, 2) == "1.1e-15"
    assert printed_number(0.0031, 2) == "3.1e-03"
    assert printed_number(1654.2234, 6) == "1654.22"
    assert printed_number(0.0, 2) == printed_number(0.0, 6) == "0"
    table = Table(["time", "reduction"], ["s", ""], [[4.0, 1.1e-15], [8.0, 0.0031]], digits=[6, 2])
    lines = table.format().splitlines()
    assert lines[0].split() == ["time", "[s]", "reduction"]
    assert [line.split() for line in lines[2:]] == [["4", "1.1e-15"], ["8", "3.1e-03"]]


def test_a_steady_report_has_its_header_its_solve_and_its_results(capsys):
    """The summary of a steady solve: the header with the method, the mesh and the run, the
    Solve section with the wall time in s, and the Results with the unit of every
    post-processor and no time column."""
    slab().solve()
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert re.fullmatch(r"dualmesh \S+, steady solve, \d{4}-\d\d-\d\d \d\d:\d\d:\d\d", lines[0])
    assert lines[1].split()[:3] == ["method", "FEM,", "11"]
    assert lines[2].split()[:3] == ["mesh", "10", "cells"]
    assert lines[3].split()[0] == "parallel"
    assert "Solve" in lines and "Results" in lines
    assert re.search(r"^  wall time\s+\S+\s+s$", out, re.MULTILINE)
    assert re.search(r"^  peak\s+\S+\s+K$", out, re.MULTILINE)
    assert "time" not in out.split("Results")[1]
    assert "Dirichlet" not in out


def test_a_full_report_shows_the_input_in_the_words_of_the_user(capfd):
    """The full report shows the input as the user wrote it, with every default the input took
    marked, and no object of the engine."""
    slab().solve(report="full")
    out = capfd.readouterr().out
    assert "\nNewton\n  iteration   residual reduction" in out
    report = out.split("Input\n")[1].split("\nNewton")[0]
    assert "  properties:\n" in report or "  properties: {" in report
    assert "thermal_conductivity: 45 W/(m*K)" in report
    assert "(default)" in report
    assert "Dirichlet_0" not in out and "constant_0" not in out


def test_a_transient_run_prints_one_row_per_step(capfd):
    """A transient run at the level full prints the table of its steps, one row per accepted
    step with the time and the step in s, and no Newton table of each step."""
    slab(time=True).solve(report="full")
    out = capfd.readouterr().out
    steps = out.split("Time steps\n")[1].splitlines()
    assert steps[0].split() == [
        "step", "time", "[s]", "step", "[s]", "Newton", "linear", "residual", "reduction",
    ]  # fmt: skip
    assert set(steps[1].replace(" ", "")) == {"-"}
    rows = [line.split() for line in steps[2:6]]
    assert [row[:3] for row in rows] == [
        ["1", "10", "10"],
        ["2", "20", "10"],
        ["3", "30", "10"],
        ["4", "40", "10"],
    ]
    assert "\nNewton\n" not in out


def test_the_command_line_prints_the_report_of_python(tmp_path, capsys, monkeypatch):
    """dualmesh run case.yaml prints the report that solve() prints for the same input, apart
    from the times of the run."""
    monkeypatch.chdir(tmp_path)
    problem = slab()
    problem.to_YAML(str(tmp_path / "slab.yaml"))
    problem.solve()
    python = capsys.readouterr().out
    assert main(["run", str(tmp_path / "slab.yaml")]) == 0
    command_line = capsys.readouterr().out
    assert without_times(command_line) == without_times(python)


def test_a_note_is_a_sentence_on_the_output(capfd):
    """A note says what the solver chose: it starts with note: and a capital, and comes on the
    output in the order of the run, before the Newton iterations it explains."""
    flow = dualmesh.Problem()
    flow.mesh(rectangle={"size": ["1 m", "1 m"], "cells": [4, 4]})
    flow.physics("fluid_dynamics", formulation="penalty", penalty_parameter="1e8 Pa*s")
    flow.properties(density="1 kg/m^3", dynamic_viscosity="1 Pa*s")
    for wall in ("left", "right", "bottom"):
        flow.boundary_conditions(wall, velocity=["0 m/s", "0 m/s"])
    flow.boundary_conditions("top", velocity=["1 m/s", "0 m/s"])
    flow.solve(report="full")
    out = capfd.readouterr().out
    notes = [line for line in out.splitlines() if line.startswith("note:")]
    assert notes and all(re.match(r"note: [A-Z].*\.$", line) for line in notes)
    assert out.index(notes[0]) < out.index("\nNewton\n")


def test_the_statistics_print_as_the_solve_reports_them(capsys):
    """print() of the statistics of a solve gives the Solve section of its report, and their repr
    counts the Newton iterations in place of listing them."""
    solution = slab().solve(report="none")
    print(solution.statistics)
    assert capsys.readouterr().out.startswith("Solve\n  quantity")
    assert "Newton iterations)" in repr(solution.statistics)
    assert "object at 0x" not in repr(solution.statistics)


def test_a_PETSc_option_that_no_solver_reads_is_refused():
    """An option of PETSc_options that no solver of the solve reads changed nothing, as a
    misspelled name does, so the solve refuses it by name. The options that a solver reads, in
    any of its setups and solves, pass."""
    mesh = dualmesh.generate_rectangle_mesh(0, 1, 0, 1, 4, 4)
    problem = dualmesh.engine.Problem(mesh)
    heat = problem.add_physics("heat_conduction", thermal_conductivity=1.0)
    heat.add_boundary_condition("temperature = 0", boundary="left")
    assert problem.solve(PETSc_options="-ksp_type preonly -pc_type lu", report="none").converged
    with pytest.raises(InputError, match=r"^PETSc_options: no solver read -pc_typo, so"):
        problem.solve(PETSc_options="-ksp_type preonly -pc_type lu -pc_typo lu", report="none")
    with pytest.raises(InputError, match=r"^PETSc_options: no solver read -snes_typo, so"):
        problem.solve(PETSc_options="-ksp_type preonly -pc_type lu -snes_typo 1", report="none")


def test_a_transient_run_refuses_an_unread_option_after_its_first_step():
    """A transient run refuses an option that no solver of its first step read, before it
    spends its other steps: the run of 1000 steps stops after one."""
    mesh = dualmesh.generate_rectangle_mesh(0, 1, 0, 1, 4, 4)
    problem = dualmesh.engine.Problem(mesh)
    heat = problem.add_physics(
        "heat_conduction",
        thermal_conductivity=1.0,
        density=1.0,
        specific_heat_capacity=1.0,
        initial_condition=0.0,
    )
    heat.add_boundary_condition("temperature = 0", boundary="left")
    with pytest.raises(InputError, match=r"^PETSc_options: no solver read -pc_typo"):
        problem.solve_transient(
            end_time=1000.0,
            time_step=1.0,
            step_control={"by": "fixed"},
            PETSc_options="-ksp_type preonly -pc_type lu -pc_typo lu",
            report="none",
        )
    assert problem.time == pytest.approx(1.0)


def test_an_option_that_one_solver_of_a_solve_reads_is_read():
    """The flow of a pipe starts at rest, so its solve takes the Stokes start and then Newton's
    method, two solvers of the same options. The pressure Laplacian of pcd is solved by one of
    them, so its option is read, and the solve takes it."""
    from test_saddle_point import _pipe, exact_split

    assert _pipe(1.0, PETSc_options=exact_split("pcd"), linear_tolerance=1e-10).statistics.converged
