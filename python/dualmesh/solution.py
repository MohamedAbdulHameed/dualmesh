"""The fields, the postprocessor table, the lines, the eigenvalues and the solve statistics of a
solved problem."""

from dataclasses import dataclass

import numpy

from dualmesh._core import InputError
from dualmesh.parameters import suggestion


@dataclass(frozen=True, repr=False)
class solve_statistics:
    """How a steady or transient solve went, by the names of the engine's solve result:
    whether it converged (``converged``), the Newton iterations (``total_iterations``) and the
    linear iterations (``linear_iterations``) of the whole run, the accepted steps
    (``time_steps``) and the rejected steps (``rejected_steps``) of a transient run, its accepted
    steps as (time, step) pairs in s (``step_history``), the step that would come next
    (``next_time_step``, in s), the largest change of the initial velocity of a transient flow,
    which the run projects onto a field without divergence, over the largest speed after it
    (``start_correction``, or None for a run without a flow), and one
    record per Newton iteration (``history``), each with its continuation_step, data_fraction,
    iteration, residual_norm and step_norm."""

    converged: bool
    total_iterations: int
    linear_iterations: int
    time_steps: int
    rejected_steps: int
    step_history: tuple
    next_time_step: float
    start_correction: float | None
    history: tuple

    @classmethod
    def of(cls, result) -> "solve_statistics":
        """The statistics of a solve result of the engine."""
        return cls(
            converged=bool(result.converged),
            total_iterations=int(result.total_iterations),
            linear_iterations=int(result.linear_iterations),
            time_steps=int(result.time_steps),
            rejected_steps=int(result.rejected_steps),
            step_history=tuple(tuple(step) for step in result.step_history),
            next_time_step=float(result.next_time_step),
            start_correction=result.start_correction,
            history=tuple(result.history),
        )

    def __str__(self) -> str:
        """The report of the solve, as the solve prints it."""
        from dualmesh.console import solve_report

        return solve_report(self)

    def __repr__(self) -> str:
        steps = f", time_steps={self.time_steps}, rejected_steps={self.rejected_steps}"
        return (
            f"solve_statistics(converged={self.converged}, "
            f"total_iterations={self.total_iterations}, "
            f"linear_iterations={self.linear_iterations}"
            + (steps if self.time_steps else "")
            + f", history: {len(self.history)} Newton iterations)"
        )


class results:
    """The accepted times, the final fields and the postprocessor table of one solve.

    Each field array holds every node of the whole mesh, gathered on every rank of a
    distributed run. The postprocessor table is the same on every rank. It has one row for each
    evaluation of the postprocessors: after a steady solve, at time 0 s, and at the start and
    after every accepted time step of a transient run. A postprocessor along a line has a table of its
    own, with the rows of every output time. An eigenvalue study holds its eigenvalues, and its
    fields are those of the first mode. The statistics say how the solve went.
    """

    def __init__(
        self, times, fields: dict, coordinates: dict, table, lines=None, study=None, solve=None
    ):
        self.times: list[float] = list(times)
        self._fields = dict(fields)
        self._coordinates = dict(coordinates)
        self._table = table
        self._lines = dict(lines or {})
        self._study = study
        self._statistics = None if solve is None else solve_statistics.of(solve)

    @property
    def statistics(self) -> solve_statistics:
        """How the solve went (:class:`solve_statistics`): of the steady solve of a steady run,
        a buckling study or a sensitivity study, and of the whole transient run."""
        if self._statistics is None:
            raise InputError(
                "the results hold the statistics of one steady or transient solve, and an "
                "eigenvalue study or a run that adapts its mesh has none."
            )
        return self._statistics

    @property
    def eigenvalues(self) -> numpy.ndarray:
        """The eigenvalues of an eigenvalue study, closest to its near first: in 1/s when the
        problem has a time derivative, and numbers when the source of a model defines them.
        Every field varies in time as u e^(-lambda t), so a vibration has the imaginary
        eigenvalues lambda = i omega, with omega the angular frequency in rad/s."""
        if self._study is None:
            raise InputError("the results of a steady or transient run hold no eigenvalues.")
        return numpy.asarray(self._study.eigenvalues)

    @property
    def frequencies(self) -> numpy.ndarray:
        """The natural frequencies f = |Im lambda| / (2 pi) in Hz of a vibration, a problem whose
        only time term is a second time derivative and in which no term uses eigenvalue."""
        if self._study is None or not self._study.vibration:
            raise InputError(
                "natural frequencies belong to a vibration, an eigenvalue study whose only time "
                "term is a second time derivative and in which no term uses eigenvalue, and these "
                "results are not one."
            )
        return self._study.frequencies

    def line(self, name: str):
        """The table of a postprocessor along a line, whose columns are those of its CSV file: the time
        in a transient run, the distance along the line, the coordinates and the field."""
        return self._lines[self._known(name, self._lines, "line")]

    @property
    def output_times(self) -> list[float]:
        """The times of the rows of the postprocessor table, in s."""
        return list(self._table["time"])

    def field(self, name: str):
        """The values of a field, an array of shape (nodes, components)."""
        return self._fields[self._known(name, self._fields, "field")]

    def coordinates(self, name: str):
        """The node coordinates of a field in m, an array of shape (nodes, dimension)."""
        return self._coordinates[self._known(name, self._fields, "field")]

    def field_names(self) -> list[str]:
        """The names of the fields of the result, such as temperature."""
        return list(self._fields)

    def postprocessor(self, name: str):
        """The values of a postprocessor in its SI unit, an array with one entry per row of the table."""
        return self._table[self._known(name, self.postprocessor_names(), "postprocessor")]

    def unit(self, name: str) -> str:
        """The SI unit of a postprocessor, for example "K"."""
        return self._table.unit(self._known(name, self.postprocessor_names(), "postprocessor"))

    def postprocessor_names(self) -> list[str]:
        """The names of the post-processors of the result."""
        return self._table.names[1:]

    def table(self):
        """The postprocessor table, a :class:`~dualmesh.Table` whose headers are those of the CSV
        file: "time [s]", then "<name> [<unit>]" for each postprocessor."""
        return self._table

    @staticmethod
    def _known(name: str, names, what: str) -> str:
        if name not in names:
            raise InputError(f"the results hold no {what} '{name}'." + suggestion(name, names))
        return name
