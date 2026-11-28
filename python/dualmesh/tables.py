# SPDX-License-Identifier: LGPL-2.1-or-later
"""Tables: the one form of every tabular result.

Every table of every result (the history of a transient, the regions of a
reactor core, the Newton iterations of a solve, the meshes of a convergence
study) is a :class:`Table`: named columns, each with its unit, and rows of
numbers or texts.  A table prints itself in aligned columns, writes a CSV
file with one header line in which every column is named with its unit, for
instance ``temperature [K]``, so that a spreadsheet, pandas or gnuplot reads
it without parsing, and gives each column as an array::

    table = result.tables["history"]
    print(table)
    table.write_csv("history.csv")
    temperature = table["temperature"]  # an array, by column name
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence

import numpy

from .parameters import suggestion, write_json_numbers

__all__ = ["Table", "column_header"]


def printed_number(value: float, digits: int) -> str:
    """A finite float with ``digits`` significant digits, as a table prints it: 6 for a physical
    value such as 1654.22, and 2 for a reduction or a step change such as 1.1e-15.

    A value of few digits is an order of magnitude, so it is always written with its exponent,
    whose two digits line the column up (3.1e-03 above 1.1e-15). A value of more digits takes the
    shortest form. An exact zero is 0 in both."""
    if value == 0.0:
        return "0"
    if digits <= 3:
        return f"{value:.{digits - 1}e}"
    return f"{value:.{digits}g}"


def column_header(name: str, unit: str) -> str:
    """The header of a column: the name and, when there is one, the unit in
    square brackets, for example ``temperature [K]``."""
    return f"{name} [{unit}]" if unit and unit not in ("-", "1") else name


def is_number(value) -> bool:
    """Whether value is a number: an integer or a float, of Python or NumPy, and no Boolean."""
    return isinstance(value, (int, float, numpy.integer, numpy.floating)) and not isinstance(
        value, (bool, numpy.bool_)
    )


class Table:
    """A table of named columns with units.

    ``columns`` are the column names, ``units`` their units (an empty text
    for a quantity without a unit, e.g., a count, a name or a ratio), and
    ``rows`` the rows.  ``title`` heads the printed table.  ``digits`` is the
    number of significant digits of the printed numbers: one for every column,
    or one per column, such as 6 for a physical value and 2 for a residual
    reduction.  The CSV file keeps every digit."""

    def __init__(
        self,
        columns: Sequence[str],
        units: Sequence[str] | None = None,
        rows: Sequence[Sequence] = (),
        title: str = "",
        digits: int | Sequence[int] = 6,
    ):
        self.names = [str(c) for c in columns]
        # A dimensionless quantity has no unit in the header ("-" is dropped).
        self.units = (
            [("" if str(u) in ("-", "1") else str(u)) for u in units]
            if units is not None
            else [""] * len(self.names)
        )
        if len(self.units) != len(self.names):
            raise ValueError(
                f"Table '{title}': {len(self.names)} columns and {len(self.units)} units."
            )
        self.rows = [list(r) for r in rows]
        for row in self.rows:
            if len(row) != len(self.names):
                raise ValueError(
                    f"Table '{title}': a row has {len(row)} values for {len(self.names)} columns."
                )
        self.title = title
        given = [digits] * len(self.names) if isinstance(digits, int) else list(digits)
        if len(given) != len(self.names):
            raise ValueError(
                f"Table '{title}': {len(self.names)} columns and {len(given)} numbers of digits."
            )
        self.digits = [int(d) for d in given]

    # ---- access -------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, name: str) -> numpy.ndarray:
        """The values of one column, by name, as an array."""
        if name not in self.names:
            raise KeyError(
                f"Table '{self.title}' has no column '{name}'." + suggestion(name, self.names)
            )
        j = self.names.index(name)
        values = [row[j] for row in self.rows]
        return (
            numpy.asarray(values, dtype=float)
            if all(is_number(v) for v in values)
            else numpy.asarray(values, dtype=object)
        )

    def headers(self) -> list[str]:
        """The column names with their units, as in the CSV header."""
        return [column_header(n, u) for n, u in zip(self.names, self.units)]

    def unit(self, name: str) -> str:
        return self.units[self.names.index(name)]

    def to_dict(self) -> dict:
        return {"title": self.title, "columns": self.names, "units": self.units, "rows": self.rows}

    # ---- output -------------------------------------------------------------
    def _cell(self, value, column: int) -> str:
        if isinstance(value, (bool, numpy.bool_)):
            return "yes" if value else "no"
        if is_number(value):
            value = float(value) if not isinstance(value, (int, numpy.integer)) else int(value)
            if isinstance(value, int):
                return str(value)
            if not math.isfinite(value):
                return "-"
            return printed_number(value, self.digits[column])
        return str(value)

    def format(self, indent: int = 2) -> str:
        """The table in aligned columns: numbers right aligned, texts left
        aligned, a rule under the header."""
        headers = self.headers()
        text = [[self._cell(v, j) for j, v in enumerate(row)] for row in self.rows]
        widths = [max([len(h)] + [len(r[j]) for r in text]) for j, h in enumerate(headers)]
        numeric = [
            bool(self.rows) and all(is_number(row[j]) or row[j] is None for row in self.rows)
            for j in range(len(headers))
        ]
        pad = " " * indent

        def line(cells):
            return (
                pad
                + "  ".join(
                    c.rjust(w) if numeric[j] else c.ljust(w)
                    for j, (c, w) in enumerate(zip(cells, widths))
                )
            ).rstrip()

        out = [self.title] if self.title else []
        out += [line(headers), pad + "  ".join("-" * w for w in widths)]
        out += [line(r) for r in text]
        return "\n".join(out)

    def __str__(self) -> str:
        return self.format()

    def __repr__(self) -> str:
        return f"Table('{self.title}', {len(self.rows)} rows, columns: {', '.join(self.headers())})"

    def write_csv(self, path) -> None:
        """Write the table: one header line of names with units, then one line
        per row, numbers at full precision (a non-finite number as an empty
        field)."""

        def cell(value):
            if isinstance(value, (bool, numpy.bool_)):
                return int(value)
            if is_number(value):
                if isinstance(value, (int, numpy.integer)):
                    return int(value)
                return repr(float(value)) if math.isfinite(value) else ""
            return value

        with open(path, "w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(self.headers())
            for row in self.rows:
                writer.writerow([cell(v) for v in row])


class ResultTables:
    """The part of the result protocol that every result shares: its tables
    in ``tables`` (name -> :class:`Table`, the main table first),
    ``write_csv(path, table=None)``, which writes the main table or the one
    named, and ``write_json(path)``, which writes the ``to_dict()`` of the
    result."""

    tables: dict

    def write_json(self, path) -> None:
        """Write :meth:`to_dict` of the result to a JSON file."""
        write_json_numbers(self.to_dict(), path)

    def write_csv(self, path, table: str | None = None) -> None:
        """Write one table of the result to a CSV file: the main table by
        default, or the table named (``result.tables`` lists them)."""
        tables = self.tables
        if not tables:
            raise ValueError(f"{type(self).__name__}: the result has no table to write.")
        name = table if table is not None else next(iter(tables))
        if name not in tables:
            raise KeyError(f"{type(self).__name__}: no table '{name}'. Tables: {', '.join(tables)}")
        tables[name].write_csv(path)
