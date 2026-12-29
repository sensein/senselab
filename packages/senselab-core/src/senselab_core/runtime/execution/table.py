"""An output of every record as a table: by one rule, from the fields the output's type declares, to rows."""

import csv
from collections.abc import Iterable, Mapping
from os import PathLike
from typing import Any, Final

import numpy

from senselab_core.kernel._base import Frozen
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.option_probabilities import OptionProbabilities
from senselab_core.kernel.results import Annotation, Events, Intervals, Metric, TextSpans, Transcript
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.time import Span
from senselab_core.kernel.wire import from_wire_form

TABLED: Final = (Annotation, Events, Intervals, Metric, OptionProbabilities, PlainText, TextSpans, Transcript)
"""The types whose values are rows."""


class Table(list[dict[str, Any]]):
    """Rows, each a mapping of column to value, with the table's `columns` in order; a missing value is None."""

    def __init__(self, rows: Iterable[dict[str, Any]], columns: Iterable[str]) -> None:
        """Hold `rows`, each with every one of `columns`, in their order."""
        self.columns = tuple(columns)
        super().__init__({**dict.fromkeys(self.columns), **row} for row in rows)

    def to_csv(self, path: str | PathLike[str]) -> None:
        """Write the table to `path`, a header and a line for each row; a missing value is empty."""
        with open(path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, self.columns)
            writer.writeheader()
            writer.writerows(self)


def _plain(values: numpy.ndarray) -> list[Any]:
    return [None if v != v else v for v in values.tolist()]  # noqa: PLR0124 - only NaN is not itself


def _named(name: str, values: list[Any]) -> tuple[str, list[Any]]:
    """Return column `name` of `values`, times in ns as seconds."""
    if name.endswith("_ns"):
        return f"{name[:-3]}_s", [None if v is None else v / 1e9 for v in values]
    return name, values


def _one(value: Frozen) -> dict[str, Any]:
    """Return the single values among the fields of `value`, a span as its times."""
    row: dict[str, Any] = {}
    for name in type(value).model_fields:
        held = getattr(value, name)
        if name in {"format", "identity"} or isinstance(held, tuple):
            continue
        if isinstance(held, Span) or name == "span":
            row |= {f"{end}_s": None if held is None else getattr(held, f"{end}_ns") / 1e9 for end in ("start", "end")}
        else:
            row[name] = held
    return row


def _columns(value: object) -> dict[str, list[Any]]:
    """Return the columns of `value`: its arrays, each a column, its segments, each a row, or the one row it is.

    Raises:
        TypeError: its type has no rows.
    """
    if isinstance(value, str | int | float):
        return {"value": [value]}
    if not isinstance(value, TABLED):
        raise TypeError(type(value).__name__)
    if isinstance(value, Transcript):
        rows = [_one(segment) for segment in value.segments]
        return {name: [row[name] for row in rows] for name in ("text", "start_s", "end_s", "confidence")}
    held = {name: getattr(value, name) for name in type(value).model_fields}
    arrays = {name: v for name, v in held.items() if isinstance(v, numpy.ndarray)}
    if not arrays:
        return {name: [v] for name, v in _one(value).items()}
    found = dict(_named(name, _plain(v)) for name, v in arrays.items() if v.ndim == 1)
    if isinstance(value, Intervals) and value.values is not None:
        for name, column in zip(value.value_names, value.values.T, strict=True):
            found[f"value_{name}" if name in found else name] = _plain(column)
    return found


def rows_of(output: object, first: Mapping[str, object]) -> Table:
    """Return the rows of `output`, as a run holds it, each beginning with `first`; an item of a list is numbered.

    Raises:
        TypeError: it is of a type that has no rows, which the message is.
    """
    listed = isinstance(output, list | tuple)
    items: Iterable[object] = output if isinstance(output, list | tuple) else [output]
    names = dict.fromkeys([*first, *(["item"] if listed else [])])
    rows: list[dict[str, Any]] = []
    for i, held in enumerate(items):
        value = from_wire_form(held) if isinstance(held, Mapping) and "format" in held else held
        if isinstance(value, Absent):
            continue
        columns = _columns(value)
        begin = {**first, **({"item": i} if listed else {})}
        rows += [{**begin, **dict(zip(columns, row, strict=True))} for row in zip(*columns.values(), strict=True)]
        names |= dict.fromkeys(columns)
    return Table(rows, names)
