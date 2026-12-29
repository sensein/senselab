"""The rows of `Intervals` and what a rule reads of a value column: its readings, the missing ones, and a comparison."""

import operator
from collections.abc import Callable, Mapping
from typing import Any, Literal

import numpy
from senselab_core.kernel.results import Intervals
from senselab_worker.faults import ContentFault

from senselab.signal.tasks.floor import unmeasured

LEVEL_UNITS = frozenset({"dB", "dBFS"})
"""The units in which `FLOOR_DBFS` is no reading."""
RELATIVE_UNITS = "dB"
"""The unit of a `dBFS` level less another."""
Op = Literal[">", ">=", "<", "<=", "=="]
COMPARISONS: Mapping[Op, Callable[[Any, float], Any]] = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
}
"""Each operator of a rule, of a number or of an array of them with a number; exact, with no tolerance."""


def missing(readings: numpy.ndarray, unit: str) -> numpy.ndarray:
    """Return which of `readings` in `unit` are none: NaN, and `FLOOR_DBFS` in a unit of a level."""
    absent = numpy.isnan(readings)
    return numpy.asarray(absent | unmeasured(readings) if unit in LEVEL_UNITS else absent)


def column_of(source: Intervals, column: str, unit: str | None, name: str) -> tuple[numpy.ndarray, str]:
    """Return the readings of `column` of `source`, which an error calls `name`, and their unit.

    Raises:
        ContentFault: `source` has no such column, or it is in another unit than `unit`, if given.
    """
    if source.values is None or column not in source.value_names:
        raise ContentFault(f"{name} has no column {column!r}; its columns are {list(source.value_names)}")
    at = source.value_names.index(column)
    if unit not in (None, source.value_units[at]):
        raise ContentFault(f"the value is in {unit!r}, but {name}.{column} is in {source.value_units[at]!r}")
    return source.values[:, at], source.value_units[at]


def rows_of(source: Intervals, kept: numpy.ndarray) -> Intervals:
    """Return the rows of `source` that `kept` says, with their labels and values."""
    values = None if source.values is None else source.values[kept]
    rows = {name: getattr(source, name)[kept] for name in ("start_ns", "end_ns", "label")}
    return Intervals.model_validate(dict(source) | rows | {"values": values})
