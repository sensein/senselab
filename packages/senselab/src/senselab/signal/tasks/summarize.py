"""`signal.summarize`: statistics of the value columns of intervals, over all rows or per label.

The backend `numpy` and its worker (`load`, `handle`) are this module; `statistic` is one statistic of one column.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from typing import Any, Literal

import numpy
from pydantic import Field, field_validator, model_validator
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_worker.faults import ContentFault

from senselab.signal.tasks import series
from senselab.signal.tasks.columns import column_of, missing

WORKER_MODULE = "senselab.signal.tasks.summarize"
COUNT_UNIT = "1"
"""The unit of a `count` asked for, in `summary`."""
READINGS = "count"
"""The unit of `counts`."""


MISSING = "missing"
"""The label of the group of the rows without a value in `over_column`."""


class Stat(StrEnum):
    """What `signal.summarize` computes of a column."""

    MEAN = "mean"
    MEDIAN = "median"
    MIN = "min"
    MAX = "max"
    STD = "std"
    IQR = "iqr"
    COUNT = "count"


class SummarizeParams(TaskParams):
    """Params of `signal.summarize`: the `stats` of each column, and what the rows are grouped by."""

    stats: tuple[Stat, ...] = Field(
        description="`mean`, `median`, `min`, `max`, `std` (population), `iqr` (75th less 25th percentile, linear) and "
        "`count`, in the order given.",
        examples=[["mean", "std"]],
        json_schema_extra={"contract_probe": ["mean"]},
    )
    over: Literal["label"] | None = Field(
        default=None,
        description="`label`: one row per distinct label, ascending; None: one row for all rows.",
        examples=["label"],
    )
    over_column: str | None = Field(
        default=None,
        min_length=1,
        description="One row per distinct value of this column, ascending, such as the number of each person's track; "
        "rows without a value are one more group, the last.",
        examples=["track"],
    )

    @field_validator("stats")
    @classmethod
    def _each_once(cls, value: tuple[Stat, ...]) -> tuple[Stat, ...]:
        if not value or len(set(value)) != len(value):
            raise ValueError(f"stats are at least one, each once: {[str(v) for v in value]}")
        return value

    @model_validator(mode="after")
    def _one_key(self) -> "SummarizeParams":
        if self.over is not None and self.over_column is not None:
            raise ValueError("rows are grouped `over` the label or over the column `over_column`, not both")
        return self


@task(name="signal.summarize", version="4", kind="transform")
class Summarize:
    """Statistics of each value column of intervals, over all rows or those of each label or of each value of a column.

    `summary` has a row per group, from the group's first start to its last end, labeled by the group (0 with no key),
    and a value column `<column>.<stat>` for each column, then each statistic in the order given, in the column's unit
    and `1` for `count`. `counts` has the same rows and a column `<column>.count` for each column: the number of its
    measured readings, in the unit `count`, whatever the statistics asked for. A missing reading (NaN) is left out of
    every statistic and of the counts, and so is a reading of a `dB` or `dBFS` column at `FLOOR_DBFS`, which has no
    power. A statistic of a group with none measured is NaN, in any column.

    With `over_column` that column stands first in both outputs, with the value of each group and no statistics of it,
    and the label is the value as text. The rows without a value are the last group, labeled `missing`, with NaN there.
    """

    inputs = {"measures": Intervals}
    outputs = {"summary": Intervals, "counts": Intervals}
    Params = SummarizeParams


@series.host_backend("signal.summarize", WORKER_MODULE, requirements=("numpy",), version="4")
class Numpy:
    """The statistics in numpy."""


_REDUCTIONS: Mapping[Stat, Callable[[numpy.ndarray], Any]] = {
    Stat.MEAN: numpy.mean,
    Stat.MEDIAN: numpy.median,
    Stat.MIN: numpy.min,
    Stat.MAX: numpy.max,
    Stat.STD: numpy.std,
}
"""The statistics that are one numpy reduction."""


def statistic(x: numpy.ndarray, stat: Stat, unit: str) -> float:
    """Return `stat` of the readings `x` in `unit`, the missing ones left out; NaN of none left."""
    x = x[~missing(x, unit)]
    if stat is Stat.COUNT:
        return float(x.size)
    if not x.size:
        return float("nan")
    if stat in _REDUCTIONS:
        return float(_REDUCTIONS[stat](x))
    low, high = numpy.percentile(x, [25, 75])
    return float(high - low)


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


Groups = Sequence[tuple[Any, numpy.ndarray]]
"""The key of each group and the numbers of its rows."""


def _groups(keys: numpy.ndarray) -> Groups:
    """Return a group for each distinct one of `keys`, ascending; every NaN is in the last."""
    distinct, inverse = numpy.unique(keys, return_inverse=True)
    order = numpy.argsort(inverse, kind="stable")
    cuts = numpy.cumsum(numpy.bincount(inverse, minlength=distinct.size))[:-1]
    return list(zip(distinct.tolist(), numpy.split(order, cuts), strict=True))


def _text(value: float) -> str:
    """Return the label of the group of `value`: a whole number without a point, and `MISSING` for NaN."""
    if math.isnan(value):
        return MISSING
    return str(int(value)) if value.is_integer() else str(value)


def _table(
    source: Intervals, groups: Groups, labels: numpy.ndarray, stats: Sequence[Stat], key: int | None
) -> Intervals:
    """Return a row per group of `source`, labeled by `labels`, with `stats` of each column but `key`, which leads."""
    assert source.values is not None
    names, units = source.value_names, source.value_units
    measured = [j for j in range(len(names)) if j != key]
    led = [] if key is None else [key]
    rows = [
        [value for _ in led] + [statistic(source.values[g, j], stat, units[j]) for j in measured for stat in stats]
        for value, g in groups
    ]
    columns = [(names[j], units[j]) for j in led] + [
        (f"{names[j]}.{stat}", COUNT_UNIT if stat is Stat.COUNT else units[j]) for j in measured for stat in stats
    ]
    return Intervals(
        start_ns=numpy.array([source.start_ns[g].min() for _, g in groups], dtype=numpy.int64),
        end_ns=numpy.array([source.end_ns[g].max() for _, g in groups], dtype=numpy.int64),
        label=labels,
        clock_id=source.clock_id,
        time_step_ns=source.time_step_ns,
        value_names=tuple(n for n, _ in columns),
        value_units=tuple(u for _, u in columns),
        values=numpy.array(rows, dtype=numpy.float64),
    )


def _grouped(source: Intervals, params: SummarizeParams) -> tuple[Groups, numpy.ndarray, int | None]:
    """Return the groups of `source`, their labels, and the number of the column that is their key, if one is.

    Raises:
        ContentFault: `source` has no column `over_column`, or no other one.
    """
    if params.over_column is not None:
        keys, unit = column_of(source, params.over_column, None, "measures")
        if len(source.value_names) == 1:
            raise ContentFault(f"the intervals have no column to summarize beside {params.over_column!r}")
        groups = _groups(numpy.where(missing(keys, unit), numpy.nan, keys))
        labels = numpy.array([_text(value) for value, _ in groups])
        return groups, labels, source.value_names.index(params.over_column)
    if params.over is not None:
        groups = _groups(source.label)
        return groups, numpy.array([key for key, _ in groups], dtype=source.label.dtype), None
    return [(0, numpy.arange(len(source.label)))], numpy.zeros(1, dtype=numpy.int64), None


def _work(inputs: Mapping[str, Any], params: SummarizeParams) -> dict[str, Any]:
    source = series.series_of(inputs["measures"])
    if source.values is None:
        raise ContentFault("the intervals have no value columns to summarize; signal.spectrum or signal.qc gives them")
    if not source.label.size:
        raise ContentFault("the intervals have no rows to summarize")
    groups, labels, key = _grouped(source, params)
    summary, counts = (_table(source, groups, labels, stats, key) for stats in (params.stats, (Stat.COUNT,)))
    units = tuple(READINGS if j or key is None else unit for j, unit in enumerate(counts.value_units))
    return {"summary": summary, "counts": counts.model_copy(update={"value_units": units})}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"summary": <wire form>, "counts": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, SummarizeParams, _work)
