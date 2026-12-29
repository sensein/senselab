"""`signal.summarize`: statistics of the value columns of intervals, over all rows or per label.

The backend `numpy` and its worker (`load`, `handle`) are this module; `statistic` is one statistic of one column.
"""

from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from typing import Any, Literal

import numpy
from pydantic import Field, field_validator
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_worker.faults import ContentFault

from senselab.signal.tasks import series
from senselab.signal.tasks.floor import unmeasured

WORKER_MODULE = "senselab.signal.tasks.summarize"
LEVEL_UNITS = frozenset({"dB", "dBFS"})
COUNT_UNIT = "1"
"""The unit of a `count` asked for, in `summary`."""
READINGS = "count"
"""The unit of `counts`."""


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
    """Params of `signal.summarize`: the `stats` of each column and the key `over` which rows are grouped."""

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

    @field_validator("stats")
    @classmethod
    def _each_once(cls, value: tuple[Stat, ...]) -> tuple[Stat, ...]:
        if not value or len(set(value)) != len(value):
            raise ValueError(f"stats are at least one, each once: {[str(v) for v in value]}")
        return value


@task(name="signal.summarize", version="3", kind="transform")
class Summarize:
    """Statistics of each value column of intervals, over all rows or the rows of each label.

    `summary` has a row per group, from the group's first start to its last end, labeled by the group (0 with no key),
    and a value column `<column>.<stat>` for each column, then each statistic in the order given, in the column's unit
    and `1` for `count`. `counts` has the same rows and a column `<column>.count` for each column: the number of its
    measured readings, in the unit `count`, whatever the statistics asked for. A missing reading (NaN) is left out of
    every statistic and of the counts, and so is a reading of a `dB` or `dBFS` column at `FLOOR_DBFS`, which has no
    power. A statistic of a group with none measured is NaN, in any column.
    """

    inputs = {"measures": Intervals}
    outputs = {"summary": Intervals, "counts": Intervals}
    Params = SummarizeParams


@series.host_backend("signal.summarize", WORKER_MODULE, requirements=("numpy",), version="3")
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


def statistic(x: numpy.ndarray, stat: Stat, level: bool) -> float:
    """Return `stat` of `x`, missing readings and floor-valued ones of a `level` column left out; NaN of none left."""
    x = x[~numpy.isnan(x)]
    if level:
        x = x[~unmeasured(x)]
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


def _groups(source: Intervals, over: str | None) -> list[tuple[Any, numpy.ndarray]]:
    if over is None:
        return [(0, numpy.arange(len(source.label)))]
    keys, inverse = numpy.unique(source.label, return_inverse=True)
    order = numpy.argsort(inverse, kind="stable")
    cuts = numpy.cumsum(numpy.bincount(inverse, minlength=keys.size))[:-1]
    return list(zip(keys.tolist(), numpy.split(order, cuts), strict=True))


def _columns(names: Sequence[str], units: Sequence[str], stats: Sequence[Stat]) -> list[tuple[str, str]]:
    return [
        (f"{name}.{stat}", COUNT_UNIT if stat is Stat.COUNT else unit)
        for name, unit in zip(names, units, strict=True)
        for stat in stats
    ]


def _table(
    source: Intervals, groups: Sequence[tuple[Any, numpy.ndarray]], stats: Sequence[Stat], *, by_label: bool
) -> Intervals:
    """Return a row per group of `source` with `stats` of each of its columns; labels are kept `by_label`, else 0."""
    assert source.values is not None
    rows = [
        [
            statistic(source.values[rows_of_group, j], stat, source.value_units[j] in LEVEL_UNITS)
            for j in range(len(source.value_names))
            for stat in stats
        ]
        for _, rows_of_group in groups
    ]
    columns = _columns(source.value_names, source.value_units, stats)
    return Intervals(
        start_ns=numpy.array([source.start_ns[g].min() for _, g in groups], dtype=numpy.int64),
        end_ns=numpy.array([source.end_ns[g].max() for _, g in groups], dtype=numpy.int64),
        label=numpy.array([k for k, _ in groups], dtype=source.label.dtype if by_label else numpy.int64),
        clock_id=source.clock_id,
        time_step_ns=source.time_step_ns,
        value_names=tuple(n for n, _ in columns),
        value_units=tuple(u for _, u in columns),
        values=numpy.array(rows, dtype=numpy.float64),
    )


def _work(inputs: Mapping[str, Any], params: SummarizeParams) -> dict[str, Any]:
    source = series.series_of(inputs["measures"])
    if source.values is None:
        raise ContentFault("the intervals have no value columns to summarise; signal.spectrum or signal.qc gives them")
    if not source.label.size:
        raise ContentFault("the intervals have no rows to summarise")
    groups = _groups(source, params.over)
    summary, counts = (
        _table(source, groups, stats, by_label=params.over is not None) for stats in (params.stats, (Stat.COUNT,))
    )
    return {
        "summary": summary,
        "counts": counts.model_copy(update={"value_units": (READINGS,) * len(counts.value_units)}),
    }


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"summary": <wire form>, "counts": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, SummarizeParams, _work)
