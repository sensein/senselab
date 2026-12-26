"""Labelled rows with named columns: what the tasks over speaker-labelled `Intervals` read and write."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy
from senselab_core.kernel.results import Intervals
from senselab_worker.units import NS_PER_S

Columns = Mapping[str, tuple[str, Sequence[float] | numpy.ndarray]]
"""Each column's unit and values, by name, in order."""

EMBEDDED = "embedded"
"""The column that is 1 on a turn lying wholly inside another speaker's turn."""
BACKCHANNEL = "backchannel"
"""The column that is 1 on a listener's short response that takes no turn."""
SPEECH = "speech_s"
"""The column that holds the seconds a turn's speaker spoke in it, its pauses left out."""
ENDS_IN_QUESTION = "ends_in_question"
"""The column that is 1 on a turn whose last utterance is a question."""
SECONDS_PER_MINUTE = 60.0


def table(
    start_ns: Sequence[int] | numpy.ndarray,
    end_ns: Sequence[int] | numpy.ndarray,
    label: numpy.ndarray,
    columns: Columns,
    source: Intervals,
) -> Intervals:
    """Return the rows `[start_ns[i], end_ns[i])` labelled `label`, with `columns`, on `source`'s clock and step."""
    rows = [numpy.asarray(values, dtype=numpy.float64) for _, values in columns.values()]
    return Intervals(
        start_ns=numpy.asarray(start_ns, dtype=numpy.int64),
        end_ns=numpy.asarray(end_ns, dtype=numpy.int64),
        label=label,
        clock_id=source.clock_id,
        time_step_ns=source.time_step_ns,
        value_names=tuple(columns),
        value_units=tuple(unit for unit, _ in columns.values()),
        values=numpy.stack(rows, axis=1),
    )


def column(rows: Intervals, name: str) -> numpy.ndarray:
    """Return the values of column `name` of `rows`, all NaN when it has none."""
    if rows.values is None or name not in rows.value_names:
        return numpy.full(len(rows.start_ns), numpy.nan)
    return rows.values[:, rows.value_names.index(name)]


def flagged(rows: Intervals, name: str) -> numpy.ndarray:
    """Return which rows hold 1 in column `name`; none when there is no such column."""
    held: numpy.ndarray = column(rows, name) == 1.0
    return held


def seconds(ns: Any) -> Any:  # noqa: ANN401 - an integer or an integer array, to a float or a float array
    """Return `ns` in seconds."""
    return ns / NS_PER_S


def speakers_of(label: numpy.ndarray) -> numpy.ndarray:
    """Return the distinct labels in the order they first occur."""
    distinct, first = numpy.unique(label, return_index=True)
    return distinct[numpy.argsort(first)]


def per_speaker(
    speakers: numpy.ndarray, columns: Mapping[str, tuple[str, Callable[[Any], float]]], source: Intervals
) -> Intervals:
    """Return one row per speaker of `speakers`, each column its function of the speaker.

    Every row spans from the first start to the last end of `source`.
    """
    start, end = extent_ns(source)
    return table(
        [start] * len(speakers),
        [end] * len(speakers),
        speakers,
        {name: (unit, [of(s) for s in speakers]) for name, (unit, of) in columns.items()},
        source,
    )


def extent_ns(rows: Intervals) -> tuple[int, int]:
    """Return the first start and the last end of `rows`, both 0 when there is none."""
    return (int(rows.start_ns.min()), int(rows.end_ns.max())) if len(rows.start_ns) else (0, 0)


def minutes_of(rows: Intervals) -> float:
    """Return the minutes from the first start to the last end of `rows`."""
    start, end = extent_ns(rows)
    return float(seconds(end - start)) / SECONDS_PER_MINUTE


def ratio(numerator: float, denominator: float) -> float:
    """Return `numerator / denominator`, NaN when the denominator is 0."""
    return float(numerator) / float(denominator) if denominator else float("nan")


def mean(values: numpy.ndarray) -> float:
    """Return the mean of `values`, NaN when there is none."""
    return float(numpy.mean(values)) if len(values) else float("nan")


def median(values: numpy.ndarray) -> float:
    """Return the median of `values`, NaN when there is none."""
    return float(numpy.median(values)) if len(values) else float("nan")


def sample_sd(values: numpy.ndarray) -> float:
    """Return the sample standard deviation of `values`, NaN below two of them."""
    return float(numpy.std(values, ddof=1)) if len(values) > 1 else float("nan")
