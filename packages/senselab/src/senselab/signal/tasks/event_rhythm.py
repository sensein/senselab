"""`signal.event_rhythm`: the intervals between the starts of events, and how steady they are.

The backend `numpy` and its worker (`load`, `handle`) are this module; `rhythm` is the measure.
"""

from collections.abc import Mapping
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.signal.tasks.event_rhythm"


class EventRhythmParams(TaskParams):
    """Params of `signal.event_rhythm`: how near the median an interval may be, and the time looked at."""

    tolerance_s: float = Field(
        ge=0,
        allow_inf_nan=False,
        description="How far from the median interval an interval may be and still count as near it, in seconds.",
        examples=[0.1],
        json_schema_extra={"contract_probe": 0.1},
    )
    observed_s: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="The length, in seconds, of the stretch that was looked at for events. None: the rate is missing, "
        "never over the time between the first and the last event.",
        examples=[60.0],
    )


@task(name="signal.event_rhythm", version="1", kind="transform")
class EventRhythm:
    """The intervals between the starts of events, and how steady they are.

    `spans` are events as spans: the start of each is an event time, and the length of a span is not used. `intervals`
    has one row per interval between the starts of two events in time order, from the first start to the next,
    labeled by the first event, with `interval_s` in seconds and `near_median` (1 when the interval is within
    `tolerance_s` of the median interval, else 0). `summary` has one row, over the spans, with `count` (the events),
    `rate_per_min` (the count times 60 over `observed_s`, NaN when `observed_s` is not given), `interval_median_s`,
    `interval_iqr_s` (the 75th less the 25th percentile, linear) and `near_median_share` (the share of intervals
    within `tolerance_s` of the median). With fewer than two events there is no interval: `intervals` is empty and
    the median, IQR and near share are NaN, not 0.
    """

    inputs = {"spans": Intervals}
    outputs = {"intervals": Intervals, "summary": Intervals}
    Params = EventRhythmParams


@series.host_backend("signal.event_rhythm", WORKER_MODULE, requirements=("numpy",))
class Numpy:
    """The intervals and their statistics in numpy."""


def rhythm(spans: Intervals, tolerance_s: float, observed_s: float | None) -> tuple[Intervals, Intervals]:
    """Return the intervals between the starts of `spans` and their summary.

    The starts are put in time order. `tolerance_s` is the widest distance from the median interval that still
    counts as near it, and `observed_s`, when given, is the length of the stretch looked at, for the rate.

    Raises:
        ContentFault: the starts lie further apart than `observed_s`.
    """
    order = numpy.argsort(spans.start_ns, kind="stable")
    starts = spans.start_ns[order]
    if observed_s is not None and starts.size and int(starts[-1] - starts[0]) > series.seconds_ns(observed_s):
        apart = float(starts[-1] - starts[0]) / NS_PER_S
        raise ContentFault(f"the events start up to {apart:g} s apart, more than `observed_s`, {observed_s:g}")
    gaps_ns = numpy.diff(starts)
    gaps_s = gaps_ns / NS_PER_S
    if gaps_ns.size:
        median_ns = float(numpy.median(gaps_ns))
        median = median_ns / NS_PER_S
        low, high = numpy.percentile(gaps_s, [25, 75])
        near = numpy.abs(gaps_ns.astype(numpy.float64) - median_ns) <= series.seconds_ns(tolerance_s)
        iqr, share = float(high - low), float(near.mean())
        flags = near.astype(numpy.float64)
    else:
        median, iqr, share, flags = float("nan"), float("nan"), float("nan"), numpy.empty(0, dtype=numpy.float64)
    intervals = Intervals(
        start_ns=starts[:-1].astype(numpy.int64),
        end_ns=starts[1:].astype(numpy.int64),
        label=spans.label[order[:-1]],
        clock_id=spans.clock_id,
        time_step_ns=spans.time_step_ns,
        value_names=("interval_s", "near_median"),
        value_units=("s", "1"),
        values=numpy.stack([gaps_s, flags], axis=1) if gaps_s.size else numpy.empty((0, 2), dtype=numpy.float64),
    )
    rate = len(starts) * 60.0 / observed_s if observed_s is not None else float("nan")
    start, end = (int(starts[0]), int(spans.end_ns.max())) if len(starts) else (0, 0)
    summary = Intervals(
        start_ns=numpy.array([start], dtype=numpy.int64),
        end_ns=numpy.array([end], dtype=numpy.int64),
        label=numpy.array([0], dtype=numpy.int64),
        clock_id=spans.clock_id,
        time_step_ns=spans.time_step_ns,
        value_names=("count", "rate_per_min", "interval_median_s", "interval_iqr_s", "near_median_share"),
        value_units=("count", "1/min", "s", "s", "1"),
        values=numpy.array([[len(starts), rate, median, iqr, share]], dtype=numpy.float64),
    )
    return intervals, summary


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: EventRhythmParams) -> dict[str, Any]:
    found, summary = rhythm(series.series_of(inputs["spans"]), params.tolerance_s, params.observed_s)
    return {"intervals": found, "summary": summary}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"intervals": <wire form>, "summary": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, EventRhythmParams, _work)
