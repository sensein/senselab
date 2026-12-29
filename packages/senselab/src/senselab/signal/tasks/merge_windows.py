"""`signal.merge_windows`: intervals or events found per window, placed on the parent clock and chained per label.

The backend `numpy` and its worker (`load`, `handle`) are this module; `merge` is the operation.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy
from pydantic import Field
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Events, Intervals, Timed
from senselab_worker.faults import ContentFault

from senselab.signal.tasks import series
from senselab.signal.tasks.place import absent_spans, place
from senselab.signal.tasks.spans import merged

WORKER_MODULE = "senselab.signal.tasks.merge_windows"
SCORE = "score"
"""The value column with the score of a span."""
Scoring = Literal["agreement", "max", "mean"]
"""Where the score of a merged span comes from: its windows, or the scores of its pieces."""


class MergeWindowsParams(TaskParams):
    """Params of `signal.merge_windows`: the widest gap chained, the shortest span kept, and the score of a span."""

    gap_s: float = Field(
        ge=0,
        allow_inf_nan=False,
        description="The widest gap between two spans of one label that are chained into one, in seconds.",
        examples=[1.0],
        json_schema_extra={"contract_probe": 1.0},
    )
    min_duration_s: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
        description="The shortest chained span kept, in seconds; 0 keeps every span, points included.",
        examples=[0.5],
    )
    score: Scoring | None = Field(
        default=None,
        description="The score of a merged span. `agreement`: the number of windows that hold a piece of it, divided "
        "by the number of windows with a result that cover its middle, at most 1. `max` or `mean`: the largest or the "
        "mean of the `score` of its pieces, however long each is. None: no score, and those of the pieces are left "
        "out.",
        examples=["agreement"],
    )


@task(
    name="signal.merge_windows",
    version="2",
    kind="transform",
    absent={"elements": "accept"},
    like={"merged": "elements"},
    input_forms={"elements": "senselab.signal.tasks.forms:last_absent"},
    by_position=("elements",),
)
class MergeWindows:
    """Join the intervals or the events found in overlapping windows into one result on the windows' clock.

    `elements` holds one `Intervals` or `Events` per row of `windows` (the `extents` of `signal.crop`), its times from
    that window's start. An `Absent` element adds nothing to `merged`, as an element that found nothing adds nothing:
    `absent` tells them apart, as that of `signal.place` does. It holds the windows whose element is absent, each
    labeled `<class>:<cause>` (`content:too-long`), and is empty when none is. With every element absent `merged` is the
    first's absence. Each element is placed at its window's start (as `signal.place` places it); then the spans of each
    label that overlap or lie at most `gap_s` apart are chained into one (an event is a span of no length, and a chain
    of events is one event at its first time), and a chain shorter than `min_duration_s` is dropped. `merged` is ordered
    by time and label, and is on the elements' `time_step_ns`; elements of two kinds, on two steps, or events with
    values are refused.

    `merged` has no value columns, unless `score` asks for one, `score` (of events, their `value`). `agreement` is the
    number of windows that hold a piece of the span, divided by the number of windows with a result that cover its
    middle, or by the first number if that is larger. It says how far the windows agree, and is no confidence of a
    model: it is 1 where one window alone covers the span, so it means little where windows do not overlap. A long span
    can score 1 although windows over it found nothing, so compare the scores of spans of about the length of a window.
    `max` and `mean` join the `score` of the pieces in its unit, each piece counted once, however long it is; a span
    with a piece without score (NaN) has none, and pieces without the column are refused.
    """

    inputs = {"elements": list[Timed], "windows": Intervals}
    outputs = {"merged": Timed, "absent": Intervals}
    Params = MergeWindowsParams


@series.host_backend("signal.merge_windows", WORKER_MODULE, requirements=("numpy",), version="2")
class Numpy:
    """The merge in numpy, in integer ns."""


def _chained(
    start: numpy.ndarray, end: numpy.ndarray, label: numpy.ndarray, gap_ns: int
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Return the pieces of each label chained within `gap_ns`, by label and time, and the chain of each piece."""
    starts, ends, labels = [], [], []
    chain, chains = numpy.zeros(start.size, dtype=numpy.int64), 0
    for name in sorted(set(label.tolist())):
        mine = label == name
        s, e, lab = merged(start[mine], end[mine], label[mine], gap_ns)
        chain[mine] = chains + numpy.searchsorted(s, start[mine], side="right") - 1
        chains += s.size
        starts.append(s)
        ends.append(e)
        labels.append(lab)
    return (
        numpy.concatenate([[], *starts]).astype(numpy.int64),
        numpy.concatenate([[], *ends]).astype(numpy.int64),
        numpy.concatenate([numpy.array([], dtype=label.dtype), *labels]),
        chain,
    )


def _agreement(
    start: numpy.ndarray, end: numpy.ndarray, chain: numpy.ndarray, window: numpy.ndarray, windows: numpy.ndarray
) -> numpy.ndarray:
    """Return the number of windows that hold a piece of each chain, over that of those over its middle, at most 1.

    `chain` and `window` are the chain and the window of each piece, and `windows` the first and the last instant of
    each window that has a result, both of which it covers.
    """
    count = windows.shape[1]
    found = numpy.bincount(numpy.unique(chain * count + window) // count, minlength=start.size)
    middle = start + end  # twice the middle, a whole number of ns
    begun = numpy.searchsorted(numpy.sort(windows[0] * 2), middle, side="right")
    over = numpy.searchsorted(numpy.sort(windows[1] * 2), middle, side="left")
    share: numpy.ndarray = found / numpy.maximum(begun - over, found)
    return share


def _joined(score: Scoring, placed: Intervals | Events, chain: numpy.ndarray, count: int) -> tuple[str, numpy.ndarray]:
    """Return the unit of the `score` of the pieces, and its largest (`max`) or mean over each of the `count` chains.

    Raises:
        ContentFault: the pieces have no `score`.
    """
    if not isinstance(placed, Intervals) or placed.values is None or SCORE not in placed.value_names:
        raise ContentFault(f"the elements have no value column '{SCORE}', which score={score!r} joins")
    column = placed.value_names.index(SCORE)
    unit, given = placed.value_units[column], placed.values[:, column].astype(numpy.float64)
    if score == "mean":
        return unit, numpy.bincount(chain, given, minlength=count) / numpy.bincount(chain, minlength=count)
    largest = numpy.full(count, -numpy.inf)
    numpy.maximum.at(largest, chain, given)
    return unit, largest


def merge(
    elements: Sequence[Intervals | Events | Absent],
    windows: Intervals,
    gap_ns: int,
    min_duration_ns: int,
    score: Scoring | None = None,
) -> Intervals | Events | Absent:
    """Return `elements` placed on `windows`' clock and chained per label within `gap_ns`, at least `min_duration_ns`.

    Raises:
        ContentFault: the element count is not the window count, the present elements are of two kinds or on more
            than one time step, events carry values, or `score` joins scores and the elements have none.
    """
    if len(elements) != len(windows.start_ns):
        raise ContentFault(f"{len(elements)} elements for {len(windows.start_ns)} windows; one per window")
    present = [e for e in elements if not isinstance(e, Absent)]
    if not present:
        first = elements[0]
        assert isinstance(first, Absent)
        return first
    kinds = sorted({type(e).__name__ for e in present})
    steps = sorted({e.time_step_ns for e in present if isinstance(e, Intervals | Events)})
    if len(kinds) != 1 or len(steps) != 1:
        raise ContentFault(f"the windows hold {kinds} on time steps {steps} ns; a merge keeps one kind and one step")
    if any(isinstance(e, Events) and e.value is not None for e in present):
        raise ContentFault("events carry values; a merge of points would invent the value of a chain")
    placed: Intervals | Events = place(elements, windows)
    start, end = (placed.time_ns, placed.time_ns) if isinstance(placed, Events) else (placed.start_ns, placed.end_ns)
    s, e, lab, chain = _chained(start, end, placed.label, gap_ns)
    kept = numpy.flatnonzero(e - s >= min_duration_ns)
    kept = kept[numpy.lexsort((lab[kept], e[kept], s[kept]))]
    unit, values = None, None
    if score == "agreement":
        read = numpy.array([not isinstance(e, Absent) for e in elements])
        window = numpy.repeat(numpy.arange(len(present)), [p.label.size for p in present])
        over = numpy.stack([windows.start_ns[read], windows.end_ns[read]])
        unit, values = "ratio", _agreement(s, e, chain, window, over)[kept]
    elif score is not None:
        unit, joined = _joined(score, placed, chain, s.size)
        values = joined[kept]
    if isinstance(placed, Events):
        return Events(time_ns=s[kept], label=lab[kept], value=values, clock_id=windows.clock_id, time_step_ns=steps[0])
    return Intervals(
        start_ns=s[kept],
        end_ns=e[kept],
        label=lab[kept],
        clock_id=windows.clock_id,
        time_step_ns=steps[0],
        value_names=() if unit is None else (SCORE,),
        value_units=() if unit is None else (unit,),
        values=None if values is None else values[:, None],
    )


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: MergeWindowsParams) -> dict[str, Any]:
    elements = [series.series_of(s) for s in inputs["elements"]]
    windows = series.series_of(inputs["windows"])
    gap, shortest = series.seconds_ns(params.gap_s), series.seconds_ns(params.min_duration_s)
    return {"merged": merge(elements, windows, gap, shortest, params.score), "absent": absent_spans(elements, windows)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"merged": <wire form>, "absent": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, MergeWindowsParams, _work)
