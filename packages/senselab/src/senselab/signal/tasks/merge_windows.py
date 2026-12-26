"""`signal.merge_windows`: intervals or events found per window, placed on the parent clock and chained per label.

The backend `numpy` and its worker (`load`, `handle`) are this module; `merge` is the operation.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Events, Intervals, Timed
from senselab_worker.faults import ContentFault

from senselab.signal.tasks import series
from senselab.signal.tasks.place import place
from senselab.signal.tasks.spans import merged

WORKER_MODULE = "senselab.signal.tasks.merge_windows"


class MergeWindowsParams(TaskParams):
    """Params of `signal.merge_windows`: the widest gap chained, `gap_s`, and the shortest span kept."""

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


@task(
    name="signal.merge_windows",
    version="1",
    kind="transform",
    absent={"elements": "accept"},
    like={"merged": "elements"},
)
class MergeWindows:
    """Join the intervals or the events found in overlapping windows into one result on the windows' clock.

    `elements` holds one `Intervals` or `Events` per row of `windows` (the `extents` of `signal.crop`), its times from
    that window's start; an `Absent` element adds nothing, and with every element absent the result is the first's
    absence. Each element is placed at its window's start (as `signal.place` places it); then the spans of each label
    that overlap or lie at most `gap_s` apart are chained into one (an event is a span of no length, and a chain of
    events is one event at its first time), and a chain shorter than `min_duration_s` is dropped. The result has no
    value columns, is ordered by time and label, and is on the elements' `time_step_ns`; elements of two kinds, on two
    steps, or events with values are refused.
    """

    inputs = {"elements": list[Timed], "windows": Intervals}
    outputs = {"merged": Timed}
    Params = MergeWindowsParams


@series.host_backend("signal.merge_windows", WORKER_MODULE, requirements=("numpy",))
class Numpy:
    """The merge in numpy, in integer ns."""


def _rows(windows: Intervals, keep: Sequence[int]) -> Intervals:
    at = numpy.asarray(keep, dtype=numpy.int64)
    return Intervals(
        start_ns=windows.start_ns[at],
        end_ns=windows.end_ns[at],
        label=windows.label[at],
        clock_id=windows.clock_id,
        time_step_ns=windows.time_step_ns,
    )


def _chained(
    start: numpy.ndarray, end: numpy.ndarray, label: numpy.ndarray, gap_ns: int, min_duration_ns: int
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Return the spans of each label chained within `gap_ns`, at least `min_duration_ns` long, by time and label."""
    starts, ends, labels = [], [], []
    for name in sorted(set(label.tolist())):
        mine = label == name
        s, e, lab = merged(start[mine], end[mine], label[mine], gap_ns)
        long_enough = e - s >= min_duration_ns
        starts.append(s[long_enough])
        ends.append(e[long_enough])
        labels.append(lab[long_enough])
    s = numpy.concatenate([[], *starts]).astype(numpy.int64)
    e = numpy.concatenate([[], *ends]).astype(numpy.int64)
    lab = numpy.concatenate([numpy.array([], dtype=label.dtype), *labels])
    order = numpy.lexsort((lab, e, s))
    return s[order], e[order], lab[order]


def merge(
    elements: Sequence[Intervals | Events | Absent], windows: Intervals, gap_ns: int, min_duration_ns: int
) -> Intervals | Events | Absent:
    """Return `elements` placed on `windows`' clock and chained per label within `gap_ns`, at least `min_duration_ns`.

    Raises:
        ContentFault: the element count is not the window count, the present elements are of two kinds or on more
            than one time step, or events carry values.
    """
    if len(elements) != len(windows.start_ns):
        raise ContentFault(f"{len(elements)} elements for {len(windows.start_ns)} windows; one per window")
    keep = [i for i, s in enumerate(elements) if not isinstance(s, Absent)]
    if not keep:
        first = elements[0]
        assert isinstance(first, Absent)
        return first
    present = [elements[i] for i in keep]
    kinds = sorted({type(e).__name__ for e in present})
    steps = sorted({e.time_step_ns for e in present if isinstance(e, Intervals | Events)})
    if len(kinds) != 1 or len(steps) != 1:
        raise ContentFault(f"the windows hold {kinds} on time steps {steps} ns; a merge keeps one kind and one step")
    if any(isinstance(e, Events) and e.value is not None for e in present):
        raise ContentFault("events carry values; a merge of points would invent the value of a chain")
    placed = place(present, _rows(windows, keep))
    if isinstance(placed, Events):
        s, _, lab = _chained(placed.time_ns, placed.time_ns, placed.label, gap_ns, min_duration_ns)
        return Events(time_ns=s, label=lab, value=None, clock_id=windows.clock_id, time_step_ns=steps[0])
    s, e, lab = _chained(placed.start_ns, placed.end_ns, placed.label, gap_ns, min_duration_ns)
    return Intervals(start_ns=s, end_ns=e, label=lab, clock_id=windows.clock_id, time_step_ns=steps[0])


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
    return {"merged": merge(elements, windows, gap, shortest)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"merged": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, MergeWindowsParams, _work)
