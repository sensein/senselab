"""`signal.merge_windows`: intervals found per window, placed on the parent clock and chained per label.

The backend `numpy` and its worker (`load`, `handle`) are this module; `merge` is the operation.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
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


@task(name="signal.merge_windows", version="1", kind="transform", absent={"segments": "accept"})
class MergeWindows:
    """Join the intervals found in overlapping windows into one list on the windows' clock.

    `segments` holds one element per row of `windows` (the `extents` of `signal.crop`), its times from that window's
    start; an `Absent` element adds nothing. Each element is placed at its window's start (as `signal.place` places
    it); then the spans of each label that overlap or lie at most `gap_s` apart are chained into one, and a chained
    span shorter than `min_duration_s` is dropped. The result has no value columns, is ordered by start, end and
    label, and is on the elements' `time_step_ns`; elements on two steps are refused.
    """

    inputs = {"segments": list[Intervals], "windows": Intervals}
    outputs = {"merged": Intervals}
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


def merge(segments: Sequence[Intervals | Absent], windows: Intervals, gap_ns: int, min_duration_ns: int) -> Intervals:
    """Return `segments` placed on `windows`' clock and chained per label within `gap_ns`, at least `min_duration_ns`.

    Raises:
        ContentFault: the element count is not the window count, no element is present, or the present elements are
            on more than one time step.
    """
    if len(segments) != len(windows.start_ns):
        raise ContentFault(f"{len(segments)} elements for {len(windows.start_ns)} windows; one per window")
    keep = [i for i, s in enumerate(segments) if not isinstance(s, Absent)]
    present = [segments[i] for i in keep]
    if not present:
        raise ContentFault("every window is absent; there is nothing to merge")
    steps = sorted({s.time_step_ns for s in present if isinstance(s, Intervals)})
    if len(steps) != 1:
        raise ContentFault(f"the windows' intervals are on time steps {steps} ns; a merge keeps one time step")
    placed = place(present, _rows(windows, keep))
    starts, ends, labels = [], [], []
    for label in sorted(set(placed.label.tolist())):
        mine = placed.label == label
        s, e, lab = merged(placed.start_ns[mine], placed.end_ns[mine], placed.label[mine], gap_ns)
        long_enough = e - s >= min_duration_ns
        starts.append(s[long_enough])
        ends.append(e[long_enough])
        labels.append(lab[long_enough])
    start, end = (
        numpy.concatenate([[], *starts]).astype(numpy.int64),
        numpy.concatenate([[], *ends]).astype(numpy.int64),
    )
    label = numpy.concatenate([numpy.array([], dtype=placed.label.dtype), *labels])
    order = numpy.lexsort((label, end, start))
    return Intervals(
        start_ns=start[order], end_ns=end[order], label=label[order], clock_id=windows.clock_id, time_step_ns=steps[0]
    )


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: MergeWindowsParams) -> dict[str, Any]:
    segments = [series.series_of(s) for s in inputs["segments"]]
    windows = series.series_of(inputs["windows"])
    gap, shortest = series.seconds_ns(params.gap_s), series.seconds_ns(params.min_duration_s)
    return {"merged": merge(segments, windows, gap, shortest)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"merged": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, MergeWindowsParams, _work)
