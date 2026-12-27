"""`signal.place`: timed results of cropped elements put back on the clock of the spans they were cropped at.

The backend `numpy` and its worker (`load`, `handle`) are this module; `place` is the join of results
and `absent_spans` names the spans of those that are absent.
"""

from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Events, Intervals, Timed, Transcript
from senselab_core.kernel.time import Span, TimeAnchor, TimeMap, rebind
from senselab_worker.faults import ContentFault

from senselab.languages import UNDETERMINED
from senselab.signal.tasks import series

WORKER_MODULE = "senselab.signal.tasks.place"


class PlaceParams(TaskParams):
    """Params of `signal.place`: none."""


@task(
    name="signal.place",
    version="3",
    kind="transform",
    absent={"elements": "accept"},
    like={"placed": "elements"},
    input_forms={"elements": "senselab.signal.tasks.forms:last_absent"},
    by_position=("elements",),
)
class Place:
    """Join timed results, one per span of `spans`, with each result's times moved by its span's start.

    `spans` are the `extents` of `signal.crop`. The `i`th element is placed at the start of the `i`th span and its times
    become times on the spans' clock. The joined result `placed` is on the coarsest `time_step_ns` of its elements, of
    the elements' type: `Intervals`, `Events` or `Transcript`, whose extent covers every element's, and whose language
    is the one its elements with text agree on, or `und`. A result with no times is joined as it is. An `Absent` element
    adds nothing to `placed`, as an element that found nothing adds nothing: `absent` tells them apart. It holds the
    spans whose element is absent, each labeled `<class>:<cause>` (`content:not-measured`), and is empty when none is.
    With every element absent `placed` is the first's absence.
    """

    inputs = {"elements": list[Timed], "spans": Intervals}
    outputs = {"placed": Timed, "absent": Intervals}
    Params = PlaceParams


@series.host_backend("signal.place", WORKER_MODULE, requirements=("numpy",), version="3")
class Numpy:
    """The join in numpy."""


def _clock(element: object) -> str | None:
    """Return the clock `element`'s times are on, None when it has no timed content."""
    if isinstance(element, Intervals | Events):
        return element.clock_id
    return element.extent.clock_id if isinstance(element, Transcript) and element.extent is not None else None


def _moved(element: Any, start_ns: int, clock: str) -> Any:  # noqa: ANN401
    source = _clock(element)
    if source is None:
        return element
    timemap = TimeMap(source=source, target=clock, offset_ns=start_ns)
    return rebind(
        element,
        TimeAnchor(clock_id=source, absolute_start_ns=None),
        TimeAnchor(clock_id=clock, absolute_start_ns=None),
        timemap,
    )


def _steps(moved: Sequence[Any]) -> int | None:
    steps = [e.time_step_ns for e in moved if e.time_step_ns is not None]
    return max(steps) if steps else None


def _joined_intervals(moved: Sequence[Intervals], clock: str, step: int) -> Intervals:
    first = moved[0]
    if any((e.value_names, e.value_units) != (first.value_names, first.value_units) for e in moved):
        raise ContentFault("intervals carry different value columns in different elements; a join would invent them")
    return Intervals(
        start_ns=numpy.concatenate([e.start_ns for e in moved]),
        end_ns=numpy.concatenate([e.end_ns for e in moved]),
        label=numpy.concatenate([e.label for e in moved]),
        clock_id=clock,
        time_step_ns=step,
        value_names=first.value_names,
        value_units=first.value_units,
        values=None
        if first.values is None
        else numpy.concatenate(cast(list[numpy.ndarray], [e.values for e in moved])),
    )


def _joined_events(moved: Sequence[Events], clock: str, step: int) -> Events:
    values = [e.value for e in moved]
    if any(v is None for v in values) and any(v is not None for v in values):
        raise ContentFault("events carry a value in some elements and none in others; a join would invent them")
    return Events(
        time_ns=numpy.concatenate([e.time_ns for e in moved]),
        label=numpy.concatenate([e.label for e in moved]),
        value=None if values[0] is None else numpy.concatenate(cast(list[numpy.ndarray], values)),
        clock_id=clock,
        time_step_ns=step,
    )


def _joined_transcript(moved: Sequence[Transcript], clock: str, step: int | None) -> Transcript:
    extents = [e.extent for e in moved if e.extent is not None]
    extent = (
        Span(start_ns=min(x.start_ns for x in extents), end_ns=max(x.end_ns for x in extents), clock_id=clock)
        if extents
        else None
    )
    languages = {e.language for e in moved if e.segments}
    return Transcript(
        segments=tuple(s for e in moved for s in e.segments),
        extent=extent,
        time_step_ns=step,
        language=None if None in languages else UNDETERMINED if len(languages) > 1 else next(iter(languages), None),
    )


def absent_spans(elements: Sequence[Any], spans: Intervals) -> Intervals:
    """Return the spans of `spans` whose element, the `i`th of `elements`, is `Absent`, labelled `<class>:<cause>`."""
    missing = [(i, f"{e.cause_class}:{e.cause}") for i, e in enumerate(elements) if isinstance(e, Absent)]
    rows = numpy.array([i for i, _ in missing], dtype=numpy.int64)
    return Intervals(
        start_ns=spans.start_ns[rows],
        end_ns=spans.end_ns[rows],
        label=numpy.array([cause for _, cause in missing], dtype=str),
        clock_id=spans.clock_id,
        time_step_ns=spans.time_step_ns,
    )


def place(elements: Sequence[Any], spans: Intervals) -> Any:  # noqa: ANN401
    """Return `elements` joined, the `i`th moved by the start of the `i`th span of `spans` onto its clock.

    An `Absent` element is left out (`absent_spans` names it); with every element absent the result is the first.

    Raises:
        ContentFault: there is no element, their count is not the spans', they are not of one type of
            `Intervals`, `Events` and `Transcript`, or events carry values in some elements only.
    """
    if not elements:
        raise ContentFault("no element to place")
    if len(elements) != len(spans.start_ns):
        raise ContentFault(f"{len(elements)} elements for {len(spans.start_ns)} spans; place takes one per span")
    starts = [int(s) for e, s in zip(elements, spans.start_ns.tolist(), strict=True) if not isinstance(e, Absent)]
    elements = [e for e in elements if not isinstance(e, Absent)] or elements[:1]
    if not starts:
        return elements[0]
    kind = type(elements[0])
    if kind not in (Intervals, Events, Transcript):
        raise ContentFault(f"{kind.__name__} has no times to place")
    if any(type(e) is not kind for e in elements):
        raise ContentFault(
            f"elements are of more than one type, {sorted({type(e).__name__ for e in elements})}; place takes one type"
        )
    moved = [_moved(e, s, spans.clock_id) for e, s in zip(elements, starts, strict=True)]
    step = _steps(moved)
    if kind is Transcript:
        return _joined_transcript(moved, spans.clock_id, step)
    assert step is not None
    return (_joined_intervals if kind is Intervals else _joined_events)(moved, spans.clock_id, step)


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: PlaceParams) -> dict[str, Any]:
    elements = [series.series_of(e) for e in inputs["elements"]]
    spans = series.series_of(inputs["spans"])
    return {"placed": place(elements, spans), "absent": absent_spans(elements, spans)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"placed": <wire form>, "absent": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, PlaceParams, _work)
