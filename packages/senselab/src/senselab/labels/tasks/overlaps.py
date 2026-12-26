"""`labels.overlaps`: where two speakers' spans overlap, and who keeps speaking."""

from collections.abc import Mapping
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals

from senselab.labels.tasks import _table
from senselab.labels.tasks._settings import SETTINGS, SETTINGS_FILE
from senselab.signal.tasks import series

WORKER_MODULE = "senselab.labels.tasks.overlaps"
BACKCHANNEL, NON_COMPETITIVE, COMPETITIVE = "backchannel", "non_competitive", "competitive"


class OverlapsParams(TaskParams):
    """Params of `labels.overlaps`: the windows, in seconds, that tell competitive overlaps and their outcome."""

    terminal_window_s: float = Field(
        default=SETTINGS["terminal_window_s"],
        ge=0,
        allow_inf_nan=False,
        description="An overlap starting within this of the end of the span it overlaps is not competitive.",
    )
    yield_window_s: float = Field(
        default=SETTINGS["yield_window_s"],
        ge=0,
        allow_inf_nan=False,
        description="The speaker overlapped yields when their span ends within this of the overlap's start.",
    )


@task(
    name="labels.overlaps",
    version="1",
    kind="transform",
    data_sources=(SETTINGS_FILE,),
    input_forms={"spans": "senselab.labels.tasks.forms:overlapping"},
)
class Overlaps:
    """Find and classify the overlaps between spans of different speakers, such as inter-pausal units.

    `overlaps` has one row per overlapping pair, over the overlap: `holder` and `overlapper` are the rows of `spans`,
    the holder's starting first. Its label is `backchannel` when either span holds 1 in a column `backchannel`,
    `non_competitive` when it starts near the end of the holder's span, else `competitive`; `yielded` is 1 when the
    holder of a competitive overlap stopped and the overlapper outlasted them, 0 when not, NaN on the others.
    `by_speaker` has one row per speaker: their overlaps, the competitive ones they made and received, how many of
    each took the floor, and `floor_holding_index`, the share of their competitive overlaps they came out of speaking.

    Limits: every row is held in memory, so memory use grows with their number.
    """

    inputs = {"spans": Intervals}
    outputs = {"overlaps": Intervals, "by_speaker": Intervals}
    Params = OverlapsParams


@series.host_backend("labels.overlaps", WORKER_MODULE, requirements=("numpy",), data_sources=(SETTINGS_FILE,))
class Numpy:
    """A sweep over the spans in start order, in numpy."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state."""
    series.check_init("numpy", init)


def _pairs(spans: Intervals) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return the rows of every overlapping pair of two speakers, the earlier starting first, by overlap start."""
    order = numpy.argsort(spans.start_ns, kind="stable")
    order = order[spans.end_ns[order] > spans.start_ns[order]]
    starts, ends = spans.start_ns[order], spans.end_ns[order]
    last = numpy.searchsorted(starts, ends, side="left")
    count = last - numpy.arange(len(order)) - 1
    holder = numpy.repeat(numpy.arange(len(order)), count)
    within = numpy.arange(len(holder)) - numpy.repeat(numpy.cumsum(count) - count, count)
    over = holder + 1 + within
    keep = spans.label[order[holder]] != spans.label[order[over]]
    holder, over = holder[keep], over[keep]
    by_start = numpy.lexsort((over, holder, starts[over]))
    return order[holder[by_start]], order[over[by_start]]


def overlaps(spans: Intervals, terminal_ns: int, yield_ns: int) -> Intervals:
    """Return a row per overlap of two speakers' spans, labelled and with its outcome."""
    holder, over = _pairs(spans)
    onset = spans.start_ns[over]
    soft = _table.flagged(spans, _table.BACKCHANNEL)
    kind = numpy.where(spans.end_ns[holder] - onset <= terminal_ns, NON_COMPETITIVE, COMPETITIVE)
    kind = numpy.where(soft[holder] | soft[over], BACKCHANNEL, kind).astype(str)
    yielded = (spans.end_ns[holder] - onset <= yield_ns) & (spans.end_ns[over] > spans.end_ns[holder])
    return _table.table(
        onset,
        numpy.minimum(spans.end_ns[holder], spans.end_ns[over]),
        kind,
        {
            "holder": ("index", holder),
            "overlapper": ("index", over),
            "yielded": ("1", numpy.where(kind == COMPETITIVE, yielded, numpy.nan)),
        },
        spans,
    )


def by_speaker(spans: Intervals, found: Intervals) -> Intervals:
    """Return each speaker's overlaps, and the competitive ones they made and received."""
    holder, over = (spans.label[_table.column(found, name).astype(numpy.int64)] for name in ("holder", "overlapper"))
    competitive, yielded = found.label == COMPETITIVE, _table.flagged(found, "yielded")

    def kept(speaker: object) -> float:
        won = numpy.sum((over == speaker) & yielded) + numpy.sum((holder == speaker) & competitive & ~yielded)
        return _table.ratio(won, numpy.sum(((over == speaker) | (holder == speaker)) & competitive))

    return _table.per_speaker(
        _table.speakers_of(spans.label),
        {
            "overlaps": ("count", lambda s: numpy.sum((holder == s) | (over == s))),
            "interruptions_made": ("count", lambda s: numpy.sum((over == s) & competitive)),
            "interruptions_made_successful": ("count", lambda s: numpy.sum((over == s) & yielded)),
            "interruptions_received": ("count", lambda s: numpy.sum((holder == s) & competitive)),
            "interruptions_received_successful": ("count", lambda s: numpy.sum((holder == s) & yielded)),
            "floor_holding_index": ("1", kept),
        },
        spans,
    )


def _work(inputs: Mapping[str, Any], params: OverlapsParams) -> dict[str, Any]:
    spans = series.series_of(inputs["spans"])
    found = overlaps(spans, series.seconds_ns(params.terminal_window_s), series.seconds_ns(params.yield_window_s))
    return {"overlaps": found, "by_speaker": by_speaker(spans, found)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"overlaps", "by_speaker"}}` of wire forms per item, or its error."""
    return series.run_items(items, params, OverlapsParams, _work)
