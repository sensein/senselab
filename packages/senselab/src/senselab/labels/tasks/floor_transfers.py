"""`labels.floor_transfers`: the offset between one speaker's turn and the next speaker's.

A row that holds 1 in a column `embedded` or `backchannel` takes no floor and is left out.
"""

from collections.abc import Mapping
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals

from senselab.labels.tasks import _table
from senselab.labels.tasks._settings import SETTINGS, SETTINGS_FILE
from senselab.signal.tasks import series

WORKER_MODULE = "senselab.labels.tasks.floor_transfers"
GAP, OVERLAP, NEITHER = "gap", "overlap", "no_gap_no_overlap"


class FloorTransfersParams(TaskParams):
    """Params of `labels.floor_transfers`: the offset that counts as neither gap nor overlap."""

    no_gap_no_overlap_s: float = Field(
        default=SETTINGS["no_gap_no_overlap_s"],
        ge=0,
        allow_inf_nan=False,
        description="An offset closer to 0 than this, in seconds, is neither a gap nor an overlap.",
    )


@task(name="labels.floor_transfers", version="1", kind="transform", data_sources=(SETTINGS_FILE,))
class FloorTransfers:
    """Measure the gap or overlap at every change of speaker between consecutive turns.

    `transfers` has one row per change, over the gap or the overlap, labelled `gap`, `overlap` or `no_gap_no_overlap`:
    `offset_s` is the next turn's start less the previous turn's end (negative in an overlap), `from_turn` and
    `to_turn` are the rows of `turns`, and `after_question` is the previous turn's `ends_in_question`, NaN when that
    is missing or `turns` has no such column. `by_speaker` has one row per speaker, over the changes that gave them the
    floor: their count, the mean and median offset, the share of each label, and the same for the changes after a
    question.
    `answers` is NaN when it is not known of each of them whether it followed one.

    Limits: the mean and median offset of the answers cover the changes known to follow a question only. Where
    `ends_in_question` is missing, an answer may be left out of them, and `answers` is NaN to say so. Every row is held
    in memory, so memory use grows with their number.
    """

    inputs = {"turns": Intervals}
    outputs = {"transfers": Intervals, "by_speaker": Intervals}
    Params = FloorTransfersParams


@series.host_backend("labels.floor_transfers", WORKER_MODULE, requirements=("numpy",), data_sources=(SETTINGS_FILE,))
class Numpy:
    """The offsets between consecutive turns, in numpy."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state."""
    series.check_init("numpy", init)


def floor_transfers(turns: Intervals, closest_ns: int) -> Intervals:
    """Return a row per change of speaker between consecutive turns; an offset under `closest_ns` is no gap."""
    floor = numpy.flatnonzero(~(_table.flagged(turns, _table.EMBEDDED) | _table.flagged(turns, _table.BACKCHANNEL)))
    floor = floor[numpy.argsort(turns.start_ns[floor], kind="stable")]
    changes = numpy.flatnonzero(turns.label[floor[1:]] != turns.label[floor[:-1]])
    before, after = floor[changes], floor[changes + 1]
    offset = turns.start_ns[after] - turns.end_ns[before]
    kind = numpy.where(offset > 0, GAP, OVERLAP)
    kind = numpy.where(numpy.abs(offset) < closest_ns, NEITHER, kind).astype(str)
    return _table.table(
        numpy.minimum(turns.end_ns[before], turns.start_ns[after]),
        numpy.maximum(turns.end_ns[before], turns.start_ns[after]),
        kind,
        {
            "offset_s": ("s", _table.seconds(offset)),
            "from_turn": ("index", before),
            "to_turn": ("index", after),
            "after_question": ("1", _table.column(turns, _table.ENDS_IN_QUESTION)[before]),
        },
        turns,
    )


def by_speaker(turns: Intervals, transfers: Intervals) -> Intervals:
    """Return each speaker's offsets over the transfers that gave them the floor."""
    taker = turns.label[_table.column(transfers, "to_turn").astype(numpy.int64)]
    offset = _table.column(transfers, "offset_s")
    asked = _table.column(transfers, "after_question")

    def answers(speaker: object) -> numpy.ndarray:
        given: numpy.ndarray = offset[(taker == speaker) & (asked == 1.0)]
        return given

    def share(kind: str) -> Any:  # noqa: ANN401 - a function of the speaker
        return lambda s: _table.ratio(numpy.sum((taker == s) & (transfers.label == kind)), numpy.sum(taker == s))

    def answered(speaker: object) -> float:
        known = _table.ENDS_IN_QUESTION in turns.value_names and not numpy.isnan(asked[taker == speaker]).any()
        return len(answers(speaker)) if known else numpy.nan

    return _table.per_speaker(
        _table.speakers_of(turns.label),
        {
            "floor_takings": ("count", lambda s: numpy.sum(taker == s)),
            "offset_mean_s": ("s", lambda s: _table.mean(offset[taker == s])),
            "offset_median_s": ("s", lambda s: _table.median(offset[taker == s])),
            "gap_share": ("1", share(GAP)),
            "overlap_share": ("1", share(OVERLAP)),
            "no_gap_no_overlap_share": ("1", share(NEITHER)),
            "answers": ("count", answered),
            "answer_offset_mean_s": ("s", lambda s: _table.mean(answers(s))),
            "answer_offset_median_s": ("s", lambda s: _table.median(answers(s))),
        },
        turns,
    )


def _work(inputs: Mapping[str, Any], params: FloorTransfersParams) -> dict[str, Any]:
    turns = series.series_of(inputs["turns"])
    transfers = floor_transfers(turns, series.seconds_ns(params.no_gap_no_overlap_s))
    return {"transfers": transfers, "by_speaker": by_speaker(turns, transfers)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"transfers", "by_speaker"}}` of wire forms per item, or its error."""
    return series.run_items(items, params, FloorTransfersParams, _work)
