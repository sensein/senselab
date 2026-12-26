"""The rows of `audio.turn_taking_events`, their columns, and what the rows of a speaker or a dyad come to."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, NamedTuple

import numpy
from senselab_core.kernel.results import Intervals
from senselab_worker.units import NS_PER_S

NAN = float("nan")
MINUTE_S: Final = 60  # invariant: seconds in a minute
Columns = tuple[tuple[str, str], ...]
"""The name and unit of each value column."""

SHIFT_COLUMNS: Columns = (
    ("gap", "s"),
    ("p_now_mean", "1"),
    ("p_now_at_change", "1"),
    ("p_future_mean", "1"),
    ("projected", "1"),
    ("lead", "s"),
)
PAUSE_COLUMNS: Columns = (
    ("shift", "1"),
    ("p_shift", "1"),
    ("projected_shift", "1"),
    ("correct", "1"),
    ("with_backchannel", "1"),
)
OPPORTUNITY_COLUMNS: Columns = (("p_bc", "1"), ("answered_by", "1"))
BACKCHANNEL_COLUMNS: Columns = (("p_bc_at_onset", "1"), ("answers", "1"))
PAUSE_SUMMARY: Columns = (
    ("pauses", "1"),
    ("pauses_with_backchannel", "1"),
    ("pause_shifts", "1"),
    ("pause_holds", "1"),
    ("pause_accuracy", "1"),
    ("pause_balanced_accuracy", "1"),
    ("pause_p_shift_at_shifts", "1"),
    ("pause_p_shift_at_holds", "1"),
    ("pause_auc", "1"),
)
SPEAKER_COLUMNS: Columns = (
    ("speech", "s"),
    ("turns", "1"),
    ("ipus", "1"),
    ("turn_ends", "1"),
    ("turn_ends_p_now", "1"),
    ("turn_ends_projected", "1"),
    ("turn_ends_lead", "s"),
    ("turn_takes", "1"),
    ("turn_takes_gap", "s"),
    ("turn_takes_gap_median", "s"),
    ("turn_takes_p_now", "1"),
    *PAUSE_SUMMARY,
    ("backchannels", "1"),
    ("backchannel_rate", "1/min"),
    ("backchannels_timed", "1"),
    ("p_bc_at_onset", "1"),
    ("opportunities", "1"),
    ("opportunities_answered", "1"),
    ("responsiveness", "1"),
    ("opportunity_rate", "1/min"),
)
DYAD_COLUMNS: Columns = (("shifts", "1"), ("shifts_p_now", "1"), ("shifts_projected", "1"), *PAUSE_SUMMARY)


class Unit(NamedTuple):
    """A stretch `[start, end)` in ns of speaker `speaker`, 0 or 1."""

    speaker: int
    start: int
    end: int


class Row(NamedTuple):
    """An event of speaker `speaker` over `[start, end)` in ns, with its `values`, one per column of its kind."""

    speaker: int
    start: int
    end: int
    values: tuple[float, ...]


def seconds(ns: int) -> float:
    """Return `ns` in seconds."""
    return ns / NS_PER_S


def table(rows: Sequence[Row], columns: Columns, labels: Sequence[str], clock_id: str, step_ns: int) -> Intervals:
    """Return `rows` as intervals labelled by `labels[row.speaker]`, a value column per entry of `columns`."""
    return Intervals(
        start_ns=numpy.array([r.start for r in rows], dtype=numpy.int64),
        end_ns=numpy.array([r.end for r in rows], dtype=numpy.int64),
        label=numpy.array([labels[r.speaker] for r in rows], dtype=str),
        clock_id=clock_id,
        time_step_ns=step_ns,
        value_names=tuple(n for n, _ in columns),
        value_units=tuple(u for _, u in columns),
        values=numpy.array([r.values for r in rows], dtype=numpy.float64).reshape(len(rows), len(columns)),
    )


def _column(rows: Sequence[Row], columns: Columns, name: str) -> numpy.ndarray:
    """Return the values of column `name` of `rows` that are there."""
    at = [n for n, _ in columns].index(name)
    x = numpy.array([r.values[at] for r in rows], dtype=numpy.float64)
    return x[~numpy.isnan(x)]


def _mean(x: numpy.ndarray) -> float:
    return float(x.mean()) if x.size else NAN


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else NAN


def auc(positive: numpy.ndarray, negative: numpy.ndarray) -> float:
    """Return the probability that one of `positive` is above one of `negative`, a tie counting half."""
    below = numpy.sort(negative)
    wins = numpy.searchsorted(below, positive, side="left") + numpy.searchsorted(below, positive, side="right")
    return _ratio(float(wins.sum()) / 2, positive.size * negative.size)


def _pauses(rows: Sequence[Row]) -> tuple[float, ...]:
    """Return the values of `PAUSE_SUMMARY`: counts over `rows`, scores over those read with no backchannel in them."""
    shift, score, _, correct, spoken = range(len(PAUSE_COLUMNS))
    scored = [r.values for r in rows if not r.values[spoken] and not numpy.isnan(r.values[score])]
    shifts, holds = ([v for v in scored if v[shift] == outcome] for outcome in (1.0, 0.0))
    recall = [_mean(numpy.array([v[correct] for v in part])) for part in (shifts, holds)]
    at_shifts, at_holds = (numpy.array([v[score] for v in part]) for part in (shifts, holds))
    return (
        len(rows),
        sum(r.values[spoken] for r in rows),
        len(shifts),
        len(holds),
        _mean(numpy.array([v[correct] for v in scored])),
        sum(recall) / len(recall),
        _mean(at_shifts),
        _mean(at_holds),
        auc(at_shifts, at_holds),
    )


@dataclass(frozen=True)
class Events:
    """The turns, floor-holding units and event rows of a dyad; `opportunities` is None when none were predicted."""

    turns: Sequence[Unit]
    floor: Sequence[Unit]
    shifts: Sequence[Row]
    pauses: Sequence[Row]
    opportunities: Sequence[Row] | None
    backchannels: Sequence[Row]

    def _speech_s(self, speaker: int) -> float:
        return seconds(sum(u.end - u.start for u in self.floor if u.speaker == speaker))

    def speaker(self, speaker: int) -> tuple[float, ...]:
        """Return the values of `SPEAKER_COLUMNS` for `speaker`."""
        takes = [r for r in self.shifts if r.speaker == speaker]
        ends = [r for r in self.shifts if r.speaker != speaker]
        gaps = _column(takes, SHIFT_COLUMNS, "gap")
        minutes = self._speech_s(1 - speaker) / MINUTE_S
        return (
            self._speech_s(speaker),
            sum(u.speaker == speaker for u in self.turns),
            sum(u.speaker == speaker for u in self.floor),
            len(ends),
            *(_mean(_column(ends, SHIFT_COLUMNS, c)) for c in ("p_now_mean", "projected", "lead")),
            len(takes),
            _mean(gaps),
            float(numpy.median(gaps)) if gaps.size else NAN,
            _mean(_column(takes, SHIFT_COLUMNS, "p_now_mean")),
            *_pauses([r for r in self.pauses if r.speaker == speaker]),
            *self._backchannels(speaker, minutes),
        )

    def _backchannels(self, speaker: int, minutes: float) -> tuple[float, ...]:
        """Return the backchannel columns of `speaker`, who listened to `minutes` of the other's speech."""
        own = [r for r in self.backchannels if r.speaker == speaker]
        rate = _ratio(len(own), minutes)
        if self.opportunities is None:
            return (len(own), rate, *(NAN,) * 6)
        found = [r for r in self.opportunities if r.speaker == speaker]
        answered = _column(found, OPPORTUNITY_COLUMNS, "answered_by").size
        return (
            len(own),
            rate,
            _ratio(_column(own, BACKCHANNEL_COLUMNS, "answers").size, len(own)),
            _mean(_column(own, BACKCHANNEL_COLUMNS, "p_bc_at_onset")),
            len(found),
            answered,
            _ratio(answered, len(found)),
            _ratio(len(found), minutes),
        )

    def dyad(self) -> tuple[float, ...]:
        """Return the values of `DYAD_COLUMNS`, over both speakers."""
        means = (_mean(_column(self.shifts, SHIFT_COLUMNS, c)) for c in ("p_now_mean", "projected"))
        return (len(self.shifts), *means, *_pauses(self.pauses))
