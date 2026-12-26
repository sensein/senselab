"""`audio.turn_taking_events`: how a voice-activity projection read a dyad's shifts, pauses and backchannels.

The backend `numpy` and its worker (`load`, `handle`) are this module; `projection` reads the frames and `summary`
aggregates the rows.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.declare import InputsAgree, TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_worker.faults import ContentFault

from senselab.audio.tasks.turn_taking import summary
from senselab.audio.tasks.turn_taking.projection import BACKCHANNEL, FLOOR, Projection, peaks
from senselab.audio.tasks.turn_taking.settings import SETTINGS, SETTINGS_FILE
from senselab.audio.tasks.turn_taking.summary import (
    BACKCHANNEL_COLUMNS,
    OPPORTUNITY_COLUMNS,
    PAUSE_COLUMNS,
    SHIFT_COLUMNS,
    Columns,
    Row,
    Unit,
)
from senselab.item_faults import NOT_REQUESTED
from senselab.signal.tasks import series

__all__ = ["WORKER_MODULE", "TurnTakingEvents", "TurnTakingEventsParams", "handle", "load", "peaks"]

WORKER_MODULE = "senselab.audio.tasks.turn_taking.events"
NAN = float("nan")
_PORTS = ("frames", "turns", "ipus", "backchannels")


def _seconds(name: str, description: str, *, ge: float = 0) -> Any:  # noqa: ANN401 - a pydantic field
    return Field(default=SETTINGS[name], ge=ge, allow_inf_nan=False, description=description, examples=[SETTINGS[name]])


def _probability(name: str, description: str) -> Any:  # noqa: ANN401 - a pydantic field
    return Field(default=SETTINGS[name], ge=0, le=1, description=description, examples=[SETTINGS[name]])


class TurnTakingEventsParams(TaskParams):
    """Params of `audio.turn_taking_events`: where the projection is read and the bars its calls are made at."""

    projection_window_s: float = _seconds(
        "projection_window_s", "Seconds before a shift over which the next speaker's projection is averaged."
    )
    pause_offset_s: float = _seconds("pause_offset_s", "Seconds into a pause its reading starts.")
    pause_read_s: float = _seconds("pause_read_s", "Seconds a pause is read for, cut at its end.")
    min_pause_s: float = _seconds("min_pause_s", "Seconds of the shortest mutual silence that is a pause.")
    shift_threshold: float = _probability(
        "shift_threshold", "`p_now` above which a speaker is projected to hold the floor."
    )
    opportunity_threshold: float = _probability(
        "opportunity_threshold", "`p_bc` above which a local maximum is a backchannel opportunity."
    )
    opportunity_separation_s: float = _seconds(
        "opportunity_separation_s",
        "Least seconds between two opportunities of one listener; the taller is kept, of equal ones the earlier.",
    )
    response_early_s: float = _seconds(
        "response_early_s", "Seconds before an opportunity a backchannel answering it may start."
    )
    response_late_s: float = _seconds(
        "response_late_s", "Seconds after an opportunity a backchannel answering it may start."
    )


@task(
    name="audio.turn_taking_events",
    version="1",
    kind="transform",
    constraints=tuple(InputsAgree(ports=(_PORTS[0], port), property="clock_id") for port in _PORTS[1:]),
    data_sources=(SETTINGS_FILE,),
    input_forms={
        "frames": "senselab.audio.tasks.turn_taking.forms:projection",
        "ipus": "senselab.audio.tasks.turn_taking.forms:units",
    },
)
class TurnTakingEvents:
    """Read the frames of `audio.turn_taking` where a dyad's turns, interpausal units and backchannels say to.

    `turns`, `ipus` (stretches of one speaker's speech between pauses) and `backchannels` are labelled by speaker as
    the frames' columns are; rows of other labels are left out. A backchannel listed in `ipus` too is the unit of the
    same label and times, and is not part of the floor. A reading the frames do not cover is missing (NaN).

    - `shifts`: one row per pair of consecutive turns of different speakers, labelled by the next speaker, between the
      first's end and the second's onset; the floor changes at the row's start. `gap` is negative in an overlap;
      `p_now_mean` and `p_future_mean` average the next speaker's projection over the window before the change,
      `p_now_at_change` reads it there; `projected` is 1 when `p_now_mean` is above `shift_threshold`; `lead` is how
      long `p_now` had stayed above it.
    - `pauses`: one row per mutual silence, labelled by the speaker who spoke last. `shift` is 1 when the other speaks
      next; `p_shift` is the other's mean `p_now` early in the pause; `projected_shift` calls it at `shift_threshold`
      and `correct` compares the two; `with_backchannel` is 1 when a backchannel is heard in it.
    - `opportunities`: the frames where a listener's `p_bc` peaks, labelled by the listener, with the row of
      `backchannels` that answered it (`answered_by`). `Absent` when the frames hold no `p_bc`.
    - `backchannels`: the given ones with `p_bc_at_onset` and the row of `opportunities` each `answers`, at most one
      each way, earliest first.
    - `speakers` and `dyad`: counts, means and rates of the above, a row per speaker and one for both. Pauses with a
      backchannel are counted but not scored. A rate is per minute of the other speaker's speech.
    """

    inputs = {"frames": Intervals, "turns": Intervals, "ipus": Intervals, "backchannels": Intervals}
    outputs = {
        "shifts": Intervals,
        "pauses": Intervals,
        "opportunities": Intervals,
        "backchannels": Intervals,
        "speakers": Intervals,
        "dyad": Intervals,
    }
    Params = TurnTakingEventsParams


@series.host_backend(
    "audio.turn_taking_events", WORKER_MODULE, requirements=("numpy", "scipy"), data_sources=(SETTINGS_FILE,)
)
class Numpy:
    """The read-out in numpy."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _units(given: Intervals, speakers: Sequence[str], port: str) -> list[Unit]:
    """Return the rows of `given` with a duration as `(speaker index, start, end)`, by start then end.

    Raises:
        ContentFault: `given` has rows and none is of `speakers`.
    """
    index = {s: k for k, s in enumerate(speakers)}
    labels = [str(label) for label in given.label.tolist()]
    if labels and not index.keys() & set(labels):
        raise ContentFault(f"the {port} are of {sorted(set(labels))}, the frames' speakers are {list(speakers)}")
    rows = zip(labels, given.start_ns.tolist(), given.end_ns.tolist(), strict=True)
    return sorted((Unit(index[s], a, b) for s, a, b in rows if s in index and b > a), key=lambda u: (u.start, u.end))


def _above(value: float, threshold: float) -> float:
    """Return whether `value` is above `threshold` as 1 or 0, NaN for a missing one."""
    return NAN if numpy.isnan(value) else float(value > threshold)


def shift_rows(found: Projection, turns: Sequence[Unit], params: TurnTakingEventsParams) -> list[Row]:
    """Return a row of `SHIFT_COLUMNS` per pair of consecutive `turns` of different speakers."""
    window = series.seconds_ns(params.projection_window_s)
    rows: list[Row] = []
    for last, following in zip(turns, turns[1:], strict=False):
        if last.speaker == following.speaker:
            continue
        change = min(last.end, following.start)
        now, future = (found.tracks[m][following.speaker] for m in (FLOOR, "p_future"))
        mean = found.mean(now, change - window, change)
        values = (
            summary.seconds(following.start - last.end),
            mean,
            found.at(now, change),
            found.mean(future, change - window, change),
            _above(mean, params.shift_threshold),
            summary.seconds(found.lead_ns(now, last.start, change, params.shift_threshold)),
        )
        rows.append(Row(following.speaker, change, max(last.end, following.start), values))
    return rows


def pause_rows(
    found: Projection, floor: Sequence[Unit], backchannels: Sequence[Unit], params: TurnTakingEventsParams
) -> list[Row]:
    """Return a row of `PAUSE_COLUMNS` per silence of at least `min_pause_s` between the units of `floor`."""
    offset, read = series.seconds_ns(params.pause_offset_s), series.seconds_ns(params.pause_read_s)
    shortest = series.seconds_ns(params.min_pause_s)
    starts = numpy.array([b.start for b in backchannels], dtype=numpy.int64)
    ends = numpy.array([b.end for b in backchannels], dtype=numpy.int64)
    rows: list[Row] = []
    last = floor[0] if floor else None
    for unit in floor[1:]:
        assert last is not None
        if unit.start > last.end and unit.start - last.end >= shortest:
            low = last.end + offset
            score = found.mean(found.tracks[FLOOR][1 - last.speaker], low, min(unit.start, low + read))
            called, shift = _above(score, params.shift_threshold), float(unit.speaker != last.speaker)
            values = (
                shift,
                score,
                called,
                NAN if numpy.isnan(called) else float(called == shift),
                float(((starts < unit.start) & (ends > last.end)).any()),
            )
            rows.append(Row(last.speaker, last.end, unit.start, values))
        if unit.end >= last.end:
            last = unit
    return rows


def _answers(peaks_ns: numpy.ndarray, onsets: Sequence[int], early: int, late: int) -> list[int | None]:
    """Return, per onset in time order, the first peak not yet answered that it follows by `-early` to `late` ns."""
    taken: set[int] = set()
    out: list[int | None] = []
    for onset in onsets:
        first = int(numpy.searchsorted(peaks_ns, onset - late, side="left"))
        stop = int(numpy.searchsorted(peaks_ns, onset + early, side="right"))
        free = next((k for k in range(first, stop) if k not in taken), None)
        out.append(free)
        if free is not None:
            taken.add(free)
    return out


def backchannel_rows(
    found: Projection, given: Sequence[Unit], params: TurnTakingEventsParams
) -> tuple[list[Row], list[Row]]:
    """Return a row of `OPPORTUNITY_COLUMNS` per peak and of `BACKCHANNEL_COLUMNS` per `given`, by each other's rows."""
    if BACKCHANNEL not in found.tracks:
        return [], [Row(b.speaker, b.start, b.end, (NAN, NAN)) for b in given]
    apart = max(1, -(-series.seconds_ns(params.opportunity_separation_s) // found.step_ns))
    early, late = series.seconds_ns(params.response_early_s), series.seconds_ns(params.response_late_s)
    listeners = [peaks(track, params.opportunity_threshold, apart).tolist() for track in found.tracks[BACKCHANNEL]]
    order = {key: row for row, key in enumerate(sorted((k, s) for s, own in enumerate(listeners) for k in own))}
    answered: dict[int, int] = {}
    produced: list[Row] = [None] * len(given)  # type: ignore[list-item]
    for speaker, own in enumerate(listeners):
        rows = [row for row, b in enumerate(given) if b.speaker == speaker]
        matches = _answers(found.ends_ns[own], [given[row].start for row in rows], early, late)
        for row, match in zip(rows, matches, strict=True):
            opportunity = None if match is None else order[own[match], speaker]
            if opportunity is not None:
                answered[opportunity] = row
            onset = found.at(found.tracks[BACKCHANNEL][speaker], given[row].start)
            values = (onset, NAN if opportunity is None else float(opportunity))
            produced[row] = Row(speaker, given[row].start, given[row].end, values)
    opportunities = [
        Row(
            speaker,
            int(found.ends_ns[k]) - found.step_ns,
            int(found.ends_ns[k]),
            (float(found.tracks[BACKCHANNEL][speaker][k]), float(answered.get(row, NAN))),
        )
        for (k, speaker), row in order.items()
    ]
    return opportunities, produced


def _work(inputs: Mapping[str, Any], params: TurnTakingEventsParams) -> dict[str, Any]:
    frames, *given = (series.series_of(inputs[port]) for port in _PORTS)
    found = Projection.of(frames)
    turns, ipus, backchannels = (
        _units(rows, found.speakers, port) for rows, port in zip(given, _PORTS[1:], strict=True)
    )
    listened = set(backchannels)
    floor = [unit for unit in ipus if unit not in listened]
    shifts = shift_rows(found, turns, params)
    pauses = pause_rows(found, floor, backchannels, params)
    opportunities, produced = backchannel_rows(found, backchannels, params)
    predicted = BACKCHANNEL in found.tracks
    counted = summary.Events(turns, floor, shifts, pauses, opportunities if predicted else None, produced)
    extent = (int(frames.start_ns[0]), int(frames.end_ns[-1]))

    def table(rows: Sequence[Row], columns: Columns, labels: Sequence[str]) -> Intervals:
        return summary.table(rows, columns, labels, frames.clock_id, found.step_ns)

    speakers = [Row(k, *extent, counted.speaker(k)) for k in range(len(found.speakers))]
    return {
        "shifts": table(shifts, SHIFT_COLUMNS, found.speakers),
        "pauses": table(pauses, PAUSE_COLUMNS, found.speakers),
        "opportunities": table(opportunities, OPPORTUNITY_COLUMNS, found.speakers) if predicted else NOT_REQUESTED,
        "backchannels": table(produced, BACKCHANNEL_COLUMNS, found.speakers),
        "speakers": table(speakers, summary.SPEAKER_COLUMNS, found.speakers),
        "dyad": table([Row(0, *extent, counted.dyad())], summary.DYAD_COLUMNS, ("dyad",)),
    }


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {<port>: <wire form>}}` per item, or its error."""
    return series.run_items(items, params, TurnTakingEventsParams, _work)
