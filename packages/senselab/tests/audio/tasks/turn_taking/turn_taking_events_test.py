"""`audio.turn_taking_events`: shifts, pauses and backchannels read from projection frames, with known answers."""

import itertools
import math
from collections.abc import Callable
from typing import Any

import numpy
import pytest
import turn_taking_fixture as fx
from hypothesis import given, settings
from hypothesis import strategies as st
from senselab.audio.tasks.turn_taking import events
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault

STEP_S = 0.1
Track = Callable[[numpy.ndarray], numpy.ndarray]


def _flat(value: float) -> Track:
    return lambda t: numpy.full(t.size, value)


def _frames(seconds: float = 10.0, *, p_bc: tuple[Track, Track] | None = None, **tracks: Track) -> Intervals:
    """Return frames of 100 ms whose `p_now` and `p_future` of `a` are functions of the row's end, `b`'s the rest."""
    ends = numpy.arange(1, round(seconds / STEP_S) + 1) * (fx.S // 10)
    t = ends / fx.S
    columns: dict[str, numpy.ndarray] = {}
    for measure in ("p_now", "p_future", "vad"):
        first = tracks.get(measure, _flat(0.5))(t)
        columns |= {f"{measure}.a": first, f"{measure}.b": 1.0 - first}
    if p_bc is not None:
        columns |= {"p_bc.a": p_bc[0](t), "p_bc.b": p_bc[1](t)}
    return Intervals(
        start_ns=ends - fx.S // 10,
        end_ns=ends,
        label=numpy.arange(ends.size),
        clock_id=fx.CLOCK,
        time_step_ns=fx.S // 10,
        value_names=tuple(columns),
        value_units=("1",) * len(columns),
        values=numpy.column_stack(list(columns.values())),
    )


NONE = fx.intervals()


def _read(
    frames: Intervals,
    turns: Intervals = NONE,
    ipus: Intervals = NONE,
    backchannels: Intervals = NONE,
    **params: Any,  # noqa: ANN401
) -> dict[str, Any]:
    return fx.run(events, {"frames": frames, "turns": turns, "ipus": ipus, "backchannels": backchannels}, params)


@pytest.mark.logic
def test_a_shift_is_read_over_the_window_before_the_floor_changed() -> None:
    """`b` takes over at 4.02 s after a gap: its `p_now` rose at 3.75 s, so three of the five frames are high."""
    frames = _frames(p_now=lambda t: numpy.where(t > 3.75, 0.2, 0.9), p_future=_flat(0.3))
    shifts = _read(frames, turns=fx.intervals(("a", 1.0, 4.02), ("b", 4.5, 6.0), ("b", 6.5, 7.0)))["shifts"]
    assert fx.rows(shifts) == [("b", 4.02, 4.5)]
    assert fx.column(shifts, "gap") == pytest.approx([0.48])
    assert fx.column(shifts, "p_now_mean") == pytest.approx([(0.1 + 0.1 + 3 * 0.8) / 5])
    assert fx.column(shifts, "p_now_at_change") == pytest.approx([0.8])
    assert fx.column(shifts, "p_future_mean") == pytest.approx([0.7])
    assert fx.column(shifts, "projected") == [1.0]
    assert fx.column(shifts, "lead") == pytest.approx([4.02 - 3.8 + STEP_S])


@pytest.mark.logic
def test_an_overlapped_shift_changes_at_the_next_speaker_s_onset_with_a_negative_gap() -> None:
    """The row spans the overlap and starts where the floor changed; nothing above the threshold is no lead."""
    shifts = _read(_frames(p_now=_flat(0.9)), turns=fx.intervals(("a", 0.0, 5.0), ("b", 4.0, 8.0)))["shifts"]
    assert fx.rows(shifts) == [("b", 4.0, 5.0)] and fx.column(shifts, "gap") == [-1.0]
    assert fx.column(shifts, "projected") == [0.0] and fx.column(shifts, "lead") == [0.0]


@pytest.mark.logic
def test_a_lead_does_not_reach_before_the_previous_turn() -> None:
    """A projection high all along leads by no more than the turn it ends."""
    shifts = _read(_frames(p_now=_flat(0.1)), turns=fx.intervals(("a", 3.0, 4.0), ("b", 4.0, 5.0)))["shifts"]
    assert fx.column(shifts, "lead") == pytest.approx([1.0])


@pytest.mark.logic
def test_a_change_before_the_first_frame_has_no_projection() -> None:
    """The model has seen nothing yet, so the readings are missing, not zero."""
    shifts = _read(_frames(), turns=fx.intervals(("a", 0.0, 0.05), ("b", 0.05, 1.0)))["shifts"]
    assert all(math.isnan(fx.column(shifts, c)[0]) for c in ("p_now_mean", "p_now_at_change", "projected"))


IPUS = fx.intervals(("a", 0.0, 2.0), ("b", 3.0, 4.0), ("b", 4.1, 5.0), ("b", 6.0, 7.0), ("a", 8.0, 9.0))


@pytest.mark.logic
def test_a_pause_is_called_from_the_other_speaker_s_projection_shortly_into_it() -> None:
    """Of four silences the 0.1 s one is no pause; two shifts and a hold are each read from 0.05 to 0.25 s in."""
    frames = _frames(p_now=lambda t: numpy.where(t < 2.5, 0.2, 0.3))
    pauses = _read(frames, ipus=IPUS)["pauses"]
    assert fx.rows(pauses) == [("a", 2.0, 3.0), ("b", 5.0, 6.0), ("b", 7.0, 8.0)]
    assert fx.column(pauses, "shift") == [1.0, 0.0, 1.0]
    assert fx.column(pauses, "p_shift") == pytest.approx([0.8, 0.3, 0.3])
    assert fx.column(pauses, "projected_shift") == [1.0, 0.0, 0.0]
    assert fx.column(pauses, "correct") == [1.0, 1.0, 0.0]


@pytest.mark.logic
def test_a_backchannel_neither_holds_the_floor_nor_leaves_its_pause_silent() -> None:
    """A unit listed as a backchannel splits no pause; the pause it is in is marked and left out of the summary."""
    ipus = fx.intervals(("a", 0.0, 2.0), ("b", 2.3, 2.6), ("a", 3.0, 4.0), ("b", 5.0, 6.0))
    out = _read(_frames(p_now=_flat(0.2)), ipus=ipus, backchannels=fx.intervals(("b", 2.3, 2.6)))
    assert fx.rows(out["pauses"]) == [("a", 2.0, 3.0), ("a", 4.0, 5.0)]
    assert fx.column(out["pauses"], "with_backchannel") == [1.0, 0.0]
    dyad = out["dyad"]
    assert fx.column(dyad, "pauses") == [2.0] and fx.column(dyad, "pauses_with_backchannel") == [1.0]
    assert fx.column(dyad, "pause_shifts") == [1.0] and fx.column(dyad, "pause_holds") == [0.0]


def _bumps(*at: tuple[float, float]) -> Track:
    """Return a track of 0.1 with a triangular peak of each height at each time."""
    return lambda t: numpy.max([numpy.full(t.size, 0.1), *(h - 2 * numpy.abs(t - s) for s, h in at)], axis=0)


@pytest.mark.logic
def test_opportunities_are_the_tallest_peaks_apart_and_each_is_answered_once() -> None:
    """A peak under the threshold or within a second of a taller one is dropped; an answer is an onset in the window."""
    listener = _bumps((2.0, 0.9), (2.5, 0.8), (5.0, 0.7), (8.0, 0.4))
    given = fx.intervals(("b", 1.6, 1.9), ("b", 2.8, 3.1), ("b", 6.5, 6.8), ("a", 5.1, 5.4))
    out = _read(_frames(p_bc=(_flat(0.0), listener)), backchannels=given)
    found, produced = out["opportunities"], out["backchannels"]
    assert fx.rows(found) == [("b", 1.9, 2.0), ("b", 4.9, 5.0)]
    assert fx.column(found, "p_bc") == pytest.approx([0.9, 0.7])
    assert fx.rows(produced) == [("b", 1.6, 1.9), ("b", 2.8, 3.1), ("a", 5.1, 5.4), ("b", 6.5, 6.8)]
    assert fx.column(found, "answered_by")[0] == 0 and math.isnan(fx.column(found, "answered_by")[1])
    answers = fx.column(produced, "answers")
    assert answers[0] == 0 and all(math.isnan(a) for a in answers[1:])
    assert fx.column(produced, "p_bc_at_onset")[0] == pytest.approx(0.1)


@pytest.mark.logic
def test_the_speakers_rows_summarise_their_turns_pauses_and_backchannels() -> None:
    """Counts, means and rates of each speaker, a rate being per minute of the other's speech outside backchannels."""
    ipus = fx.intervals(("a", 0.0, 3.0), ("b", 1.0, 1.3), ("b", 3.5, 5.0), ("a", 5.6, 8.6))
    turns = fx.intervals(("a", 0.0, 3.0), ("b", 3.5, 5.0), ("a", 5.6, 8.6))
    frames = _frames(p_now=_flat(0.4), p_bc=(_flat(0.0), _bumps((1.0, 0.9), (7.0, 0.8))))
    speakers = _read(frames, turns, ipus, fx.intervals(("b", 1.0, 1.3)))["speakers"]
    assert fx.rows(speakers) == [("a", 0.0, 10.0), ("b", 0.0, 10.0)]
    want = {
        "speech": (6.0, 1.5),
        "turns": (2, 1),
        "ipus": (2, 1),
        "turn_ends": (1, 1),
        "turn_ends_p_now": (0.6, 0.4),
        "turn_ends_projected": (1.0, 0.0),
        "turn_takes": (1, 1),
        "turn_takes_gap": (0.6, 0.5),
        "turn_takes_gap_median": (0.6, 0.5),
        "turn_takes_p_now": (0.4, 0.6),
        "pauses": (1, 1),
        "pause_accuracy": (1.0, 0.0),
        "backchannels": (0, 1),
        "opportunities": (0, 2),
        "opportunities_answered": (0, 1),
        "responsiveness": (math.nan, 0.5),
        "backchannels_timed": (math.nan, 1.0),
        "backchannel_rate": (0.0, 10.0),
        "opportunity_rate": (0.0, 20.0),
        "p_bc_at_onset": (math.nan, 0.9),
    }
    for name, value in want.items():
        assert fx.column(speakers, name) == pytest.approx(value, nan_ok=True), name


@pytest.mark.logic
def test_the_dyad_s_row_scores_shift_against_hold() -> None:
    """Three pauses, two shifts projected at 0.8 and 0.3 and a hold at 0.3: accuracy 2/3, balanced 3/4, AUC 3/4."""
    dyad = _read(_frames(p_now=lambda t: numpy.where(t < 2.5, 0.2, 0.3)), ipus=IPUS)["dyad"]
    want = {"pause_accuracy": 2 / 3, "pause_balanced_accuracy": 0.75, "pause_auc": 0.75}
    want |= {"pause_p_shift_at_shifts": 0.55, "pause_p_shift_at_holds": 0.3, "shifts": 0}
    for name, value in want.items():
        assert fx.column(dyad, name) == pytest.approx([value]), name
    assert math.isnan(fx.column(dyad, "shifts_p_now")[0])


@pytest.mark.logic
def test_frames_without_backchannel_columns_leave_the_opportunities_absent() -> None:
    """Nothing was predicted, so opportunities are absent, not none; what was produced is still listed."""
    out = _read(_frames(), backchannels=fx.intervals(("b", 1.0, 1.3)))
    assert isinstance(out["opportunities"], Absent) and out["opportunities"].cause == "not-requested"
    assert fx.column(out["speakers"], "backchannels") == [0, 1]
    assert all(math.isnan(v) for v in fx.column(out["speakers"], "opportunities"))
    assert math.isnan(fx.column(out["backchannels"], "p_bc_at_onset")[0])


@pytest.mark.logic
def test_another_speaker_s_rows_are_left_out_and_rows_of_no_speaker_are_a_fault() -> None:
    """A third label is no part of the dyad; turns that name neither speaker were labelled by something else."""
    turns = fx.intervals(("a", 0.0, 1.0), ("c", 1.0, 2.0), ("b", 2.0, 3.0))
    assert fx.rows(_read(_frames(), turns=turns)["shifts"]) == [("b", 1.0, 2.0)]
    with pytest.raises(ContentFault, match="turns.*'x'.*'a', 'b'"):
        _read(_frames(), turns=fx.intervals(("x", 0.0, 1.0)))


@pytest.mark.logic
def test_frames_that_are_no_projection_of_two_speakers_are_a_fault() -> None:
    """The columns say who the speakers are: none, or one speaker's, is refused naming the task that makes them."""
    whole = _frames()
    assert whole.values is not None
    one = whole.model_copy(update={"value_names": ("p_now.a",), "value_units": ("1",), "values": whole.values[:, :1]})
    for bad in (fx.intervals(("a", 0.0, 1.0)), one):
        with pytest.raises(ContentFault, match="audio.turn_taking"):
            _read(bad)


@pytest.mark.logic
def test_a_speaker_s_name_may_hold_a_dot() -> None:
    """A column is a measure, a dot and the rest is the speaker."""
    frames = _frames()
    names = tuple(n.replace(".a", ".a.1") for n in frames.value_names)
    turns = fx.intervals(("a.1", 0.0, 1.0), ("b", 1.0, 2.0))
    assert fx.rows(_read(frames.model_copy(update={"value_names": names}), turns=turns)["speakers"])[0][0] == "a.1"


@pytest.mark.logic
@settings(deadline=None)
@given(
    p=st.lists(st.one_of(st.floats(0, 1, width=32), st.sampled_from([0.25, 0.75, 1.0])), min_size=1, max_size=60),
    separation=st.integers(1, 8),
)
def test_peaks_are_the_greedy_tallest_first_choice(p: list[float], separation: int) -> None:
    """Against the rule written out: runs above both sides, each at least `separation` from a taller or earlier kept."""
    x = numpy.array(p)
    around = [-numpy.inf, *p, -numpy.inf]
    tops, start = [], 0
    for height, run in itertools.groupby(p):
        stop = start + len(list(run))
        if height > 0.5 and around[start] < height > around[stop + 1]:
            tops.append((start + stop - 1) // 2)
        start = stop
    kept: list[int] = []
    for i in sorted(tops, key=lambda i: (-x[i], i)):
        if all(abs(i - k) >= separation for k in kept):
            kept.append(i)
    assert events.peaks(x, 0.5, separation).tolist() == sorted(kept)


@pytest.mark.logic
def test_of_two_equal_peaks_too_close_together_the_earlier_is_kept() -> None:
    """As 1.x keeps them, over any number of ties."""
    assert events.peaks(numpy.array([0.9, 0.1, 0.9]), 0.5, 3).tolist() == [0]
    assert events.peaks(numpy.tile([0.1, 0.9], 40), 0.5, 3).tolist() == list(range(1, 80, 4))


@pytest.mark.logic
def test_a_flat_top_is_one_peak_at_its_middle() -> None:
    """Three equal frames peak at the second, two at the first, and a flat start at its own middle."""
    assert events.peaks(numpy.array([0.1, 0.9, 0.9, 0.9, 0.1]), 0.5, 1).tolist() == [2]
    assert events.peaks(numpy.array([0.1, 0.9, 0.9, 0.1]), 0.5, 1).tolist() == [1]
    assert events.peaks(numpy.array([0.9, 0.9, 0.9, 0.1]), 0.5, 1).tolist() == [1]


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in fx.names(
            contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab")), "audio.turn_taking_events"
        )
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
