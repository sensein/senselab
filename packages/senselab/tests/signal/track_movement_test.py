"""`signal.track_movement`: how a track moves within each span."""

import math
import warnings
from typing import Any

import numpy
import pytest
from senselab.signal.tasks import summarize, track_movement
from senselab.signal.tasks.floor import FLOOR_DBFS
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import ChannelInfo, IrregularGroup, Recording, RegularGroup, RegularRecording
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_worker.faults import ContentFault, UnsupportedInput

LOCK_RECORDS = packaged_lock_records("senselab")
NAN = float("nan")
FRAME_NS = 10_000_000
CLOCK = "recording"


def _track(*channels: Any, units: str = "Hz", names: tuple[str, ...] = ("f0_hz", "other")) -> Recording:  # noqa: ANN401
    """Return a track of one group with a reading every 10 ms from 0, on `CLOCK`."""
    data = numpy.asarray(channels, dtype=numpy.float64)
    named = tuple(ChannelInfo(name=n, type="track", units=units) for n in names[: len(channels)])
    times = numpy.arange(data.shape[1], dtype=numpy.int64) * FRAME_NS
    group = IrregularGroup(channels=named, timestamps_ns=times, data=data)
    return Recording(groups={"track": group}, anchor=TimeAnchor(clock_id=CLOCK, absolute_start_ns=None))


def _spans(*frames: tuple[int, int], clock: str = CLOCK, labels: list[str] | None = None) -> Intervals:
    """Return the spans from each first frame to the one after the last."""
    return Intervals(
        start_ns=numpy.array([a * FRAME_NS for a, _ in frames], dtype=numpy.int64),
        end_ns=numpy.array([b * FRAME_NS for _, b in frames], dtype=numpy.int64),
        label=numpy.array(labels if labels is not None else ["hold"] * len(frames)),
        clock_id=clock,
        time_step_ns=FRAME_NS,
    )


def _rows(out: Intervals) -> list[dict[str, float]]:
    assert out.values is not None
    return [dict(zip(out.value_names, row, strict=True)) for row in out.values.tolist()]


def _only(run: Run, values: Any, **params: Any) -> dict[str, float]:  # noqa: ANN401
    """Return both rows of one span over all `values`, joined."""
    out = run(track_movement, params, track=_track(values), spans=_spans((0, len(values))))
    return _rows(out["movement"])[0] | _rows(out["readings"])[0]


@pytest.mark.logic
def test_each_span_has_a_row_in_its_order_with_its_label(run: Run) -> None:
    """Spans out of order and overlapping keep their place, times, and labels in both outputs."""
    spans = _spans((3, 5), (0, 4), labels=["b", "a"])
    out = run(track_movement, {}, track=_track([1.0, 2.0, 3.0, 4.0, 8.0]), spans=spans)
    for held in out.values():
        assert held.label.tolist() == ["b", "a"] and held.clock_id == CLOCK and held.time_step_ns == FRAME_NS
        assert (held.start_ns == spans.start_ns).all() and (held.end_ns == spans.end_ns).all()
    assert [r["highest"] for r in _rows(out["movement"])] == [8.0, 4.0]
    assert out["movement"].value_names == ("median", "lowest", "highest", "rise", "fall", "largest_step")
    assert out["movement"].value_units == ("Hz",) * 6
    assert (out["readings"].value_names, out["readings"].value_units) == (("measured",), ("1",))


@pytest.mark.logic
def test_a_rise_is_from_a_reading_to_a_later_one(run: Run) -> None:
    """A fall of 8 and a rise of 3 after it: the rise is 3, not the highest less the lowest."""
    row = _only(run, [10.0, 6.0, 2.0, 4.0, 5.0])
    assert (row["fall"], row["rise"], row["highest"] - row["lowest"]) == (8.0, 3.0, 8.0)
    row = _only(run, [5.0, 5.0, 5.0])
    assert (row["fall"], row["rise"], row["largest_step"]) == (0.0, 0.0, 0.0)


@pytest.mark.logic
def test_vibrato_moves_by_its_width_and_not_by_its_sum(run: Run) -> None:
    """Five waves of one semitone each way rise and fall by two, and do not add up."""
    waves = numpy.sin(2 * numpy.pi * numpy.arange(100) / 20)
    row = _only(run, 220.0 * 2 ** (waves / 12), scale="semitones")
    assert row["rise"] == pytest.approx(2.0, abs=1e-9) and row["fall"] == pytest.approx(2.0, abs=1e-9)


@pytest.mark.logic
def test_semitones_are_of_the_ratio_and_places_stay_in_hertz(run: Run) -> None:
    """From 110 to 220 Hz is 12 semitones up."""
    out = run(track_movement, {"scale": "semitones"}, track=_track([110.0, 165.0, 220.0]), spans=_spans((0, 3)))
    [row] = _rows(out["movement"])
    assert row["rise"] == pytest.approx(12.0) and (row["median"], row["lowest"], row["highest"]) == (
        165.0,
        110.0,
        220.0,
    )
    assert out["movement"].value_units == ("Hz", "Hz", "Hz", "semitone", "semitone", "semitone")


@pytest.mark.logic
def test_a_movement_across_a_gap_counts(run: Run) -> None:
    """The pitch before and after unvoiced frames follow one another."""
    row = _only(run, [100.0, 101.0, NAN, NAN, 104.0, 104.0])
    assert (row["rise"], row["largest_step"], row["measured"]) == (4.0, 3.0, 4 / 6)


@pytest.mark.logic
def test_an_octave_jump_is_movement_unless_a_step_limit_leaves_it_out(run: Run) -> None:
    """A tracker that doubles two frames: 12 semitones, seen in `largest_step`; with `max_step` it is two jumps."""
    values = [100.0, 100.0, 200.0, 200.0, 100.0, 100.0]
    row = _only(run, values, scale="semitones")
    assert (row["rise"], row["fall"], row["largest_step"]) == (12.0, 12.0, 12.0) and "jumps" not in row
    row = _only(run, values, scale="semitones", max_step=6.0)
    assert (row["rise"], row["fall"], row["largest_step"], row["jumps"]) == (0.0, 0.0, 12.0, 2.0)
    assert _only(run, [0.0, 6.0], max_step=6.0)["jumps"] == 0.0
    assert numpy.isnan(_only(run, [NAN, NAN], max_step=6.0)["jumps"])


@pytest.mark.logic
def test_movements_add_up_across_a_step_that_is_left_out(run: Run) -> None:
    """Two falls of 7 with a jump back up between them are a fall of 14; a step across a gap is left out too."""
    row = _only(run, [10.0, 6.5, 3.0, 10.0, 6.5, 3.0], max_step=6.0)
    assert (row["fall"], row["rise"], row["highest"] - row["lowest"], row["jumps"]) == (14.0, 0.0, 7.0, 1.0)
    row = _only(run, [1.0, 2.0, NAN, 12.0, 13.0], max_step=9.0)
    assert (row["rise"], row["jumps"]) == (2.0, 1.0)


@pytest.mark.logic
def test_a_span_without_a_reading_is_missing(run: Run) -> None:
    """All NaN, or no frame at all, gives NaN, and only a span with frames has a share."""
    out = run(
        track_movement, {"max_step": 1.0}, track=_track([NAN, NAN, 5.0]), spans=_spans((0, 2), (2, 2), (7, 9), (2, 3))
    )
    rows = _rows(out["movement"])
    assert all(math.isnan(v) for row in rows[:3] for v in row.values())
    assert rows[3] == {"median": 5.0, "lowest": 5.0, "highest": 5.0, "rise": 0.0, "fall": 0.0, "largest_step": 0.0}
    shares = [row["measured"] for row in _rows(out["readings"])]
    assert shares[0] == 0.0 and math.isnan(shares[1]) and math.isnan(shares[2]) and shares[3] == 1.0
    empty = run(track_movement, {}, track=_track([1.0]), spans=_spans())
    assert empty["movement"].values is not None and empty["movement"].values.shape == (0, 6)


@pytest.mark.logic
def test_a_level_at_the_floor_is_no_reading(run: Run) -> None:
    """Digital silence in a dBFS track is left out."""
    track = _track([-20.0, FLOOR_DBFS, -23.0], units="dBFS")
    [row] = _rows(run(track_movement, {}, track=track, spans=_spans((0, 3)))["movement"])
    assert (row["lowest"], row["fall"]) == (-23.0, 3.0)


@pytest.mark.logic
def test_smoothing_takes_out_a_short_error_and_does_not_read_outside_the_span(run: Run) -> None:
    """One wrong frame of 200 vanishes under a median of five; the values past the span do not enter it."""
    values = [100.0, 100.0, 100.0, 200.0, 100.0, 100.0, 900.0, 900.0, 900.0]
    out = run(track_movement, {"smooth_s": 0.04}, track=_track(values), spans=_spans((0, 6)))
    assert _rows(out["movement"])[0]["highest"] == 100.0


@pytest.mark.logic
def test_smoothing_is_the_median_around_each_reading() -> None:
    """Against a plain loop, over uneven times and more readings than one block."""
    rng = numpy.random.default_rng(1)
    times = numpy.cumsum(rng.integers(5, 15, track_movement.BLOCK_READINGS + 50)).astype(numpy.int64)
    values = rng.normal(size=times.size)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = track_movement.smoothed(times, values, 60)
    assert found.tolist() == [float(numpy.median(values[numpy.abs(times - t) <= 30])) for t in times]


@pytest.mark.logic
def test_a_regular_recording_is_read_at_its_sample_times(run: Run) -> None:
    """A span of an envelope takes the samples in it."""
    channel = ChannelInfo(name="level", type="audio", units="FS")
    group = RegularGroup(channels=(channel,), sampling_rate=100.0, data=numpy.array([[0.0, 0.25, 0.5, -0.5]]))
    track = RegularRecording.from_group(group)
    [row] = _rows(run(track_movement, {}, track=track, spans=_spans((1, 3), clock=track.anchor.clock_id))["movement"])
    assert (row["lowest"], row["highest"], row["rise"]) == (0.25, 0.5, 0.25)


@pytest.mark.logic
def test_what_has_no_answer_is_refused_with_the_reason(refused: Refused) -> None:
    """Semitones of a level or of 0 Hz, a channel that is not there or not named, and another clock."""
    one = {"spans": _spans((0, 1))}
    error = refused(track_movement, {"scale": "semitones"}, track=_track([1.0], units="dB"), **one)
    assert isinstance(error, UnsupportedInput) and "Hz" in str(error)
    error = refused(track_movement, {"scale": "semitones"}, track=_track([0.0]), **one)
    assert isinstance(error, ContentFault) and "NaN, not 0" in str(error)
    for params in ({}, {"channel": "hnr_db"}):
        error = refused(track_movement, params, track=_track([1.0], [2.0]), **one)
        assert isinstance(error, UnsupportedInput) and "'f0_hz', 'other'" in str(error)
    error = refused(track_movement, {}, track=_track([1.0]), spans=_spans((0, 1), clock="elsewhere"))
    assert isinstance(error, ContentFault) and "elsewhere" in str(error)


@pytest.mark.logic
def test_a_channel_is_chosen_by_name_and_the_rows_can_be_summarized(run: Run) -> None:
    """The second channel, and the mean of its rises over two spans, which has no count among its columns."""
    track = _track([1.0, 1.0, 1.0, 1.0], [1.0, 3.0, 1.0, 5.0])
    out = run(track_movement, {"channel": "other", "max_step": 9.0}, track=track, spans=_spans((0, 2), (2, 4)))
    summary = run(summarize, {"stats": ["mean"]}, measures=out["movement"])["summary"]
    assert _rows(summary)[0]["rise.mean"] == 3.0 and "jumps.mean" not in summary.value_names


def _travel_in_1x(f0_hz: numpy.ndarray, width: int, jump: float) -> tuple[float, float]:
    """Return the rise and fall 1.x's `glide_of` (`triage/voice_phonation.py`) gives."""
    st = 12.0 * numpy.log2(f0_hz[numpy.isfinite(f0_hz)])
    if width > 1 and st.size >= width:
        st = numpy.array([numpy.median(st[max(0, i - width // 2) : i + width // 2 + 1]) for i in range(st.size)])
    steps = numpy.diff(st)
    steps[numpy.abs(steps) > jump] = 0.0
    path = numpy.concatenate([[0.0], numpy.cumsum(steps)])
    up = float(numpy.max(path - numpy.minimum.accumulate(path)))
    return up, float(numpy.max(numpy.maximum.accumulate(path) - path))


@pytest.mark.logic
@pytest.mark.parametrize("width", [1, 5])
def test_seeded_pitch_tracks_move_as_in_1x(run: Run, width: int) -> None:
    """Without gaps, a window of `width` frames and a step limit give 1.x's travel; a gap changes only the window."""
    rng = numpy.random.default_rng(20261228)
    for _ in range(30):
        f0 = 150.0 * 2 ** (numpy.cumsum(rng.normal(0.0, 1.5, 60)) / 12)
        if width == 1:
            f0[rng.integers(0, 60, 10)] = NAN
        params = {"scale": "semitones", "max_step": 3.0} | ({"smooth_s": (width - 1) * 0.01} if width > 1 else {})
        row = _only(run, f0, **params)
        up, down = _travel_in_1x(f0, width, 3.0)
        # An even window at an edge has the mean of its middle two: in Hz here, in semitones in 1.x.
        assert (row["rise"], row["fall"]) == pytest.approx((up, down), abs=1e-9 if width == 1 else 0.05)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.track_movement::", "signal.track_movement/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
