"""`signal.background_level`: the level of the quietest stretch of a level track, per channel."""

import math
import tracemalloc
from typing import Any

import numpy
import pytest
from pydantic import ValidationError
from senselab.signal.tasks import background_level, crop, envelope, place, summarize
from senselab.signal.tasks import series as series_helpers
from senselab.signal.tasks.floor import FLOOR_DBFS
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio, ChannelInfo, RegularGroup
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_worker.faults import UnsupportedInput

LOCK_RECORDS = packaged_lock_records("senselab")
NS = 1_000_000_000
RATE = 10.0
WINDOW_S = 0.3
WIDTH = 3
"""The samples in `WINDOW_S` at `RATE`."""


def _track(*channels: Any, units: tuple[str, ...] | str = "dBFS") -> RegularGroup:  # noqa: ANN401
    """Return the level track of `channels` at `RATE`."""
    each = (units,) * len(channels) if isinstance(units, str) else units
    named = tuple(ChannelInfo(name=f"band{i}", type="level", units=u) for i, u in enumerate(each))
    return RegularGroup(channels=named, sampling_rate=RATE, data=numpy.asarray(channels, dtype=numpy.float32))


def _background(run: Run, track: Any, window_s: float = WINDOW_S) -> Intervals:  # noqa: ANN401
    out = run(background_level, {"window_s": window_s}, series=track)["background"]
    assert isinstance(out, Intervals) and out.value_names == ("level", "measured_s")
    return out


def _rows(out: Intervals) -> list[tuple[float, float, float, float]]:
    """Return the start and end in seconds, `level` and `measured_s` of each row."""
    assert out.values is not None
    times = zip(out.start_ns.tolist(), out.end_ns.tolist(), out.values.tolist(), strict=True)
    return [(start / NS, end / NS, level, measured) for start, end, (level, measured) in times]


def _in_1x(level: numpy.ndarray, valid: numpy.ndarray, digital_floor_dbfs: float = -90.0) -> float:
    """Return what 1.x's `floor_db` (`triage/background_model.py`) gives for a window of `WIDTH` frames."""
    values = numpy.where(valid & (level >= digital_floor_dbfs), level, numpy.nan)
    if numpy.isfinite(values).sum() < WIDTH:
        finite = values[numpy.isfinite(values)]
        return float(numpy.min(finite)) if finite.size else float(numpy.min(level))
    kernel = numpy.ones(WIDTH)
    sums = numpy.convolve(numpy.nan_to_num(values), kernel, mode="valid")
    counts = numpy.convolve(numpy.isfinite(values).astype(float), kernel, mode="valid")
    means = numpy.where(counts >= WIDTH, sums / numpy.maximum(counts, 1), numpy.nan)
    return float(numpy.nanmin(means)) if numpy.isfinite(means).any() else float(numpy.nanmin(values))


@pytest.mark.logic
def test_the_row_is_the_quietest_stretch_and_its_mean(run: Run) -> None:
    """Bursts do not move the level, one quiet sample does not set it, and the first of equal stretches is taken."""
    track = _track([-60.0] * 5 + [-30.0] * 5 + [-90.0] + [-30.0] * 5 + [-62.0] * 6)
    out = _background(run, track)
    assert _rows(out) == [(1.6, 1.9, -62.0, 0.3)]
    assert out.label.tolist() == [0] and out.value_units == ("dBFS", "s")
    assert out.clock_id == series_helpers.clock_of(track) and out.time_step_ns == NS // 10


@pytest.mark.logic
def test_a_level_in_decibels_is_the_mean_of_the_decibels(run: Run) -> None:
    """-70, -60 and -50 dB read -60, not the -55.4 dB of their mean power."""
    assert _rows(_background(run, _track([-70.0, -60.0, -50.0]))) == [(0.0, 0.3, -60.0, 0.3)]


@pytest.mark.logic
def test_noise_with_bursts_reads_the_level_of_the_noise(run: Run) -> None:
    """Noise 1 dB around -60 dB with bursts 25 dB higher reads -60 within the noise's deviation, outside the burst."""
    values = numpy.random.default_rng(7).normal(-60.0, 1.0, 100)
    values[40:50] += 25.0
    [(start, end, level, _)] = _rows(_background(run, _track(values), window_s=2.0))
    assert abs(level + 60.0) <= 1.0
    assert end <= 4.0 or start >= 5.0


@pytest.mark.logic
def test_a_fade_reads_its_quiet_end(run: Run) -> None:
    """A track that falls by 1 dB a sample is quietest in its last stretch."""
    assert _rows(_background(run, _track(numpy.arange(-40.0, -70.0, -1.0)))) == [(2.7, 3.0, -68.0, 0.3)]


@pytest.mark.logic
def test_each_channel_has_a_row_and_one_without_a_stretch_reads_nan_over_the_whole_track(run: Run) -> None:
    """A band in digital silence does not take the other bands' levels away."""
    out = _background(run, _track([-60.0] * 10, [FLOOR_DBFS] * 10, [-40.0] * 10, units="dB"))
    first, silent, last = _rows(out)
    assert (first, last) == ((0.0, 0.3, -60.0, 0.3), (0.0, 0.3, -40.0, 0.3))
    assert silent[:2] == (0.0, 1.0) and math.isnan(silent[2]) and silent[3] == 0.0
    assert out.label.tolist() == [0, 1, 2]


@pytest.mark.logic
@pytest.mark.parametrize("values", [[-60.0] * 2, [], [-60.0, -60.0, FLOOR_DBFS] * 4])
def test_a_track_without_a_measurable_stretch_reads_nan(run: Run, values: list[float]) -> None:
    """Too short, empty, or never `window_s` between samples of digital silence: no level is made up."""
    [(start, end, level, measured)] = _rows(_background(run, _track(values)))
    assert (start, end, measured) == (0.0, len(values) / RATE, 0.0) and math.isnan(level)


@pytest.mark.logic
def test_digital_silence_has_no_level_in_decibels_only(run: Run) -> None:
    """`FLOOR_DBFS` is skipped in a `dBFS` track; in a unit that is no level it is a value like any other."""
    values = [FLOOR_DBFS] * 5 + [-60.0] * 5
    assert _rows(_background(run, _track(values))) == [(0.5, 0.8, -60.0, 0.3)]
    [(start, _, level, _)] = _rows(_background(run, _track(values, units="g")))
    assert start == 0.0 and level == pytest.approx(FLOOR_DBFS, rel=1e-6)


@pytest.mark.logic
def test_digital_silence_has_no_level_in_a_float64_track(run: Run) -> None:
    """`FLOOR_DBFS` held in float64 is not the float32 value nearest to it, and is skipped all the same."""
    channel = ChannelInfo(name="level", type="level", units="dBFS")
    track = RegularGroup(channels=(channel,), sampling_rate=RATE, data=numpy.array([[FLOOR_DBFS] * 5 + [-60.0] * 5]))
    assert track.read().dtype == numpy.float64
    assert _rows(_background(run, track)) == [(0.5, 0.8, -60.0, 0.3)]


@pytest.mark.logic
def test_channels_in_two_units_are_refused(refused: Refused) -> None:
    """The levels of all channels are one column, which has one unit."""
    track = _track([-60.0] * 5, [1.0] * 5, units=("dBFS", "g"))
    assert isinstance(refused(background_level, {"window_s": WINDOW_S}, series=track), UnsupportedInput)


@pytest.mark.logic
@pytest.mark.parametrize("given", [{}, {"window_s": 0.0}, {"window_s": -0.1}, {"window_s": math.inf}])
def test_window_s_is_required_positive_and_finite(given: dict[str, float]) -> None:
    """The length of a pause depends on the recordings, so there is no default."""
    with pytest.raises(ValidationError):
        background_level.BackgroundLevelParams.model_validate(given)


@pytest.mark.logic
@pytest.mark.parametrize("width", [1, 2, 7, 40, 64])
def test_quietest_agrees_with_the_mean_of_every_stretch(width: int) -> None:
    """Over seeded tracks with unmeasured samples, whose lengths are and are not whole blocks of `width`."""
    rng = numpy.random.default_rng(width)
    for size in (width - 1, width, width + 1, 2 * width, 2 * width + 1, 200):
        values = rng.uniform(-90.0, -10.0, size)
        values[rng.random(size) < 1 / (2 * width)] = numpy.inf
        means = [float(values[i : i + width].mean()) for i in range(size - width + 1)]
        found = background_level.quietest(values, width)
        if min(means, default=math.inf) == math.inf:
            assert found is None
        else:
            assert found is not None and found[0] == int(numpy.argmin(means))
            assert found[1] == pytest.approx(min(means), rel=1e-12)


@pytest.mark.logic
def test_a_quiet_stretch_keeps_its_value_after_loud_samples() -> None:
    """The sum of a stretch holds none of the track before it: a level 1e-12 of the loud part's is exact."""
    values = numpy.concatenate((numpy.full(1000, 1e6 / 3.0), numpy.full(5, 1e-7)))
    found = background_level.quietest(values, 5)
    assert found is not None and found[0] == 1000
    assert found[1] == pytest.approx(1e-7, rel=1e-12)


class _Counted(float):
    """A number that counts the additions made with it."""

    made = 0

    def __add__(self, other: float) -> "_Counted":
        _Counted.made += 1
        return _Counted(float(self) + float(other))

    __radd__ = __add__


@pytest.mark.logic
def test_the_work_does_not_grow_with_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """At most three additions for each sample, whether a stretch holds 10 of them or 1000."""
    size = 5000
    for width in (10, 1000):
        monkeypatch.setattr(_Counted, "made", 0)
        values = numpy.array([_Counted(-(i % 97)) for i in range(size)], dtype=object)
        assert background_level.quietest(values, width) is not None
        assert size <= _Counted.made <= 3 * (size + width)


@pytest.mark.logic
def test_a_window_longer_than_the_track_reserves_no_window() -> None:
    """The memory taken is that of the track at most, however long the window."""
    values = numpy.full(1000, -60.0)
    tracemalloc.start()
    try:
        assert background_level.quietest(values, 1_000_000) is None
        assert tracemalloc.get_traced_memory()[1] < 2 * values.nbytes
    finally:
        tracemalloc.stop()


def _pauses(valid: numpy.ndarray, track: Any) -> Intervals:  # noqa: ANN401
    firsts, stops = series_helpers.true_runs(valid)
    pauses: Intervals = series_helpers.intervals_of(track, firsts.tolist(), stops.tolist())
    return pauses


def _lowest_of_pauses(run: Run, track: Any, pauses: Intervals) -> float:  # noqa: ANN401
    """Return the lowest background of `pauses`, by crop, background_level, place and summarize."""
    cut = run(crop, {}, series=track, spans=pauses)
    found = [_background(run, clip) for clip in cut["clips"]]
    by_pause = run(place, {}, elements=found, spans=cut["extents"])["placed"]
    summary = run(summarize, {"stats": ["min"]}, measures=by_pause)["summary"]
    assert summary.value_names[0] == "level.min" and summary.values is not None
    return float(summary.values[0, 0])


@pytest.mark.logic
def test_no_stretch_holds_a_sample_of_a_span_left_out(run: Run) -> None:
    """The quietest stretch outside the spans, not across one, in each channel; with nothing left it reads NaN."""
    values = [-80.0] * 4 + [-60.0] * 2 + [-90.0] + [-60.0] * 2 + [-50.0] * 3
    track = _track(values, values)
    spans = series_helpers.intervals_of(track, [0, 6], [4, 7])
    out = run(background_level, {"window_s": WINDOW_S}, series=track, leave_out=spans)["background"]
    [first, second] = _rows(out)
    assert first == second and first[:2] == (0.7, 1.0) and first[2] == pytest.approx(-170.0 / 3)
    everything = series_helpers.intervals_of(track, [0], [len(values)])
    nothing = run(background_level, {"window_s": WINDOW_S}, series=track, leave_out=everything)["background"]
    assert all(math.isnan(level) and measured == 0 for _, _, level, measured in _rows(nothing))


@pytest.mark.logic
def test_with_no_pause_as_long_as_the_window_the_lowest_is_missing(run: Run) -> None:
    """Two pauses of two samples, for a stretch of three: no number that could be read as a quiet recording."""
    valid = numpy.array([True] * 2 + [False] * 5 + [True] * 2)
    track = _track([-60.0] * 9)
    assert math.isnan(_lowest_of_pauses(run, track, _pauses(valid, track)))


@pytest.mark.logic
def test_outside_some_spans_the_level_is_that_of_the_quietest_pause(run: Run) -> None:
    """A stretch quieter than every pause is not read when it is cut out, and a pause too short adds nothing."""
    values = numpy.array([-60.0] * 10 + [-80.0] * 10 + [-85.0] + [-30.0] * 9 + [-65.0] * 10)
    valid = numpy.array([True] * 10 + [False] * 10 + [True] + [False] * 9 + [True] * 10)
    track = _track(values)
    assert _rows(_background(run, track))[0][2] < -80.0
    assert _lowest_of_pauses(run, track, _pauses(valid, track)) == -65.0


@pytest.mark.logic
@pytest.mark.parametrize("excluding", [False, True])
def test_seeded_tracks_read_what_1x_reads_where_both_measure(run: Run, excluding: bool) -> None:
    """A whole track, and the pauses of one, against 1.x's level over the same samples, without its two differences.

    They have tests of their own below: 1.x skips all under -90 dB, and with no whole stretch reads single samples.
    """
    rng = numpy.random.default_rng(20261228)
    for _ in range(40):
        values = rng.uniform(-70.0, -30.0, int(rng.integers(12, 60)))
        valid = numpy.ones(values.size, dtype=bool)
        if excluding:
            valid[4 : 4 + int(rng.integers(1, 8))] = False
        track = _track(values)
        ours = (
            _lowest_of_pauses(run, track, _pauses(valid, track)) if excluding else _rows(_background(run, track))[0][2]
        )
        assert ours == pytest.approx(_in_1x(values, valid), abs=1e-5)


@pytest.mark.logic
def test_a_level_under_1xs_cut_is_background_here(run: Run) -> None:
    """1.x skips what is under -90 dB; here only `FLOOR_DBFS` has no level."""
    values = numpy.array([-60.0] * 10 + [-100.0] * 10)
    assert _rows(_background(run, _track(values)))[0][2] == -100.0
    assert _in_1x(values, numpy.ones(20, dtype=bool)) == -60.0


@pytest.mark.logic
def test_without_a_whole_stretch_1x_reads_one_sample_and_this_reads_nan(run: Run) -> None:
    """Two measured samples at a time, for a stretch of three."""
    values = numpy.array([-60.0, -50.0, FLOOR_DBFS] * 4)
    assert math.isnan(_rows(_background(run, _track(values)))[0][2])
    assert _in_1x(values, numpy.ones(12, dtype=bool)) == -60.0


def _noise_beside_silence() -> Audio:
    """Return a second of noise at about -40 dBFS, one of digital silence and one of the noise again, at 1 kHz."""
    samples = numpy.random.default_rng(3).normal(0.0, 0.01, 3000)
    samples[1000:2000] = 0.0
    return Audio.from_array(samples.astype(numpy.float32), 1000.0)


@pytest.mark.logic
def test_an_rms_level_reads_the_noise_beside_digital_silence_and_a_hilbert_one_does_not(run: Run) -> None:
    """The limit the page names: a Hilbert envelope of digital silence reads levels above `FLOOR_DBFS`."""

    def level_of(**how: Any) -> float:  # noqa: ANN401
        track = run(envelope, {"units": "dbfs", **how}, series=_noise_beside_silence())["envelope"]
        return _rows(_background(run, track, window_s=0.5))[0][2]

    assert level_of(method="rms", smooth_s=0.05) == pytest.approx(-40.0, abs=1.0)
    assert level_of(method="hilbert") < -60.0


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.background_level::", "signal.background_level/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
