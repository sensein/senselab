"""`signal.above_background`: a track less its own running background."""

import tracemalloc
from typing import Any

import numpy
import pytest
from pydantic import ValidationError
from senselab.signal.tasks import above_background, activity, envelope, track_movement
from senselab.signal.tasks.floor import FLOOR_DBFS
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio, ChannelInfo, RegularGroup, RegularRecording
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_worker.faults import ContentFault

LOCK_RECORDS = packaged_lock_records("senselab")
NS = 1_000_000_000
RATE = 10.0
RNG = numpy.random.default_rng(20261229)


def _track(*channels: Any, units: str = "dBFS", rate: float = RATE) -> RegularRecording:  # noqa: ANN401
    """Return the track of `channels` at `rate`, as `signal.envelope` gives one."""
    named = tuple(ChannelInfo(name=f"ch{i}", type="audio", units=units) for i in range(len(channels)))
    data = numpy.asarray(channels, dtype=numpy.float32)
    return RegularRecording.from_group(RegularGroup(channels=named, sampling_rate=rate, data=data))


def _spans(track: RegularRecording, *seconds: tuple[float, float]) -> Intervals:
    """Return the spans of `seconds`, each a start and an end, on the clock of `track`."""
    return Intervals(
        start_ns=numpy.array([round(a * NS) for a, _ in seconds], dtype=numpy.int64),
        end_ns=numpy.array([round(b * NS) for _, b in seconds], dtype=numpy.int64),
        label=numpy.array(["span"] * len(seconds)),
        clock_id=track.anchor.clock_id,
        time_step_ns=NS // 10,
    )


def _whole(track: RegularRecording) -> Intervals:
    return _spans(track, (0.0, track.group.frames / track.group.sampling_rate))


def _above(
    run: Run, track: RegularRecording, window_s: float, percentile: float = 50.0, within: Intervals | None = None
) -> numpy.ndarray:
    """Return the samples of `above`, the background read `within` or in the whole track."""
    given = {"series": track, "within": within or _whole(track)}
    out = run(above_background, {"window_s": window_s, "percentile": percentile}, **given)["above"]
    assert type(out) is RegularRecording and out.anchor.clock_id == track.anchor.clock_id
    return numpy.asarray(out.group.data)


def _exact(values: numpy.ndarray, width: int, percentile: float) -> numpy.ndarray:
    """Return `values` less the percentile over all samples within `width // 2` of each, those there are at an end."""
    half = width // 2
    around = (values[max(0, i - half) : i + half + 1] for i in range(values.size))
    return numpy.asarray(values - numpy.array([numpy.percentile(x, percentile) for x in around]))


@pytest.mark.logic
@pytest.mark.parametrize("percentile", [0.0, 20.0, 50.0, 100.0])
def test_a_window_of_few_samples_has_the_exact_percentile(run: Run, percentile: float) -> None:
    """Every sample less the percentile of the samples around it, at the ends of those there are, in each channel."""
    levels = RNG.normal(-50.0, 5.0, (2, 60)).astype(numpy.float32)
    found = _above(run, _track(*levels), 1.0, percentile)
    expected = numpy.stack([_exact(row.astype(numpy.float64), 10, percentile) for row in levels])
    assert found == pytest.approx(expected, abs=1e-4)


@pytest.mark.logic
def test_a_long_window_is_close_to_the_exact_percentile(run: Run) -> None:
    """On the coarser grid: a level that swings 100 times a second, whose period the grid must not fall in step with."""
    rate, seconds = 4000.0, 4
    times = numpy.arange(int(rate * seconds)) / rate
    swing = 20.0 * numpy.log10(numpy.abs(numpy.sin(2 * numpy.pi * 50 * times)) + 0.05) - 40.0
    found = _above(run, _track(swing, rate=rate), 2.0, 20.0)[0]
    assert numpy.abs(found - _exact(swing, 8000, 20.0)).max() < 1.0


@pytest.mark.logic
@pytest.mark.parametrize("window_s", [100.0, 1000.0, 3600.0])
def test_a_window_longer_than_the_track_reads_all_of_it(run: Run, window_s: float) -> None:
    """The background of 10 s that start loud is that of all its samples, however long the window."""
    level = numpy.random.default_rng(0).normal(-60.0, 1.0, 1000)
    level[:5] = level[500:520] = -30.0
    found = _above(run, _track(level, rate=100.0), window_s)[0]
    assert found == pytest.approx(level - numpy.median(level), abs=0.5)


@pytest.mark.logic
def test_a_brief_sound_stands_out_of_a_background_that_changes(run: Run) -> None:
    """20 dB in a quiet part and in a loud one, where one floor for the whole track gives 20 and 40."""
    level = numpy.repeat([-60.0, -40.0], 100)
    level[[50, 150]] += 20.0
    found = _above(run, _track(level), 2.0)[0]
    assert found[[50, 150]].tolist() == [20.0, 20.0] and found[[20, 180]].tolist() == [0.0, 0.0]


@pytest.mark.logic
def test_events_that_fill_the_window_are_left_out_of_the_background(run: Run) -> None:
    """Events for 8 of every 10 samples are their own background, unless it is read between them."""
    level = numpy.where(numpy.arange(200) % 10 < 8, -40.0, -60.0)
    track = _track(level)
    assert _above(run, track, 4.0)[0][100] == 0.0
    between = _spans(track, *[(s + 0.8, s + 1.0) for s in range(20)])
    assert _above(run, track, 4.0, within=between)[0][100] == 20.0


@pytest.mark.logic
def test_an_event_longer_than_the_window_has_the_nearest_background(run: Run) -> None:
    """In its middle no window reaches outside: the background is between those before and after it."""
    level = numpy.concatenate([numpy.full(50, -60.0), numpy.full(101, -30.0), numpy.full(50, -50.0)])
    track = _track(level)
    found = _above(run, track, 1.0, within=_spans(track, (0.0, 5.0), (15.1, 20.1)))[0]
    assert found[100] == pytest.approx(25.0, abs=0.01) and (found[50:151] > 19.9).all()


@pytest.mark.logic
def test_digital_silence_is_no_background_and_has_no_height(run: Run) -> None:
    """A level at `FLOOR_DBFS` stays there, which other tools take for no level, and pulls no background down."""
    level = numpy.full(100, -50.0)
    level[30:70] = FLOOR_DBFS
    found = _above(run, _track(level), 2.0)[0]
    assert found[30:70] == pytest.approx(FLOOR_DBFS) and not found[:30].any() and not found[70:].any()
    silent = _above(run, _track(numpy.full(20, FLOOR_DBFS)), 2.0)[0]
    assert silent == pytest.approx(FLOOR_DBFS)


@pytest.mark.logic
def test_a_track_without_a_background_is_refused(refused: Refused) -> None:
    """No span over a sample with a level, and no span at all."""
    track, params = _track([-40.0, -40.0, FLOOR_DBFS]), {"window_s": 1.0, "percentile": 50.0}
    for within in (_spans(track, (0.2, 0.3)), _spans(track)):
        error = refused(above_background, params, series=track, within=within)
        assert isinstance(error, ContentFault) and "'ch0'" in str(error)


@pytest.mark.logic
def test_spans_missed_by_a_long_window_name_it_as_the_cause(refused: Refused) -> None:
    """A span of 0.02 s falls between the points read for a window of 100 s."""
    track = _track(RNG.normal(-60.0, 1.0, 100_000), rate=1000.0)
    params = {"window_s": 100.0, "percentile": 50.0}
    error = refused(above_background, params, series=track, within=_spans(track, (10.02, 10.04)))
    assert isinstance(error, ContentFault) and "window_s" in str(error)


@pytest.mark.logic
@pytest.mark.parametrize(("units", "given"), [("dBFS", "dB"), ("dB", "dB"), ("g", "g")])
def test_the_units_are_those_of_a_difference(run: Run, units: str, given: str) -> None:
    """A level over a level is in dB; any other track keeps its units, and 0 in it is a value."""
    track = _track([0.0, 0.0, 3.0, 0.0], units=units)
    out = run(above_background, {"window_s": 0.3, "percentile": 50.0}, series=track, within=_whole(track))
    assert out["above"].channels[0].units == given and out["above"].group.data[0].tolist() == [0.0, 0.0, 3.0, 0.0]


@pytest.mark.logic
def test_the_next_tools_read_it(run: Run) -> None:
    """Spans of a knock in a loud part by `signal.activity`, and the height of an event by `signal.track_movement`."""
    rate = 1000
    sound = RNG.normal(0.0, 1.0, 4 * rate) * numpy.repeat([0.001, 0.01], 2 * rate)
    sound[3000:3010] = 0.5
    audio = Audio.from_array(sound[None].astype(numpy.float32), rate)
    level = run(envelope, {"method": "rms", "smooth_s": 0.02, "units": "dbfs"}, series=audio)["envelope"]
    above = run(above_background, {"window_s": 0.5, "percentile": 50.0}, series=level, within=_whole(level))["above"]
    spans = run(activity, {"on_level": 15.0}, series=above)["spans"]
    assert spans.start_ns / NS == pytest.approx([3.0], abs=0.02)
    row = run(track_movement, {}, track=above, spans=spans)["movement"]
    assert row.values is not None and row.values[0, 2] == pytest.approx(31.0, abs=2.0)


@pytest.mark.logic
def test_memory_does_not_grow_with_the_window(run: Run) -> None:
    """A window over the whole of a track of 200,000 samples holds the track a few times, not the pairs of samples."""
    track = _track(RNG.normal(-50.0, 5.0, 200_000), rate=1000.0)
    tracemalloc.start()
    try:
        _above(run, track, 200.0)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 20 * 8 * 200_000


@pytest.mark.logic
@pytest.mark.parametrize("params", [{"window_s": 0.0}, {"percentile": -1.0}, {"percentile": 100.5}, {"window_s": "x"}])
def test_params_outside_their_range_are_refused(params: dict[str, Any]) -> None:
    """No window, a percentile outside 0 to 100, and no number."""
    with pytest.raises(ValidationError):
        above_background.AboveBackgroundParams(**{"window_s": 1.0, "percentile": 50.0, **params})


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.above_background::", "signal.above_background/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
