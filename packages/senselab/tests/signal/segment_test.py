"""`signal.segment`: pause-aware pieces as intervals, against known pauses and 1.x."""

from typing import Any

import numpy
import pytest
from pydantic import ValidationError
from senselab.signal.tasks import crop, segment
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.signals import Audio, ChannelInfo, RegularGroup
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.audio_io import READER
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_worker.faults import ContentFault

LOCK_RECORDS = packaged_lock_records("senselab")
NS = 1_000_000_000
RATE = 100.0


def _signal(blocks: list[tuple[float, float]], channels: int = 1) -> Audio:
    """Return an Audio of constant blocks: `(level, seconds)` at 100 Hz, one row per channel."""
    samples = numpy.concatenate(
        [numpy.full(round(seconds * RATE), level, dtype=numpy.float32) for level, seconds in blocks]
    )
    return Audio.from_array(numpy.tile(samples, (channels, 1)), RATE)


def _seconds(out: Any) -> list[tuple[float, float]]:  # noqa: ANN401
    return [(s / NS, e / NS) for s, e in zip(out.start_ns.tolist(), out.end_ns.tolist(), strict=True)]


def _call(run: Run, series: Any, **params: Any) -> Any:  # noqa: ANN401
    return run(segment, params, series=series)["segments"]


def _params(**over: Any) -> dict[str, Any]:  # noqa: ANN401
    given: dict[str, Any] = {"max_s": 3.0, "threshold": 0.1, "min_pause_s": 0.2, "frame_s": 0.01}
    given.update(over)
    return given


def _notes(series: Any, **params: Any) -> list[dict[str, Any]]:  # noqa: ANN401
    [result] = segment.handle(
        None,
        [{"id": "a", "inputs": {"series": wire_form(series, READER)}}],
        {**_params(**params), "backend_params": {}},
    )
    assert "error" not in result, result["error"]
    notes: list[dict[str, Any]] = result.get("notes", [])
    return notes


@pytest.mark.logic
def test_cuts_are_the_last_pause_middle_that_fits_in_the_longest_piece(run: Run) -> None:
    """Pauses at 2.0, 5.0 and 8.0 s give cuts at their middles 2.2, 5.2 and 8.2 s under a 3 s longest piece."""
    series = _signal([(0.5, 2.0), (0.0, 0.4), (0.5, 2.6), (0.0, 0.4), (0.5, 2.6), (0.0, 0.4), (0.5, 1.6)])
    out = _call(run, series, **_params())
    assert _seconds(out) == [(0.0, 2.2), (2.2, 5.2), (5.2, 8.2), (8.2, 10.0)]
    assert out.start_ns.tolist() == [0, 2_200_000_000, 5_200_000_000, 8_200_000_000]
    assert out.end_ns.tolist() == [2_200_000_000, 5_200_000_000, 8_200_000_000, 10_000_000_000]
    assert out.label.tolist() == [0, 1, 2, 3] and out.time_step_ns == 10_000_000
    assert out.clock_id == series.anchor.clock_id
    assert _notes(series) == [{"backend": "signal.segment", "counts": {"forced_cuts": 0}}]


@pytest.mark.logic
def test_a_pause_of_exactly_min_pause_s_counts_and_one_sample_short_does_not(run: Run) -> None:
    """A 20-sample pause at 100 Hz meets `min_pause_s=0.2` and cuts at sample 210; a 19-sample pause does not."""
    exact = _signal([(0.5, 2.0), (0.0, 0.2), (0.5, 1.8)])
    assert _seconds(_call(run, exact, **_params())) == [(0.0, 2.1), (2.1, 4.0)]
    assert _notes(exact) == [{"backend": "signal.segment", "counts": {"forced_cuts": 0}}]
    short = _signal([(0.5, 2.0), (0.0, 0.19), (0.5, 1.81)])
    out = _call(run, short, **_params())
    assert out.start_ns[0] == 0 and out.end_ns[-1] == 4 * NS and len(out.start_ns) == 2
    assert 2_000_000_000 <= out.start_ns[1] <= 2_180_000_000
    assert _notes(short) == [{"backend": "signal.segment", "counts": {"forced_cuts": 1}}]


@pytest.mark.logic
def test_a_stretch_without_a_pause_cuts_at_the_quietest_point_in_its_second_half(run: Run) -> None:
    """A 0.1 s dip to 0.2, too short to be a pause, is the quietest point of the window from 1.5 to 3.0 s."""
    series = _signal([(0.5, 2.6), (0.2, 0.1), (0.5, 1.3)])
    assert _seconds(_call(run, series, **_params())) == [(0.0, 2.6), (2.6, 4.0)]
    assert _notes(series) == [{"backend": "signal.segment", "counts": {"forced_cuts": 1}}]


@pytest.mark.logic
def test_no_pause_at_all_cuts_the_second_half_of_each_longest_piece(run: Run) -> None:
    """A constant signal has no pause: each forced cut is the middle of the window from half to the longest piece."""
    series = _signal([(0.5, 10.0)])
    assert _seconds(_call(run, series, **_params())) == [
        (0.0, 2.25),
        (2.25, 4.5),
        (4.5, 6.75),
        (6.75, 9.0),
        (9.0, 10.0),
    ]
    assert _notes(series) == [{"backend": "signal.segment", "counts": {"forced_cuts": 4}}]


@pytest.mark.logic
def test_silence_throughout_tiles_the_recording_with_forced_cuts(run: Run) -> None:
    """All silence is one pause: its middle fits only after a forced cut, then fits, then forces again."""
    series = _signal([(0.0, 10.0)])
    out = _call(run, series, **_params())
    assert _seconds(out) == [(0.0, 2.25), (2.25, 5.0), (5.0, 7.25), (7.25, 10.0)]
    assert _notes(series) == [{"backend": "signal.segment", "counts": {"forced_cuts": 2}}]


@pytest.mark.logic
def test_a_recording_no_longer_than_the_longest_piece_is_one_piece(run: Run) -> None:
    """Two seconds under a 3 s longest piece, and three seconds at it, are each a single piece."""
    assert _seconds(_call(run, _signal([(0.5, 2.0)]), **_params())) == [(0.0, 2.0)]
    assert _seconds(_call(run, _signal([(0.5, 3.0)]), **_params())) == [(0.0, 3.0)]


@pytest.mark.logic
def test_a_pause_counts_only_when_every_channel_is_below_the_threshold(run: Run) -> None:
    """With both channels quiet at 2.0 s the cut is the pause middle; one channel loud throughout forces a cut."""
    both_quiet = _signal([(0.5, 2.0), (0.0, 0.4), (0.5, 3.6)], channels=2)
    assert _seconds(_call(run, both_quiet, **_params())) == [(0.0, 2.2), (2.2, 4.45), (4.45, 6.0)]
    samples = numpy.concatenate(
        [
            numpy.full(200, 0.5, dtype=numpy.float32),
            numpy.full(40, 0.0, dtype=numpy.float32),
            numpy.full(360, 0.5, dtype=numpy.float32),
        ]
    )
    mixed = Audio.from_array(numpy.stack([samples, numpy.full(600, 0.5, dtype=numpy.float32)]), RATE)
    assert _seconds(_call(run, mixed, **_params())) == [(0.0, 2.25), (2.25, 4.5), (4.5, 6.0)]
    assert _notes(mixed) == [{"backend": "signal.segment", "counts": {"forced_cuts": 2}}]


@pytest.mark.logic
def test_the_segments_cut_the_recording_with_signal_crop_without_loss(run: Run) -> None:
    """The intervals are `signal.crop`'s spans: their clips join back to the whole recording, in order."""
    series = _signal([(0.5, 2.0), (0.0, 0.4), (0.5, 2.6), (0.0, 0.4), (0.5, 2.6), (0.0, 0.4), (0.5, 1.6)])
    spans = _call(run, series, **_params())
    clips = run(crop, {"pad_s": 0.0}, series=series, spans=spans)["clips"]
    assert [c.frames for c in clips] == [220, 300, 300, 180]
    numpy.testing.assert_array_equal(numpy.concatenate([c.read() for c in clips], axis=1), series.read())


@pytest.mark.logic
def test_a_series_without_samples_is_a_content_fault(refused: Refused) -> None:
    """Segmenting nothing is undefined: the item fails, naming the series."""
    empty = RegularGroup(
        channels=(ChannelInfo(name="c", type="audio", units="FS"),),
        sampling_rate=RATE,
        data=numpy.zeros((1, 0), dtype=numpy.float32),
    )
    assert isinstance(refused(segment, _params(), series=empty), ContentFault)


@pytest.mark.logic
def test_params_refuse_non_positive_or_non_finite_values_and_keep_the_1x_defaults() -> None:
    """A longest piece, threshold, shortest pause or frame that is not positive and finite is refused at params."""
    for bad in (
        {"max_s": 0.0},
        {"max_s": float("inf")},
        {"max_s": 1.0, "threshold": 0.0},
        {"max_s": 1.0, "threshold": float("nan")},
        {"max_s": 1.0, "threshold": 0.1, "min_pause_s": 0.0},
        {"max_s": 1.0, "threshold": 0.1, "frame_s": -0.01},
    ):
        with pytest.raises(ValidationError):
            segment.SegmentParams(**bad)
    defaults = segment.SegmentParams(max_s=3.0, threshold=0.1)
    assert (defaults.min_pause_s, defaults.frame_s) == (0.2, 0.02)


@pytest.mark.logic
def test_the_segments_are_on_the_clock_of_the_series_and_tile_it(run: Run) -> None:
    """Every piece starts where the last ended, the first at 0 and the last at the series' end, in sample steps."""
    series = _signal([(0.5, 9.0)])
    out = _call(run, series, **_params())
    assert out.clock_id == series.anchor.clock_id
    assert out.start_ns[0] == 0 and out.end_ns[-1] == 9 * NS
    assert out.start_ns[1:].tolist() == out.end_ns[:-1].tolist()
    assert all(e - s > 0 for s, e in zip(out.start_ns.tolist(), out.end_ns.tolist(), strict=True))
    assert all(e - s <= 3 * NS for s, e in zip(out.start_ns.tolist(), out.end_ns.tolist(), strict=True))


@pytest.mark.logic
def test_a_pause_of_exactly_min_pause_s_counts_with_a_frame_wider_than_a_sample() -> None:
    """A 20-sample pause at 100 Hz meets `min_pause_s=0.2` under `frame_s=0.02` and cuts at sample 210."""
    samples = numpy.concatenate(
        [
            numpy.full(200, 0.5, dtype=numpy.float32),
            numpy.zeros(20, dtype=numpy.float32),
            numpy.full(180, 0.5, dtype=numpy.float32),
        ]
    )[None]
    params = segment.SegmentParams(max_s=3.0, threshold=0.1, min_pause_s=0.2, frame_s=0.02)
    assert segment.segments_of(samples, RATE, params) == ([0, 210], [210, 400], 0)


@pytest.mark.logic
def test_a_pause_one_sample_short_of_min_pause_s_does_not_count_with_a_wide_frame() -> None:
    """A 19-sample pause at 100 Hz is short of `min_pause_s=0.2` under `frame_s=0.02`: the cut is forced."""
    samples = numpy.concatenate(
        [
            numpy.full(200, 0.5, dtype=numpy.float32),
            numpy.zeros(19, dtype=numpy.float32),
            numpy.full(181, 0.5, dtype=numpy.float32),
        ]
    )[None]
    params = segment.SegmentParams(max_s=3.0, threshold=0.1, min_pause_s=0.2, frame_s=0.02)
    assert segment.segments_of(samples, RATE, params) == ([0, 218], [218, 400], 1)


@pytest.mark.logic
def test_a_pause_at_the_start_or_end_counts_with_a_wide_frame() -> None:
    """A 20-sample pause at the start or end meets `min_pause_s=0.2` under `frame_s=0.02` and cuts at its middle."""
    params = segment.SegmentParams(max_s=3.0, threshold=0.1, min_pause_s=0.2, frame_s=0.02)
    start = numpy.concatenate([numpy.zeros(20, dtype=numpy.float32), numpy.full(580, 0.5, dtype=numpy.float32)])[None]
    assert segment.segments_of(start, RATE, params) == ([0, 10, 235, 460], [10, 235, 460, 600], 2)
    end = numpy.concatenate(
        [
            numpy.full(280, 0.5, dtype=numpy.float32),
            numpy.zeros(20, dtype=numpy.float32),
            numpy.full(280, 0.5, dtype=numpy.float32),
            numpy.zeros(20, dtype=numpy.float32),
        ]
    )[None]
    assert segment.segments_of(end, RATE, params) == ([0, 290, 590], [290, 590, 600], 0)


@pytest.mark.logic
def test_a_pause_one_sample_short_at_the_start_does_not_count_with_a_wide_frame() -> None:
    """A 19-sample pause at the start is short of `min_pause_s=0.2` under `frame_s=0.02`: the cut is forced."""
    params = segment.SegmentParams(max_s=3.0, threshold=0.1, min_pause_s=0.2, frame_s=0.02)
    samples = numpy.concatenate([numpy.zeros(19, dtype=numpy.float32), numpy.full(381, 0.5, dtype=numpy.float32)])[None]
    assert segment.segments_of(samples, RATE, params) == ([0, 225], [225, 400], 1)


@pytest.mark.logic
def test_a_max_s_shorter_than_one_sample_is_a_content_fault() -> None:
    """`max_s=0.005` s at 100 Hz holds no whole sample, so no piece can be at most `max_s`."""
    samples = numpy.full((1, 10), 0.5, dtype=numpy.float32)
    params = segment.SegmentParams(max_s=0.005, threshold=0.1, min_pause_s=0.2, frame_s=0.01)
    with pytest.raises(ContentFault, match="max_s 0.005"):
        segment.segments_of(samples, RATE, params)


@pytest.mark.logic
def test_a_max_s_of_exactly_one_sample_tiles_in_samples() -> None:
    """`max_s=0.01` s at 100 Hz is one sample: five loud samples give five one-sample pieces."""
    samples = numpy.full((1, 5), 0.5, dtype=numpy.float32)
    params = segment.SegmentParams(max_s=0.01, threshold=0.1, min_pause_s=0.2, frame_s=0.01)
    assert segment.segments_of(samples, RATE, params) == ([0, 1, 2, 3, 4], [1, 2, 3, 4, 5], 4)


@pytest.mark.logic
def test_a_nan_in_the_forced_window_is_not_the_quietest_sample() -> None:
    """A NaN level is not quiet: a constant signal with one NaN forces the cut to the middle of the half."""
    samples = numpy.full((1, 400), 0.5, dtype=numpy.float32)
    samples[0, 260] = numpy.nan
    params = segment.SegmentParams(max_s=3.0, threshold=0.1, min_pause_s=0.2, frame_s=0.01)
    assert segment.segments_of(samples, RATE, params) == ([0, 225], [225, 400], 1)


@pytest.mark.logic
def test_a_pause_already_cut_at_its_middle_is_not_taken_again() -> None:
    """A 600-sample silence has one middle, at 300: the next cut after 300 is forced, not the same middle."""
    samples = numpy.concatenate([numpy.zeros(600, dtype=numpy.float32), numpy.full(100, 0.5, dtype=numpy.float32)])[
        None
    ]
    params = segment.SegmentParams(max_s=3.0, threshold=0.1, min_pause_s=0.2, frame_s=0.01)
    assert segment.segments_of(samples, RATE, params) == ([0, 300, 525], [300, 525, 700], 1)


@pytest.mark.logic
def test_a_level_at_threshold_is_not_below_it() -> None:
    """A constant level equal to `threshold` is no pause: the cut is forced to the middle of the half."""
    samples = numpy.full((1, 400), 0.1, dtype=numpy.float32)
    params = segment.SegmentParams(max_s=3.0, threshold=0.1, min_pause_s=0.2, frame_s=0.01)
    assert segment.segments_of(samples, RATE, params) == ([0, 225], [225, 400], 1)


@pytest.mark.logic
def test_a_long_constant_recording_tiles_in_equal_forced_pieces() -> None:
    """360 s of constant level at 100 Hz gives 159 forced cuts, each piece at most 300 samples."""
    samples = numpy.full((1, 36_000), 0.5, dtype=numpy.float32)
    params = segment.SegmentParams(max_s=3.0, threshold=0.1, min_pause_s=0.2, frame_s=0.01)
    firsts, stops, forced = segment.segments_of(samples, RATE, params)
    assert (firsts[0], stops[-1], forced, len(firsts)) == (0, 36_000, 159, 160)
    assert all(stop - first <= 300 for first, stop in zip(firsts, stops, strict=True))
    assert firsts[1:] == stops[:-1]


@pytest.mark.logic
def test_the_series_input_is_a_regular_series_not_a_video() -> None:
    """The numpy backend reads a regular series; there is no video backend to send a video to."""
    assert REGISTRY.spec("signal.segment").inputs["series"] == "RegularSeries"


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.segment::", "signal.segment/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
