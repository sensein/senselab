"""FCPE as the pitch of `audio.voice_features`: its voicing, its f0 summary, and the f0 range it gives Praat."""

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy
import pytest
from praat_engine_test import BACKEND, LIBRARY, SAMPLES, SETTINGS, ScriptedFcpe
from senselab.audio.tasks.voice_features import praat as pr
from senselab.audio.tasks.voice_features.praat_backend import PraatParams


def _track(f0: list[float], confidence: list[float]) -> pr.PitchTrack:
    return pr.PitchTrack(numpy.arange(len(f0)) * 0.01, numpy.array(f0), numpy.array(confidence))


class WideSound:
    """A sound whose wide pitch pass finds the given f0 values, 0 for unvoiced frames, counting the passes."""

    def __init__(self, frames: list[float]) -> None:
        """Hold the wide pass's frames."""
        self.frames = numpy.asarray(frames, dtype=numpy.float64)
        self.passes = 0

    def to_pitch_ac(self, **_: float) -> Any:  # noqa: ANN401
        """Return the wide pass: its frames as a pitch's `selected_array`."""
        self.passes += 1
        return SimpleNamespace(selected_array={"frequency": self.frames})


class Engine(pr.PraatEngine):
    """An engine over a scripted FCPE whose sound is the `wide` pass of the test, so no Praat is needed."""

    def __init__(self, f0: list[float], confidence: list[float] | None = None, wide: list[float] | None = None) -> None:
        """Script FCPE's frames and the wide pass."""
        super().__init__(LIBRARY, ScriptedFcpe(f0, confidence or [0.9] * len(f0)))
        self.wide = WideSound(wide if wide is not None else [120.0] * 100)

    def sound(self, samples: numpy.ndarray) -> Any:  # noqa: ANN401, ARG002
        """The scripted wide pass."""
        return self.wide


def _engine(f0: list[float], confidence: list[float] | None = None) -> Engine:
    return Engine(f0, confidence)


def _range(voiced: list[float], wide: WideSound | None = None, **backend: float) -> tuple[dict[str, float], WideSound]:
    wide = wide or WideSound([120.0] * 100)
    return _engine(voiced).derive_range(wide, numpy.asarray(voiced), {**BACKEND, **backend}), wide


@pytest.mark.logic
def test_a_frame_is_voiced_when_its_confidence_is_over_the_threshold_and_its_f0_is_a_pitch_inside_the_bounds() -> None:
    """Strictly over the threshold; an f0 of 0 is no pitch; bounds, where given, are inclusive."""
    track = _track([100.0, 200.0, 300.0, 0.0, 150.0], [0.9, 0.3, 0.5, 0.9, 0.31])
    assert track.voiced(0.3).tolist() == [True, False, True, False, True]
    assert track.voiced(0.3, (150.0, 250.0)).tolist() == [False, False, False, False, True]
    assert track.voiced(0.95).tolist() == [False] * 5


@pytest.mark.logic
def test_the_voicing_threshold_is_a_backend_param_with_its_default_and_reaches_the_engine() -> None:
    """The default is 0.3; a higher one drops the frames of lower confidence from the mean."""
    assert PraatParams().fcpe_voicing_threshold == 0.3
    engine = Engine([100.0, 110.0, 120.0, 130.0], [0.9, 0.8, 0.7, 0.6])
    means = {}
    for threshold in (0.3, 0.75):
        settings = pr.Settings(0.025, 0.005, None, {**BACKEND, "fcpe_voicing_threshold": threshold})
        means[threshold] = engine.summary(SAMPLES, ["mean_f0_hertz"], settings)[0]
    assert means == {0.3: 115.0, 0.75: 105.0}


@pytest.mark.logic
def test_params_refuse_a_threshold_outside_0_to_1_and_a_range_rule_out_of_order() -> None:
    """The latent peak is a probability; the percentiles are ordered; the margin is at least 1."""
    for bad in (
        {"fcpe_voicing_threshold": 1.5},
        {"fcpe_voicing_threshold": -0.1},
        {"fcpe_range_low_percentile": 99.0, "fcpe_range_high_percentile": 1.0},
        {"fcpe_range_margin": 0.9},
    ):
        with pytest.raises(ValueError, match=next(iter(bad))):
            PraatParams(**bad)


@pytest.mark.logic
def test_the_range_is_p1_over_1_2_to_p99_times_1_2_of_the_voiced_f0() -> None:
    """Voiced f0 of 100 to 200 Hz has p1 = 101 and p99 = 199, so the range is [101 / 1.2, 199 * 1.2]."""
    got, wide = _range([float(f) for f in range(100, 201)])
    assert got["pitch_floor"] == pytest.approx(101.0 / 1.2) and got["pitch_ceiling"] == pytest.approx(199.0 * 1.2)
    assert (got["pitch_range_from_fcpe"], got["pitch_frames"], got["pitch_range_fell_back"]) == (1.0, 101.0, 0.0)
    assert wide.passes == 0


@pytest.mark.logic
def test_the_range_is_clipped_to_the_search_range() -> None:
    """p1 of 52 Hz would give 43 Hz and p99 of 580 Hz would give 696 Hz; the search range is 50 to 600 Hz."""
    got, _ = _range([52.0] * 50 + [580.0] * 50)
    assert (got["pitch_floor"], got["pitch_ceiling"]) == (50.0, 600.0)


@pytest.mark.logic
def test_the_percentiles_and_the_margin_are_backend_params() -> None:
    """Percentiles 0 and 100 with a margin of 1 reach the extreme voiced frames exactly."""
    voiced = [float(f) for f in range(100, 201)]
    got, _ = _range(voiced, fcpe_range_low_percentile=0.0, fcpe_range_high_percentile=100.0, fcpe_range_margin=1.0)
    assert (got["pitch_floor"], got["pitch_ceiling"]) == (100.0, 200.0)
    assert PraatParams().model_dump()["fcpe_range_margin"] == 1.2


@pytest.mark.logic
def test_the_voiced_frames_outside_the_range_are_counted() -> None:
    """With p0 and p100 the range holds every voiced frame; with p1 and p99 the two extremes of 100 are outside."""
    voiced = [120.0] * 98 + [330.0] + [62.0]
    inside, _ = _range(voiced, fcpe_range_low_percentile=0.0, fcpe_range_high_percentile=100.0, fcpe_range_margin=1.0)
    assert inside["pitch_frames_outside_range"] == 0.0
    clipped, _ = _range([120.0] * 98 + [700.0] + [40.0])
    assert clipped["pitch_frames_outside_range"] == 2.0


@pytest.mark.logic
def test_where_fcpe_finds_no_voiced_frame_the_range_is_1xs_narrowing_and_says_so() -> None:
    """An empty voiced set runs the wide pass, whose narrowing is 1.x's [80, 300] Hz for 120 Hz; the source is 0."""
    got, wide = _range([], WideSound([120.0] * 100))
    assert (got["pitch_floor"], got["pitch_ceiling"], got["pitch_range_from_fcpe"]) == (80.0, 300.0, 0.0)
    assert got["pitch_range_fell_back"] == 0.0 and got["pitch_frames"] == 100.0 and wide.passes == 1
    pinned, _ = _range([], WideSound([60.0] * 100))
    assert (pinned["pitch_floor"], pinned["pitch_ceiling"], pinned["pitch_range_fell_back"]) == (50.0, 600.0, 1.0)


@pytest.mark.logic
def test_no_pitch_from_fcpe_or_the_wide_pass_is_no_pitch() -> None:
    """With neither source voiced the recording has no range of its own."""
    with pytest.raises(pr.NoPitch):
        _range([], WideSound([0.0] * 10))


@pytest.mark.logic
def test_the_summary_records_the_source_of_the_range_and_its_fallback() -> None:
    """`pitch_range_from_fcpe` is 1 from FCPE's voiced frames, 0 from the fallback, and NaN under a given range."""
    names = ["pitch_floor", "pitch_range_from_fcpe", "pitch_frames"]
    engine = Engine([100.0, 110.0, 120.0], [0.9, 0.9, 0.9])
    row = dict(zip(names, engine.summary(SAMPLES, names, SETTINGS), strict=True))
    assert row["pitch_range_from_fcpe"] == 1.0 and row["pitch_frames"] == 3.0
    fallback = Engine([100.0, 110.0], [0.1, 0.1])
    row = dict(zip(names, fallback.summary(SAMPLES, names, SETTINGS), strict=True))
    assert (row["pitch_floor"], row["pitch_range_from_fcpe"], row["pitch_frames"]) == (80.0, 0.0, 100.0)
    given = pr.Settings(0.025, 0.005, (75.0, 500.0), BACKEND)
    row = dict(zip(names, engine.summary(SAMPLES, names, given), strict=True))
    assert row["pitch_floor"] == 75.0 and numpy.isnan([row["pitch_range_from_fcpe"], row["pitch_frames"]]).all()


@pytest.mark.logic
def test_a_given_range_bounds_the_voiced_frames_and_is_not_derived() -> None:
    """With `f0_range_hz` only the frames inside it are voiced; FCPE's range rule is not run."""
    engine = Engine([100.0, 110.0, 120.0, 130.0])
    given = pr.Settings(0.025, 0.005, (115.0, 135.0), BACKEND)
    assert engine.summary(SAMPLES, ["mean_f0_hertz", "pitch_floor"], given) == [125.0, 115.0]


@pytest.mark.logic
def test_the_f0_mean_and_deviation_are_over_the_voiced_frames_with_n_minus_1() -> None:
    """Voiced f0 of 100, 110, 120 and 130 Hz: mean 115, sample deviation sqrt(500 / 3); one frame has no deviation."""
    engine = _engine([100.0, 110.0, 120.0, 130.0])
    got = engine.pitch(numpy.array([100.0, 110.0, 120.0, 130.0]))
    assert got["mean_f0_hertz"] == 115.0 and got["std_f0_hertz"] == pytest.approx((500.0 / 3.0) ** 0.5)
    with pytest.raises(pr.Undefined):
        engine.pitch(numpy.array([]))
    single = engine.pitch(numpy.array([100.0]))
    assert single["mean_f0_hertz"] == 100.0 and numpy.isnan(single["std_f0_hertz"])


@pytest.mark.logic
def test_no_voiced_frame_leaves_the_f0_summary_missing() -> None:
    """Both f0 columns are NaN where FCPE finds nothing voiced, and nothing faults."""
    engine = Engine([100.0, 110.0], [0.1, 0.1])
    got = engine.summary(SAMPLES, ["mean_f0_hertz", "std_f0_hertz"], SETTINGS)
    assert numpy.isnan(got).all()


@pytest.mark.logic
def test_the_bundled_weights_are_checked_against_their_sha256(tmp_path: Path) -> None:
    """A file whose digest is not the pinned one is refused, naming both."""
    weights = tmp_path / "fcpe.pt"
    weights.write_bytes(b"weights")
    pr.verify_weights(weights, hashlib.sha256(b"weights").hexdigest())
    with pytest.raises(ValueError, match="sha256"):
        pr.verify_weights(weights, hashlib.sha256(b"other").hexdigest())
    assert len(pr.FCPE_WEIGHTS_SHA256) == 64 and int(pr.FCPE_WEIGHTS_SHA256, 16) >= 0
