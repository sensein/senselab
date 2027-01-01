"""The praat engine and what Praat leaves undefined, with a scripted Praat: which groups run and which fail."""

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import numpy
import pytest
from senselab.audio.tasks.voice_features import praat as pr
from senselab.audio.tasks.voice_features.praat_backend import PraatParams


class PraatError(Exception):
    """The library's own error."""


LIBRARY = SimpleNamespace(PraatError=PraatError, praat=SimpleNamespace(call=lambda *a, **k: 0.0), Sound=None)
BACKEND = PraatParams().model_dump()
SETTINGS = pr.Settings(window_s=0.025, hop_s=0.005, f0_range_hz=None, backend=BACKEND)
SAMPLES = numpy.zeros(16000, dtype=numpy.float32)
FRAME_TIMES = numpy.array([0.0125, 0.0175, 0.0225])
FCPE_F0 = numpy.array([100.0, 110.0, 120.0, 130.0, 0.0])
FCPE_CONFIDENCE = numpy.array([0.9, 0.8, 0.7, 0.6, 0.1])


class ScriptedFcpe:
    """FCPE whose track is the test's: frames with their f0 and confidence, counting the calls."""

    def __init__(
        self,
        f0: Sequence[float] | numpy.ndarray = FCPE_F0,
        confidence: Sequence[float] | numpy.ndarray = FCPE_CONFIDENCE,
    ) -> None:
        """Hold the track."""
        self.f0 = numpy.asarray(f0, dtype=numpy.float64)
        self.confidence = numpy.asarray(confidence, dtype=numpy.float64)
        self.calls = 0

    def track(self, samples: numpy.ndarray, chunk_s: float, overlap_s: float) -> pr.PitchTrack:  # noqa: ARG002
        """The scripted track."""
        self.calls += 1
        return pr.PitchTrack(numpy.arange(self.f0.size) * 0.01, self.f0, self.confidence)


class Scripted(pr.PraatEngine):
    """An engine whose Praat is a script: what `derive_range` and each group give, or raise, is set by the test."""

    def __init__(
        self,
        *,
        range_raises: Exception | None = None,
        group_raises: Mapping[str, Exception] | None = None,
        fcpe: ScriptedFcpe | None = None,
    ) -> None:
        """Script what `derive_range` raises and which groups fail, over `fcpe`."""
        self.scripted_fcpe = fcpe or ScriptedFcpe()
        super().__init__(LIBRARY, self.scripted_fcpe)
        self.range_raises = range_raises
        self.group_raises = dict(group_raises or {})
        self.ran: list[str] = []
        self.derived = 0

    def sound(self, samples: numpy.ndarray) -> Any:  # noqa: ANN401
        """The scripted `sound`."""
        return SimpleNamespace(duration=samples.size / pr.EXPECTED_RATE)

    def derive_range(self, snd: Any, voiced: numpy.ndarray, backend: Mapping[str, Any]) -> dict[str, float]:  # noqa: ANN401, ARG002
        """The scripted `derive_range`."""
        self.derived += 1
        if self.range_raises is not None:
            raise self.range_raises
        return {"pitch_floor": 80.0, "pitch_ceiling": 300.0, "pitch_frames": 7.0, "pitch_range_fell_back": 0.0}

    def intensity(self, snd: Any, floor: float, hop_s: float) -> dict[str, float]:  # noqa: ANN401, ARG002
        """The scripted `intensity`."""
        return self._group(
            "intensity", {"mean_intensity_db": 60.0, "std_intensity_db": 5.0, "range_ratio_intensity": float("inf")}
        )

    def harmonicity(self, snd: Any, floor: float, hop_s: float) -> dict[str, float]:  # noqa: ANN401, ARG002
        """The scripted `harmonicity`."""
        return self._group("harmonicity", {"mean_hnr_db": 20.0, "std_hnr_db": 2.0})

    def slope(self, snd: Any, floor: float, ceiling: float) -> dict[str, float]:  # noqa: ANN401, ARG002
        """The scripted `slope`."""
        return self._group("slope", {"spectral_slope": -1.0, "spectral_tilt": -0.01})

    def formants(self, snd: Any, floor: float, ceiling: float, settings: pr.Settings) -> dict[str, float]:  # noqa: ANN401, ARG002
        """The scripted `formants`."""
        return self._group("formants", {f: 1.0 for f, (g, _) in pr.SUMMARY.items() if g == "formants"})

    def moments(self, snd: Any, floor: float, ceiling: float, settings: pr.Settings) -> dict[str, float]:  # noqa: ANN401, ARG002
        """The scripted `moments`."""
        return self._group("moments", {f: 1.0 for f, (g, _) in pr.SUMMARY.items() if g == "moments"})

    def jitter(self, snd: Any, floor: float, ceiling: float) -> dict[str, float]:  # noqa: ANN401, ARG002
        """The scripted `jitter`."""
        return self._group("jitter", {f: 0.01 for f, (g, _) in pr.SUMMARY.items() if g == "jitter"})

    def shimmer(self, snd: Any, floor: float, ceiling: float) -> dict[str, float]:  # noqa: ANN401, ARG002
        """The scripted `shimmer`."""
        return self._group("shimmer", {f: 0.05 for f, (g, _) in pr.SUMMARY.items() if g == "shimmer"})

    def cpp(self, snd: Any, settings: pr.Settings) -> dict[str, float]:  # noqa: ANN401, ARG002
        """The scripted `cpp`."""
        return self._group("cpp", {f: 1.0 for f, (g, _) in pr.SUMMARY.items() if g == "cpp"})

    def speech_rate(self, snd: Any, settings: pr.Settings) -> tuple[dict[str, float], numpy.ndarray, numpy.ndarray]:  # noqa: ANN401, ARG002
        """The scripted `speech_rate`."""
        values = self._group("speech_rate", {f: 1.0 for f, (g, _) in pr.SUMMARY.items() if g == "speech_rate"})
        return values, numpy.array([0.1, 0.4]), numpy.array([60.0, 61.0])

    def _group(self, name: str, values: dict[str, float]) -> dict[str, float]:
        self.ran.append(name)
        if name in self.group_raises:
            raise self.group_raises[name]
        return values


def _summary(engine: Scripted, features: Sequence[str], settings: pr.Settings = SETTINGS) -> dict[str, float]:
    return dict(zip(features, engine.summary(SAMPLES, features, settings), strict=True))


@pytest.mark.logic
def test_duration_needs_no_f0_range_and_is_a_number_on_audio_with_no_pitch() -> None:
    """`duration` runs without deriving a range, so noise that has no pitch still has one."""
    engine = Scripted(range_raises=pr.NoPitch("none"))
    assert _summary(engine, ["duration"]) == {"duration": 1.0} and engine.derived == 0
    got = _summary(engine, ["duration", "mean_intensity_db"])
    assert got["duration"] == 1.0 and numpy.isnan(got["mean_intensity_db"]) and engine.derived == 1 and engine.ran == []


@pytest.mark.logic
def test_the_range_is_derived_once_and_only_for_the_groups_that_read_it() -> None:
    """Two groups that read the range share one derivation; a given range is never derived."""
    engine = Scripted()
    got = _summary(engine, ["mean_f0_hertz", "mean_hnr_db"])
    assert engine.derived == 1 and got == {"mean_f0_hertz": 115.0, "mean_hnr_db": 20.0}
    assert engine.scripted_fcpe.calls == 1
    given = pr.Settings(window_s=0.025, hop_s=0.005, f0_range_hz=(75.0, 500.0), backend=BACKEND)
    engine = Scripted()
    assert _summary(engine, ["mean_f0_hertz"], given) == {"mean_f0_hertz": 115.0} and engine.derived == 0


@pytest.mark.logic
def test_the_nuclei_are_those_the_summary_counted_and_are_not_measured_again() -> None:
    """`nuclei` gives what the summary of the same samples found, once; none when the measure failed."""
    engine = Scripted()
    _summary(engine, ["speaking_rate"])
    found = engine.nuclei(SAMPLES)
    assert found is not None and found[0].tolist() == [0.1, 0.4] and engine.ran == ["speech_rate"]
    assert engine.nuclei(SAMPLES) is None
    failed = Scripted(group_raises={"speech_rate": pr.Undefined("silence")})
    assert numpy.isnan(_summary(failed, ["speaking_rate"])["speaking_rate"]) and failed.nuclei(SAMPLES) is None


@pytest.mark.logic
def test_one_group_praat_fails_on_is_missing_and_the_others_are_numbers() -> None:
    """A Praat error or a value the recording does not define makes that group's features NaN only."""
    for error in (PraatError("boom"), pr.Undefined("no pulse"), pr.NoPitch("none")):
        engine = Scripted(group_raises={"intensity": error})
        got = _summary(engine, ["mean_f0_hertz", "mean_intensity_db", "std_intensity_db", "mean_hnr_db"])
        assert numpy.isnan([got["mean_intensity_db"], got["std_intensity_db"]]).all()
        assert got["mean_f0_hertz"] == 115.0 and got["mean_hnr_db"] == 20.0


@pytest.mark.logic
@pytest.mark.parametrize("error", [ValueError("broken report"), ZeroDivisionError(), KeyError("x")])
def test_any_other_error_is_a_failure_of_the_item_and_never_a_missing_value(error: Exception) -> None:
    """A parse that breaks or a bug in a group is not an undefined feature: it propagates."""
    with pytest.raises(type(error)):
        _summary(Scripted(group_raises={"intensity": error}), ["mean_intensity_db"])


class _IntensityLibrary:
    """A Praat whose intensity has the minimum and maximum its test gives."""

    def __init__(self, low: float, high: float) -> None:
        """Hold the extremes."""
        self.values = {"Get minimum": low, "Get maximum": high, "Get mean": 60.0, "Get standard deviation": 5.0}

    def call(self, obj: Any, command: str, *args: Any) -> float:  # noqa: ANN401, ARG002
        """Answer a Praat command from `values`."""
        return self.values[command]


@pytest.mark.logic
def test_an_intensity_with_a_zero_minimum_has_no_ratio_and_raises_undefined() -> None:
    """A ratio over a zero minimum is undefined for the recording, as 1.x's NaN; a non-zero one is a number."""
    snd = SimpleNamespace(to_intensity=lambda **_: object())
    for low, high, want in ((0.0, 50.0, None), (25.0, 50.0, 2.0)):
        engine = pr.PraatEngine(LIBRARY, ScriptedFcpe())
        engine.call = _IntensityLibrary(low, high).call
        if want is None:
            with pytest.raises(pr.Undefined):
                engine.intensity(snd, 75.0, 0.005)
        else:
            assert engine.intensity(snd, 75.0, 0.005)["range_ratio_intensity"] == want


@pytest.mark.logic
def test_an_infinite_reading_is_missing_and_a_given_range_is_echoed_with_its_derivation_columns_missing() -> None:
    """An infinity is NaN, and with a given range `pitch_floor` and `pitch_ceiling` are it, the rest NaN."""
    engine = Scripted()
    assert numpy.isnan(_summary(engine, ["range_ratio_intensity"])["range_ratio_intensity"])
    given = pr.Settings(window_s=0.025, hop_s=0.005, f0_range_hz=(75.0, 500.0), backend=BACKEND)
    got = _summary(Scripted(), ["pitch_floor", "pitch_ceiling", "pitch_frames", "pitch_range_fell_back"], given)
    assert (got["pitch_floor"], got["pitch_ceiling"]) == (75.0, 500.0)
    assert numpy.isnan([got["pitch_frames"], got["pitch_range_fell_back"]]).all()


@pytest.mark.logic
def test_the_default_features_run_under_a_given_range() -> None:
    """Every summary feature, with a range given, comes back as a number or NaN, never an error."""
    given = pr.Settings(window_s=0.025, hop_s=0.005, f0_range_hz=(75.0, 500.0), backend=BACKEND)
    got = _summary(Scripted(group_raises={"slope": PraatError("x")}), list(pr.SUMMARY), given)
    assert set(got) == set(pr.SUMMARY) and got["duration"] == 1.0 and got["mean_f0_hertz"] == 115.0


class FakeSound:
    """A sound whose harmonicity analysis records the pitch floor it was asked for."""

    def __init__(self) -> None:
        """Script the engine."""
        self.asked: list[float] = []
        self.duration = 1.0

    def to_harmonicity_cc(self, *, minimum_pitch: float, **_: float) -> Any:  # noqa: ANN401
        """The scripted `to_harmonicity_cc`."""
        self.asked.append(minimum_pitch)
        return SimpleNamespace(values=numpy.array([[20.0, -200.0, 21.0]]), xs=lambda: FRAME_TIMES)


class TrackEngine(Scripted):
    """A scripted engine whose sound is a `FakeSound`, and whose formant analysis is a fixed set of frames."""

    def __init__(self, **kwargs: Any) -> None:  # noqa: ANN401
        """Script as `Scripted` does, over a `FakeSound`."""
        super().__init__(**kwargs)
        self.snd = FakeSound()

    def sound(self, samples: numpy.ndarray) -> Any:  # noqa: ANN401, ARG002
        """The scripted `sound`."""
        return self.snd

    def formant_tracks(self, snd: Any, settings: pr.Settings) -> pr.Frames:  # noqa: ANN401, ARG002
        """The scripted `formant_tracks`."""
        return FRAME_TIMES, {"f1_hz": numpy.array([500.0, numpy.nan, 510.0])}


@pytest.mark.logic
def test_formant_tracks_derive_no_range_and_run_no_fcpe() -> None:
    """Formants need no f0 range, so a recording with no pitch still has them, and FCPE is not run for them."""
    engine = TrackEngine(range_raises=pr.NoPitch("none"))
    found = engine.tracks(SAMPLES, ["f1_hz"], SETTINGS)
    assert engine.derived == 0 and engine.scripted_fcpe.calls == 0
    assert list(found) == ["formants"] and numpy.isnan(found["formants"][1]["f1_hz"][1])


@pytest.mark.logic
def test_the_f0_track_is_fcpes_frames_nan_where_unvoiced_and_its_confidence_is_the_strength() -> None:
    """f0 sits at FCPE's own frame times; a frame under the threshold is NaN, never 0; strength is the confidence."""
    engine = TrackEngine()
    times, channels = engine.tracks(SAMPLES, ["f0_hz", "f0_strength"], SETTINGS)["f0"]
    assert times.tolist() == (numpy.arange(5) * 0.01).tolist()
    assert channels["f0_strength"].tolist() == FCPE_CONFIDENCE.tolist()
    assert channels["f0_hz"][:4].tolist() == FCPE_F0[:4].tolist() and numpy.isnan(channels["f0_hz"][4])
    assert engine.derived == 0


@pytest.mark.logic
def test_hnr_runs_from_the_floor_of_the_range_derived_from_fcpe() -> None:
    """The harmonicity floor is the derived range's, and the f0 range is derived once for hnr and f0 together."""
    engine = TrackEngine()
    engine.tracks(SAMPLES, ["f0_hz", "hnr_db"], SETTINGS)
    assert engine.snd.asked == [80.0] and engine.derived == 1 and engine.scripted_fcpe.calls == 1
    engine = TrackEngine()
    engine.tracks(SAMPLES, ["hnr_db"], pr.Settings(0.025, 0.005, (70.0, 400.0), BACKEND))
    assert engine.snd.asked == [70.0] and engine.derived == 0 and engine.scripted_fcpe.calls == 0


@pytest.mark.logic
def test_hnr_runs_over_the_search_range_where_no_pitch_is_found() -> None:
    """No pitch means no range of its own: the hnr group takes the search range, and Praat's -200 dB is NaN."""
    engine = TrackEngine(range_raises=pr.NoPitch("none"))
    _, channels = engine.tracks(SAMPLES, ["hnr_db"], SETTINGS)["hnr"]
    assert engine.snd.asked == [BACKEND["search_floor_hz"]]
    assert channels["hnr_db"][0] == 20.0 and numpy.isnan(channels["hnr_db"][1])


@pytest.mark.logic
def test_a_pair_of_periods_is_left_out_when_one_is_too_long_or_longer_than_the_other_by_the_factor() -> None:
    """Pulses 10 ms apart, one 14 ms after them, and a pause: Praat compares the pairs of equal periods alone."""
    pulses = numpy.array([0.0, 0.010, 0.020, 0.030, 0.044, 0.500, 0.510, 0.520])
    assert pr.regular_pairs(pulses).tolist() == [True, True, False, False, False, True]
    assert pr.share_left_out(3, 6) == 0.5 and numpy.isnan(pr.share_left_out(0, 0))


@pytest.mark.logic
def test_the_time_without_periods_is_all_that_no_two_near_pulses_enclose() -> None:
    """Of half a second, two periods of 10 ms are inside; the 100 ms between two pulses is a pause, not a period."""
    assert pr.share_without_periods(numpy.array([0.1, 0.11, 0.12, 0.22]), 0.5) == pytest.approx(0.96)
    assert pr.share_without_periods(numpy.empty(0), 0.5) == 1.0


class _Pulses:
    """Praat's pulses and the amplitudes at all but the first and last, answering what `PraatEngine` asks."""

    def __init__(self, times: Sequence[float], heights: Sequence[float]) -> None:
        """Script the pulses."""
        self.values = {"pulses": numpy.array([times]), "tier": numpy.array([times[1:-1], heights]).T}

    def call(self, obj: Any, command: str, *_: Any) -> Any:  # noqa: ANN401
        """The scripted `parselmouth.praat.call`."""
        if command == "To Matrix":
            return SimpleNamespace(values=self.values[obj])
        if command == "Get number of points":
            return self.values[obj].size
        made = {"To PointProcess (periodic, cc)": "pulses", "To AmplitudeTier (period)": "tier"}
        return made.get(command, "tier" if command.startswith("Down") else 0.01)


@pytest.mark.logic
def test_jitter_and_shimmer_say_what_share_of_the_periods_they_left_out() -> None:
    """Six equal periods with one amplitude twice its neighbors: jitter compares all, shimmer not the two at it."""
    library = _Pulses([0.01 * k for k in range(7)], [1.0, 1.0, 2.0, 1.0, 1.0])
    engine = pr.PraatEngine(SimpleNamespace(praat=library, PraatError=PraatError), ScriptedFcpe())
    assert engine.jitter(None, 75.0, 500.0)["jitter_periods_left_out"] == 0.0
    assert engine.shimmer(None, 75.0, 500.0)["shimmer_periods_left_out"] == 0.5


@pytest.mark.logic
def test_the_cpp_window_edges_sit_at_zero_and_the_box_average_is_unpadded() -> None:
    """The Gaussian window is 0 at its edges and 1 at its center; a width-3 average keeps its length and edges."""
    window = pr._gaussian_window(9)
    assert abs(window[0]) < 1e-3 and window[4] == pytest.approx(1.0)
    assert pr._box_average(numpy.array([1.0, 2.0, 3.0, 4.0]), 3, axis=0).tolist() == [2.0, 2.0, 3.0, 3.5]


@pytest.mark.logic
def test_the_robust_line_fit_ignores_an_outlying_stretch() -> None:
    """A 40 dB excursion over the first bins does not move the fitted slope off the trend."""
    quefrency = numpy.linspace(0.001, 0.05, 400)
    decibels = (-300.0 * quefrency + 5.0)[None, :].copy()
    decibels[0, :20] += 40.0
    [slope], _ = pr._robust_line_fit(quefrency, decibels, 0.05)
    assert abs(float(slope) - (-300.0)) < 10.0


@pytest.mark.logic
def test_the_cpp_prominence_is_the_peak_height_above_the_trend() -> None:
    """A peak 20 dB above a linear trend at a searched quefrency reads as a prominence of 20 dB."""
    quefrency = numpy.arange(200) * 0.0001
    decibels = (-300.0 * quefrency + 5.0)[None, :].copy()
    decibels[0, 50] += 20.0
    assert pr._cpp_prominence(decibels, 0.0001, BACKEND)[0] == pytest.approx(20.0, abs=2.0)


class _Resampled:
    """A resampled sound holding one channel of samples, whose pre-emphasis does nothing."""

    def __init__(self, samples: numpy.ndarray) -> None:
        """Hold the samples."""
        self.values = samples[None, :]

    def pre_emphasize(self, from_frequency: float) -> None:  # noqa: ARG002
        """No-op."""


class _CppSound:
    """A sound whose resample returns `_Resampled` of a fixed signal, whatever it holds."""

    def __init__(self, samples: numpy.ndarray) -> None:
        """Hold the signal the resample returns."""
        self.held = samples

    def resample(self, new_frequency: float, precision: int) -> _Resampled:  # noqa: ARG002
        """Return the held signal as the resample."""
        return _Resampled(self.held)


@pytest.mark.logic
def test_a_sound_shorter_than_one_cpp_window_places_no_frame() -> None:
    """The window is 0.1 s at 10 kHz, so 100 samples are no frame; a longer signal gives a finite CPP."""
    engine = pr.PraatEngine(LIBRARY, ScriptedFcpe())
    with pytest.raises(pr.Undefined):
        engine.cpp(_CppSound(numpy.zeros(100)), SETTINGS)
    t = numpy.arange(5000) / 10000
    got = engine.cpp(_CppSound(0.3 * numpy.sin(2 * numpy.pi * 200 * t)), SETTINGS)
    assert got["cpp_frames"] > 0.0 and numpy.isfinite(got["mean_cpp"])


class _SpeechRateSound:
    """A sound whose harmonicity, intensity and pitch answer what the speech-rate test sets."""

    def __init__(self, hnr: float, dip: float) -> None:
        """Hold the mean HNR and the dip between the two loud peaks."""
        self.hnr, self.dip = hnr, dip

    def to_harmonicity_cc(self) -> object:
        """The harmonicity object."""
        return "harmonicity"

    def to_intensity(self, **_: float) -> object:
        """The intensity object."""
        return "intensity"

    def to_pitch_ac(self, **_: float) -> object:
        """A pitch that is voiced at 0.1 s and unvoiced elsewhere."""
        return SimpleNamespace(get_value_at_time=lambda t: 120.0 if t == 0.1 else float("nan"))


class _SpeechRateLibrary:
    """A Praat whose calls answer the speech-rate script: two sounding intervals, three peaks, one dip."""

    def __init__(self, sound: _SpeechRateSound) -> None:
        """Hold the sound's script."""
        self.sound = sound

    def call(self, obj: Any, command: str, *args: Any) -> Any:  # noqa: ANN401
        """Answer a Praat command from the script."""
        table = {
            ("harmonicity", "Get mean"): self.sound.hnr,
            ("intensity", "Get maximum"): 60.0,
            ("intensity", "Get quantile"): 55.0,
            ("any", "To TextGrid (silences)"): "textgrid",
            ("any", "Extract tier"): "tier",
            ("any", "Down to TableOfReal"): "table",
            ("any", "Get number of rows"): 2,
            ("any", "Down to Matrix"): "matrix",
            ("any", "To Sound (slice)"): "sound",
            ("any", "To PointProcess (extrema)"): "process",
            ("any", "Get number of points"): 3,
            ("any", "Get interval at time"): 1,
            ("any", "Get label of interval"): "sounding",
        }
        if (obj, command) in table:
            return table[(obj, command)]
        if ("any", command) in table:
            return table[("any", command)]
        if command == "Get minimum" and obj == "intensity":
            return -40.0 if args[2] == "parabolic" else self.sound.dip
        if command == "Get value" and obj == "table":
            return {(1, 1): 0.0, (1, 2): 0.5, (2, 1): 0.6, (2, 2): 1.0}[(args[0], args[1])]
        if command == "Get time from index":
            return [0.1, 0.3, 0.9][args[0] - 1]
        if command == "Get value at time" and obj == "sound":
            return {0.1: 50.0, 0.3: 40.0, 0.9: 20.0}[args[0]]
        raise AssertionError(f"unscripted call {command} on {obj!r}")


@pytest.mark.logic
@pytest.mark.parametrize(("hnr", "want_nuclei"), [(80.0, 0), (10.0, 1)])
def test_speech_rate_counts_a_peak_only_when_its_dip_clears_the_threshold(hnr: float, want_nuclei: int) -> None:
    """A 3 dB dip clears the noisy dip of 2 dB but not the clean dip of 4 dB, so only low HNR counts the nucleus."""
    sound = _SpeechRateSound(hnr=hnr, dip=47.0)
    engine = pr.PraatEngine(SimpleNamespace(praat=_SpeechRateLibrary(sound), PraatError=PraatError), ScriptedFcpe())
    values, times, intensities = engine.speech_rate(sound, SETTINGS)
    assert times.tolist() == ([0.1] if want_nuclei else []) and intensities.tolist() == ([50.0] if want_nuclei else [])
    assert values == pytest.approx(
        {
            "speaking_rate": float(want_nuclei),
            "articulation_rate": float(want_nuclei) / 0.9,
            "phonation_ratio": 0.9,
            "pause_rate": 1.0,
            "mean_pause_dur": 0.1,
        }
    )


@pytest.mark.logic
def test_period_marks_keep_only_periods_inside_the_f0_range() -> None:
    """Pulses 10 ms apart are periods at 75 to 500 Hz; a 490 ms gap is a voicing break, not a period."""
    library = _Pulses([0.0, 0.010, 0.020, 0.030, 0.520, 0.530], [1.0, 1.0, 1.0, 1.0])
    engine = pr.PraatEngine(
        SimpleNamespace(praat=library, PraatError=PraatError, Sound=lambda *_, **__: object()), ScriptedFcpe()
    )
    got = engine.period_marks(SAMPLES, pr.Settings(0.025, 0.005, (75.0, 500.0), BACKEND))
    assert got is not None
    times, periods = got
    assert times.tolist() == [0.0, 0.010, 0.020, 0.520] and numpy.allclose(periods, 0.010)


@pytest.mark.logic
def test_hnr_says_what_share_of_the_frames_praat_judged_silent() -> None:
    """One of the three frames of the scripted sound is."""
    library = SimpleNamespace(praat=SimpleNamespace(call=lambda *_: 20.0), PraatError=PraatError)
    found = pr.PraatEngine(library, ScriptedFcpe()).harmonicity(FakeSound(), 75.0, 0.005)
    assert found["hnr_frames_left_out"] == pytest.approx(1 / 3)
