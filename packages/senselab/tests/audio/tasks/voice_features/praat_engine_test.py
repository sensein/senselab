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


class Scripted(pr.PraatEngine):
    """An engine whose Praat is a script: what `derive_range` and each group give, or raise, is set by the test."""

    def __init__(
        self, *, range_raises: Exception | None = None, group_raises: Mapping[str, Exception] | None = None
    ) -> None:
        """Script what `derive_range` raises and which groups fail."""
        super().__init__(LIBRARY)
        self.range_raises = range_raises
        self.group_raises = dict(group_raises or {})
        self.ran: list[str] = []
        self.derived = 0

    def sound(self, samples: numpy.ndarray) -> Any:  # noqa: ANN401
        """The scripted `sound`."""
        return SimpleNamespace(duration=samples.size / pr.EXPECTED_RATE)

    def derive_range(self, snd: Any, backend: Mapping[str, Any]) -> dict[str, float]:  # noqa: ANN401, ARG002
        """The scripted `derive_range`."""
        self.derived += 1
        if self.range_raises is not None:
            raise self.range_raises
        return {"pitch_floor": 80.0, "pitch_ceiling": 300.0, "pitch_frames": 7.0, "pitch_range_fell_back": 0.0}

    def pitch(self, snd: Any, floor: float, ceiling: float, hop_s: float) -> dict[str, float]:  # noqa: ANN401, ARG002
        """The scripted `pitch`."""
        return self._group("pitch", {"mean_f0_hertz": floor, "std_f0_hertz": ceiling})

    def intensity(self, snd: Any, floor: float, hop_s: float) -> dict[str, float]:  # noqa: ANN401, ARG002
        """The scripted `intensity`."""
        return self._group(
            "intensity", {"mean_intensity_db": 60.0, "std_intensity_db": 5.0, "range_ratio_intensity_db": float("inf")}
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
    assert engine.derived == 1 and got == {"mean_f0_hertz": 80.0, "mean_hnr_db": 20.0}
    given = pr.Settings(window_s=0.025, hop_s=0.005, f0_range_hz=(75.0, 500.0), backend=BACKEND)
    engine = Scripted()
    assert _summary(engine, ["mean_f0_hertz"], given) == {"mean_f0_hertz": 75.0} and engine.derived == 0


@pytest.mark.logic
def test_one_group_praat_fails_on_is_missing_and_the_others_are_numbers() -> None:
    """A Praat error or a value the recording does not define makes that group's features NaN only."""
    for error in (PraatError("boom"), pr.Undefined("no pulse"), pr.NoPitch("none")):
        engine = Scripted(group_raises={"intensity": error})
        got = _summary(engine, ["mean_f0_hertz", "mean_intensity_db", "std_intensity_db", "mean_hnr_db"])
        assert numpy.isnan([got["mean_intensity_db"], got["std_intensity_db"]]).all()
        assert got["mean_f0_hertz"] == 80.0 and got["mean_hnr_db"] == 20.0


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
        engine = pr.PraatEngine(LIBRARY)
        engine.call = _IntensityLibrary(low, high).call
        if want is None:
            with pytest.raises(pr.Undefined):
                engine.intensity(snd, 75.0, 0.005)
        else:
            assert engine.intensity(snd, 75.0, 0.005)["range_ratio_intensity_db"] == want


@pytest.mark.logic
def test_an_infinite_reading_is_missing_and_a_given_range_is_echoed_with_its_derivation_columns_missing() -> None:
    """An infinity is NaN, and with a given range `pitch_floor` and `pitch_ceiling` are it, the rest NaN."""
    engine = Scripted()
    assert numpy.isnan(_summary(engine, ["range_ratio_intensity_db"])["range_ratio_intensity_db"])
    given = pr.Settings(window_s=0.025, hop_s=0.005, f0_range_hz=(75.0, 500.0), backend=BACKEND)
    got = _summary(Scripted(), ["pitch_floor", "pitch_ceiling", "pitch_frames", "pitch_range_fell_back"], given)
    assert (got["pitch_floor"], got["pitch_ceiling"]) == (75.0, 500.0)
    assert numpy.isnan([got["pitch_frames"], got["pitch_range_fell_back"]]).all()


@pytest.mark.logic
def test_the_default_features_run_under_a_given_range() -> None:
    """Every summary feature, with a range given, comes back as a number or NaN, never an error."""
    given = pr.Settings(window_s=0.025, hop_s=0.005, f0_range_hz=(75.0, 500.0), backend=BACKEND)
    got = _summary(Scripted(group_raises={"slope": PraatError("x")}), list(pr.SUMMARY), given)
    assert set(got) == set(pr.SUMMARY) and got["duration"] == 1.0 and got["mean_f0_hertz"] == 75.0


class FakeSound:
    """A sound whose pitch analyses record the range they were asked for."""

    def __init__(self) -> None:
        """Script the engine."""
        self.asked: list[tuple[float, float]] = []
        self.duration = 1.0

    def to_pitch_cc(self, *, time_step: float, pitch_floor: float, pitch_ceiling: float) -> Any:  # noqa: ANN401
        """The scripted `to_pitch_cc`."""
        self.asked.append((pitch_floor, pitch_ceiling))
        return SimpleNamespace(
            xs=lambda: FRAME_TIMES,
            selected_array={"frequency": numpy.array([0.0, 0.0, 0.0]), "strength": numpy.array([0.1, 0.2, 0.3])},
        )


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
def test_formant_tracks_derive_no_range() -> None:
    """Formants need no f0 range, so a recording with no pitch still has them."""
    engine = TrackEngine(range_raises=pr.NoPitch("none"))
    found = engine.tracks(SAMPLES, ["f1_hz"], SETTINGS)
    assert engine.derived == 0 and list(found) == ["formants"] and numpy.isnan(found["formants"][1]["f1_hz"][1])


@pytest.mark.logic
def test_f0_runs_over_the_search_range_where_the_wide_search_places_no_pitch_and_is_missing_throughout() -> None:
    """No pitch means no range of its own: the f0 group takes the search range and every f0 is NaN, never 0."""
    engine = TrackEngine(range_raises=pr.NoPitch("none"))
    found = engine.tracks(SAMPLES, ["f0_hz", "f0_strength"], SETTINGS)
    times, channels = found["f0"]
    assert engine.snd.asked == [(BACKEND["search_floor_hz"], BACKEND["search_ceiling_hz"])]
    assert numpy.isnan(channels["f0_hz"]).all() and channels["f0_strength"].tolist() == [0.1, 0.2, 0.3]
    assert times.tolist() == FRAME_TIMES.tolist()


class WideSound:
    """A sound whose wide pitch pass finds the given f0 values, 0 for unvoiced frames."""

    def __init__(self, frames: Sequence[float]) -> None:
        """Hold the wide pass's frames."""
        self.frames = numpy.asarray(frames, dtype=numpy.float64)

    def to_pitch_ac(self, **_: float) -> Any:  # noqa: ANN401
        """Return the wide pass: its frames as a pitch's `selected_array`."""
        return SimpleNamespace(selected_array={"frequency": self.frames})


def _range(frames: Sequence[float], **backend: float) -> dict[str, float]:
    return pr.PraatEngine(LIBRARY).derive_range(WideSound(frames), {**BACKEND, **backend})


STEADY_WITH_EXCURSIONS = [120.0] * 96 + [330.0] * 2 + [62.0] * 2
"""Percentiles 5, 75 and 95 are all 120 Hz: the narrowed range is [80, 300] Hz, and the excursions lie outside it."""


@pytest.mark.logic
def test_the_narrowed_range_is_widened_to_cover_every_voiced_frame_of_the_wide_pass() -> None:
    """With a margin of 1.0 the range reaches the lowest and highest voiced frame; a larger one reaches past them."""
    got = _range(STEADY_WITH_EXCURSIONS, pitch_range_margin=1.0)
    assert (got["pitch_floor"], got["pitch_ceiling"], got["pitch_range_widened"]) == (62.0, 330.0, 1.0)
    got = _range(STEADY_WITH_EXCURSIONS, pitch_range_margin=1.2)
    assert got["pitch_floor"] == pytest.approx(62.0 / 1.2) and got["pitch_ceiling"] == pytest.approx(330.0 * 1.2)
    assert got["pitch_range_widened"] == 1.0 and got["pitch_frames"] == 100.0 and got["pitch_range_fell_back"] == 0.0


@pytest.mark.logic
def test_the_default_range_is_the_narrowing_and_counts_the_voiced_frames_outside_it() -> None:
    """With no margin the range is 1.x's [80, 300] Hz and frames outside it are counted; widened, none are."""
    got = _range(STEADY_WITH_EXCURSIONS)
    assert (got["pitch_floor"], got["pitch_ceiling"], got["pitch_range_widened"]) == (80.0, 300.0, 0.0)
    assert got["pitch_frames_outside_range"] == 4.0
    got = _range(STEADY_WITH_EXCURSIONS, pitch_range_margin=1.0)
    assert got["pitch_frames_outside_range"] == 0.0
    assert _range([120.0] * 98 + [330.0] * 2)["pitch_frames_outside_range"] == 2.0
    assert _range([120.0] * 100)["pitch_frames_outside_range"] == 0.0


@pytest.mark.logic
def test_the_widened_range_stays_inside_the_search_range() -> None:
    """Frames at 55 and 590 Hz would widen to 45.8 and 708 Hz; the search range of 50 to 600 Hz clamps both."""
    got = _range([120.0] * 96 + [590.0] * 2 + [55.0] * 2, pitch_range_margin=1.2)
    assert (got["pitch_floor"], got["pitch_ceiling"], got["pitch_range_widened"]) == (50.0, 600.0, 1.0)


@pytest.mark.logic
def test_a_range_that_already_covers_the_voiced_frames_is_not_widened() -> None:
    """Voiced frames at 120 Hz lie inside the narrowed range [80, 300] with margin to spare: 1.x's range, unflagged."""
    got = _range([120.0] * 100, pitch_range_margin=1.2)
    assert (got["pitch_floor"], got["pitch_ceiling"], got["pitch_range_widened"]) == (80.0, 300.0, 0.0)


@pytest.mark.logic
def test_widening_moves_only_the_side_a_frame_reaches_past() -> None:
    """A frame above the narrowed ceiling raises the ceiling and leaves the floor at the narrowed floor."""
    got = _range([120.0] * 98 + [330.0] * 2, pitch_range_margin=1.0)
    assert (got["pitch_floor"], got["pitch_ceiling"], got["pitch_range_widened"]) == (80.0, 330.0, 1.0)


@pytest.mark.logic
def test_the_fallback_and_the_no_pitch_branches_keep_their_behaviour() -> None:
    """Low voiced frames fall back to the search range, never widened; no voiced frame is `NoPitch`."""
    got = _range([60.0] * 100, pitch_range_margin=1.2)
    assert (got["pitch_floor"], got["pitch_ceiling"]) == (50.0, 600.0)
    assert (got["pitch_range_fell_back"], got["pitch_range_widened"]) == (1.0, 0.0)
    with pytest.raises(pr.NoPitch):
        _range([0.0] * 10)


@pytest.mark.logic
def test_a_given_range_is_used_exactly_and_is_not_widened() -> None:
    """With `f0_range_hz` the engine measures at that range, and `pitch_range_widened` is missing."""
    given = pr.Settings(window_s=0.025, hop_s=0.005, f0_range_hz=(75.0, 500.0), backend=BACKEND)
    names = ["pitch_floor", "pitch_ceiling", "pitch_range_widened", "pitch_frames_outside_range", "mean_f0_hertz"]
    got = _summary(Scripted(), names, given)
    assert (got["pitch_floor"], got["pitch_ceiling"], got["mean_f0_hertz"]) == (75.0, 500.0, 75.0)
    assert numpy.isnan([got["pitch_range_widened"], got["pitch_frames_outside_range"]]).all()
