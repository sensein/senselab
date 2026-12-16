"""Worker of backend `praat` of `audio.voice_features`: Praat through parselmouth, a summary or tracks per item.

`load` takes `{"stub": True}` for the stub engine or `{"device": ...}` for Praat; `handle` answers one `intervals@3.0`
summary or one `recording@3.0` of irregular groups at Praat's frame times per item, or its typed fault. A feature
Praat leaves undefined is NaN. Imports are stdlib, numpy, `senselab_worker` and `common`; `parselmouth` loads when the
engine is built.
"""

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.voice_features.common import (
    MIN_INPUT_NS,
    NOT_MEASURED,
    State,
    check_init,
    chosen,
    duration_ns,
    intervals_wire,
    recording_wire,
)
from senselab.item_faults import mono_samples

WORKER_MODULE = "senselab.audio.tasks.voice_features.praat"
EXPECTED_RATE = 16_000
DEFAULT_HOP_SECONDS = 0.005
DEFAULT_WINDOW_SECONDS = 0.025
RANGE_STEP_SECONDS = 0.005
"""The frame step of the wide pitch pass the f0 range is derived from."""
PITCH_FLOOR_PERCENTILE = 5.0
PITCH_CEILING_QUARTILE = 75.0
HNR_SILENCE_THRESHOLD = 0.1
HNR_PERIODS_PER_WINDOW = 4.5
HNR_UNDEFINED_DB = -200.0
"""What Praat's harmonicity holds in a frame it judges silent."""
PERIOD_LIMITS = (0.0001, 0.02, 1.3)
"""Praat's `shortest period`, `longest period` and `maximum period factor` for jitter and shimmer."""
AMPLITUDE_FACTOR = 1.6
LTAS_ARGUMENTS = (5000, 100, 0.0001, 0.02, 1.3)
"""`maximum frequency`, `bandwidth` and the period limits of `To Ltas (pitch-corrected)`."""
SLOPE_BANDS = (50, 1000, 1000, 4000)
TILT_BAND = (100, 5000)

SUMMARY: dict[str, tuple[str, str]] = {
    "duration": ("duration", "s"),
    "pitch_floor": ("range", "Hz"),
    "pitch_ceiling": ("range", "Hz"),
    "pitch_frames": ("range", "1"),
    "pitch_frames_outside_range": ("range", "1"),
    "pitch_range_fell_back": ("range", "1"),
    "pitch_range_widened": ("range", "1"),
    "mean_f0_hertz": ("pitch", "Hz"),
    "std_f0_hertz": ("pitch", "Hz"),
    "mean_intensity_db": ("intensity", "dB"),
    "std_intensity_db": ("intensity", "dB"),
    "range_ratio_intensity_db": ("intensity", "1"),
    "mean_hnr_db": ("harmonicity", "dB"),
    "std_hnr_db": ("harmonicity", "dB"),
    "spectral_slope": ("slope", "dB"),
    "spectral_tilt": ("slope", "dB/Hz"),
    "mean_f1_loc": ("formants", "Hz"),
    "std_f1_loc": ("formants", "Hz"),
    "mean_b1_loc": ("formants", "Hz"),
    "std_b1_loc": ("formants", "Hz"),
    "mean_f2_loc": ("formants", "Hz"),
    "std_f2_loc": ("formants", "Hz"),
    "mean_b2_loc": ("formants", "Hz"),
    "std_b2_loc": ("formants", "Hz"),
    "spectral_gravity": ("moments", "Hz"),
    "spectral_std_dev": ("moments", "Hz"),
    "spectral_skewness": ("moments", "1"),
    "spectral_kurtosis": ("moments", "1"),
    "local_jitter": ("jitter", "1"),
    "localabsolute_jitter": ("jitter", "s"),
    "rap_jitter": ("jitter", "1"),
    "ppq5_jitter": ("jitter", "1"),
    "ddp_jitter": ("jitter", "1"),
    "local_shimmer": ("shimmer", "1"),
    "localDB_shimmer": ("shimmer", "dB"),
    "apq3_shimmer": ("shimmer", "1"),
    "apq5_shimmer": ("shimmer", "1"),
    "apq11_shimmer": ("shimmer", "1"),
    "dda_shimmer": ("shimmer", "1"),
}
"""Each summary feature's group and unit; a group is computed once for all its requested features."""
READS_RANGE = frozenset({"pitch", "intensity", "harmonicity", "slope", "formants", "moments", "jitter", "shimmer"})
"""The summary groups that take the f0 range; `duration` does not, and `range` is the range itself."""
FORMANT_ORDERS = (1, 2, 3, 4)
TRACKS: dict[str, tuple[str, str]] = {
    "f0_hz": ("f0", "Hz"),
    "f0_strength": ("f0", "1"),
    "hnr_db": ("hnr", "dB"),
    **{f"f{k}_hz": ("formants", "Hz") for k in FORMANT_ORDERS},
    **{f"b{k}_hz": ("formants", "Hz") for k in FORMANT_ORDERS},
}
"""Each track feature's group, whose channels share Praat's frame times, and its unit; a frame with no value is NaN."""
OFFERED = {"summary": tuple(SUMMARY), "track": tuple(TRACKS)}
BACKEND_PARAMS = (
    "search_floor_hz",
    "search_ceiling_hz",
    "pitch_floor_divisor",
    "pitch_ceiling_quartile_multiplier",
    "pitch_pinned_percentile",
    "pitch_excursion_multiplier",
    "pitch_pinned_octave_ratio",
    "pitch_range_margin",
    "max_formants",
    "maximum_formant_hz",
    "pre_emphasis_from_hz",
)


class Undefined(Exception):  # noqa: N818 - a state of the recording, not a failure
    """A feature the recording does not define: Praat has nothing to measure, as 1.x's NaN."""


def require_backend_params(backend: Mapping[str, Any]) -> None:
    """Raise unless `backend` holds every param of `BACKEND_PARAMS`, which the runtime sends with their defaults.

    Raises:
        ValueError: naming each missing param.
    """
    missing = sorted(set(BACKEND_PARAMS) - set(backend))
    if missing:
        raise ValueError(
            f"backend params {missing} are missing: the runtime sends every declared param with its default"
        )


class NoPitch(Undefined):
    """The wide pitch search placed no voiced frame, so the recording has no f0 range of its own."""


@dataclass(frozen=True)
class Settings:
    """One call's analysis settings: the task's window, hop and f0 range, and the backend's params."""

    window_s: float
    hop_s: float
    f0_range_hz: tuple[float, float] | None
    backend: Mapping[str, Any]


Frames = tuple[numpy.ndarray, dict[str, numpy.ndarray]]
"""A track group: its frame times in seconds and each channel's values at them."""


class StubEngine:
    """The fake stack's engine: each feature is a finite number derived from the samples and its name."""

    def summary(self, samples: numpy.ndarray, features: Sequence[str], settings: Settings) -> list[float]:  # noqa: ARG002
        """Return one finite value per feature."""
        return [self._value(samples, name) for name in features]

    def tracks(self, samples: numpy.ndarray, features: Sequence[str], settings: Settings) -> dict[str, Frames]:
        """Return each requested group at `hop_s` steps from half a step, its first value missing."""
        count = max(2, int(samples.size / EXPECTED_RATE / settings.hop_s))
        times = (numpy.arange(count) + 0.5) * settings.hop_s
        out: dict[str, Frames] = {}
        for name in features:
            values = self._value(samples, name) + numpy.arange(count, dtype=numpy.float64)
            values[0] = numpy.nan
            out.setdefault(TRACKS[name][0], (times, {}))[1][name] = values
        return out

    @staticmethod
    def _value(samples: numpy.ndarray, name: str) -> float:
        digest = hashlib.sha256(samples.astype(numpy.float32).tobytes() + name.encode()).digest()
        return 1.0 + int.from_bytes(digest[:4], "big") / 2**32


class PraatEngine:
    """Praat through parselmouth; `library` is the parselmouth module."""

    def __init__(self, library: Any = None) -> None:  # noqa: ANN401 - the parselmouth module, or a stand-in
        """Import parselmouth unless `library` is given."""
        if library is None:
            import parselmouth  # noqa: PLC0415 - loads when the engine is built

            library = parselmouth
        self.parselmouth = library
        self.call = library.praat.call

    def sound(self, samples: numpy.ndarray) -> Any:  # noqa: ANN401 - a parselmouth Sound
        """Return `samples` as a Praat sound at `EXPECTED_RATE`."""
        return self.parselmouth.Sound(samples.astype(numpy.float64), sampling_frequency=float(EXPECTED_RATE))

    def attempt(self, measure: Callable[[], Mapping[str, float]]) -> Mapping[str, float]:
        """Return `measure()`, or nothing where Praat fails or the recording has no such value."""
        try:
            return measure()
        except (self.parselmouth.PraatError, Undefined):
            return {}

    def derive_range(self, snd: Any, backend: Mapping[str, Any]) -> dict[str, float]:  # noqa: ANN401
        """Return the f0 range of the recording and how it was derived.

        The range is 1.x's narrowing of the wide pass (`pitch_range_fell_back` says it was not narrowed). With
        `pitch_range_margin` set it is then widened to cover every voiced frame of the wide pass with that margin to
        spare, inside the search range; `pitch_range_widened` says the widening moved it. `pitch_frames_outside_range`
        counts the voiced frames of the wide pass that lie outside the range returned.

        Raises:
            NoPitch: if the wide search places no voiced frame.
        """
        search_floor, search_ceiling = float(backend["search_floor_hz"]), float(backend["search_ceiling_hz"])
        wide = snd.to_pitch_ac(time_step=RANGE_STEP_SECONDS, pitch_floor=search_floor, pitch_ceiling=search_ceiling)
        voiced = wide.selected_array["frequency"]
        voiced = voiced[voiced != 0]
        if voiced.size == 0:
            raise NoPitch(f"no pitch in [{search_floor}, {search_ceiling}] Hz")
        low, upper_quartile, high = numpy.percentile(
            voiced, [PITCH_FLOOR_PERCENTILE, PITCH_CEILING_QUARTILE, float(backend["pitch_pinned_percentile"])]
        )
        if float(high) < float(backend["pitch_pinned_octave_ratio"]) * search_floor:
            floor, ceiling, fell_back = search_floor, search_ceiling, 1.0
        else:
            floor = max(search_floor, float(low) / float(backend["pitch_floor_divisor"]))
            ceiling = min(
                search_ceiling,
                max(
                    float(upper_quartile) * float(backend["pitch_ceiling_quartile_multiplier"]),
                    float(high) * float(backend["pitch_excursion_multiplier"]),
                ),
            )
            fell_back = 0.0
        margin = backend["pitch_range_margin"]
        wide_floor, wide_ceiling = floor, ceiling
        if margin is not None and not fell_back:
            wide_floor = max(search_floor, min(floor, float(voiced.min()) / float(margin)))
            wide_ceiling = min(search_ceiling, max(ceiling, float(voiced.max()) * float(margin)))
        return {
            "pitch_floor": wide_floor,
            "pitch_ceiling": wide_ceiling,
            "pitch_frames": float(voiced.size),
            "pitch_frames_outside_range": float(((voiced < wide_floor) | (voiced > wide_ceiling)).sum()),
            "pitch_range_fell_back": fell_back,
            "pitch_range_widened": float((wide_floor, wide_ceiling) != (floor, ceiling)),
        }

    def summary(self, samples: numpy.ndarray, features: Sequence[str], settings: Settings) -> list[float]:
        """Return the value of each feature, NaN where it is undefined; each group is computed once and on its own.

        The f0 range is derived only when a requested group reads it and none is given. Where it cannot be derived,
        the groups that read it are NaN and `duration` is not.
        """
        require_backend_params(settings.backend)
        snd = self.sound(samples)
        wanted = {SUMMARY[f][0] for f in features}
        found: dict[str, float] = {}
        floor = ceiling = None
        if settings.f0_range_hz is not None:
            floor, ceiling = settings.f0_range_hz
            found |= {"pitch_floor": floor, "pitch_ceiling": ceiling}
        elif wanted & (READS_RANGE | {"range"}):
            derived = self.attempt(lambda: self.derive_range(snd, settings.backend))
            found |= derived
            floor, ceiling = derived.get("pitch_floor"), derived.get("pitch_ceiling")
        for group in sorted(wanted - {"range"}):
            if group in READS_RANGE and floor is None:
                continue
            found |= self.attempt(lambda group=group: self.measure(group, snd, floor, ceiling, settings))  # type: ignore[misc]
        return [float(v) if (v := found.get(f)) is not None and numpy.isfinite(v) else float("nan") for f in features]

    def measure(
        self,
        group: str,
        snd: Any,  # noqa: ANN401 - a parselmouth Sound
        floor: float | None,
        ceiling: float | None,
        settings: Settings,
    ) -> Mapping[str, float]:
        """Return the features of summary `group`."""
        if group == "duration":
            return {"duration": float(snd.duration)}
        assert floor is not None and ceiling is not None  # noqa: S101 - `summary` skips a group that reads the range without one
        hop = settings.hop_s
        return {
            "pitch": lambda: self.pitch(snd, floor, ceiling, hop),
            "intensity": lambda: self.intensity(snd, floor, hop),
            "harmonicity": lambda: self.harmonicity(snd, floor, hop),
            "slope": lambda: self.slope(snd, floor, ceiling),
            "formants": lambda: self.formants(snd, floor, ceiling, settings),
            "moments": lambda: self.moments(snd, floor, ceiling, settings),
            "jitter": lambda: self.jitter(snd, floor, ceiling),
            "shimmer": lambda: self.shimmer(snd, floor, ceiling),
        }[group]()

    def pitch(self, snd: Any, floor: float, ceiling: float, hop_s: float) -> dict[str, float]:  # noqa: ANN401
        """Return the mean and standard deviation of f0 in Hz."""
        pitch = snd.to_pitch_ac(time_step=hop_s, pitch_floor=floor, pitch_ceiling=ceiling)
        return {
            "mean_f0_hertz": float(self.call(pitch, "Get mean", 0, 0, "Hertz")),
            "std_f0_hertz": float(self.call(pitch, "Get standard deviation", 0, 0, "Hertz")),
        }

    def intensity(self, snd: Any, floor: float, hop_s: float) -> dict[str, float]:  # noqa: ANN401
        """Return the mean, standard deviation and extreme ratio of the intensity in dB."""
        intensity = snd.to_intensity(minimum_pitch=floor, time_step=hop_s, subtract_mean=True)
        low = float(self.call(intensity, "Get minimum", 0, 0, "parabolic"))
        high = float(self.call(intensity, "Get maximum", 0, 0, "parabolic"))
        if low == 0.0:
            raise Undefined("the intensity minimum is 0, so its ratio to the maximum is undefined")
        return {
            "mean_intensity_db": float(self.call(intensity, "Get mean", 0, 0, "energy")),
            "std_intensity_db": float(self.call(intensity, "Get standard deviation", 0, 0)),
            "range_ratio_intensity_db": high / low,
        }

    def harmonicity(self, snd: Any, floor: float, hop_s: float) -> dict[str, float]:  # noqa: ANN401
        """Return the mean and standard deviation of the harmonics-to-noise ratio in dB."""
        harmonicity = snd.to_harmonicity_cc(
            time_step=hop_s,
            minimum_pitch=floor,
            silence_threshold=HNR_SILENCE_THRESHOLD,
            periods_per_window=HNR_PERIODS_PER_WINDOW,
        )
        return {
            "mean_hnr_db": float(self.call(harmonicity, "Get mean", 0, 0)),
            "std_hnr_db": float(self.call(harmonicity, "Get standard deviation", 0, 0)),
        }

    def slope(self, snd: Any, floor: float, ceiling: float) -> dict[str, float]:  # noqa: ANN401
        """Return the spectral slope and tilt of the pitch-corrected long-term average spectrum."""
        ltas = self.call(snd, "To Ltas (pitch-corrected)...", floor, ceiling, *LTAS_ARGUMENTS)
        report = self.call(ltas, "Report spectral tilt", *TILT_BAND, "Linear", "Robust")
        start = report.index("Slope: ") + len("Slope: ")
        return {
            "spectral_slope": float(self.call(ltas, "Get slope", *SLOPE_BANDS, "dB")),
            "spectral_tilt": float(report[start : report.index("d", start)]),
        }

    def formants(
        self,
        snd: Any,  # noqa: ANN401 - a parselmouth Sound
        floor: float,
        ceiling: float,
        settings: Settings,
    ) -> dict[str, float]:
        """Return the mean and standard deviation of F1, F2 and their bandwidths at the glottal pulses.

        Raises:
            Undefined: if the recording has no glottal pulse in the f0 range.
        """
        formants = self.formant_object(snd, settings)
        pitch = snd.to_pitch_cc(time_step=settings.hop_s, pitch_floor=floor, pitch_ceiling=ceiling)
        pulses = self.call([snd, pitch], "To PointProcess (cc)")
        count = int(self.call(pulses, "Get number of points"))
        if count == 0:
            raise Undefined("no glottal pulse in the f0 range; formants at pulses are undefined")
        times = [self.call(pulses, "Get time from index", i + 1) for i in range(count)]
        hertz = self.parselmouth.FormantUnit.HERTZ
        out: dict[str, float] = {}
        for order in (1, 2):
            f = numpy.array([formants.get_value_at_time(order, t, unit=hertz) for t in times], dtype=float)
            b = numpy.array([formants.get_bandwidth_at_time(order, t, unit=hertz) for t in times], dtype=float)
            out |= {
                f"mean_f{order}_loc": float(numpy.nanmean(f)),
                f"std_f{order}_loc": float(numpy.nanstd(f)),
                f"mean_b{order}_loc": float(numpy.nanmean(b)),
                f"std_b{order}_loc": float(numpy.nanstd(b)),
            }
        return out

    def formant_object(self, snd: Any, settings: Settings) -> Any:  # noqa: ANN401
        """Return Praat's Burg formant analysis of `snd` under the backend's formant params."""
        p = settings.backend
        return snd.to_formant_burg(
            time_step=settings.hop_s,
            max_number_of_formants=int(p["max_formants"]),
            maximum_formant=float(p["maximum_formant_hz"]),
            window_length=settings.window_s,
            pre_emphasis_from=float(p["pre_emphasis_from_hz"]),
        )

    def moments(self, snd: Any, floor: float, ceiling: float, settings: Settings) -> dict[str, float]:  # noqa: ANN401
        """Return the mean over voiced frames of the spectral centre of gravity, deviation, skewness and kurtosis."""
        pitch = snd.to_pitch_ac(time_step=settings.hop_s, pitch_floor=floor, pitch_ceiling=ceiling)
        spectrogram = snd.to_spectrogram(window_length=settings.window_s, time_step=settings.hop_s)
        lists: dict[str, list[float]] = {"gravity": [], "std": [], "skew": [], "kurt": []}
        for i in range(1, spectrogram.nx + 1):
            t = spectrogram.x1 + (i - 1) * spectrogram.dx
            if numpy.isnan(pitch.get_value_at_time(t)):
                continue
            spectrum = spectrogram.to_spectrum_slice(t)
            for key, value in (
                ("gravity", spectrum.get_centre_of_gravity(power=2)),
                ("std", spectrum.get_standard_deviation(power=2)),
                ("skew", spectrum.get_skewness(power=2)),
                ("kurt", spectrum.get_kurtosis(power=2)),
            ):
                if not numpy.isnan(value):
                    lists[key].append(value)
        mean = {k: float(numpy.mean(v)) if v else float("nan") for k, v in lists.items()}
        return {
            "spectral_gravity": mean["gravity"],
            "spectral_std_dev": mean["std"],
            "spectral_skewness": mean["skew"],
            "spectral_kurtosis": mean["kurt"],
        }

    def jitter(self, snd: Any, floor: float, ceiling: float) -> dict[str, float]:  # noqa: ANN401
        """Return the five jitter measures of the pulses found in the f0 range."""
        pulses = self.call(snd, "To PointProcess (periodic, cc)", floor, ceiling)
        return {
            f"{key}_jitter": float(self.call(pulses, f"Get jitter ({kind})", 0, 0, *PERIOD_LIMITS))
            for key, kind in (
                ("local", "local"),
                ("localabsolute", "local, absolute"),
                ("rap", "rap"),
                ("ppq5", "ppq5"),
                ("ddp", "ddp"),
            )
        }

    def shimmer(self, snd: Any, floor: float, ceiling: float) -> dict[str, float]:  # noqa: ANN401
        """Return the six shimmer measures of the pulses found in the f0 range."""
        pulses = self.call(snd, "To PointProcess (periodic, cc)", floor, ceiling)
        return {
            f"{key}_shimmer": float(
                self.call([snd, pulses], f"Get shimmer ({kind})", 0, 0, *PERIOD_LIMITS, AMPLITUDE_FACTOR)
            )
            for key, kind in (
                ("local", "local"),
                ("localDB", "local_dB"),
                ("apq3", "apq3"),
                ("apq5", "apq5"),
                ("apq11", "apq11"),
                ("dda", "dda"),
            )
        }

    def tracks(self, samples: numpy.ndarray, features: Sequence[str], settings: Settings) -> dict[str, Frames]:
        """Return each requested track group at Praat's own frame times, NaN where a frame has no value.

        The f0 range is derived only for the f0 and hnr groups; where the wide search places no pitch, they run over
        the search range and their f0 is missing throughout.

        Raises:
            ContentFault: if Praat fails on the recording.
        """
        require_backend_params(settings.backend)
        try:
            return self.frames(samples, features, settings)
        except self.parselmouth.PraatError as exc:
            raise ContentFault(f"praat failed: {exc}") from exc

    def frames(self, samples: numpy.ndarray, features: Sequence[str], settings: Settings) -> dict[str, Frames]:
        """Return `tracks`, leaving a Praat error to its caller."""
        snd, hop, p = self.sound(samples), settings.hop_s, settings.backend
        wanted = {TRACKS[f][0] for f in features}
        out: dict[str, Frames] = {}
        if wanted & {"f0", "hnr"}:
            if settings.f0_range_hz is not None:
                floor, ceiling = settings.f0_range_hz
            else:
                try:
                    derived = self.derive_range(snd, p)
                    floor, ceiling = derived["pitch_floor"], derived["pitch_ceiling"]
                except NoPitch:
                    floor, ceiling = float(p["search_floor_hz"]), float(p["search_ceiling_hz"])
        if "f0" in wanted:
            pitch = snd.to_pitch_cc(time_step=hop, pitch_floor=floor, pitch_ceiling=ceiling)
            frames = pitch.selected_array
            f0 = numpy.asarray(frames["frequency"], dtype=numpy.float64)
            out["f0"] = (
                numpy.asarray(pitch.xs(), dtype=numpy.float64),
                {
                    "f0_hz": numpy.where(f0 == 0.0, numpy.nan, f0),
                    "f0_strength": numpy.asarray(frames["strength"], dtype=numpy.float64),
                },
            )
        if "hnr" in wanted:
            harmonicity = snd.to_harmonicity_cc(
                time_step=hop,
                minimum_pitch=floor,
                silence_threshold=HNR_SILENCE_THRESHOLD,
                periods_per_window=HNR_PERIODS_PER_WINDOW,
            )
            hnr = numpy.asarray(harmonicity.values, dtype=numpy.float64).squeeze(0)
            out["hnr"] = (
                numpy.asarray(harmonicity.xs(), dtype=numpy.float64),
                {"hnr_db": numpy.where(hnr == HNR_UNDEFINED_DB, numpy.nan, hnr)},
            )
        if "formants" in wanted:
            out["formants"] = self.formant_tracks(snd, settings)
        return {
            g: (times, {c: v for c, v in channels.items() if c in features}) for g, (times, channels) in out.items()
        }

    def formant_tracks(self, snd: Any, settings: Settings) -> Frames:  # noqa: ANN401
        """Return F1 to F4 and their bandwidths at the formant frames, NaN where Praat places none."""
        formants = self.formant_object(snd, settings)
        times = numpy.asarray(formants.xs(), dtype=numpy.float64)
        hertz = self.parselmouth.FormantUnit.HERTZ
        channels: dict[str, numpy.ndarray] = {}
        for order in FORMANT_ORDERS:
            for prefix, read in (("f", formants.get_value_at_time), ("b", formants.get_bandwidth_at_time)):
                channels[f"{prefix}{order}_hz"] = numpy.array(
                    [read(order, t, unit=hertz) for t in times], dtype=numpy.float64
                )
        return times, channels


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`: the stub engine under `"stub": True`, else Praat.

    Raises:
        ValueError: on an unknown key or a `model`.
        ModuleNotFoundError: if parselmouth is not installed.
    """
    return State(StubEngine() if check_init(init, "praat") else PraatEngine())


def _settings(params: Mapping[str, Any]) -> Settings:
    backend = params.get("backend_params", {})
    unknown = sorted(set(backend) - set(BACKEND_PARAMS))
    if unknown:
        raise ValueError(f"unknown backend params {unknown}; known: {list(BACKEND_PARAMS)}")
    f0_range = params.get("f0_range_hz")
    return Settings(
        window_s=float(params.get("win_length_s") or DEFAULT_WINDOW_SECONDS),
        hop_s=float(params.get("hop_length_s") or DEFAULT_HOP_SECONDS),
        f0_range_hz=None if f0_range is None else (float(f0_range[0]), float(f0_range[1])),
        backend=backend,
    )


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"features": ..., "tracks": ...}}` per item, or its typed fault.

    `params` holds the task's `features`, `output`, `f0_range_hz`, `win_length_s` and `hop_length_s` and
    `backend_params`; the output not asked for is `Absent` (`not-measured`).

    Raises:
        ValueError: on an unknown backend param, or `output` other than `summary` and `track`.
        UnsupportedInput: on a feature Praat does not offer for that output.
    """
    output = str(params.get("output", "summary"))
    if output not in OFFERED:
        raise ValueError(f"output is summary or track, got {output!r}")
    features = chosen(params.get("features"), OFFERED[output], "praat")
    settings = _settings(params)
    faults = injected(params)
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            samples, clock_id = mono_samples(item, faults, EXPECTED_RATE, "praat", MIN_INPUT_NS)
            outputs: dict[str, Any]
            if output == "summary":
                values = state.engine.summary(samples, features, settings)
                step = round(settings.hop_s * NS_PER_S)
                length = duration_ns(samples.size, EXPECTED_RATE)
                outputs = {
                    "features": intervals_wire(
                        features, [SUMMARY[f][1] for f in features], values, clock_id, length, step
                    ),
                    "tracks": NOT_MEASURED,
                }
            else:
                found = state.engine.tracks(samples, features, settings)
                anchor = dict(item["inputs"]["audio"]["anchor"])
                units = {f: TRACKS[f][1] for f in features}
                outputs = {"features": NOT_MEASURED, "tracks": recording_wire(found, units, anchor)}
            results.append({"outputs": outputs})
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results
