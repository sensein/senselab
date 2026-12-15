"""Worker of backend `praat` of `audio.voice_features`: Praat through parselmouth, a summary or tracks per item.

`load` takes `{"stub": True}` for the stub engine or `{"device": ...}` for Praat; `handle` answers one `intervals@3.0`
summary or one `regular-group@3.0` list per item, or its typed fault. Imports are stdlib, numpy, `senselab_worker` and
`common`; `parselmouth` loads when the engine is built.
"""

import hashlib
from collections.abc import Mapping, Sequence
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
    grid_length,
    intervals_wire,
    on_grid,
    track_wire,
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
    "pitch_range_fell_back": ("range", "1"),
    "mean_f0_hertz": ("pitch", "Hz"),
    "std_f0_hertz": ("pitch", "Hz"),
    "mean_intensity_db": ("intensity", "dB"),
    "std_intensity_db": ("intensity", "dB"),
    "range_ratio_intensity_db": ("intensity", "1"),
    "mean_hnr_db": ("harmonicity", "dB"),
    "std_hnr_db": ("harmonicity", "dB"),
    "spectral_slope": ("slope", "dB"),
    "spectral_tilt": ("slope", "dB"),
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
FORMANT_ORDERS = (1, 2, 3, 4)
TRACKS: dict[str, str] = {
    "f0_hz": "Hz",
    "f0_strength": "1",
    **{f"f{k}_hz": "Hz" for k in FORMANT_ORDERS},
    **{f"b{k}_hz": "Hz" for k in FORMANT_ORDERS},
    "hnr_db": "dB",
}
"""Each track feature and its unit. A frame with no value reads 0, as Praat reports an unvoiced frame."""
OFFERED = {"summary": tuple(SUMMARY), "track": tuple(TRACKS)}
BACKEND_PARAMS = (
    "search_floor_hz",
    "search_ceiling_hz",
    "pitch_floor_divisor",
    "pitch_ceiling_quartile_multiplier",
    "pitch_pinned_percentile",
    "pitch_excursion_multiplier",
    "pitch_pinned_octave_ratio",
    "max_formants",
    "maximum_formant_hz",
    "pre_emphasis_from_hz",
)


@dataclass(frozen=True)
class Settings:
    """One call's analysis settings: the task's window, hop and f0 range, and the backend's params."""

    window_s: float
    hop_s: float
    f0_range_hz: tuple[float, float] | None
    backend: Mapping[str, Any]


class StubEngine:
    """The fake stack's engine: each feature is a finite number derived from the samples and its name."""

    def summary(self, samples: numpy.ndarray, features: Sequence[str], settings: Settings) -> list[float]:  # noqa: ARG002
        """Return one finite value per feature."""
        return [self._value(samples, name) for name in features]

    def tracks(
        self, samples: numpy.ndarray, features: Sequence[str], settings: Settings, count: int
    ) -> dict[str, numpy.ndarray]:
        """Return `count` finite samples of each track."""
        return {name: self._value(samples, name) + numpy.arange(count, dtype=numpy.float64) for name in features}

    @staticmethod
    def _value(samples: numpy.ndarray, name: str) -> float:
        digest = hashlib.sha256(samples.astype(numpy.float32).tobytes() + name.encode()).digest()
        return 1.0 + int.from_bytes(digest[:4], "big") / 2**32


class PraatEngine:
    """Praat through parselmouth."""

    def __init__(self) -> None:
        """Import parselmouth."""
        import parselmouth  # noqa: PLC0415 - loads when the engine is built

        self.parselmouth = parselmouth
        self.call = parselmouth.praat.call

    def sound(self, samples: numpy.ndarray) -> Any:  # noqa: ANN401 - a parselmouth Sound
        """Return `samples` as a Praat sound at `EXPECTED_RATE`."""
        return self.parselmouth.Sound(samples.astype(numpy.float64), sampling_frequency=float(EXPECTED_RATE))

    def derive_range(self, snd: Any, backend: Mapping[str, Any]) -> dict[str, float]:  # noqa: ANN401
        """Return `pitch_floor`, `pitch_ceiling`, `pitch_frames` and `pitch_range_fell_back` of the recording.

        Raises:
            ContentFault: if the wide search places no pitch.
        """
        search_floor, search_ceiling = float(backend["search_floor_hz"]), float(backend["search_ceiling_hz"])
        wide = snd.to_pitch_ac(time_step=RANGE_STEP_SECONDS, pitch_floor=search_floor, pitch_ceiling=search_ceiling)
        voiced = wide.selected_array["frequency"]
        voiced = voiced[voiced != 0]
        if voiced.size == 0:
            raise ContentFault(f"no pitch in [{search_floor}, {search_ceiling}] Hz; pass `f0_range_hz`")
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
        return {
            "pitch_floor": floor,
            "pitch_ceiling": ceiling,
            "pitch_frames": float(voiced.size),
            "pitch_range_fell_back": fell_back,
        }

    def summary(self, samples: numpy.ndarray, features: Sequence[str], settings: Settings) -> list[float]:
        """Return the value of each feature, computing each group once.

        Raises:
            ContentFault: if Praat fails on the recording, or a feature is undefined for it.
        """
        snd = self.sound(samples)
        wanted = {SUMMARY[f][0] for f in features}
        found: dict[str, float] = {}
        try:
            derived = self.derive_range(snd, settings.backend) if settings.f0_range_hz is None else None
            floor, ceiling = settings.f0_range_hz or (derived["pitch_floor"], derived["pitch_ceiling"])  # type: ignore[index]
            found.update(derived or {})
            groups = {
                "duration": lambda: {"duration": float(snd.duration)},
                "pitch": lambda: self.pitch(snd, floor, ceiling, settings.hop_s),
                "intensity": lambda: self.intensity(snd, floor, settings.hop_s),
                "harmonicity": lambda: self.harmonicity(snd, floor, settings.hop_s),
                "slope": lambda: self.slope(snd, floor, ceiling),
                "formants": lambda: self.formants(snd, floor, ceiling, settings),
                "moments": lambda: self.moments(snd, floor, ceiling, settings),
                "jitter": lambda: self.jitter(snd, floor, ceiling),
                "shimmer": lambda: self.shimmer(snd, floor, ceiling),
            }
            for group in sorted(wanted - {"range"}):
                found.update(groups[group]())
        except self.parselmouth.PraatError as exc:
            raise ContentFault(f"praat failed: {exc}") from exc
        undefined = [f for f in features if not numpy.isfinite(found[f])]
        if undefined:
            raise ContentFault(f"undefined for this recording: {undefined}; leave them out of `features`")
        return [float(found[f]) for f in features]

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
            ContentFault: if the recording has no glottal pulse in the f0 range.
        """
        p = settings.backend
        formants = snd.to_formant_burg(
            time_step=settings.hop_s,
            max_number_of_formants=int(p["max_formants"]),
            maximum_formant=float(p["maximum_formant_hz"]),
            window_length=settings.window_s,
            pre_emphasis_from=float(p["pre_emphasis_from_hz"]),
        )
        pitch = snd.to_pitch_cc(time_step=settings.hop_s, pitch_floor=floor, pitch_ceiling=ceiling)
        pulses = self.call([snd, pitch], "To PointProcess (cc)")
        count = int(self.call(pulses, "Get number of points"))
        if count == 0:
            raise ContentFault("no glottal pulse in the f0 range; formants at pulses are undefined")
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

    def tracks(
        self, samples: numpy.ndarray, features: Sequence[str], settings: Settings, count: int
    ) -> dict[str, numpy.ndarray]:
        """Return each requested track as `count` samples at `k * hop_s`.

        Raises:
            ContentFault: if Praat fails on the recording or no f0 range can be derived.
        """
        snd, hop = self.sound(samples), settings.hop_s
        try:
            floor, ceiling = settings.f0_range_hz or tuple(
                self.derive_range(snd, settings.backend)[k] for k in ("pitch_floor", "pitch_ceiling")
            )
            out: dict[str, numpy.ndarray] = {}
            if {"f0_hz", "f0_strength"} & set(features):
                pitch = snd.to_pitch_cc(time_step=hop, pitch_floor=floor, pitch_ceiling=ceiling)
                times = numpy.asarray(pitch.xs(), dtype=numpy.float64)
                frames = pitch.selected_array
                out["f0_hz"] = on_grid(times, numpy.asarray(frames["frequency"], dtype=numpy.float64), hop, count)
                out["f0_strength"] = on_grid(times, numpy.asarray(frames["strength"], dtype=numpy.float64), hop, count)
            if "hnr_db" in features:
                harmonicity = snd.to_harmonicity_cc(
                    time_step=hop,
                    minimum_pitch=floor,
                    silence_threshold=HNR_SILENCE_THRESHOLD,
                    periods_per_window=HNR_PERIODS_PER_WINDOW,
                )
                values = numpy.asarray(harmonicity.values, dtype=numpy.float64).squeeze(0)
                out["hnr_db"] = on_grid(numpy.asarray(harmonicity.xs(), dtype=numpy.float64), values, hop, count)
            if any(f.startswith(("f", "b")) and f.endswith("_hz") and f[1].isdigit() for f in features):
                out |= self.formant_tracks(snd, settings, count)
        except self.parselmouth.PraatError as exc:
            raise ContentFault(f"praat failed: {exc}") from exc
        return {f: out[f] for f in features}

    def formant_tracks(self, snd: Any, settings: Settings, count: int) -> dict[str, numpy.ndarray]:  # noqa: ANN401
        """Return F1 to F4 and their bandwidths as `count` samples at `k * hop_s`, 0 where Praat places none."""
        p, hop = settings.backend, settings.hop_s
        formants = snd.to_formant_burg(
            time_step=hop,
            max_number_of_formants=int(p["max_formants"]),
            maximum_formant=float(p["maximum_formant_hz"]),
            window_length=settings.window_s,
            pre_emphasis_from=float(p["pre_emphasis_from_hz"]),
        )
        times = numpy.asarray(formants.xs(), dtype=numpy.float64)
        hertz = self.parselmouth.FormantUnit.HERTZ
        out: dict[str, numpy.ndarray] = {}
        for order in FORMANT_ORDERS:
            for prefix, read in (("f", formants.get_value_at_time), ("b", formants.get_bandwidth_at_time)):
                values = numpy.array([read(order, t, unit=hertz) for t in times], dtype=numpy.float64)
                out[f"{prefix}{order}_hz"] = on_grid(times, numpy.nan_to_num(values, nan=0.0), hop, count)
        return out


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
                units = [SUMMARY[f][1] for f in features]
                step = round(settings.hop_s * NS_PER_S)
                length = duration_ns(samples.size, EXPECTED_RATE)
                outputs = {
                    "features": intervals_wire(features, units, values, clock_id, length, step),
                    "tracks": NOT_MEASURED,
                }
            else:
                count = grid_length(samples.size, EXPECTED_RATE, settings.hop_s)
                found = state.engine.tracks(samples, features, settings, count)
                rate = 1.0 / settings.hop_s
                outputs = {
                    "features": NOT_MEASURED,
                    "tracks": [track_wire(f, TRACKS[f], found[f], rate) for f in features],
                }
            results.append({"outputs": outputs})
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results
