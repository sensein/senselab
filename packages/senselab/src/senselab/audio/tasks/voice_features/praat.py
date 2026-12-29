"""Worker of backend `praat` of `audio.voice_features`: FCPE for pitch, Praat through parselmouth for the rest.

`load` takes `{"stub": True}` for the stub engine or `{"device": ...}` for FCPE and Praat; `handle` answers one
`intervals@3.0` summary or one `recording@3.0` of irregular groups per item, or its typed fault: the f0 group at FCPE's
frame times, the others at Praat's. A feature the recording leaves undefined is NaN. Imports are stdlib, numpy,
`senselab_worker` and `common`; `parselmouth` and `torchfcpe` load when the engine is built.
"""

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.voice_features.common import (
    MIN_INPUT_NS,
    State,
    check_init,
    chosen,
    duration_ns,
    intervals_wire,
    recording_wire,
)
from senselab.item_faults import NOT_REQUESTED, check_packaged, init_companion, mono_samples

WORKER_MODULE = "senselab.audio.tasks.voice_features.praat"
EXPECTED_RATE = 16_000
DEFAULT_HOP_SECONDS = 0.005
DEFAULT_WINDOW_SECONDS = 0.025
RANGE_STEP_SECONDS = 0.005
"""The frame step of the wide pitch pass the f0 range is derived from."""
PITCH_FLOOR_PERCENTILE = 5.0
PITCH_CEILING_QUARTILE = 75.0
PITCH_MODEL = "pitch"
"""The companion for pitch: FCPE's weights, a file of the torchfcpe package."""
FCPE_HOP_SECONDS = 0.01
"""FCPE's frame step: its hop of 160 samples at 16 kHz."""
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
    "pitch_range_from_fcpe": ("range", "1"),
    "mean_f0_hertz": ("pitch", "Hz"),
    "std_f0_hertz": ("pitch", "Hz"),
    "mean_intensity_db": ("intensity", "dB"),
    "std_intensity_db": ("intensity", "dB"),
    "range_ratio_intensity_db": ("intensity", "1"),
    "mean_hnr_db": ("harmonicity", "dB"),
    "std_hnr_db": ("harmonicity", "dB"),
    "hnr_frames_left_out": ("harmonicity", "1"),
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
    "jitter_periods_left_out": ("jitter", "1"),
    "local_shimmer": ("shimmer", "1"),
    "localDB_shimmer": ("shimmer", "dB"),
    "apq3_shimmer": ("shimmer", "1"),
    "apq5_shimmer": ("shimmer", "1"),
    "apq11_shimmer": ("shimmer", "1"),
    "dda_shimmer": ("shimmer", "1"),
    "shimmer_periods_left_out": ("shimmer", "1"),
    "voiced_frames_without_pulses": ("pulses", "1"),
}
"""Each summary feature's group and unit; a group is computed once for all its requested features."""
READS_RANGE = frozenset({"intensity", "harmonicity", "slope", "formants", "moments", "jitter", "shimmer", "pulses"})
"""The Praat summary groups that take the f0 range; `duration` does not, `pitch` is FCPE's, `range` is the range."""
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
    "fcpe_voicing_threshold",
    "fcpe_range_low_percentile",
    "fcpe_range_high_percentile",
    "fcpe_range_margin",
    "fcpe_chunk_s",
    "fcpe_overlap_s",
    "max_formants",
    "maximum_formant_hz",
    "pre_emphasis_from_hz",
)


def regular_pairs(times_s: numpy.ndarray) -> numpy.ndarray:
    """Return, for each pulse at `times_s` but the first and last, whether Praat compares the periods either side.

    It does when both are within `PERIOD_LIMITS` and neither is longer than the other by more than its factor.
    """
    shortest, longest, factor = PERIOD_LIMITS
    periods = numpy.diff(times_s)
    before, after = periods[:-1], periods[1:]
    low, high = numpy.minimum(before, after), numpy.maximum(before, after)
    return numpy.asarray((low >= shortest) & (high <= longest) & (high <= factor * low))


def share_left_out(kept: int, of: int) -> float:
    """Return the share of `of` things that are not among the `kept`; NaN when there are none."""
    return 1.0 - kept / of if of > 0 else float("nan")


def share_without_pulses(voiced_s: numpy.ndarray, pulses_s: numpy.ndarray) -> float:
    """Return the share of the frames at `voiced_s` that lie in no period: between no two pulses near enough for one."""
    if voiced_s.size == 0:
        return float("nan")
    after = numpy.searchsorted(pulses_s, voiced_s)
    edges = numpy.concatenate([[-numpy.inf], pulses_s, [numpy.inf]])
    return float(numpy.mean(edges[after + 1] - edges[after] > PERIOD_LIMITS[1]))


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


@dataclass(frozen=True)
class PitchTrack:
    """FCPE's frames: their times in seconds, the f0 in Hz of each and the confidence of its voicing."""

    times_s: numpy.ndarray
    f0_hz: numpy.ndarray
    confidence: numpy.ndarray

    def voiced(self, threshold: float) -> numpy.ndarray:
        """Return which frames are voiced: confidence over `threshold` and an f0 above 0."""
        return (self.confidence > threshold) & (self.f0_hz > 0)


def frame_times(count: int, hop: int, rate: int) -> numpy.ndarray:
    """Return the times in seconds of `count` frames: frame k describes the f0 at `k * hop` samples."""
    return numpy.arange(count) * hop / rate


def frames_inside(samples: int, hop: int) -> int:
    """Return how many frames lie before the end of `samples` samples; torchfcpe's frame at the end is dropped."""
    return -(-samples // hop)


Infer = Callable[[numpy.ndarray], tuple[numpy.ndarray, numpy.ndarray]]
"""A model pass: the f0 and the confidence of each frame of a waveform, frame j at `j * hop` samples."""


def stitched(  # noqa: PLR0913 - the model pass, the audio and the chunking
    infer: Infer, samples: numpy.ndarray, hop: int, frames: int, chunk: int, overlap: int
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return `frames` frames of `infer` over `samples`, in chunks of `chunk` frames with `overlap` frames of context.

    Each pass sees its chunk's samples and `overlap` frames either side; only the chunk's own frames are kept. An item
    of one chunk or less is the single pass; for a longer one the result depends on the chunking, as the model's output
    depends on everything in its pass.
    """
    f0, confidence = numpy.empty(frames), numpy.empty(frames)
    for start in range(0, frames, chunk):
        stop, first = min(start + chunk, frames), max(0, start - overlap)
        last = stop + overlap
        got = infer(samples[first * hop : (samples.size if last >= frames else last * hop)])
        f0[start:stop], confidence[start:stop] = (
            got[0][start - first : stop - first],
            got[1][start - first : stop - first],
        )
    return f0, confidence


class TorchFcpe:
    """FCPE through torchfcpe on the CPU, its bundled weights checked against the companion's sha256."""

    def __init__(self, companion: Mapping[str, str]) -> None:
        """Load the bundled model, whose file and sha256 are `companion`'s (`init_companion`).

        Raises:
            ValueError: if the weights are not the pinned ones.
        """
        import torch  # noqa: PLC0415 - loads when the engine is built
        import torchfcpe  # noqa: PLC0415

        check_packaged(companion)
        self.torch = torch
        self.model = torchfcpe.spawn_bundled_infer_model(device="cpu")
        mel = self.model.get_mel_config()
        self.hop, self.rate = int(mel["hop_size"]), int(self.model.get_model_sr())
        if self.rate != EXPECTED_RATE or not math.isclose(self.hop / self.rate, FCPE_HOP_SECONDS):
            raise ValueError(
                f"FCPE's hop {self.hop} at {self.rate} Hz is not {FCPE_HOP_SECONDS} s at {EXPECTED_RATE} Hz"
            )

    def infer(self, samples: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Return the local-argmax f0 of every frame of `samples` and the peak of its latent, its voicing confidence."""
        torch = self.torch
        with torch.no_grad():
            wave = torch.from_numpy(samples.astype(numpy.float32))[None, :, None]
            latent = self.model.model(self.model.wav2mel(wave, EXPECTED_RATE))
            cents = self.model.model.latent2cents_local_decoder(latent, mask=False)
            f0 = self.model.model.cent_to_f0(cents)[0, :, 0]
            confidence = latent.max(dim=-1).values[0]
        return f0.numpy().astype(numpy.float64), confidence.numpy().astype(numpy.float64)

    def track(self, samples: numpy.ndarray, chunk_s: float, overlap_s: float) -> PitchTrack:
        """Return the frames inside `samples`, run in chunks of `chunk_s` seconds with `overlap_s` of context."""
        frames = frames_inside(samples.size, self.hop)
        chunk, overlap = round(chunk_s / FCPE_HOP_SECONDS), round(overlap_s / FCPE_HOP_SECONDS)
        f0, confidence = stitched(self.infer, samples, self.hop, frames, chunk, overlap)
        return PitchTrack(frame_times(frames, self.hop, self.rate), f0, confidence)


class StubEngine:
    """The fake stack's engine: each feature is a finite number derived from the samples and its name."""

    def summary(self, samples: numpy.ndarray, features: Sequence[str], settings: Settings) -> list[float]:  # noqa: ARG002
        """Return one finite value per feature."""
        return [self._value(samples, name) for name in features]

    def tracks(self, samples: numpy.ndarray, features: Sequence[str], settings: Settings) -> dict[str, Frames]:
        """Return each group at its step from half a step, its first value missing: FCPE's for f0, else `hop_s`."""
        out: dict[str, Frames] = {}
        for name in features:
            group = TRACKS[name][0]
            step = FCPE_HOP_SECONDS if group == "f0" else settings.hop_s
            count = max(2, int(samples.size / EXPECTED_RATE / step))
            values = self._value(samples, name) + numpy.arange(count, dtype=numpy.float64)
            values[0] = numpy.nan
            out.setdefault(group, ((numpy.arange(count) + 0.5) * step, {}))[1][name] = values
        return out

    @staticmethod
    def _value(samples: numpy.ndarray, name: str) -> float:
        digest = hashlib.sha256(samples.astype(numpy.float32).tobytes() + name.encode()).digest()
        return 1.0 + int.from_bytes(digest[:4], "big") / 2**32


class PraatEngine:
    """FCPE for pitch and the f0 range, Praat through parselmouth for the rest; `library` is the parselmouth module."""

    def __init__(self, library: Any, fcpe: Any) -> None:  # noqa: ANN401 - the parselmouth module and a `TorchFcpe`, or stand-ins
        """Hold the libraries; `library` None imports parselmouth."""
        if library is None:
            import parselmouth  # noqa: PLC0415 - loads when the engine is built

            library = parselmouth
        self.parselmouth = library
        self.call = library.praat.call
        self.fcpe = fcpe

    def fcpe_voiced(self, samples: numpy.ndarray, settings: Settings) -> tuple[PitchTrack, numpy.ndarray]:
        """Return FCPE's track of `samples` and which of its frames are voiced under the backend's threshold."""
        p = settings.backend
        track = self.fcpe.track(samples, float(p["fcpe_chunk_s"]), float(p["fcpe_overlap_s"]))
        return track, track.voiced(float(p["fcpe_voicing_threshold"]))

    def sound(self, samples: numpy.ndarray) -> Any:  # noqa: ANN401 - a parselmouth Sound
        """Return `samples` as a Praat sound at `EXPECTED_RATE`."""
        return self.parselmouth.Sound(samples.astype(numpy.float64), sampling_frequency=float(EXPECTED_RATE))

    def attempt(self, measure: Callable[[], Mapping[str, float]]) -> Mapping[str, float]:
        """Return `measure()`, or nothing where Praat fails or the recording has no such value."""
        try:
            return measure()
        except (self.parselmouth.PraatError, Undefined):
            return {}

    def derive_range(self, snd: Any, voiced: numpy.ndarray, backend: Mapping[str, Any]) -> dict[str, float]:  # noqa: ANN401
        """Return the f0 range of the recording and where it came from.

        The range is the `fcpe_range_low_percentile` and `fcpe_range_high_percentile` of the part of FCPE's `voiced`
        f0 inside the search range, divided and multiplied by `fcpe_range_margin`. Where none lies inside it, or the
        range is not ordered, it is 1.x's narrowing of a wide pass (`pitch_range_fell_back` says that was not
        narrowed). `pitch_frames` counts the voiced frames of the source and `pitch_frames_outside_range` those outside
        the range returned; `pitch_range_from_fcpe` is 1 for FCPE.

        Raises:
            NoPitch: if neither FCPE nor the wide search places a voiced frame.
        """
        search_floor, search_ceiling = float(backend["search_floor_hz"]), float(backend["search_ceiling_hz"])
        inside = voiced[(voiced >= search_floor) & (voiced <= search_ceiling)]
        from_fcpe = False
        if inside.size:
            low, high = numpy.percentile(
                inside, [float(backend["fcpe_range_low_percentile"]), float(backend["fcpe_range_high_percentile"])]
            )
            margin = float(backend["fcpe_range_margin"])
            floor, ceiling = max(search_floor, float(low) / margin), min(search_ceiling, float(high) * margin)
            from_fcpe = floor < ceiling
        if from_fcpe:
            fell_back, source = 0.0, voiced
        else:
            source = self.wide_voiced(snd, search_floor, search_ceiling)
            floor, ceiling, fell_back = self.narrowed(source, backend, search_floor, search_ceiling)
        return {
            "pitch_floor": floor,
            "pitch_ceiling": ceiling,
            "pitch_frames": float(source.size),
            "pitch_frames_outside_range": float(((source < floor) | (source > ceiling)).sum()),
            "pitch_range_fell_back": fell_back,
            "pitch_range_from_fcpe": float(from_fcpe),
        }

    @staticmethod
    def wide_voiced(snd: Any, search_floor: float, search_ceiling: float) -> numpy.ndarray:  # noqa: ANN401
        """Return the f0 of the voiced frames of a wide autocorrelation pass over the search range.

        Raises:
            NoPitch: if the pass places no voiced frame.
        """
        wide = snd.to_pitch_ac(time_step=RANGE_STEP_SECONDS, pitch_floor=search_floor, pitch_ceiling=search_ceiling)
        frames = numpy.asarray(wide.selected_array["frequency"], dtype=numpy.float64)
        voiced: numpy.ndarray = frames[frames != 0]
        if voiced.size == 0:
            raise NoPitch(f"no pitch in [{search_floor}, {search_ceiling}] Hz")
        return voiced

    @staticmethod
    def narrowed(
        voiced: numpy.ndarray, backend: Mapping[str, Any], search_floor: float, search_ceiling: float
    ) -> tuple[float, float, float]:
        """Return 1.x's narrowing of the search range to `voiced`: the floor, the ceiling and 1 where it was pinned."""
        low, upper_quartile, high = numpy.percentile(
            voiced, [PITCH_FLOOR_PERCENTILE, PITCH_CEILING_QUARTILE, float(backend["pitch_pinned_percentile"])]
        )
        if float(high) < float(backend["pitch_pinned_octave_ratio"]) * search_floor:
            return search_floor, search_ceiling, 1.0
        floor = max(search_floor, float(low) / float(backend["pitch_floor_divisor"]))
        ceiling = min(
            search_ceiling,
            max(
                float(upper_quartile) * float(backend["pitch_ceiling_quartile_multiplier"]),
                float(high) * float(backend["pitch_excursion_multiplier"]),
            ),
        )
        return floor, ceiling, 0.0

    def summary(self, samples: numpy.ndarray, features: Sequence[str], settings: Settings) -> list[float]:
        """Return the value of each feature, NaN where it is undefined; each group is computed once and on its own.

        FCPE runs once, for the `pitch` group and for the f0 range, which is derived only when a requested group reads
        it and none is given; a given range does not touch FCPE's f0, which `pitch_frames_outside_range` counts
        against it. Where the range cannot be derived, the groups that read it are NaN and `duration` is not.
        """
        require_backend_params(settings.backend)
        snd = self.sound(samples)
        wanted = {SUMMARY[f][0] for f in features}
        given = settings.f0_range_hz
        derive = given is None and bool(wanted & (READS_RANGE | {"range"}))
        voiced = voiced_s = numpy.empty(0)
        if derive or wanted & {"pitch", "pulses"} or (given is not None and "range" in wanted):
            track, mask = self.fcpe_voiced(samples, settings)
            voiced, voiced_s = track.f0_hz[mask], track.times_s[mask]
        found: dict[str, float] = {}
        floor = ceiling = None
        if given is not None:
            floor, ceiling = given
            found |= {
                "pitch_floor": floor,
                "pitch_ceiling": ceiling,
                "pitch_frames_outside_range": float(((voiced < floor) | (voiced > ceiling)).sum()),
            }
        elif derive:
            derived = self.attempt(lambda: self.derive_range(snd, voiced, settings.backend))
            found |= derived
            floor, ceiling = derived.get("pitch_floor"), derived.get("pitch_ceiling")
        if "pitch" in wanted:
            found |= self.attempt(lambda: self.pitch(voiced))
        if "pulses" in wanted and floor is not None and ceiling is not None:
            low, high = floor, ceiling
            found |= self.attempt(
                lambda: {"voiced_frames_without_pulses": share_without_pulses(voiced_s, self.pulses(snd, low, high)[1])}
            )
        for group in sorted(wanted - {"range", "pitch", "pulses"}):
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
        """Return the features of Praat summary `group`."""
        if group == "duration":
            return {"duration": float(snd.duration)}
        assert floor is not None and ceiling is not None  # noqa: S101 - `summary` skips a group that reads the range without one
        hop = settings.hop_s
        return {
            "intensity": lambda: self.intensity(snd, floor, hop),
            "harmonicity": lambda: self.harmonicity(snd, floor, hop),
            "slope": lambda: self.slope(snd, floor, ceiling),
            "formants": lambda: self.formants(snd, floor, ceiling, settings),
            "moments": lambda: self.moments(snd, floor, ceiling, settings),
            "jitter": lambda: self.jitter(snd, floor, ceiling),
            "shimmer": lambda: self.shimmer(snd, floor, ceiling),
        }[group]()

    @staticmethod
    def pitch(voiced: numpy.ndarray) -> dict[str, float]:
        """Return the mean and the sample standard deviation of the voiced f0 in Hz.

        Raises:
            Undefined: if no frame is voiced.
        """
        if voiced.size == 0:
            raise Undefined("no voiced frame; the f0 summary is undefined")
        return {
            "mean_f0_hertz": float(voiced.mean()),
            "std_f0_hertz": float(voiced.std(ddof=1)) if voiced.size > 1 else float("nan"),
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
        """Return the mean and standard deviation of the harmonics-to-noise ratio in dB, and the share of silent frames.

        Praat leaves those out: a frame whose peak is under `HNR_SILENCE_THRESHOLD` of the recording's has no ratio.
        """
        harmonicity = snd.to_harmonicity_cc(
            time_step=hop_s,
            minimum_pitch=floor,
            silence_threshold=HNR_SILENCE_THRESHOLD,
            periods_per_window=HNR_PERIODS_PER_WINDOW,
        )
        return {
            "mean_hnr_db": float(self.call(harmonicity, "Get mean", 0, 0)),
            "std_hnr_db": float(self.call(harmonicity, "Get standard deviation", 0, 0)),
            "hnr_frames_left_out": float(numpy.mean(numpy.asarray(harmonicity.values) == HNR_UNDEFINED_DB)),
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

    def pulses(self, snd: Any, floor: float, ceiling: float) -> tuple[Any, numpy.ndarray]:  # noqa: ANN401
        """Return Praat's pulses found in the f0 range, and their times in seconds."""
        found = self.call(snd, "To PointProcess (periodic, cc)", floor, ceiling)
        some = self.call(found, "Get number of points") > 0
        return found, self.call(found, "To Matrix").values[0] if some else numpy.empty(0)

    def amplitudes(self, snd: Any, pulses: Any) -> tuple[numpy.ndarray, numpy.ndarray]:  # noqa: ANN401
        """Return the times in seconds and the amplitudes of the pulses Praat compares the periods either side of."""
        tier = self.call([snd, pulses], "To AmplitudeTier (period)", 0, 0, *PERIOD_LIMITS)
        if self.call(tier, "Get number of points") == 0:
            return numpy.empty(0), numpy.empty(0)
        times, heights = self.call(self.call(tier, "Down to TableOfReal"), "To Matrix").values.T
        return times, heights

    def jitter(self, snd: Any, floor: float, ceiling: float) -> dict[str, float]:  # noqa: ANN401
        """Return the five jitter measures of the pulses found in the f0 range, and the share of periods left out.

        The share is of the pairs of neighboring periods `local_jitter` could compare (`regular_pairs`).
        """
        pulses, times = self.pulses(snd, floor, ceiling)
        compared = regular_pairs(times)
        return {"jitter_periods_left_out": share_left_out(int(compared.sum()), compared.size)} | {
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
        """Return the six shimmer measures of the pulses found in the f0 range, and the share of periods left out.

        The share is of the pairs of neighboring amplitudes `local_shimmer` could compare: Praat gives a pulse an
        amplitude where it compares the periods either side, and compares two within `AMPLITUDE_FACTOR` of each other.
        """
        pulses, at_s = self.pulses(snd, floor, ceiling)
        times, heights = self.amplitudes(snd, pulses)
        apart = numpy.diff(times)
        low, high = numpy.minimum(heights[:-1], heights[1:]), numpy.maximum(heights[:-1], heights[1:])
        kept = (apart >= PERIOD_LIMITS[0]) & (apart <= PERIOD_LIMITS[1]) & (high <= AMPLITUDE_FACTOR * low)
        pairs = (
            int(self.call(pulses, "Get number of points")) - 3
        )  # invariant: the first and last pulse have no amplitude
        return {"shimmer_periods_left_out": share_left_out(int(kept.sum()), pairs)} | {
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
        """Return each requested track group, NaN where a frame has no value: f0 at FCPE's frames, the rest at Praat's.

        The f0 range is derived only for the hnr group; where neither FCPE nor the wide search places a pitch it runs
        over the search range.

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
        derive = "hnr" in wanted and settings.f0_range_hz is None
        track, voiced = self.fcpe_voiced(samples, settings) if "f0" in wanted or derive else (None, None)
        if "f0" in wanted:
            assert track is not None and voiced is not None  # noqa: S101 - fetched above for the f0 group
            out["f0"] = (
                track.times_s,
                {"f0_hz": numpy.where(voiced, track.f0_hz, numpy.nan), "f0_strength": track.confidence},
            )
        if "hnr" in wanted:
            if settings.f0_range_hz is not None:
                floor = settings.f0_range_hz[0]
            else:
                assert track is not None and voiced is not None  # noqa: S101 - fetched above for the range
                try:
                    floor = self.derive_range(snd, track.f0_hz[voiced], p)["pitch_floor"]
                except NoPitch:
                    floor = float(p["search_floor_hz"])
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
    """Return the worker's state from `init`: the stub engine under `"stub": True`, else Praat and FCPE.

    Raises:
        ValueError: on an unknown key or a `model`, or as `init_companion`.
        ModuleNotFoundError: if parselmouth is not installed.
    """
    if check_init(init, "praat"):
        return State(StubEngine())
    return State(PraatEngine(None, TorchFcpe(init_companion(init, PITCH_MODEL, "praat"))))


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
    `backend_params`; the output not asked for is `Absent` (`not-requested`).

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
                    "tracks": NOT_REQUESTED,
                }
            else:
                found = state.engine.tracks(samples, features, settings)
                anchor = dict(item["inputs"]["audio"]["anchor"])
                units = {f: TRACKS[f][1] for f in features}
                outputs = {"features": NOT_REQUESTED, "tracks": recording_wire(found, units, anchor)}
            results.append({"outputs": outputs})
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results
