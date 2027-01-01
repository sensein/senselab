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
    events_wire,
    intervals_wire,
    recording_wire,
)
from senselab.item_faults import NOT_REQUESTED, absent, check_packaged, init_companion, mono_samples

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
CPP_WINDOW_PERIODS = 3.0
CPP_GAUSSIAN_WIDTH_FACTOR = 2.0
CPP_HUBER_K = 1.345
CPP_MAX_ROBUST_ITERATIONS = 50
CPP_QUEFRENCY_FLOOR = 1e-300
CPP_RESAMPLE_PRECISION = 50
"""The shape of the CPP analysis, from 1.x: its window and robust fit are conventions, not settings that move a value
beside the `cpp_*` backend params."""
SPEECH_RATE_VERY_ACCURATE = False
"""The pitch search of the speech rate is not very accurate, as in 1.x."""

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
    "range_ratio_intensity": ("intensity", "1"),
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
    "time_without_periods": ("pulses", "1"),
    "mean_cpp": ("cpp", "dB"),
    "std_dev_cpp": ("cpp", "dB"),
    "cpp_frames": ("cpp", "1"),
    "speaking_rate": ("speech_rate", "1/s"),
    "articulation_rate": ("speech_rate", "1/s"),
    "phonation_ratio": ("speech_rate", "1"),
    "pause_rate": ("speech_rate", "1/s"),
    "mean_pause_dur": ("speech_rate", "s"),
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
OFFERED = {"summary": tuple(SUMMARY), "track": (*TRACKS, "period_marks")}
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
    "cpp_pitch_floor_hz",
    "cpp_time_step_s",
    "cpp_max_frequency_hz",
    "cpp_preemphasis_from_hz",
    "cpp_time_averaging_s",
    "cpp_quefrency_averaging_s",
    "cpp_peak_search_floor_hz",
    "cpp_peak_search_ceiling_hz",
    "cpp_trend_start_s",
    "cpp_trend_end_s",
    "cpp_robust_tolerance",
    "speech_rate_silence_db",
    "speech_rate_min_pause_s",
    "speech_rate_min_sounding_s",
    "speech_rate_minimum_pitch_hz",
    "speech_rate_time_step_s",
    "speech_rate_silence_quantile",
    "speech_rate_min_dip_db",
    "speech_rate_noisy_min_dip_db",
    "speech_rate_hnr_threshold_db",
    "speech_rate_pitch_time_step_s",
    "speech_rate_pitch_floor_hz",
    "speech_rate_pitch_ceiling_hz",
    "speech_rate_pitch_candidates",
    "speech_rate_silence_threshold",
    "speech_rate_voicing_threshold",
    "speech_rate_voiced_unvoiced_cost",
    "speech_rate_octave_cost",
    "speech_rate_octave_jump_cost",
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


def share_without_periods(times_s: numpy.ndarray, duration_s: float) -> float:
    """Return the share of `duration_s` in no period: between no two pulses of `times_s` near enough for one."""
    periods = numpy.diff(times_s)
    return 1.0 - float(periods[periods <= PERIOD_LIMITS[1]].sum()) / duration_s


def _gaussian_window(length: int) -> numpy.ndarray:
    """Return Praat's Gaussian analysis window of `length`, normalized so its edges sit at zero."""
    edge = numpy.exp(-12.0)
    phase = (numpy.arange(1, length + 1) - 0.5 * (length + 1)) / length
    return numpy.asarray((numpy.exp(-48.0 * phase * phase) - edge) / (1.0 - edge), dtype=numpy.float64)


def _box_average(values: numpy.ndarray, width: int, axis: int) -> numpy.ndarray:
    """Return `values` smoothed by a centered moving average of `width` along `axis`, unpadded at the edges."""
    if width <= 1:
        return values
    moved = numpy.moveaxis(values, axis, -1)
    length = moved.shape[-1]
    low = numpy.clip(numpy.arange(length) - (width - 1) // 2, 0, length)
    high = numpy.clip(low + width, 0, length)
    cumulative = numpy.concatenate([numpy.zeros(moved.shape[:-1] + (1,)), numpy.cumsum(moved, axis=-1)], axis=-1)
    averaged = (cumulative[..., high] - cumulative[..., low]) / (high - low)
    return numpy.moveaxis(averaged, -1, axis)


def _robust_line_fit(x: numpy.ndarray, y: numpy.ndarray, tolerance: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return, for each row of `y`, the slope and intercept of a straight line fitted by Huber reweighting.

    The first pass is unweighted; the scale is the median absolute deviation of the residuals.
    """
    weights = numpy.ones_like(y)
    slope = numpy.zeros(y.shape[0])
    intercept = numpy.zeros(y.shape[0])
    for _ in range(CPP_MAX_ROBUST_ITERATIONS):
        sum_w = weights.sum(axis=1)
        sum_x = (weights * x).sum(axis=1)
        sum_y = (weights * y).sum(axis=1)
        sum_xx = (weights * x * x).sum(axis=1)
        sum_xy = (weights * x * y).sum(axis=1)
        determinant = numpy.where(sum_w * sum_xx - sum_x * sum_x == 0.0, numpy.nan, sum_w * sum_xx - sum_x * sum_x)
        next_slope = (sum_w * sum_xy - sum_x * sum_y) / determinant
        next_intercept = (sum_y - next_slope * sum_x) / sum_w
        converged = numpy.abs(next_slope - slope) <= tolerance * numpy.abs(next_slope)
        slope, intercept = next_slope, next_intercept
        if numpy.all(converged | ~numpy.isfinite(slope)):
            break
        residual = y - (intercept[:, None] + slope[:, None] * x)
        deviation = numpy.abs(residual - numpy.median(residual, axis=1, keepdims=True))
        scaled = 1.4826 * numpy.median(deviation, axis=1, keepdims=True)
        scale = numpy.where(scaled > 0.0, scaled, 1.0)
        standardized = numpy.abs(residual) / (CPP_HUBER_K * scale)
        weights = numpy.where(standardized <= 1.0, 1.0, 1.0 / numpy.where(standardized > 0.0, standardized, 1.0))
    return slope, intercept


def _smoothed_power_cepstrogram(snd: Any, backend: Mapping[str, Any]) -> tuple[numpy.ndarray, float]:  # noqa: ANN401
    """Return the smoothed power cepstrogram of `snd` in dB under the `cpp_*` settings, and its quefrency step.

    The cepstrogram is empty when the sound is shorter than one analysis window.
    """
    sampling_rate = 2.0 * float(backend["cpp_max_frequency_hz"])
    resampled = snd.resample(new_frequency=sampling_rate, precision=CPP_RESAMPLE_PRECISION)
    resampled.pre_emphasize(from_frequency=float(backend["cpp_preemphasis_from_hz"]))
    samples = numpy.asarray(resampled.values[0], dtype=float)
    samples = samples - samples.mean()
    window_s = CPP_GAUSSIAN_WIDTH_FACTOR * CPP_WINDOW_PERIODS / float(backend["cpp_pitch_floor_hz"])
    frame_length = 2 * int(round(window_s * sampling_rate / 2.0))
    hop = max(1, int(round(float(backend["cpp_time_step_s"]) * sampling_rate)))
    if frame_length < 2 or samples.size < frame_length:  # noqa: PLR2004 - two samples is the shortest frame
        return numpy.zeros((0, 0)), 1.0 / sampling_rate
    n_frames = 1 + (samples.size - frame_length) // hop
    n_fft = 1 << (frame_length - 1).bit_length()
    starts = numpy.arange(n_frames)[:, None] * hop + numpy.arange(frame_length)[None, :]
    frames = samples[starts] * _gaussian_window(frame_length)
    power = numpy.abs(numpy.fft.rfft(frames, n=n_fft, axis=1)) ** 2
    log_power = numpy.log(numpy.maximum(power, CPP_QUEFRENCY_FLOOR))
    cepstrum = numpy.fft.irfft(log_power, n=n_fft, axis=1)[:, : n_fft // 2 + 1] ** 2
    across_time = max(1, int(round(float(backend["cpp_time_averaging_s"]) / float(backend["cpp_time_step_s"]))))
    across_quefrency = max(1, int(round(float(backend["cpp_quefrency_averaging_s"]) * sampling_rate)))
    smoothed = _box_average(_box_average(cepstrum, across_time, axis=0), across_quefrency, axis=1)
    return 10.0 * numpy.log10(numpy.maximum(smoothed, CPP_QUEFRENCY_FLOOR)), 1.0 / sampling_rate


def _cpp_prominence(decibels: numpy.ndarray, quefrency_step: float, backend: Mapping[str, Any]) -> numpy.ndarray:
    """Return, for each frame of `decibels`, its cepstral peak prominence in dB over the robust trend line."""
    quefrency = numpy.arange(decibels.shape[1]) * quefrency_step
    trend_end = float(backend["cpp_trend_end_s"]) if float(backend["cpp_trend_end_s"]) > 0.0 else quefrency[-1]
    fitted = numpy.flatnonzero((quefrency >= float(backend["cpp_trend_start_s"])) & (quefrency <= trend_end))
    searched = numpy.flatnonzero(
        (quefrency >= 1.0 / float(backend["cpp_peak_search_ceiling_hz"]))
        & (quefrency <= 1.0 / float(backend["cpp_peak_search_floor_hz"]))
    )
    if fitted.size < 2 or searched.size == 0:  # noqa: PLR2004 - a line needs two fitted quefrencies
        return numpy.empty(0)
    rows = numpy.arange(decibels.shape[0])
    peak = searched[decibels[:, searched].argmax(axis=1)]
    before = decibels[rows, numpy.maximum(peak - 1, 0)]
    at = decibels[rows, peak]
    after = decibels[rows, numpy.minimum(peak + 1, decibels.shape[1] - 1)]
    curvature = before - 2.0 * at + after
    offset = numpy.clip(
        numpy.where(curvature < 0.0, 0.5 * (before - after) / numpy.where(curvature < 0.0, curvature, 1.0), 0.0),
        -0.5,
        0.5,
    )
    peak_db = at - 0.25 * (before - after) * offset
    slope, intercept = _robust_line_fit(quefrency[fitted], decibels[:, fitted], float(backend["cpp_robust_tolerance"]))
    return numpy.asarray(peak_db - (intercept + slope * (peak + offset) * quefrency_step), dtype=numpy.float64)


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

    def nuclei(self, samples: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Return synthetic nuclei at 0.3 s steps from the first half-step, with a finite intensity each."""
        count = max(1, int(samples.size / EXPECTED_RATE / 0.3))
        return (numpy.arange(count) + 0.5) * 0.3, numpy.full(count, self._value(samples, "speaking_rate"))

    def period_marks(self, samples: numpy.ndarray, settings: Settings) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Return synthetic period marks at 8 ms steps, each of period 0.008 s."""
        count = max(1, int(samples.size / EXPECTED_RATE / 0.008))
        return (numpy.arange(count) + 0.5) * 0.008, numpy.full(count, 0.008)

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
        self._rated: tuple[numpy.ndarray, tuple[numpy.ndarray, numpy.ndarray] | None] | None = None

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
        self._rated = (samples, None)
        wanted = {SUMMARY[f][0] for f in features}
        given = settings.f0_range_hz
        derive = given is None and bool(wanted & (READS_RANGE | {"range"}))
        voiced = numpy.empty(0)
        if derive or "pitch" in wanted or (given is not None and "range" in wanted):
            track, mask = self.fcpe_voiced(samples, settings)
            voiced = track.f0_hz[mask]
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
        for group in sorted(wanted - {"range", "pitch"}):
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
        if group == "cpp":
            return self.cpp(snd, settings)
        if group == "speech_rate":
            values, times_s, levels_db = self.speech_rate(snd, settings)
            if self._rated is not None:
                self._rated = (self._rated[0], (times_s, levels_db))
            return values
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
            "pulses": lambda: {
                "time_without_periods": share_without_periods(self.pulses(snd, floor, ceiling)[1], float(snd.duration))
            },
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
            "range_ratio_intensity": high / low,
        }

    def harmonicity(self, snd: Any, floor: float, hop_s: float) -> dict[str, float]:  # noqa: ANN401
        """Return the mean and spread of the harmonics-to-noise ratio in dB, and the share of frames without one.

        Praat gives none to a frame that is quiet beside the recording's peak (`HNR_SILENCE_THRESHOLD`), and to a noisy
        one already at a higher level.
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
        """Return the mean over voiced frames of the spectral center of gravity, deviation, skewness and kurtosis."""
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
        pairs = at_s.size - 3  # invariant: the first and last pulse have no amplitude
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

    def cpp(self, snd: Any, settings: Settings) -> dict[str, float]:  # noqa: ANN401
        """Return the mean and standard deviation of the smoothed cepstral peak prominence, and its frame count.

        Raises:
            Undefined: if the recording is shorter than one analysis window, or the fit finds no peak.
        """
        decibels, quefrency_step = _smoothed_power_cepstrogram(snd, settings.backend)
        if decibels.size == 0:
            raise Undefined("the recording is shorter than one CPP analysis window")
        prominence = _cpp_prominence(decibels, quefrency_step, settings.backend)
        finite = prominence[numpy.isfinite(prominence)]
        if finite.size == 0:
            raise Undefined("no CPP peak was placed")
        return {
            "mean_cpp": float(numpy.mean(finite)),
            "std_dev_cpp": float(numpy.std(finite)),
            "cpp_frames": float(finite.size),
        }

    def speech_rate(
        self,
        snd: Any,  # noqa: ANN401 - a parselmouth Sound
        settings: Settings,
    ) -> tuple[dict[str, float], numpy.ndarray, numpy.ndarray]:
        """Return the speech-rate measures, and the times and intensities of the nuclei counted for them.

        The nuclei are intensity peaks above the silence threshold whose dip from the neighboring peak exceeds
        `speech_rate_min_dip_db` (or `speech_rate_noisy_min_dip_db` when the mean HNR is below its threshold), in a
        sounding interval, with a pitch at the peak.

        Raises:
            Undefined: if the recording has no sounding interval, no intensity peak, or no duration to rate over.
        """
        textgrid, intensity, silence_1, count, phonation_time, begin_speak, end_speak = self._sounding(snd, settings)
        nuclei = self._nuclei(snd, intensity, textgrid, silence_1, settings)
        duration = end_speak - begin_speak
        if duration <= 0.0:
            raise Undefined("no duration to rate speech over")
        pauses = count - 1
        return (
            {
                "speaking_rate": len(nuclei) / duration,
                "articulation_rate": len(nuclei) / phonation_time if phonation_time > 0.0 else float("nan"),
                "phonation_ratio": phonation_time / duration,
                "pause_rate": pauses / duration,
                "mean_pause_dur": (duration - phonation_time) / pauses if pauses > 0 else float("nan"),
            },
            numpy.array([t for t, _ in nuclei], dtype=numpy.float64),
            numpy.array([v for _, v in nuclei], dtype=numpy.float64),
        )

    def _sounding(
        self,
        snd: Any,  # noqa: ANN401 - a parselmouth Sound
        settings: Settings,
    ) -> tuple[Any, Any, float, int, float, float, float]:
        """Return the TextGrid, intensity, silence threshold, sounding count, phonation time and its span."""
        p = settings.backend
        intensity = snd.to_intensity(
            minimum_pitch=float(p["speech_rate_minimum_pitch_hz"]),
            time_step=float(p["speech_rate_time_step_s"]),
            subtract_mean=True,
        )
        low = float(self.call(intensity, "Get minimum", 0, 0, "parabolic"))
        high = float(self.call(intensity, "Get maximum", 0, 0, "parabolic"))
        top = float(self.call(intensity, "Get quantile", 0, 0, float(p["speech_rate_silence_quantile"])))
        silence_1 = max(top + float(p["speech_rate_silence_db"]), low)
        textgrid = self.call(
            intensity,
            "To TextGrid (silences)",
            float(p["speech_rate_silence_db"]) - (high - top),
            float(p["speech_rate_min_pause_s"]),
            float(p["speech_rate_min_sounding_s"]),
            "silent",
            "sounding",
        )
        table = self.call(self.call(textgrid, "Extract tier", 1), "Down to TableOfReal", "sounding")
        count = int(self.call(table, "Get number of rows"))
        if count == 0:
            raise Undefined("no sounding interval; speech rate is undefined")
        phonation_time, begin_speak, end_speak = 0.0, 0.0, 0.0
        for row in range(1, count + 1):
            start, stop = float(self.call(table, "Get value", row, 1)), float(self.call(table, "Get value", row, 2))
            phonation_time += stop - start
            begin_speak, end_speak = start if row == 1 else begin_speak, stop
        return textgrid, intensity, silence_1, count, phonation_time, begin_speak, end_speak

    def _nuclei(
        self,
        snd: Any,  # noqa: ANN401 - parselmouth objects
        intensity: Any,  # noqa: ANN401 - a parselmouth Intensity
        textgrid: Any,  # noqa: ANN401 - a parselmouth TextGrid
        silence_1: float,
        settings: Settings,
    ) -> list[tuple[float, float]]:
        """Return the nuclei of `snd`: peaks above `silence_1` with a dip over the threshold, voiced and sounding."""
        p = settings.backend
        hnr = float(self.call(snd.to_harmonicity_cc(), "Get mean", 0, 0))
        min_dip = (
            float(p["speech_rate_noisy_min_dip_db"])
            if hnr < float(p["speech_rate_hnr_threshold_db"])
            else float(p["speech_rate_min_dip_db"])
        )
        sound = self.call(self.call(intensity, "Down to Matrix"), "To Sound (slice)", 1)
        process = self.call(sound, "To PointProcess (extrema)", "Left", "yes", "no", "Sinc70")
        peak_times = [
            float(self.call(process, "Get time from index", i + 1))
            for i in range(int(self.call(process, "Get number of points")))
        ]
        if not peak_times:
            raise Undefined("no intensity peak; speech rate is undefined")
        above = []
        for t in peak_times:
            value = float(self.call(sound, "Get value at time", t, "Cubic"))
            if value > silence_1:
                above.append((t, value))
        valid = []
        for (t, value), (following_t, _) in zip(above, above[1:], strict=False):
            if abs(value - float(self.call(intensity, "Get minimum", t, following_t, "None"))) > min_dip:
                valid.append((t, value))
        pitch = snd.to_pitch_ac(
            time_step=float(p["speech_rate_pitch_time_step_s"]),
            pitch_floor=float(p["speech_rate_pitch_floor_hz"]),
            max_number_of_candidates=int(p["speech_rate_pitch_candidates"]),
            very_accurate=SPEECH_RATE_VERY_ACCURATE,
            silence_threshold=float(p["speech_rate_silence_threshold"]),
            voicing_threshold=float(p["speech_rate_voicing_threshold"]),
            octave_cost=float(p["speech_rate_octave_cost"]),
            octave_jump_cost=float(p["speech_rate_octave_jump_cost"]),
            voiced_unvoiced_cost=float(p["speech_rate_voiced_unvoiced_cost"]),
            pitch_ceiling=float(p["speech_rate_pitch_ceiling_hz"]),
        )
        nuclei = []
        for t, value in valid:
            interval = int(self.call(textgrid, "Get interval at time", 1, t))
            if self.call(textgrid, "Get label of interval", 1, interval) == "sounding" and not numpy.isnan(
                pitch.get_value_at_time(t)
            ):
                nuclei.append((t, value))
        return nuclei

    def nuclei(self, samples: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray] | None:
        """Return the times and intensities of the nuclei the last `summary`, of `samples`, counted; None for none."""
        rated, self._rated = self._rated, None
        return rated[1] if rated is not None and rated[0] is samples else None

    def period_marks(self, samples: numpy.ndarray, settings: Settings) -> tuple[numpy.ndarray, numpy.ndarray] | None:
        """Return the opening times and period durations of the glottal periods, or None on Praat failure."""
        try:
            snd = self.sound(samples)
            if settings.f0_range_hz is not None:
                floor, ceiling = settings.f0_range_hz
            else:
                track, voiced = self.fcpe_voiced(samples, settings)
                try:
                    derived = self.derive_range(snd, track.f0_hz[voiced], settings.backend)
                    floor, ceiling = derived["pitch_floor"], derived["pitch_ceiling"]
                except NoPitch:
                    floor, ceiling = (
                        float(settings.backend["search_floor_hz"]),
                        float(settings.backend["search_ceiling_hz"]),
                    )
            _, times = self.pulses(snd, floor, ceiling)
            periods = numpy.diff(times)
            keep = (periods >= 1.0 / ceiling) & (periods <= 1.0 / floor)
            return times[:-1][keep], periods[keep]
        except self.parselmouth.PraatError:
            return None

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
    """Return one `{"outputs": {"features", "tracks", "nuclei", "period_marks": ...}}` per item, or its typed fault.

    `params` holds the task's `features`, `output`, `f0_range_hz`, `win_length_s` and `hop_length_s` and
    `backend_params`; an output the call does not ask for is `Absent` (`not-requested`), and one Praat cannot
    place is `Absent` with its own reason.

    Raises:
        ValueError: on an unknown backend param, or `output` other than `summary` and `track`.
        UnsupportedInput: on a feature Praat does not offer for that output.
    """
    output = str(params.get("output", "summary"))
    if output not in OFFERED:
        raise ValueError(f"output is summary or track, got {output!r}")
    features = chosen(params.get("features"), OFFERED[output], "praat")
    settings = _settings(params)
    require_backend_params(settings.backend)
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
                nuclei: Any = NOT_REQUESTED
                if any(SUMMARY[f][0] == "speech_rate" for f in features):
                    found_nuclei = state.engine.nuclei(samples)
                    nuclei = (
                        events_wire(
                            found_nuclei[0],
                            found_nuclei[1],
                            clock_id,
                            round(float(settings.backend["speech_rate_time_step_s"]) * NS_PER_S),
                        )
                        if found_nuclei is not None
                        else absent("no-nuclei")
                    )
                outputs = {
                    "features": intervals_wire(
                        features, [SUMMARY[f][1] for f in features], values, clock_id, length, step
                    ),
                    "tracks": NOT_REQUESTED,
                    "nuclei": nuclei,
                    "period_marks": NOT_REQUESTED,
                }
            else:
                track_features = [f for f in features if f in TRACKS]
                outputs = {"features": NOT_REQUESTED, "nuclei": NOT_REQUESTED, "period_marks": NOT_REQUESTED}
                if track_features:
                    found = state.engine.tracks(samples, track_features, settings)
                    outputs["tracks"] = recording_wire(
                        found, {f: TRACKS[f][1] for f in track_features}, dict(item["inputs"]["audio"]["anchor"])
                    )
                else:
                    outputs["tracks"] = NOT_REQUESTED
                if "period_marks" in features:
                    marks = state.engine.period_marks(samples, settings)
                    outputs["period_marks"] = (
                        events_wire(marks[0], marks[1], clock_id, NS_PER_S // EXPECTED_RATE)
                        if marks is not None
                        else absent("no-periods")
                    )
            results.append({"outputs": outputs})
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results
