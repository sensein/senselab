"""Worker of backend `sepformer` of `audio.enhance`: a SpeechBrain SepFormer enhancement model, one audio per item.

The output is polarity-inverted against the input (the model's, as in 1.x): its correlation with the input is
about -0.98.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model); `handle` answers one
`audio@5.0` wire form per item, in the input's rate, length and clock, or one typed fault. An item longer than its
segment is enhanced in segments, each alone, and joined. The segment is `segment_s` seconds, or the longest whose
modelled memory fits `memory_budget_gb` (the default budget when neither is given), and at most the model's own
limit. The enhanced peak is at most the input's, and an input whose peak is under `silence_peak` gives silence.
Imports are stdlib, numpy and `senselab_worker`; `torch` and the library load when the model is built.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy
from senselab_worker.fake import injected
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.enhancement.common import audio_like, residual_of
from senselab.audio.tasks.enhancement.data.sepformer_memory import SEPFORMER_MEMORY
from senselab.audio.tasks.pinned_speechbrain import load_pinned
from senselab.item_faults import NOT_REQUESTED, init_model, mono_samples

WORKER_MODULE = "senselab.audio.tasks.enhancement.speechbrain"
MODEL_ID = "speechbrain/sepformer-wham16k-enhancement"
EXPECTED_RATE = 16_000
ENCODER_KERNEL_SAMPLES: Final = 16  # invariant: `kernel_size` of the encoder in the model's hyperparameters
MIN_INPUT_SAMPLES = ENCODER_KERNEL_SAMPLES
MIN_INPUT_NS = MIN_INPUT_SAMPLES * NS_PER_S // EXPECTED_RATE
ENCODER_STRIDE: Final = 8  # invariant: `kernel_stride` of the encoder in the model's hyperparameters
CHUNK_FRAMES: Final = 250  # invariant: `K` of the masknet in the model's hyperparameters
POSITION_LIMIT: Final = 2500  # invariant: `max_len` of SpeechBrain's `PositionalEncoding`, over the inter-chunk axis
BACKEND_PARAMS = ("segment_s", "memory_budget_gb", "silence_peak")
DEFAULT_SILENCE_PEAK = 1e-4
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})


def inter_chunks(samples: int) -> int:
    """Return the length of the inter-chunk sequence the model builds for `samples` samples (dual-path segmentation)."""
    half = CHUNK_FRAMES // 2
    frames = max(1, (samples - ENCODER_KERNEL_SAMPLES) // ENCODER_STRIDE + 1)
    gap = CHUNK_FRAMES - (half + frames % CHUNK_FRAMES) % CHUNK_FRAMES
    return 2 * ((frames + gap + half) // CHUNK_FRAMES)


def _largest(high: int, fits: Callable[[int], bool]) -> int:
    """Return the largest `n` in `[0, high]` for which `fits(n)` holds; `fits` is true up to a point, false after."""
    low = 0
    while low < high:
        mid = (low + high + 1) // 2
        if fits(mid):
            low = mid
        else:
            high = mid - 1
    return low


MAX_SEGMENT_SAMPLES: Final = _largest(
    POSITION_LIMIT * CHUNK_FRAMES * ENCODER_STRIDE,
    lambda n: inter_chunks(n + MIN_INPUT_SAMPLES - 1) <= POSITION_LIMIT,
)


def fit_envelope(points: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """Return `(a, b)` of `a s + b s^2`, the upper envelope of `(seconds, peak GB)` `points` of least relative slack.

    Relative slack is the sum over `points` of (model - peak) / peak, so each length weighs the same.

    The optimum of this linear program over `a, b >= 0` is where two bounds meet, or one meets an axis.

    Raises:
        ValueError: when `points` is empty or holds a length or peak that is no finite number above 0.
    """
    if not points or not all(math.isfinite(x) and x > 0 for point in points for x in point):
        raise ValueError("peaks are (seconds, GB) pairs of finite numbers above 0, at least one")
    weights = (sum(s / y for s, y in points), sum(s * s / y for s, y in points))
    candidates = [(y / s, 0.0) for s, y in points] + [(0.0, y / (s * s)) for s, y in points]
    for i, (s1, y1) in enumerate(points):
        for s2, y2 in points[i + 1 :]:
            determinant = s1 * s2 * s2 - s2 * s1 * s1
            if determinant:
                candidates.append(((y1 * s2 * s2 - y2 * s1 * s1) / determinant, (s1 * y2 - s2 * y1) / determinant))
    feasible = [
        (a, b)
        for a, b in candidates
        if a >= 0 and b >= 0 and all(a * s + b * s * s >= y * (1 - 1e-12) for s, y in points)
    ]
    return min(feasible, key=lambda ab: ab[0] * weights[0] + ab[1] * weights[1])


MEMORY_GB_PER_SECOND, MEMORY_GB_PER_SECOND_SQUARED = fit_envelope(
    [(row["seconds"], row["peak_gb"]) for row in SEPFORMER_MEMORY["peaks"]]
)
DEFAULT_MEMORY_BUDGET_GB = SEPFORMER_MEMORY["default_budget_gb"]


def segment_memory_gb(seconds: float) -> float:
    """Return the modelled peak memory in GB, above the loaded model, of one forward pass over `seconds` of audio."""
    return MEMORY_GB_PER_SECOND * seconds + MEMORY_GB_PER_SECOND_SQUARED * seconds**2


def check_segment_s(value: object) -> float:
    """Return `value`, a segment length in seconds between the model's minimum input and its longest segment.

    Raises:
        ValueError: when `value` is no finite number, or its segment is outside `MIN_INPUT_SAMPLES` to
            `MAX_SEGMENT_SAMPLES`.
    """
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"segment_s is a finite number of seconds, got {value!r}")
    if round(value * EXPECTED_RATE) < MIN_INPUT_SAMPLES:
        raise ValueError(f"segment_s {value} s is under the {MIN_INPUT_SAMPLES} samples the model takes")
    if round(value * EXPECTED_RATE) > MAX_SEGMENT_SAMPLES:
        raise ValueError(f"segment_s {value} s is over the {MAX_SEGMENT_SAMPLES} samples the model's positions reach")
    return float(value)


def check_memory_budget_gb(value: object) -> float:
    """Return `value`, a memory budget in GB.

    Raises:
        ValueError: when `value` is no finite number above 0.
    """
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"memory_budget_gb is a finite number of gigabytes above 0, got {value!r}")
    return float(value)


def budget_segment_samples(memory_budget_gb: float) -> int:
    """Return the largest segment, in samples, whose modelled memory fits `memory_budget_gb`, at most the limit.

    Raises:
        ValueError: when `memory_budget_gb` is invalid or fits no segment of `MIN_INPUT_SAMPLES`.
    """
    budget = check_memory_budget_gb(memory_budget_gb)
    n = _largest(MAX_SEGMENT_SAMPLES, lambda n: segment_memory_gb(n / EXPECTED_RATE) <= budget)
    if n < MIN_INPUT_SAMPLES:
        raise ValueError(
            f"memory_budget_gb {budget} fits no segment of the model's minimum {MIN_INPUT_SAMPLES} samples"
        )
    return n


def segment_samples(segment_s: float | None, memory_budget_gb: float | None) -> int:
    """Return the segment length in samples: `segment_s`, else the budget's, else the default budget's.

    Raises:
        ValueError: when both are given, or either is invalid.
    """
    if segment_s is not None and memory_budget_gb is not None:
        raise ValueError("segment_s and memory_budget_gb are both given; give one")
    if segment_s is not None:
        return round(check_segment_s(segment_s) * EXPECTED_RATE)
    return budget_segment_samples(DEFAULT_MEMORY_BUDGET_GB if memory_budget_gb is None else memory_budget_gb)


def check_silence_peak(value: object) -> float:
    """Return `value`, a peak amplitude under which input is silence.

    Raises:
        ValueError: when `value` is no finite number, or is negative.
    """
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"silence_peak is a finite amplitude of at least 0, got {value!r}")
    return float(value)


def segment_bounds(frames: int, segment: int) -> list[tuple[int, int]]:
    """Return the `[start, end)` of each segment of `frames` samples: whole segments, then the rest.

    A rest shorter than `MIN_INPUT_SAMPLES` is part of the segment before it.
    """
    bounds = [(start, min(start + segment, frames)) for start in range(0, frames, segment)]
    if len(bounds) > 1 and bounds[-1][1] - bounds[-1][0] < MIN_INPUT_SAMPLES:
        bounds[-2:] = [(bounds[-2][0], frames)]
    return bounds


def match_peak(enhanced: numpy.ndarray, input_peak: float, silence_peak: float) -> numpy.ndarray:
    """Return `enhanced` limited to `input_peak`: silence under `silence_peak`, never louder than it was given.

    An output of zero peak is returned as it is.
    """
    if input_peak < silence_peak:
        return numpy.zeros_like(enhanced)
    output_peak = float(numpy.abs(enhanced).max())
    if output_peak > 0:
        return enhanced * numpy.float32(min(input_peak / output_peak, 1.0))
    return enhanced


class StubModel:
    """The fake stack's model: each segment reversed and scaled by `gain`, so a segment's samples decide its output."""

    def __init__(self, gain: float = 2.0) -> None:
        """Scale by `-gain`."""
        self.gain = gain

    def separate(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return `samples` reversed in time and scaled by `-gain`, as float32."""
        return (-self.gain * samples[::-1]).astype(numpy.float32)


def check_geometry(separator: Any) -> None:  # noqa: ANN401 - a SpeechBrain separator
    """Check that `separator` has the encoder and masknet geometry the segment limit is derived for.

    Raises:
        ValueError: when the encoder's kernel or stride or the masknet's chunk length differs.
    """
    found = (
        int(separator.mods.encoder.conv1d.kernel_size[0]),
        int(separator.mods.encoder.conv1d.stride[0]),
        int(separator.mods.masknet.K),
    )
    expected = (ENCODER_KERNEL_SAMPLES, ENCODER_STRIDE, CHUNK_FRAMES)
    if found != expected:
        raise ValueError(
            f"the model's geometry (kernel, stride, chunk) is {found}, not {expected}, which the limit uses"
        )


def check_sources(separator: Any) -> None:  # noqa: ANN401 - a SpeechBrain separator
    """Check that `separator` has one source: an enhancement model, not a separation model.

    Raises:
        ValueError: when the model separates more than one source.
    """
    sources = int(separator.hparams.num_spks)
    if sources != 1:
        raise ValueError(f"the model separates {sources} sources; audio.enhance takes an enhancement model of one")


class Separator:
    """The SpeechBrain SepFormer, loaded from the pinned commit of the model onto one device."""

    def __init__(self, model: Mapping[str, Any], device: str, dtype: str) -> None:
        """Build the separator from the snapshot at the model's commit.

        Raises:
            RuntimeError: when a checkpoint path of the model lies outside the snapshot.
            ValueError: when the model has more than one source or another geometry.
        """
        self.device = device
        self.separator, self._scratch = load_pinned(
            "speechbrain.inference.separation", "SepformerSeparation", model, device, dtype
        )
        check_sources(self.separator)
        check_geometry(self.separator)

    def separate(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return the model's one source of `samples` as float32, one forward pass.

        Raises:
            ValueError: when the output is not one source.
        """
        import torch  # noqa: PLC0415 - loads when the separator is built

        with torch.inference_mode():
            sources = self.separator.separate_batch(torch.from_numpy(samples[None, :]).to(self.device))
        if sources.ndim != 3 or sources.shape[-1] != 1:  # noqa: PLR2004 - (batch, samples, sources) with one source
            raise ValueError(f"the model returned an output of shape {tuple(sources.shape)}, not (1, samples, 1)")
        return numpy.asarray(sources[0, :, 0].detach().cpu().numpy(), dtype=numpy.float32)


@dataclass(frozen=True)
class State:
    """A loaded backend: the model, a stub or a separator."""

    model: Any  # noqa: ANN401 - a StubModel or a Separator


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model` (`{"source": "hf", "id", "identity"}`, `identity` a 40-hex commit), `device` and `dtype`, or
    `"stub": True`; it may hold `array_dir`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, "sepformer")
    return State(StubModel() if model is None else Separator(model, str(init.get("device", "cpu")), str(init["dtype"])))


def enhance(model: Any, samples: numpy.ndarray, segment: int, silence_peak: float) -> numpy.ndarray:  # noqa: ANN401
    """Return `samples` enhanced by `model` in segments of `segment` samples, joined, and limited by `match_peak`.

    Raises:
        ValueError: when the model returns another number of samples than a segment holds.
    """
    enhanced = numpy.empty_like(samples)
    for start, end in segment_bounds(samples.size, segment):
        out = model.separate(samples[start:end])
        if out.size != end - start:
            raise ValueError(f"the model returned {out.size} samples for a segment of {end - start}")
        enhanced[start:end] = out
    return match_peak(enhanced, float(numpy.abs(samples).max()), silence_peak)


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"enhanced": ..., "residual": ...}}` per item, or its typed fault.

    `params` holds `with_residual` and `backend_params` (`segment_s`, `memory_budget_gb`, `silence_peak`); the host
    sends every one with its default filled. When `with_residual` is false, `residual` is `Absent`
    (`not-requested`); when true, it is the input minus `enhanced`, sample by sample.

    Raises:
        ValueError: on a backend param that is unknown or invalid, or a `with_residual` that is not a bool.
    """
    given = params.get("backend_params", {})
    if set(given) - set(BACKEND_PARAMS):
        raise ValueError(
            f"unknown backend params {sorted(set(given) - set(BACKEND_PARAMS))}; known: {list(BACKEND_PARAMS)}"
        )
    with_residual = params.get("with_residual", False)
    if not isinstance(with_residual, bool):
        raise ValueError(f"with_residual is a bool, got {with_residual!r}")
    segment = segment_samples(given.get("segment_s"), given.get("memory_budget_gb"))
    silence_peak = check_silence_peak(given.get("silence_peak", DEFAULT_SILENCE_PEAK))
    faults = injected(params)
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            samples, _ = mono_samples(item, faults, EXPECTED_RATE, "sepformer", MIN_INPUT_NS)
            enhanced = enhance(state.model, samples, segment, silence_peak)
            wire = item["inputs"]["audio"]
            outputs: dict[str, Any] = {
                "enhanced": audio_like(wire, enhanced[None, :]),
                "residual": (
                    audio_like(wire, residual_of(samples, enhanced)[None, :]) if with_residual else NOT_REQUESTED
                ),
            }
            results.append({"outputs": outputs})
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results
