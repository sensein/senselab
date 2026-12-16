"""Worker of backend `sepformer` of `audio.enhance`: a SpeechBrain SepFormer enhancement model, one audio per item.

The output is polarity-inverted against the input (the model's, as in 1.x): its correlation with the input is
about -0.98.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model); `handle` answers one
`audio@3.0` wire form per item, in the input's rate, length and clock, or one typed fault. An item longer than
`segment_s` is enhanced in segments, each alone, and joined. The enhanced peak is at most the input's, and an input
whose peak is under `silence_peak` gives silence. Imports are stdlib, numpy and `senselab_worker`; `torch` and the
library load when the model is built.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy
from senselab_worker.fake import injected
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.pinned_speechbrain import load_pinned
from senselab.item_faults import init_model, mono_samples

WORKER_MODULE = "senselab.audio.tasks.enhancement.speechbrain"
MODEL_ID = "speechbrain/sepformer-wham16k-enhancement"
EXPECTED_RATE = 16_000
ENCODER_KERNEL_SAMPLES: Final = 16  # invariant: `kernel_size` of the encoder in the model's hyperparameters
MIN_INPUT_SAMPLES = ENCODER_KERNEL_SAMPLES
MIN_INPUT_NS = MIN_INPUT_SAMPLES * NS_PER_S // EXPECTED_RATE
BACKEND_PARAMS = ("segment_s", "silence_peak")
DEFAULT_SEGMENT_SECONDS = 10.0
DEFAULT_SILENCE_PEAK = 1e-4
_INIT_KEYS = frozenset({"stub", "model", "device", "array_dir"})


def audio_like(wire: Mapping[str, Any], samples: numpy.ndarray) -> dict[str, Any]:
    """Return the `audio@3.0` wire form of `samples` `(channels, n)`, in the channels, rate and clock of `wire`."""
    group = wire["groups"]["audio"]
    data = numpy.asarray(samples, dtype=numpy.float32)
    held = {"channels": group["channels"], "sampling_rate": group["sampling_rate"], "data": data}
    return {"format": "audio@3.0", "groups": {"audio": held}, "anchor": wire["anchor"]}


def check_segment_s(value: object) -> float:
    """Return `value`, a segment length in seconds that holds at least the model's minimum input.

    Raises:
        ValueError: when `value` is no finite number, or its segment is shorter than `MIN_INPUT_SAMPLES`.
    """
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"segment_s is a finite number of seconds, got {value!r}")
    if round(value * EXPECTED_RATE) < MIN_INPUT_SAMPLES:
        raise ValueError(f"segment_s {value} s is under the {MIN_INPUT_SAMPLES} samples the model takes")
    return float(value)


def check_silence_peak(value: object) -> float:
    """Return `value`, a peak amplitude under which input is silence.

    Raises:
        ValueError: when `value` is no finite number, or is negative.
    """
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"silence_peak is a finite amplitude of at least 0, got {value!r}")
    return float(value)


def segment_bounds(frames: int, segment_samples: int) -> list[tuple[int, int]]:
    """Return the `[start, end)` of each segment of `frames` samples: whole segments, then the rest.

    A rest shorter than `MIN_INPUT_SAMPLES` is part of the segment before it.
    """
    bounds = [(start, min(start + segment_samples, frames)) for start in range(0, frames, segment_samples)]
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

    def __init__(self, model: Mapping[str, Any], device: str) -> None:
        """Build the separator from the snapshot at the model's commit.

        Raises:
            RuntimeError: when a checkpoint path of the model lies outside the snapshot.
            ValueError: when the model has more than one source.
        """
        self.device = device
        self.separator, self._scratch = load_pinned(
            "speechbrain.inference.separation", "SepformerSeparation", model, device
        )
        check_sources(self.separator)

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

    `init` holds `model` (`{"source": "hf", "id", "identity"}`, `identity` a 40-hex commit) and `device`, or
    `"stub": True`; it may hold `array_dir`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, "sepformer")
    return State(StubModel() if model is None else Separator(model, str(init.get("device", "cpu"))))


def enhance(model: Any, samples: numpy.ndarray, segment_s: float, silence_peak: float) -> numpy.ndarray:  # noqa: ANN401
    """Return `samples` enhanced by `model` segment by segment, joined, and limited by `match_peak`.

    Raises:
        ValueError: when the model returns another number of samples than a segment holds.
    """
    enhanced = numpy.empty_like(samples)
    for start, end in segment_bounds(samples.size, max(1, round(segment_s * EXPECTED_RATE))):
        out = model.separate(samples[start:end])
        if out.size != end - start:
            raise ValueError(f"the model returned {out.size} samples for a segment of {end - start}")
        enhanced[start:end] = out
    return match_peak(enhanced, float(numpy.abs(samples).max()), silence_peak)


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"enhanced": <audio@3.0 wire form>}}` per item, or its typed fault.

    `params` holds `backend_params` (`segment_s`, `silence_peak`); the host sends every one with its default filled.

    Raises:
        ValueError: on a backend param that is unknown or invalid.
    """
    given = params.get("backend_params", {})
    if set(given) - set(BACKEND_PARAMS):
        raise ValueError(
            f"unknown backend params {sorted(set(given) - set(BACKEND_PARAMS))}; known: {list(BACKEND_PARAMS)}"
        )
    segment_s = check_segment_s(given.get("segment_s", DEFAULT_SEGMENT_SECONDS))
    silence_peak = check_silence_peak(given.get("silence_peak", DEFAULT_SILENCE_PEAK))
    faults = injected(params)
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            samples, _ = mono_samples(item, faults, EXPECTED_RATE, "sepformer", MIN_INPUT_NS)
            enhanced = enhance(state.model, samples, segment_s, silence_peak)
            results.append({"outputs": {"enhanced": audio_like(item["inputs"]["audio"], enhanced[None, :])}})
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results
