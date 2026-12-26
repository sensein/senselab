"""Worker of backend `brouhaha` of `audio.scene_quality`: Brouhaha's voice activity, SNR and C50 of each frame.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model); `handle` answers one
`intervals@3.0` wire form per item, a row per model frame and the columns `vad`, `snr` and `c50`, or one typed fault.
A row is the model's frame step, centred on the middle of the frame's receptive field and clamped to the audio.
Imports are stdlib, numpy and
`senselab_worker`; `torch`, `pyannote.audio` and `brouhaha` load when the model is built. The model is gated: the
token is `HF_TOKEN`.
"""

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy
from senselab_worker.fake import FakeFaults, injected
from senselab_worker.precision import check_module
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.classify.common import scores_wire
from senselab.item_faults import init_model, mono_samples

WORKER_MODULE = "senselab.audio.tasks.scene_quality.brouhaha"
MODEL_ID = "pyannote/brouhaha"
CHECKPOINT = "pytorch_model.bin"
EXPECTED_RATE = 16_000
SAMPLE_NS = NS_PER_S // EXPECTED_RATE
FRAME_STEP_SAMPLES = 270
"""The model's frame step in samples, the strides of its SincNet front end: 10 * 3 * 3 * 3."""
RECEPTIVE_FIELD_SAMPLES = 991
"""The audio one frame reads, from the SincNet kernels and strides: the fewest samples the model takes."""
MIN_INPUT_NS = RECEPTIVE_FIELD_SAMPLES * SAMPLE_NS
COLUMNS = ("vad", "snr", "c50")
UNITS = ("1", "dB", "dB")
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})


class StubModel:
    """The fake stack's model: a frame count and values derived from the samples."""

    step_samples = FRAME_STEP_SAMPLES

    @staticmethod
    def frame_count(samples: int) -> int:
        """Return the stub's frames for `samples` samples: one per step started."""
        return -(-samples // FRAME_STEP_SAMPLES)

    def frames(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return `(frame_count, 3)` probabilities and dB values seeded by the digest of `samples`."""
        seed = int.from_bytes(hashlib.sha256(samples.tobytes()).digest()[:8], "big")
        rng = numpy.random.default_rng(seed)
        count = self.frame_count(samples.size)
        return numpy.column_stack([rng.random(count), 40 * rng.random(count) - 10, 20 * rng.random(count) - 5])


def whole_samples(seconds: float, what: str) -> int:
    """Return `seconds` as a whole number of samples at `EXPECTED_RATE`; `what` names it in the error.

    Raises:
        ValueError: when `seconds` is no whole number of samples.
    """
    samples = seconds * EXPECTED_RATE
    if seconds <= 0 or not math.isclose(samples, round(samples)):
        raise ValueError(f"the model's {what} of {seconds} s is no whole number of samples at {EXPECTED_RATE} Hz")
    return round(samples)


class Detector:
    """Brouhaha at the pinned commit of its checkpoint, sliding its trained window over an audio, on one device."""

    def __init__(self, model: Mapping[str, Any], device: str, dtype: str) -> None:
        """Download the checkpoint at the commit `model["identity"]` and build the sliding inference on `device`.

        Raises:
            ValueError: when the model's frame step is no whole number of samples, or its receptive field is not
                `RECEPTIVE_FIELD_SAMPLES`.
        """
        import torch  # noqa: PLC0415 - loads when the model is built
        from brouhaha.inference import BrouhahaInference  # noqa: PLC0415 - as above
        from huggingface_hub import hf_hub_download  # noqa: PLC0415 - as above
        from pyannote.audio import Model  # noqa: PLC0415 - as above

        checkpoint = hf_hub_download(str(model["id"]), CHECKPOINT, revision=str(model["identity"]))
        network = Model.from_pretrained(checkpoint)
        check_module(network, dtype, str(model["id"]))
        field = network.receptive_field
        self.step_samples = whole_samples(float(field.step), "frame step")
        if whole_samples(float(field.duration), "receptive field") != RECEPTIVE_FIELD_SAMPLES:
            raise ValueError(f"the model's receptive field is not the {RECEPTIVE_FIELD_SAMPLES} samples it declares")
        self.inference = BrouhahaInference(network, device=torch.device(device))

    def frames(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return the model's `(frames, 3)` float64 `vad`, `snr` and `c50` of `samples`."""
        import torch  # noqa: PLC0415 - loads when the model is built

        out = self.inference({"waveform": torch.from_numpy(samples[None, :]), "sample_rate": EXPECTED_RATE})
        return numpy.asarray(out.data, dtype=numpy.float64)


@dataclass(frozen=True)
class State:
    """A loaded backend: the model, a stub or a detector."""

    model: Any  # noqa: ANN401 - a StubModel or a Detector


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model` (`{"source": "hf", "id", "identity"}`, `identity` a 40-hex commit), `device` and `dtype`, or
    `"stub": True`; it may hold `array_dir`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, "brouhaha")
    return State(StubModel() if model is None else Detector(model, str(init.get("device", "cpu")), str(init["dtype"])))


def intervals(values: numpy.ndarray, step_samples: int, samples: int, clock_id: str) -> dict[str, Any]:
    """Return the `intervals@3.0` wire form of `values` `(frames, 3)`: one step-wide cell per frame, centred on it.

    Frame `k` reads `[k * step, k * step + RECEPTIVE_FIELD_SAMPLES)`; its row is the `step_samples` cell centred on
    the middle of that window, clamped to `[0, samples)`. The audio has `ceil(samples / step_samples)` frames. The
    model may return one more, which reads only padding, and it is dropped.

    Raises:
        ValueError: when `values` is not `(frames, 3)` with a frame, has fewer frames than the audio has or more than
            one extra, or holds a kept value that is not finite.
    """
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] != len(COLUMNS):  # noqa: PLR2004 - 2-D (frames, columns)
        raise ValueError(f"the model returned frames of shape {values.shape}, not (frames, {len(COLUMNS)})")
    cells = -(-samples // step_samples)
    if not cells <= values.shape[0] <= cells + 1:
        raise ValueError(f"the model returned {values.shape[0]} frames for {cells} step cells; it may return one more")
    values = values[:cells]
    if not numpy.isfinite(values).all():
        raise ValueError("the model returned a frame value that is not finite")
    centres = 2 * numpy.arange(cells, dtype=numpy.int64) * step_samples + RECEPTIVE_FIELD_SAMPLES
    duration_ns = samples * SAMPLE_NS
    starts = numpy.clip((centres - step_samples) * (SAMPLE_NS // 2), 0, duration_ns)
    ends = numpy.clip((centres + step_samples) * (SAMPLE_NS // 2), 0, duration_ns)
    return scores_wire(starts.tolist(), ends.tolist(), values, COLUMNS, clock_id, step_samples * SAMPLE_NS, UNITS)


def _frames_of(state: State, item: dict[str, Any], faults: FakeFaults) -> dict[str, Any]:
    """Return the `{"outputs": {"frames": <intervals@3.0 wire form>}}` of `item`, or its typed fault."""
    try:
        samples, clock_id = mono_samples(item, faults, EXPECTED_RATE, "brouhaha", MIN_INPUT_NS)
        frames = intervals(state.model.frames(samples), state.model.step_samples, samples.size, clock_id)
        return {"outputs": {"frames": frames}}
    except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
        return {"error": exc}


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"frames": <intervals@3.0 wire form>}}` per item, or its typed fault.

    Raises:
        ValueError: on a backend param; this backend takes none.
    """
    if params.get("backend_params"):
        raise ValueError(f"unknown backend params {sorted(params['backend_params'])}; known: []")
    faults = injected(params)
    return [_frames_of(state, item, faults) for item in items]
