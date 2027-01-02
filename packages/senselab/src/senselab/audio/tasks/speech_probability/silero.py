"""Worker of backend `silero` of `audio.speech_probability`: Silero VAD, one probability per chunk.

`load` takes the pinned model file in `init["model"]` (or `"stub": True` for the stub model); `handle` answers one
`regular-recording@1.0` wire form per item, one channel `speech_probability` in unit `1`, on the input's clock, at
the model's step, or one typed fault, or `absent@1.0` of cause `too-short` for a recording shorter than one chunk.
Chunks partition the recording in order; a final chunk shorter than one chunk is zero-padded to one chunk and gives
one value. Each chunk is run with the last `CONTEXT_SAMPLES` of the chunk before it in front, and with the state the
model gave there; both are zeros at the start of each recording. This is what `OnnxWrapper` of silero-vad does.
Imports are stdlib, numpy and `senselab_worker`; `onnxruntime` loads when the model is built.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import numpy
from senselab_worker.fake import injected
from senselab_worker.precision import check_precision

from senselab.item_faults import absent, mono_check, per_item, wire_audio
from senselab.url_files import staged
from senselab.url_weights import url_weights

WORKER_MODULE = "senselab.audio.tasks.speech_probability.silero"
EXPECTED_RATE = 16_000
CHUNK_SAMPLES = 512
"""The samples the model takes at 16 kHz, also the step between chunks."""
CONTEXT_SAMPLES = 64
"""The samples of the previous chunk that go in front of each chunk."""
STATE_SHAPE = (2, 1, 128)
CHANNEL_NAME = "speech_probability"
CHANNEL_TYPE = "voice"
CHANNEL_UNITS = "1"
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})


class Model(Protocol):
    """A stateful chunk model: one probability per chunk, with a state carried from chunk to chunk."""

    @property
    def chunk_samples(self) -> int:
        """The samples in one chunk, also the step between chunks."""
        ...

    def reset(self) -> None:
        """Clear the state carried from the previous recording."""
        ...

    def step(self, chunk: numpy.ndarray) -> float:
        """Return the probability of speech in `chunk`, of `chunk_samples` float32 samples, advancing the state."""
        ...


class StubModel:
    """The fake stack's model: a probability from the chunk's mean and the chunk's place in the recording."""

    chunk_samples = CHUNK_SAMPLES

    def __init__(self) -> None:
        """Start with no chunk seen."""
        self._seen = 0

    def reset(self) -> None:
        """Forget how many chunks the previous recording had."""
        self._seen = 0

    def step(self, chunk: numpy.ndarray) -> float:
        """Return a probability in `[0, 1]` from the chunk mean and its place in the recording."""
        value = 0.5 + 0.4 * float(chunk.mean()) + 0.01 * self._seen
        self._seen += 1
        return float(min(1.0, max(0.0, value)))


class Onnx:
    """Silero VAD from its pinned ONNX file, run by ONNX Runtime on one CPU thread."""

    chunk_samples = CHUNK_SAMPLES

    def __init__(self, model: Mapping[str, Any], dtype: str) -> None:
        """Fetch the file `model["id"]` of sha256 `model["identity"]` and build its session.

        Raises:
            ValueError: the URL serves another content.
            PrecisionMismatch: the session does not take and give `dtype`.
        """
        import onnxruntime  # noqa: PLC0415 - loads when the model is built

        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = options.intra_op_num_threads = 1
        path = staged(str(model["id"]), str(model["identity"]))
        self._session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        tensors = [one for one in (*self._session.get_inputs(), *self._session.get_outputs()) if one.name != "sr"]
        kinds = {"tensor(float)": "float32"}
        check_precision((kinds.get(one.type, one.type) for one in tensors), dtype, str(model["id"]))
        self.reset()

    def reset(self) -> None:
        """Set the context and the state to zeros."""
        self._context = numpy.zeros(CONTEXT_SAMPLES, dtype=numpy.float32)
        self._state = numpy.zeros(STATE_SHAPE, dtype=numpy.float32)

    def step(self, chunk: numpy.ndarray) -> float:
        """Run one chunk behind its context, carrying the state, and return the probability of speech."""
        heard = numpy.concatenate([self._context, numpy.asarray(chunk, dtype=numpy.float32)])
        feeds = {"input": heard[None, :], "state": self._state, "sr": numpy.array(EXPECTED_RATE, dtype=numpy.int64)}
        probability, self._state = self._session.run(None, feeds)
        self._context = heard[-CONTEXT_SAMPLES:]
        return float(numpy.asarray(probability).item())


@dataclass(frozen=True)
class State:
    """A loaded backend: the model, a stub or an ONNX session."""

    model: Model


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model`, a file at a URL pinned by its sha256, and `dtype`, or `"stub": True` for the stub model; it
    may hold `array_dir` and `device`.

    Raises:
        ValueError: on an unknown key, a model that is not a URL pinned by its sha256, one without its `dtype`, or
            both `stub` and `model`.
        PrecisionMismatch: as `check_precision`.
    """
    if unknown := sorted(init.keys() - _INIT_KEYS):
        raise ValueError(f"silero init takes only {sorted(_INIT_KEYS)}, got {unknown}")
    if init.get("stub") and init.get("model") is None:
        return State(StubModel())
    return State(Onnx(url_weights(init, "silero"), str(init["dtype"])))


def probabilities(model: Model, samples: numpy.ndarray) -> numpy.ndarray:
    """Return one probability per chunk of `samples`, in order, from a fresh state.

    Chunks partition `samples`; a final chunk shorter than `model.chunk_samples` is zero-padded to one chunk and
    gives one value, so the result has `ceil(len(samples) / chunk_samples)` values.

    Raises:
        ValueError: `samples` is shorter than one chunk, or a value is not finite and in `[0, 1]`.
    """
    chunk_samples = model.chunk_samples
    if chunk_samples < 1 or samples.size < chunk_samples:
        raise ValueError(f"the recording has {samples.size} samples, under one chunk of {chunk_samples}")
    model.reset()
    values = []
    for start in range(0, samples.size, chunk_samples):
        chunk = samples[start : start + chunk_samples]
        if chunk.size < chunk_samples:
            chunk = numpy.pad(chunk, (0, chunk_samples - chunk.size))
        value = model.step(numpy.asarray(chunk, dtype=numpy.float32))
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"the model returned a probability {value!r}, not finite and in [0, 1]")
        values.append(value)
    return numpy.array(values, dtype=numpy.float64)


def series_wire(values: numpy.ndarray, chunk_samples: int, anchor: Mapping[str, Any]) -> dict[str, Any]:
    """Return the `regular-recording@1.0` wire form of `values`, one per chunk, on `anchor`'s clock.

    Sample `k` is at `k * chunk_samples` input samples, so the sampling rate is `EXPECTED_RATE / chunk_samples`.
    """
    return {
        "format": "regular-recording@1.0",
        "groups": {
            "series": {
                "channels": [
                    {
                        "name": CHANNEL_NAME,
                        "type": CHANNEL_TYPE,
                        "units": CHANNEL_UNITS,
                        "placement": None,
                        "reference": None,
                    }
                ],
                "sampling_rate": EXPECTED_RATE / chunk_samples,
                "data": numpy.asarray(values, dtype=numpy.float32)[None, :],
                "source": None,
                "source_stamp": None,
                "decoded": None,
            }
        },
        "anchor": dict(anchor),
    }


def _probability_of(model: Model, audio: Mapping[str, Any]) -> dict[str, Any]:
    """Return the `{"probability": ...}` outputs of the recording `audio`, an `audio@5.0` wire form."""
    samples, _clock_id = mono_check(*wire_audio(audio), EXPECTED_RATE, "silero")
    if samples.size < model.chunk_samples:
        return {"probability": absent("too-short")}
    return {"probability": series_wire(probabilities(model, samples), model.chunk_samples, audio["anchor"])}


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"probability": <regular-recording@1.0 wire form>}}` per item, or its typed fault.

    Raises:
        ValueError: on a backend param; this backend takes none.
    """
    if given := params.get("backend_params"):
        raise ValueError(f"silero takes no backend params, got {sorted(given)}")
    return per_item(items, injected(params), lambda item: _probability_of(state.model, item["inputs"]["audio"]))
