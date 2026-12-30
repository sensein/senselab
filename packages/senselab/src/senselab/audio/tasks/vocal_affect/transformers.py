"""Worker of backend `transformers` of `audio.vocal_affect`: valence, arousal, and dominance of each window.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model); `handle` answers one
`intervals@3.0` wire form per item, or one typed fault. Each window is scored alone, without padding. No code of the
model's repository runs. `torch` and `transformers` load when the model is built.
"""

import json
from collections.abc import Mapping
from fractions import Fraction
from typing import Any, Final

import numpy
from senselab_core.kernel.declare import BackendParams
from senselab_worker.fake import injected, without_fault
from senselab_worker.precision import check_module
from senselab_worker.units import NS_PER_S, frame_at

from senselab.audio.tasks.classify.common import scores_wire
from senselab.audio.tasks.classify.transformers import (
    EXPECTED_RATE,
    FRAME_SAMPLES,
    MIN_INPUT_NS,
    catalogued_max_samples,
    refuse_long,
    windows_of_item,
)
from senselab.audio.tasks.classify.transformers import StubModel as StubScores
from senselab.audio.tasks.item_audio import mono_item_samples
from senselab.audio.tasks.vocal_affect.api import VocalAffectParams
from senselab.item_faults import per_item
from senselab.label_names import check_names
from senselab.signal.tasks import series
from senselab.signal.tasks.crop import check_inside
from senselab.transformers_classifier import State, load_classifier, parameter_bytes

__all__ = ["State", "handle", "load", "state_bytes"]

WORKER_MODULE = "senselab.audio.tasks.vocal_affect.transformers"
MODEL_ID = "3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes"
CONFIG_FILE: Final = "config.json"
WEIGHTS_FILE: Final = "model.safetensors"
VALUE_NAMES = ("valence", "arousal", "dominance")
"""The columns, `valence` and `arousal` as `video.facial_affect` names them."""
STD_FLOOR: Final = 1e-6  # invariant: added to the standard deviation by the model card's code


class StubModel(StubScores):
    """The fake stack's model: numbers derived from the window's samples."""

    names = ("arousal", "dominance", "valence")

    def predict(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return a number per name, seeded by the digest of `samples`."""
        return self.logits(samples)[: len(self.names)]


class Checkpoint:
    """The network with what its checkpoint's `config.json` says of its input and outputs, on one device."""

    def __init__(  # noqa: PLR0913 - the network, its config, the device and the longest window
        self,
        network: Any,  # noqa: ANN401 - a torch module
        config: Mapping[str, Any],
        device: str,
        max_samples: int | None,
    ) -> None:
        """Put `network` on `device` in eval mode, and keep the input's mean and std and the outputs' names.

        Raises:
            ValueError: the config's sampling rate is not `EXPECTED_RATE`, or two outputs share a name.
        """
        if int(config["sampling_rate"]) != EXPECTED_RATE:
            raise ValueError(f"the model takes {config['sampling_rate']} Hz, not {EXPECTED_RATE} Hz")
        id2label = config["id2label"]
        self.names = check_names([id2label[i] for i in sorted(id2label, key=int)], "the model")
        self.mean, self.std = float(config["mean"]), float(config["std"])
        self.model = network.to(device).eval()
        self.device = device
        self.max_samples = max_samples

    @classmethod
    def pinned(cls, model: Mapping[str, Any], device: str, dtype: str) -> "Checkpoint":
        """Return the hub model `model` (`id`, `identity` a 40-hex commit) in `dtype` on `device`.

        Raises:
            RuntimeError: the weights are not exactly the network's (`load_weights`).
            ValueError: as `__init__`, or a weight is not in `dtype`.
        """
        import huggingface_hub  # noqa: PLC0415 - loads when the model is built
        import torch  # noqa: PLC0415 - as above

        from senselab.audio.tasks.vocal_affect.network import Regressor, load_weights  # noqa: PLC0415 - as above

        name, commit = str(model["id"]), str(model["identity"])
        with open(huggingface_hub.hf_hub_download(name, CONFIG_FILE, revision=commit), encoding="utf-8") as file:
            config = json.load(file)
        weights = huggingface_hub.hf_hub_download(name, WEIGHTS_FILE, revision=commit)
        network = load_weights(Regressor(config), weights).to(getattr(torch, dtype))
        check_module(network, dtype, name)
        return cls(network, config, device, catalogued_max_samples(name, commit))

    def predict(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return the float32 outputs, in the order of `names`, for one window of `samples`."""
        import torch  # noqa: PLC0415 - loads when the model is built

        normalized = (samples - self.mean) / (self.std + STD_FLOOR)
        with torch.inference_mode():
            out = self.model(torch.from_numpy(normalized.astype(numpy.float32)).unsqueeze(0).to(self.device))
        return out[0].float().cpu().numpy()  # type: ignore[no-any-return]


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`, as `load_classifier`."""
    return load_classifier(init, StubModel, Checkpoint.pinned)


def state_bytes(state: State) -> int:
    """Return the bytes `state` holds, as `parameter_bytes`."""
    return parameter_bytes(state)


def _windows(samples: int, task: VocalAffectParams, spans: Any, max_samples: int | None) -> list[tuple[int, int, int]]:  # noqa: ANN401
    """Return `(start_ns, end_ns, span)` of each window over `samples` samples, or over each of `spans` of them.

    A span without samples is one row of its own edges.

    Raises:
        ContentFault: a span is not inside the audio.
    """
    if spans is None:
        starts, ends = windows_of_item(samples, task, max_samples)
        return [(start, end, 0) for start, end in zip(starts, ends, strict=True)]
    duration_ns = Fraction(samples * NS_PER_S, EXPECTED_RATE)
    found: list[tuple[int, int, int]] = []
    for i, (low, high) in enumerate(zip(spans.start_ns.tolist(), spans.end_ns.tolist(), strict=True)):
        check_inside(i, low, high, duration_ns)
        first, stop = frame_at(low, EXPECTED_RATE), frame_at(high, EXPECTED_RATE)
        if stop <= first:
            found.append((low, high, i))
            continue
        offset = series.ns_at(first, EXPECTED_RATE)
        starts, ends = windows_of_item(stop - first, task, max_samples)
        found += [(offset + start, offset + end, i) for start, end in zip(starts, ends, strict=True)]
    return found


def _score(
    model: Any,  # noqa: ANN401 - a StubModel or a Checkpoint
    samples: numpy.ndarray,
    clock_id: str,
    task: VocalAffectParams,
    spans: Any,  # noqa: ANN401 - Intervals or None
) -> dict[str, Any]:
    windows = _windows(samples.size, task, spans, model.max_samples)
    shortest = max(FRAME_SAMPLES, frame_at(series.seconds_ns(task.min_length_s), EXPECTED_RATE))
    order = [model.names.index(name) for name in VALUE_NAMES]
    values = numpy.full((len(windows), len(VALUE_NAMES)), numpy.nan)
    for row, (start, end, _) in enumerate(windows):
        window = samples[frame_at(start, EXPECTED_RATE) : frame_at(end, EXPECTED_RATE)]
        if window.size < shortest or window.max() == window.min():
            continue
        refuse_long(window.size, model.max_samples)
        values[row] = model.predict(window)[order]
    labels = None if spans is None else spans.label[numpy.array([i for _, _, i in windows], dtype=numpy.int64)]
    starts, ends = [w[0] for w in windows], [w[1] for w in windows]
    step_ns = series.step_ns(EXPECTED_RATE)
    return scores_wire(starts, ends, values, VALUE_NAMES, clock_id, step_ns, labels=labels)


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"affect": <intervals@3.0 wire form>}}` per item, or its typed fault.

    `params` holds the task's `win_length_s`, `hop_length_s`, and `min_length_s`; the backend takes none of its own.

    Raises:
        ValueError: on an unknown or invalid param.
    """
    task = VocalAffectParams.model_validate({k: v for k, v in without_fault(params).items() if k != "backend_params"})
    BackendParams.model_validate(params.get("backend_params", {}))
    faults = injected(params)

    def outputs(item: dict[str, Any]) -> dict[str, Any]:
        samples, clock_id = mono_item_samples(item, faults, EXPECTED_RATE, "transformers", MIN_INPUT_NS)
        given = item["inputs"].get("spans")
        spans = None if given is None else series.series_of(given)
        return {"affect": _score(state.model, samples, clock_id, task, spans)}

    return per_item(items, faults, outputs)
