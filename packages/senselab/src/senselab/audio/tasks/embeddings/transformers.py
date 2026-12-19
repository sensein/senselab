"""Worker of backend `transformers` of `audio.embeddings`: one vector per item from a transformers audio encoder.

The vector is the mean over time of the model's output layer, in float32; `layers="all"` gives every hidden layer and
`pool="none"` every frame, as `layer-embeddings@1.0`. A model with a decoder (Whisper) runs its encoder only, over
consecutive windows of the feature extractor's `n_samples`, joined in time. `load` takes the pinned model in
`init["model"]` (or `"stub": True` for the stub model); `handle` answers one wire form, or one typed fault, per item.
Each item is encoded alone. `torch` and `transformers` load when the encoder is built.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.declare import BackendParams
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.embeddings import memory
from senselab.audio.tasks.embeddings.common import State, StubModel, handle_items
from senselab.float32 import exact_float32
from senselab.item_faults import init_model

WORKER_MODULE = "senselab.audio.tasks.embeddings.transformers"
WAV2VEC2_MODEL = "facebook/wav2vec2-base"
WHISPER_MODEL = "openai/whisper-large-v3"
EXPECTED_RATE = 16_000


class TransformersParams(BackendParams):
    """Backend params of `transformers`: the memory of one worker the length limit is derived from."""

    memory_bytes: int | None = Field(
        default=None,
        gt=0,
        description="Memory of one worker in bytes; None takes the profile's default pass bytes.",
        examples=[68719476736],
    )


_INIT_KEYS = frozenset({"stub", "model", "device", "array_dir"})
CONV_KERNELS = (10, 3, 3, 3, 3, 2, 2)
CONV_STRIDES = (5, 2, 2, 2, 2, 2, 2)


def receptive_field(kernels: Sequence[int], strides: Sequence[int]) -> int:
    """Return the samples one output frame of a convolution stack with `kernels` and `strides` depends on."""
    field, step = 1, 1
    for kernel, stride in zip(kernels, strides, strict=True):
        field += (kernel - 1) * step
        step *= stride
    return field


RECEPTIVE_FIELD = receptive_field(CONV_KERNELS, CONV_STRIDES)
MIN_INPUT_NS = RECEPTIVE_FIELD * NS_PER_S // EXPECTED_RATE


class Encoder:
    """A transformers audio model and its feature extractor on one device, embedding one item at a time.

    `frame_step_samples` is the samples between frames, `output_layer` the index of the last hidden state and
    `costs` the memory cost of a pass by `layers` (`memory.memory_profile`, None for no limit).
    """

    def __init__(  # noqa: PLR0913 - the model, its extractor, the device and the all-layers limit
        self,
        model: Any,  # noqa: ANN401 - a transformers object
        extractor: Any,  # noqa: ANN401 - as above
        device: str,
        costs: Mapping[str, memory.Cost] | None = None,
    ) -> None:
        """Put `model`, or its encoder alone when it has a decoder, on `device` in eval mode.

        Raises:
            ValueError: when the extractor's rate is not `EXPECTED_RATE`, the model has a decoder and the extractor
                names no window length `n_samples`, or the frame step is not a whole number of samples.
        """
        if int(extractor.sampling_rate) != EXPECTED_RATE:
            raise ValueError(f"the feature extractor takes {extractor.sampling_rate} Hz, not {EXPECTED_RATE} Hz")
        self.window: int | None = None
        config = model.config
        if not config.is_encoder_decoder:
            step, remainder = math.prod(config.conv_stride), 0
        else:
            if not hasattr(extractor, "n_samples"):
                raise ValueError("a model with a decoder runs its encoder over windows; the extractor has no n_samples")
            self.window = int(extractor.n_samples)
            step, remainder = divmod(self.window, int(config.max_source_positions))
            model = model.get_encoder()
        if step < 1 or remainder:
            raise ValueError(f"the model's frame step is not a whole number of samples: {step} remainder {remainder}")
        self.frame_step_samples = step
        self.output_layer = int(config.num_hidden_layers)
        self.costs = costs or {}
        self.profile = memory.memory_profile()
        self.model = model.to(device).eval()
        self.extractor = extractor
        self.device = device

    @classmethod
    def pinned(cls, model: dict[str, Any], device: str) -> "Encoder":
        """Return the encoder of the hub model `model` (`id`, `identity` a 40-hex commit) as float32 on `device`."""
        import torch  # noqa: PLC0415 - loads when the encoder is built
        from transformers import AutoFeatureExtractor, AutoModel  # noqa: PLC0415 - as above

        name, commit = str(model["id"]), str(model["identity"])
        return cls(
            AutoModel.from_pretrained(name, revision=commit, dtype=torch.float32),
            AutoFeatureExtractor.from_pretrained(name, revision=commit),  # type: ignore[no-untyped-call]
            device,
            memory.memory_profile().costs.get(name, {}).get("cuda" if device.startswith("cuda") else "cpu"),
        )

    def states(self, samples: numpy.ndarray, layers: str = "output") -> numpy.ndarray:
        """Return the `(layers, frames, hidden)` states of `samples` as float32, computed without TF32.

        The states are the output layer or every hidden one.

        A model with a decoder is cut into windows; window `k` fills frames `[k * F, (k + 1) * F)`, `F` the frames of
        a full window, and the last window keeps only the frames its samples cover.
        """
        import torch  # noqa: PLC0415 - loads when the encoder is built

        step = samples.size if self.window is None else self.window
        pieces = []
        with exact_float32(), torch.inference_mode():
            for start in range(0, samples.size, step):
                chunk = samples[start : start + step]
                inputs = self.extractor(chunk, sampling_rate=EXPECTED_RATE, return_tensors="pt")
                features = inputs[self.extractor.model_input_names[0]].to(self.device)
                out = self.model(features, output_hidden_states=layers == "all")
                held = out.hidden_states if layers == "all" else (out.last_hidden_state,)
                hidden = torch.stack([h[0] for h in held])
                if self.window is not None:
                    hidden = hidden[:, : math.ceil(chunk.size * hidden.shape[1] / self.window)]
                pieces.append(hidden.float().cpu().numpy())
        return numpy.concatenate(pieces, axis=1).astype(numpy.float32, copy=False)

    def max_samples(self, layers: str, memory_bytes: int | None) -> int | None:
        """Return the longest item, in samples, `layers` takes under `memory_bytes` of worker memory; None for no limit.

        `memory_bytes` None takes the profile's default pass bytes.
        """
        cost = self.costs.get(layers)
        if cost is None:
            return None
        weights = sum(p.numel() * p.element_size() for p in self.model.parameters())
        return memory.limit_samples(cost, EXPECTED_RATE, memory.pass_bytes(self.profile, memory_bytes, weights))

    def embed(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return the 1-D float32 mean over time of the output layer of `samples`."""
        pooled: numpy.ndarray = self.states(samples)[0].mean(axis=0, dtype=numpy.float64)
        return pooled.astype(numpy.float32)


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model` (`{"source": "hf", "id", "identity"}`, `identity` a 40-hex commit) and `device`, or
    `"stub": True` for the stub model; it may hold `array_dir`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, "transformers")
    if model is None:
        return State(StubModel(), "stub:transformers")
    return State(Encoder.pinned(dict(model), str(init.get("device", "cpu"))), f"{model['id']}@{model['identity']}")


def state_bytes(state: State) -> int:
    """Return the bytes of the loaded model's parameters, 0 for the stub."""
    model = getattr(state.model, "model", None)
    return 0 if model is None else int(sum(p.numel() * p.element_size() for p in model.parameters()))


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"embedding": ..., "layer_embeddings": ...}}` per item, or its typed fault.

    Raises:
        ValueError: on a backend param, which this backend takes none, or a `layers` or `pool` it does not know.
    """
    return handle_items(state, items, params, "transformers", EXPECTED_RATE, MIN_INPUT_NS, layered=True)
