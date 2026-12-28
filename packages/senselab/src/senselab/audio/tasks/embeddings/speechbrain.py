"""Worker of backend `speechbrain` of `audio.embeddings`: a SpeechBrain `EncoderClassifier`, one vector per item.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model); `handle` answers one
`embedding@1.0` wire form, or one typed fault, per item. Each item is encoded alone: no item is padded to another's
length. Imports are stdlib, numpy and `senselab_worker`; `torch` and the library load when the model is built.
"""

from collections.abc import Mapping
from typing import Any

import numpy
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.embeddings.common import State, StubModel, handle_items
from senselab.audio.tasks.pinned_speechbrain import load_pinned
from senselab.item_faults import init_model, mono_samples

WORKER_MODULE = "senselab.audio.tasks.embeddings.speechbrain"
MODEL_ID = "speechbrain/spkrec-ecapa-voxceleb"
EXPECTED_RATE = 16_000
FBANK_HOP_SAMPLES = 160
ENCODER_KERNELS_DILATIONS = ((5, 1), (3, 2), (3, 3), (3, 4), (1, 1))
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})


MIN_INPUT_FRAMES = max(d * (k - 1) // 2 for k, d in ENCODER_KERNELS_DILATIONS) + 1
MIN_INPUT_NS = (MIN_INPUT_FRAMES - 1) * FBANK_HOP_SAMPLES * NS_PER_S // EXPECTED_RATE
TRAINING_LENGTHS_NS = {MODEL_ID: 3 * NS_PER_S}
"""The length, in ns, of the pieces a model was trained on: `sentence_len: 3.0` of SpeechBrain's VoxCeleb recipe
`train_ecapa_tdnn.yaml`."""


class Encoder:
    """The SpeechBrain speaker encoder, loaded from the pinned commit of the model onto one device."""

    def __init__(self, model: Mapping[str, Any], device: str, dtype: str) -> None:
        """Build the classifier from the snapshot at the model's commit, its checkpoints overridden to the snapshot.

        Raises:
            RuntimeError: when a checkpoint path of the classifier lies outside the snapshot.
        """
        self.device = device
        self.classifier, self._scratch = load_pinned(
            "speechbrain.inference.speaker", "EncoderClassifier", model, device, dtype, "pretrained_path"
        )

    def embed(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return the 1-D embedding of `samples` as float32."""
        import torch  # noqa: PLC0415 - loads when the encoder is built

        with torch.inference_mode():
            vector = self.classifier.encode_batch(torch.from_numpy(samples[None, :]).to(self.device))
        return numpy.asarray(vector.reshape(-1).detach().cpu().numpy(), dtype=numpy.float32)


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model` (`{"source": "hf", "id", "identity"}`, `identity` a 40-hex commit), `device` and `dtype`, or
    `"stub": True`; it may hold `array_dir`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, "speechbrain")
    if model is None:
        return State(StubModel(), f"stub:{MODEL_ID}", TRAINING_LENGTHS_NS[MODEL_ID])
    return State(
        Encoder(model, str(init.get("device", "cpu")), str(init["dtype"])),
        f"{model['id']}@{model['identity']}",
        TRAINING_LENGTHS_NS.get(str(model["id"])),
    )


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one result per item, `{"outputs": ...}` with a `validation` note for a known model, or its typed fault.

    Raises:
        ValueError: on a backend param, which this backend takes none, or a `layers` or `pool` but the output layer
            mean-pooled.
    """
    return handle_items(
        state, items, params, "speechbrain", EXPECTED_RATE, MIN_INPUT_NS, layered=False, read=mono_samples
    )
