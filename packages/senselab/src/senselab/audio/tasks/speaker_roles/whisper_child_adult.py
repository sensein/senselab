"""Worker of backend `whisper-child-adult` of `audio.speaker_roles`: child, adult, or both in each 20 ms frame.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model); `handle` answers the wire
forms of `spans` and `roles`, or one typed fault, per item. The network is the encoder of Whisper base with low-rank
updates of its feed-forward layers, a weighted mean of its layers, and four 1-D convolutions (arXiv 2409.08881). `torch`
and `transformers` load when it is built.
"""

from collections.abc import Mapping
from typing import Any, Final

import numpy
from pydantic import Field, field_validator
from senselab_core.kernel.declare import BackendParams
from senselab_worker.precision import check_module

from senselab.audio.tasks.speaker_roles.settings import SETTINGS
from senselab.audio.tasks.speaker_roles.spans import ADULT, CHILD, outputs
from senselab.audio.tasks.speaker_roles.windows import (
    EXPECTED_RATE,
    STEP_NS,
    WINDOW_FRAMES,
    WINDOW_SAMPLES,
    WindowStep,
    answers,
    averaged,
    step_frames,
)
from senselab.transformers_classifier import State, load_classifier, parameter_bytes

WORKER_MODULE = "senselab.audio.tasks.speaker_roles.whisper_child_adult"
MODEL_ID = "AlexXu811/whisper-child-adult"
CHECKPOINT = "whisper-base_rank8_pretrained_50k.pt"
BOTH = "both"
CLASSES = ("silence", CHILD, ADULT, BOTH)
"""What the model tells apart in a frame, in the order of its output; the scores of a frame sum to 1."""
MEMBERS = {CHILD: (CHILD, BOTH), ADULT: (ADULT, BOTH)}
ENCODER = "backbone_model.encoder."
CONVOLUTIONS = ("model_seq.0", "model_seq.3", "model_seq.6", "model_seq.9")
"""The checkpoint's names of the convolutions over the encoder's output, each but the last followed by a ReLU."""
BASE: Final[dict[str, Any]] = {
    "d_model": 512,
    "encoder_layers": 6,
    "encoder_attention_heads": 8,
    "encoder_ffn_dim": 2048,
}
"""The shape of the encoder of Whisper base; invariant: the checkpoint's own, whose weights must all fit."""
RANK_SCALE: Final = 1 / 8  # invariant: the low-rank updates' scale, alpha 1 over their rank 8


class WhisperChildAdultParams(BackendParams):
    """Backend params of `whisper-child-adult`."""

    window_step_s: WindowStep = Field(
        default=SETTINGS["whisper_child_adult"]["window_step_s"],
        examples=[SETTINGS["whisper_child_adult"]["window_step_s"]],
    )
    smooth_frames: int = Field(
        default=SETTINGS["whisper_child_adult"]["smooth_frames"],
        ge=1,
        description="Frames of 20 ms around each frame, an odd number, whose most frequent label the frame gets. With "
        "1 each frame keeps its own.",
    )

    @field_validator("smooth_frames")
    @classmethod
    def _odd(cls, value: int) -> int:
        if value % 2 == 0:
            raise ValueError(f"smooth_frames is an odd number, got {value}")
        return value


class StubModel:
    """The fake stack's model: silence, child, adult, both, a quarter of each window each, scored from the samples."""

    def scores(self, windows: numpy.ndarray) -> numpy.ndarray:
        """Return `(windows, frames, classes)` scores: more than 0.5 for the quarter's own class; they sum to 1."""
        level = 1 - 0.4 / (1 + numpy.abs(windows).mean(axis=1))
        quarter = numpy.arange(WINDOW_FRAMES) * len(CLASSES) // WINDOW_FRAMES
        own = numpy.eye(len(CLASSES))[quarter]
        rest = (1 - level[:, None, None]) / (len(CLASSES) - 1)
        return numpy.where(own == 1, level[:, None, None], rest)


def encoder_weights(held: Mapping[str, Any]) -> dict[str, Any]:
    """Return the encoder's weights of the checkpoint `held`, in transformers' names, the low-rank updates added."""
    found = {k.removeprefix(ENCODER): v for k, v in held.items() if k.startswith(ENCODER)}
    for down in [k for k in found if k.endswith(".lora_A")]:
        layer = down.removesuffix(".lora_A")
        update = RANK_SCALE * found.pop(f"{layer}.lora_B") @ found.pop(down)
        found[f"{layer}.weight"] = found[f"{layer}.weight"] + update
    return found | {"embed_positions.weight": found["embed_positions.weight"][:WINDOW_FRAMES]}


class Network:
    """The pinned network on one device."""

    def __init__(self, held: Mapping[str, Any], device: str, dtype: str) -> None:
        """Build the network of the checkpoint `held`.

        Raises:
            RuntimeError: the checkpoint does not hold every weight of the encoder, or holds others.
        """
        import torch  # noqa: PLC0415 - loads when the network is built
        from transformers import WhisperConfig, WhisperFeatureExtractor  # noqa: PLC0415 - as above
        from transformers.models.whisper.modeling_whisper import WhisperEncoder  # noqa: PLC0415 - as above

        encoder: Any = WhisperEncoder(WhisperConfig(**BASE, max_source_positions=WINDOW_FRAMES))
        encoder.load_state_dict(encoder_weights(held))
        check_module(encoder, dtype, MODEL_ID)
        self.model = encoder.to(device).eval()
        self.shares = torch.softmax(held["weights"], dim=0).to(device)
        self.convolutions = [tuple(held[f"{n}.{part}"].to(device) for part in ("weight", "bias")) for n in CONVOLUTIONS]
        self.features = WhisperFeatureExtractor(  # type: ignore[no-untyped-call]
            chunk_length=WINDOW_SAMPLES // EXPECTED_RATE
        )
        self.device = device

    @classmethod
    def pinned(cls, model: Mapping[str, Any], device: str, dtype: str) -> "Network":
        """Return the network of the checkpoint at the commit `model["identity"]`."""
        import torch  # noqa: PLC0415 - loads when the network is built
        from huggingface_hub import hf_hub_download  # noqa: PLC0415 - as above

        path = hf_hub_download(str(model["id"]), CHECKPOINT, revision=str(model["identity"]))
        return cls(torch.load(path, map_location="cpu", weights_only=True), device, dtype)

    def scores(self, windows: numpy.ndarray) -> numpy.ndarray:
        """Return the `(windows, frames, classes)` probabilities of `windows`."""
        import torch  # noqa: PLC0415 - loads when the network is built
        from torch.nn.functional import conv1d  # noqa: PLC0415 - as above

        mel = self.features(list(windows), sampling_rate=EXPECTED_RATE, return_tensors="pt").input_features.to(
            self.device
        )
        with torch.inference_mode():
            layers = self.model(mel.to(self.device), output_hidden_states=True).hidden_states
            x = torch.stack(layers[1:], dim=-1).matmul(self.shares).transpose(1, 2)
            for weight, bias in self.convolutions[:-1]:
                x = torch.relu(conv1d(x, weight, bias))
            logits = conv1d(x, *self.convolutions[-1])
            return logits.softmax(dim=1).transpose(1, 2).float().cpu().numpy()


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`, as `load_classifier`."""
    return load_classifier(init, StubModel, Network.pinned)


def state_bytes(state: State) -> int:
    """Return the bytes `state` holds, as `parameter_bytes`."""
    return parameter_bytes(state)


def smoothed(best: numpy.ndarray, classes: int, frames: int) -> numpy.ndarray:
    """Return the most frequent class among the `frames`, an odd number, around each frame of the 1-D `best`.

    Of classes as frequent as each other it is the first. The first and last frame count again beyond the ends.
    """
    near = numpy.lib.stride_tricks.sliding_window_view(numpy.pad(best, frames // 2, mode="edge"), frames)
    return numpy.stack([(near == k).sum(axis=1) for k in range(classes)]).argmax(axis=0)


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"spans", "roles"}}` of `intervals@3.0` wire forms per item, or its typed fault.

    `params` holds `backend_params` (`WhisperChildAdultParams`).

    Raises:
        ValueError: on an unknown or invalid backend param.
    """
    given = WhisperChildAdultParams.model_validate(params.get("backend_params", {}))

    def heard(samples: numpy.ndarray, clock_id: str, duration_ns: int) -> dict[str, Any]:
        found = averaged(state.model.scores, samples, step_frames(given.window_step_s), SETTINGS["windows_at_once"])
        best = smoothed(found.argmax(axis=1), len(CLASSES), given.smooth_frames)
        scores = {label: found[:, k] for k, label in enumerate(CLASSES) if k}
        active = {label: best == k for k, label in enumerate(CLASSES) if k}
        return {"outputs": outputs(active, scores, MEMBERS, lambda s: s.sum(axis=0), clock_id, STEP_NS, duration_ns)}

    return answers(items, params, "whisper-child-adult", heard)
