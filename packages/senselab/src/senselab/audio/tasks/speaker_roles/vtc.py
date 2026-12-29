"""Worker of backend `vtc` of `audio.speaker_roles`: the four voice types of VTC 2.1 in each frame of a recording.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model); `handle` answers the wire
forms of `spans` and `roles`, or one typed fault, per item. The network is HuBERT base with a linear layer and a sigmoid
for each voice type (arXiv 2509.15001). `torch` and `transformers` load when it is built.
"""

from collections.abc import Mapping
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.declare import BackendParams
from senselab_worker.notes import validation
from senselab_worker.precision import check_module
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.speaker_roles.settings import SETTINGS
from senselab.audio.tasks.speaker_roles.spans import ADULT, CHILD, outputs, runs, tidy
from senselab.audio.tasks.speaker_roles.windows import (
    STEP_NS,
    VOICE_WITHOUT_SOUND,
    WINDOW_FRAMES,
    WindowStep,
    answers,
    averaged,
    step_frames,
    without_sound,
)
from senselab.transformers_classifier import State, load_classifier, parameter_bytes

WORKER_MODULE = "senselab.audio.tasks.speaker_roles.vtc"
MODEL_ID = "coml/VTC-2"
CHECKPOINT = "model/best.ckpt"
LABELS = ("KCHI", "OCH", "MAL", "FEM")
"""The model's voice types: the child who wears the recorder, another child, a man, and a woman."""
MEMBERS = {CHILD: ("KCHI", "OCH"), ADULT: ("MAL", "FEM")}
_DEFAULT = SETTINGS["vtc"]


def _cutoff(name: str, who: str) -> Any:  # noqa: ANN401 - a pydantic field
    return Field(default=_DEFAULT[name], ge=0, le=1, description=f"Least score at which {who} is heard in a frame.")


class VtcParams(BackendParams):
    """Backend params of `vtc`."""

    kchi_cutoff: float = _cutoff("kchi_cutoff", "the child who wears the recorder (`KCHI`)")
    och_cutoff: float = _cutoff("och_cutoff", "another child (`OCH`)")
    mal_cutoff: float = _cutoff("mal_cutoff", "a man (`MAL`)")
    fem_cutoff: float = _cutoff("fem_cutoff", "a woman (`FEM`)")
    window_step_s: WindowStep = Field(default=_DEFAULT["window_step_s"], examples=[_DEFAULT["window_step_s"]])
    min_gap_s: float = Field(
        default=_DEFAULT["min_gap_s"],
        ge=0,
        allow_inf_nan=False,
        description="Gaps within a voice type shorter than this are filled.",
    )
    min_duration_s: float = Field(
        default=_DEFAULT["min_duration_s"],
        ge=0,
        allow_inf_nan=False,
        description="Spans shorter than this are dropped, after gaps are filled.",
    )


class StubModel:
    """The fake stack's model: the voice types take turns, four in each 2.5 s, their scores made of the samples."""

    def scores(self, windows: numpy.ndarray) -> numpy.ndarray:
        """Return `(windows, frames, labels)` scores: 0.5 to 1 in the label's own turn and 0 elsewhere."""
        level = 1 - 0.5 / (1 + numpy.abs(windows).mean(axis=1))
        turn = numpy.arange(WINDOW_FRAMES) * len(LABELS) ** 2 // WINDOW_FRAMES % len(LABELS)
        return level[:, None, None] * numpy.eye(len(LABELS))[turn]


ENCODER = "model.encoder."
HEAD = "model.task_heads.linear_head_"
_PARTS = {"encoder.transformer.": "encoder.", "encoder.feature_projection.": "feature_projection."}
"""The parts of HuBERT that the checkpoint, in torchaudio's names, and transformers call by different names."""
_UNREAD = ("tomlkit.items.Integer", "tomlkit.items.Float", "tomlkit.items.Trivia")
"""The classes in the checkpoint, of its training settings, that are not tensors and are not needed."""


class _Unread:
    """Stands for a value of the checkpoint that is not needed: made of anything, it holds nothing."""

    def __new__(cls, *_: object) -> "_Unread":
        """Return an empty one."""
        return object.__new__(cls)


def read_checkpoint(path: str) -> dict[str, Any]:
    """Return the weights of the training checkpoint at `path`; no code of the file runs."""
    import torch  # noqa: PLC0415 - loads when the network is built

    with torch.serialization.safe_globals([(_Unread, name) for name in _UNREAD]):
        return torch.load(path, map_location="cpu", weights_only=True)["state_dict"]  # type: ignore[no-any-return]


def encoder_weights(held: Mapping[str, Any]) -> dict[str, Any]:
    """Return the encoder's weights of the checkpoint `held`, in transformers' names for HuBERT."""
    found = {}
    for name, weight in held.items():
        if name.startswith(ENCODER):
            inner = name.removeprefix(ENCODER)
            part = next((p for p in _PARTS if inner.startswith(p)), "")
            found[_PARTS.get(part, "") + inner.removeprefix(part)] = weight
    return found


class Network:
    """The pinned network on one device."""

    def __init__(self, held: Mapping[str, Any], device: str, dtype: str) -> None:
        """Build the network of the weights `held`.

        Raises:
            RuntimeError: they do not hold every weight of the encoder, or hold others.
        """
        import torch  # noqa: PLC0415 - loads when the network is built
        from transformers import HubertConfig, HubertModel  # noqa: PLC0415 - as above

        encoder: Any = HubertModel(HubertConfig(mask_time_prob=0.0))
        encoder.load_state_dict(encoder_weights(held))
        check_module(encoder, dtype, MODEL_ID)
        self.model = encoder.to(device).eval()
        weight, bias = (torch.cat([held[f"{HEAD}{n}.{part}"] for n in LABELS]) for part in ("weight", "bias"))
        self.weight, self.bias = weight.to(device), bias.to(device)
        self.device = device

    @classmethod
    def pinned(cls, model: Mapping[str, Any], device: str, dtype: str) -> "Network":
        """Return the network of the checkpoint at the commit `model["identity"]`."""
        from huggingface_hub import hf_hub_download  # noqa: PLC0415 - loads when the network is built

        path = hf_hub_download(str(model["id"]), CHECKPOINT, revision=str(model["identity"]))
        return cls(read_checkpoint(path), device, dtype)

    def scores(self, windows: numpy.ndarray) -> numpy.ndarray:
        """Return the `(windows, frames, labels)` scores, each voice type on its own from 0 to 1."""
        import torch  # noqa: PLC0415 - loads when the network is built

        with torch.inference_mode():
            hidden = self.model(torch.from_numpy(windows).to(self.device)).last_hidden_state
            return torch.sigmoid(hidden @ self.weight.T + self.bias).float().cpu().numpy()


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`, as `load_classifier`."""
    return load_classifier(init, StubModel, Network.pinned)


def state_bytes(state: State) -> int:
    """Return the bytes `state` holds, as `parameter_bytes`."""
    return parameter_bytes(state)


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"spans", "roles"}}` of `intervals@3.0` wire forms per item, or its typed fault.

    A note of the item has the spans in which a voice was heard in windows of digital silence.
    `params` holds `backend_params` (`VtcParams`).

    Raises:
        ValueError: on an unknown or invalid backend param.
    """
    given = VtcParams.model_validate(params.get("backend_params", {}))
    cutoffs = {label: getattr(given, f"{label.lower()}_cutoff") for label in LABELS}
    gap, span = (round(s * NS_PER_S) for s in (given.min_gap_s, given.min_duration_s))

    def heard(samples: numpy.ndarray, clock_id: str, duration_ns: int) -> dict[str, Any]:
        found = averaged(state.model.scores, samples, step_frames(given.window_step_s), SETTINGS["windows_at_once"])
        scores = dict(zip(LABELS, found.T, strict=True))
        active = {label: tidy(scores[label] >= cutoffs[label], STEP_NS, gap, span) for label in LABELS}
        made = {"outputs": outputs(active, scores, MEMBERS, lambda s: s.max(axis=0), clock_id, STEP_NS, duration_ns)}
        silent = without_sound(samples, step_frames(given.window_step_s))
        spans = [
            (first * STEP_NS, min(stop * STEP_NS, duration_ns))
            for first, stop in runs(silent & numpy.any(list(active.values()), axis=0))
        ]
        note = validation("vtc", {VOICE_WITHOUT_SOUND: len(spans)}, {VOICE_WITHOUT_SOUND: spans})
        return {**made, "notes": [note]} if spans else made

    return answers(items, params, "vtc", heard)
