"""Worker of backend `transformers` of `video.describe_scene`: an image-text model run by transformers, greedy.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model and the stub frame reader).
Replies are not constrained; the shared validation refuses one that is no description. `torch`, `transformers`, `PIL`
and `av` load when they are first needed.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy

from senselab.item_faults import init_model
from senselab.multimodal.frames import PyAvFrames, StubFrames
from senselab.video.tasks.describe_scene.describe import Describer, Reply, StubDescriber, describe_items, messages

WORKER_MODULE = "senselab.video.tasks.describe_scene.transformers"
BACKEND = "transformers"
LAUNCH_VARIABLES: Final = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
"""What the worker is launched with: CUDA's matrix products are reproducible only with a fixed workspace."""
_INIT_KEYS = frozenset({"stub", "model", "device", "array_dir"})


class Model:
    """A transformers image-text model and its processor on one device: bfloat16 on cuda, float32 elsewhere.

    On cuda the arithmetic is deterministic: PyTorch raises on an op that has no deterministic version, and attention is
    eager. `LAUNCH_VARIABLES` must be set in the process.
    """

    def __init__(self, model: Mapping[str, Any], device: str) -> None:
        """Load hub model `model` (`id`, `identity` a 40-hex commit) on `device` in eval mode."""
        import torch  # noqa: PLC0415 - loads with the model
        from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415 - as above

        name, commit = str(model["id"]), str(model["identity"])
        processors: Any = AutoProcessor  # untyped in some transformers releases
        self.processor = processors.from_pretrained(name, revision=commit)
        options: dict[str, Any] = {"dtype": torch.float32}
        if device.startswith("cuda"):
            torch.use_deterministic_algorithms(True)
            options = {"dtype": torch.bfloat16, "attn_implementation": "eager"}
        loaded: Any = AutoModelForImageTextToText.from_pretrained(name, revision=commit, **options)
        self.model = loaded.to(device).eval()
        self.device = device

    def reply(self, prompt: str, image: numpy.ndarray | None, params: Mapping[str, Any]) -> Reply:
        """Return the greedy reply, as `Describer.reply`."""
        import torch  # noqa: PLC0415 - loads with the model
        from PIL import Image  # noqa: PLC0415 - as above

        chat = self.processor.apply_chat_template(
            messages(prompt, image is not None), add_generation_prompt=True, tokenize=False
        )
        limit = int(params["max_new_tokens"])
        images = {} if image is None else {"images": [Image.fromarray(image)]}
        inputs = self.processor(text=[chat], return_tensors="pt", **images).to(self.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=limit, do_sample=False)
        answer = out[:, inputs["input_ids"].shape[1] :]
        [text] = self.processor.batch_decode(answer, skip_special_tokens=True)
        return Reply(str(text), cut_off=ran_out(answer[0].tolist(), limit, self.model.generation_config.eos_token_id))


def ran_out(answer: Sequence[int], limit: int, ends: int | Sequence[int]) -> bool:
    """Return whether the tokens of an `answer` stopped at the `limit` and not at one of the end tokens `ends`."""
    return len(answer) >= limit and answer[-1] not in ([ends] if isinstance(ends, int) else ends)


@dataclass(frozen=True)
class State:
    """A loaded backend: the model (a stub or a `Model`) and the frame reader."""

    model: Describer
    frames: StubFrames | PyAvFrames


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`: `model` pinned by its commit and `device`, or `"stub": True`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, BACKEND)
    if model is None:
        return State(StubDescriber(), StubFrames())
    return State(Model(model, str(init.get("device", "cpu"))), PyAvFrames())


def state_bytes(state: State) -> int:
    """Return the bytes of the loaded model's parameters, 0 for the stub."""
    model = getattr(state.model, "model", None)
    return 0 if model is None else int(sum(p.numel() * p.element_size() for p in model.parameters()))


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"scene", "tiles", "notes"}, "notes": [<validation>]}` per item, or its typed fault.

    `params` holds the task's params; the backend takes no other.

    Raises:
        ValueError: on a backend param.
    """
    if params.get("backend_params"):
        raise ValueError(f"unknown backend params {sorted(params['backend_params'])}; known: []")
    return describe_items(BACKEND, state.model, state.frames, items, params)
