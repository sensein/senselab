"""Worker of backend `vllm` of `video.describe_scene`: vLLM's offline engine, each reply constrained to the schema.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model and the stub frame reader);
the engine starts at the first request, with the request's engine settings. `vllm`, `transformers`, `PIL` and `av`
load there.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy

from senselab.item_faults import init_model
from senselab.multimodal.frames import PyAvFrames, StubFrames
from senselab.multimodal.vllm_engine import EngineState, OfflineEngine, Refused, settings_of
from senselab.video.tasks.describe_scene.describe import (
    Describer,
    Reply,
    StubDescriber,
    TooLong,
    describe_items,
    messages,
)
from senselab.video.tasks.describe_scene.reply import limits_of, schema

WORKER_MODULE = "senselab.video.tasks.describe_scene.vllm"
BACKEND = "vllm"
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})


class Engine(OfflineEngine):
    """vLLM's offline engine over an image-text model, its replies under the description's JSON schema."""

    def reply(self, prompt: str, image: numpy.ndarray | None, params: Mapping[str, Any]) -> Reply:
        """Return the reply, as `Describer.reply`.

        Raises:
            TooLong: if the engine refuses the request as too long.
            RequestRefused: if it refuses it for any other reason.
        """
        chat = self.processor.apply_chat_template(
            messages(prompt, image is not None), add_generation_prompt=True, tokenize=False
        )
        request: dict[str, Any] = {"prompt": chat}
        if image is not None:
            from PIL import Image  # noqa: PLC0415 - loads with the engine

            request["multi_modal_data"] = {"image": Image.fromarray(image)}
        what = "a repair" if image is None else f"a frame of {image.shape[1]}x{image.shape[0]} px"
        try:
            text, ended = self.generate(request, schema(limits_of(params)), int(params["max_new_tokens"]), what)
        except Refused as error:
            raise TooLong(str(error)) from error
        return Reply(text, cut_off=ended == "length")


@dataclass
class State(EngineState[Describer]):
    """A loaded backend: the model to start (None for the stub), its engine once started, and the frame reader."""

    frames: StubFrames | PyAvFrames

    def stub_engine(self) -> Describer:
        """Return the fake stack's model."""
        return StubDescriber()

    def real_engine(self, model: Mapping[str, Any], dtype: str, settings: Mapping[str, Any]) -> Describer:
        """Return the started engine."""
        return Engine(model, dtype, settings)


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`: `model` pinned by its commit, or `"stub": True`; the engine starts later.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, BACKEND)
    return State(None, None, StubFrames()) if model is None else State(model, str(init["dtype"]), PyAvFrames())


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"scene", "tiles", "notes"}, "notes": [<validation>]}` per item, or its typed fault.

    `params` holds the task's params and `backend_params` `{"settings": <engine settings>}`.

    Raises:
        ValueError: if the backend params are not exactly `settings`.
    """
    return describe_items(BACKEND, state.started(settings_of(params)), state.frames, items, params)
