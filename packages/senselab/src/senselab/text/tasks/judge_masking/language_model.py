"""Worker of backend `vllm` of `text.judge_masking`: a served language model asked for a list of what is left.

Runs in the calling process. `load` takes the running server in `init["server"]` (or `"stub": True`); `handle` sends one
chat request per text, at temperature 0.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from senselab.text.tasks.judge_masking.engine import StubModel, listed
from senselab.text.tasks.pii_spans import vllm

WORKER_MODULE = "senselab.text.tasks.judge_masking.language_model"


@dataclass(frozen=True)
class State:
    """The running server, None for the stub, and the tokens that end the model's replies."""

    server: Any = None  # a `VllmServer`, which a worker module does not import
    ends: tuple[int, ...] = ()

    def model(self, given: Mapping[str, Any]) -> Any:  # noqa: ANN401 - a StubModel or a `ServerModel`
        """Return the model, asked as the backend params `given` say."""
        if self.server is None:
            return StubModel()
        sampling = {
            "temperature": 0,
            "max_tokens": given["max_new_tokens"],
            "stop_token_ids": list(self.ends),
            "skip_special_tokens": given["answer_opens"] is None,
            "chat_template_kwargs": dict(given["template"]),
        }
        return vllm.ServerModel(self.server, sampling)


def load(init: Mapping[str, Any]) -> State:
    """Return the worker's state from `init`, which is that of the `vllm` backend of `text.pii_spans`."""
    vllm.load(init)
    if init.get("stub"):
        return State()
    from huggingface_hub import hf_hub_download  # noqa: PLC0415 - loads only with a model

    model = init["model"]
    config = Path(hf_hub_download(str(model["id"]), "generation_config.json", revision=str(model["identity"])))
    ends = json.loads(config.read_text("utf-8"))["eos_token_id"]
    return State(init["server"], tuple(ends) if isinstance(ends, list) else (ends,))


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"left", "reasons"}}` per item, or its typed fault; a text without a word is not sent."""
    return listed(items, params, state.model(params["backend_params"]))
