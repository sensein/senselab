"""Worker of the backends of `text.judge_masking` that ask a served language model for a list of what is left.

Runs in the calling process. `load` takes the running server in `init["server"]` (or `"stub": True`); `handle` sends one
chat request per text, at temperature 0.
"""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from senselab.text.tasks.judge_masking.engine import (
    TEXT_CLOSE,
    TEXT_OPEN,
    build_prompt,
    each_text,
    read_answer,
    spans_of,
)
from senselab.text.tasks.pii_spans import vllm

WORKER_MODULE = "senselab.text.tasks.judge_masking.language_model"


class StubServer:
    """The fake stack's model: every run of digits of the text is left."""

    def generate(self, prompt: str) -> str:
        """Return the answer to `prompt`."""
        text = prompt.split(TEXT_OPEN, 1)[1].rsplit(TEXT_CLOSE, 1)[0]
        kind = re.search(r"^- (\w+):", prompt, re.MULTILINE)
        found = sorted(set(re.findall(r"\d+", text)))
        rows = [{"text": run, "kind": kind and kind[1], "reason": "a run of digits"} for run in found]
        return json.dumps({"left": rows})


@dataclass(frozen=True)
class State:
    """The running server, None for the stub, and the tokens that end the model's replies."""

    server: Any = None  # a `VllmServer`, which a worker module does not import
    ends: tuple[int, ...] = ()

    def model(self, given: Mapping[str, Any]) -> Any:  # noqa: ANN401 - a StubServer or a `ServerModel`
        """Return the model, asked as the backend params `given` say."""
        if self.server is None:
            return StubServer()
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
    given, kinds = params["backend_params"], params["kinds"]
    model = state.model(given)

    def judged(text: Mapping[str, Any]) -> dict[str, Any]:
        content, rows = text["content"], []
        if content.strip():
            reply = model.generate(build_prompt(params["instruction"], kinds, content))
            names = [kind["name"] for kind in kinds]
            rows = read_answer(reply, content, names, params["placeholder"], opens=given["answer_opens"])
        places = [(start, end) for start, end, _, _ in rows]
        return {
            "left": spans_of(text, places, [kind for _, _, kind, _ in rows]),
            "reasons": spans_of(text, places, [reason for *_, reason in rows]),
        }

    return each_text(items, params, judged)
