"""Worker of backend `vllm` of `text.pii_spans`: the engine's prompt answered by a running `VllmServer`.

Runs in the calling process. `load` takes the running server in `init["server"]` (or `"stub": True` for the stub
model); `handle` is the engine's. Each item is one chat request, greedy and bounded by `MAX_NEW_TOKENS`.
"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from senselab_worker.faults import ContentFault, InfrastructureFault
from senselab_worker.precision import check_quantized, quantized_config

from senselab.item_faults import init_model
from senselab.text.tasks.pii_spans.engine import MAX_NEW_TOKENS, State, StubModel, handle

__all__ = ["WORKER_MODULE", "ServerModel", "handle", "load"]

WORKER_MODULE = "senselab.text.tasks.pii_spans.vllm"
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir", "server"})
SAMPLING = {"temperature": 0, "max_tokens": MAX_NEW_TOKENS}


class ServerModel:
    """The served model: answers a prompt with one chat completion of the attested server, greedy unless told."""

    def __init__(self, server: Any, sampling: Mapping[str, Any] = SAMPLING) -> None:  # noqa: ANN401 - a `VllmServer`, which a worker module does not import
        """Hold the running `server` and the `sampling`, whose `max_tokens` bounds an answer."""
        self.server, self.sampling = server, sampling

    def generate(self, prompt: str) -> str:
        """Return the server's answer to `prompt`; raises as `answer`.

        Raises:
            ContentFault: the answer was cut off at `max_tokens`.
        """
        text, cut_off = self.answer(prompt)
        if cut_off:
            raise ContentFault(f"the answer was cut off at {self.sampling['max_tokens']} tokens; give a shorter text")
        return text

    def answer(self, prompt: str) -> tuple[str, bool]:
        """Return the server's answer to `prompt`, and whether it was cut off at `max_tokens`.

        Raises:
            ValueError: if the reply has no completion text.
            InfrastructureFault: if the server ended the answer for another reason, such as its own shutdown.
        """
        reply = self.server.chat([{"role": "user", "content": prompt}], sampling=self.sampling)
        try:
            choice = reply.body["choices"][0]
            text, reason = str(choice["message"]["content"]), choice.get("finish_reason")
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(f"the server's reply holds no completion ({type(exc).__name__})") from exc
        if reason not in ("stop", "length"):
            raise InfrastructureFault(f"the server ended an answer with {reason!r}")
        return text, reason == "length"


def load(init: Mapping[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model` (`{"source": "hf", "id", "identity"}`) and `server`, or `"stub": True`;
    it may hold `device` and `array_dir`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, both `stub` and `model`, or a model
            without a `server`.
        PrecisionMismatch: the model has no `precision` and its `config.json` quantizes it.
    """
    model = init_model(init, _INIT_KEYS, "vllm")
    if model is None:
        return State(StubModel(), "vllm")
    if init.get("server") is None:
        raise ValueError("vllm init takes the running `server` beside `model`")
    if "precision" not in model:
        from huggingface_hub import hf_hub_download  # noqa: PLC0415 - loads only when a config is read

        name = str(model["id"])
        config = Path(hf_hub_download(name, "config.json", revision=str(model["identity"]))).read_text("utf-8")
        check_quantized(quantized_config(json.loads(config)), False, name)
    return State(ServerModel(init["server"]), "vllm")
