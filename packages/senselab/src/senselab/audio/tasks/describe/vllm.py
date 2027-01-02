"""Worker of backend `vllm` of `audio.describe`: vLLM's offline engine over Qwen3-Omni, greedy.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model); the engine starts at the
first request, with the request's engine settings. `handle` answers as `reply.describe_items`. `vllm` and
`transformers` load when the engine starts.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy

from senselab.audio.tasks.describe.reply import EXPECTED_RATE, Describer, Reply, StubModel, describe_items
from senselab.item_faults import init_model, mono_check, wire_audio
from senselab.multimodal.vllm_engine import EngineState, OfflineEngine, settings_of

WORKER_MODULE = "senselab.audio.tasks.describe.vllm"
BACKEND = "vllm"
QWEN3_OMNI = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})


def engine_request(processor: Any, samples: numpy.ndarray, prompt: str) -> dict[str, Any]:  # noqa: ANN401
    """Return the engine's request: the chat prompt of one recording and `prompt`, and the samples at their rate."""
    content = [{"type": "audio"}, {"type": "text", "text": prompt}]
    text = processor.apply_chat_template(
        [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False
    )
    return {"prompt": text, "multi_modal_data": {"audio": (samples, EXPECTED_RATE)}}


class Engine(OfflineEngine):
    """vLLM's offline engine over the pinned Qwen3-Omni, its reply free text."""

    def describe(self, samples: numpy.ndarray, prompt: str, max_new_tokens: int) -> Reply:
        """Return the greedy reply to `prompt` about mono 16 kHz `samples`.

        Raises:
            Refused, RequestRefused: as `OfflineEngine.generate`.
        """
        request = engine_request(self.processor, samples, prompt)
        text, ended = self.generate(request, None, max_new_tokens, f"{samples.size} samples of audio")
        return Reply(text, cut_off=ended == "length")


@dataclass
class State(EngineState[Describer]):
    """A loaded backend: the model to start (None for the stub) and its engine once started."""

    def stub_engine(self) -> Describer:
        """Return the fake stack's model."""
        return StubModel()

    def real_engine(self, model: Mapping[str, Any], dtype: str, settings: Mapping[str, Any]) -> Describer:
        """Return the started engine."""
        return Engine(model, dtype, settings)


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`: `model` pinned by its commit, or `"stub": True`; the engine starts later.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, BACKEND)
    return State(None, None) if model is None else State(dict(model), str(init["dtype"]))


def state_bytes(state: State) -> int:  # noqa: ARG001 - the engine holds its own device memory
    """Return 0: the engine's weights live in its own process, outside this worker's accounting."""
    return 0


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one result per item, as `reply.describe_items`.

    `params` holds the task's params and `backend_params` `{"settings": <engine settings>}`.

    Raises:
        ValueError: if the backend params are not exactly `settings`.
    """

    def read(item: dict[str, Any]) -> numpy.ndarray:
        samples, sampling_rate, clock_id = wire_audio(item["inputs"]["audio"])
        return mono_check(samples, sampling_rate, clock_id, EXPECTED_RATE, BACKEND)[0]

    return describe_items(BACKEND, state.started(settings_of(params)), read, items, params)
