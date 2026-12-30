"""Worker of backend `glimmer` of `text.judge_masking`: Muse Glimmer in vLLM's offline engine, one text at a time.

`load` takes the pinned model in `init["model"]` (or `"stub": True`); the engine starts at the first request. No
message made here repeats a text or an answer.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from senselab_worker.faults import ContentFault, InfrastructureFault

from senselab.item_faults import init_model
from senselab.multimodal.vllm_engine import EngineState, OfflineEngine
from senselab.text.tasks.judge_masking.engine import StubModel, listed

WORKER_MODULE = "senselab.text.tasks.judge_masking.glimmer"
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})


class GlimmerEngine(OfflineEngine):
    """The offline engine over the pinned model, asked for a reply to a text prompt by the likeliest token."""

    def __init__(self, model: Mapping[str, Any], dtype: str, settings: Mapping[str, Any]) -> None:
        """Start the engine, as `OfflineEngine`, and read the tokens that end the model's replies."""
        super().__init__(model, dtype, settings)
        from transformers import GenerationConfig  # noqa: PLC0415 - loads with the engine

        ends = GenerationConfig.from_pretrained(str(model["id"]), revision=str(model["identity"])).eos_token_id
        self.ends = ends if isinstance(ends, list) else [ends]

    def reply(self, prompt: str, given: Mapping[str, Any]) -> str:
        """Return the reply to `prompt`, asked as the backend params `given` say.

        Raises:
            ContentFault: the engine refused the request, or the reply was cut off.
            InfrastructureFault: the engine ended the request for another reason.
        """
        from vllm import SamplingParams  # noqa: PLC0415 - loads with the engine
        from vllm.exceptions import VLLMValidationError  # noqa: PLC0415 - as above

        most = given["max_new_tokens"]
        tokens = self.processor.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, return_dict=False, **given["template"]
        )
        sampling = SamplingParams(temperature=0, max_tokens=most, stop_token_ids=self.ends, skip_special_tokens=False)
        try:
            [out] = self.llm.generate({"prompt_token_ids": tokens}, sampling, use_tqdm=False)
        except VLLMValidationError:
            raise ContentFault(
                "the engine refused the request, as it does a text too long for max_model_len: give a shorter text"
            ) from None
        answer = out.outputs[0]
        if answer.finish_reason in ("length", "repetition"):
            raise ContentFault(f"the answer was cut off at {most} tokens; give a shorter text")
        if answer.finish_reason != "stop":
            raise InfrastructureFault(f"the engine ended a request with {answer.finish_reason!r}")
        return str(answer.text)


@dataclass(frozen=True)
class _Asking:
    engine: GlimmerEngine
    given: Mapping[str, Any]

    def generate(self, prompt: str) -> str:
        return self.engine.reply(prompt, self.given)


@dataclass
class State(EngineState["StubModel | GlimmerEngine"]):
    """A loaded backend: the model to start (None for the stub) and its engine once started."""

    def stub_engine(self) -> StubModel:
        """Return the fake stack's model."""
        return StubModel()

    def real_engine(self, model: Mapping[str, Any], dtype: str, settings: Mapping[str, Any]) -> GlimmerEngine:
        """Return the started engine."""
        return GlimmerEngine(model, dtype, settings)


def load(init: Mapping[str, Any]) -> State:
    """Return the worker's state from `init`: `model`, `device` and `dtype`, or `"stub": True`.

    Raises:
        ValueError: as `init_model`.
    """
    model = init_model(init, _INIT_KEYS, "glimmer")
    return State(None, None) if model is None else State(dict(model), str(init["dtype"]))


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"left", "reasons"}}` per item, or its typed fault; a text without a word is not sent."""
    given = params["backend_params"]
    engine = state.started(given["settings"])
    return listed(items, params, engine if isinstance(engine, StubModel) else _Asking(engine, given))
