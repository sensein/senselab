"""vLLM's offline engine inside a worker: one start per worker, one greedy request at a time, typed refusals.

Imports are stdlib and `senselab_worker`; `vllm` and `transformers` load when an engine starts.
"""

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Generic, NamedTuple, TypeVar

from senselab_worker.faults import InfrastructureFault
from senselab_worker.precision import PrecisionMismatch, check_precision, check_quantized

__all__ = [
    "LENGTH_REFUSALS",
    "EngineStartFailed",
    "EngineState",
    "Generated",
    "OfflineEngine",
    "Refused",
    "RequestRefused",
    "settings_of",
    "too_long",
]

LENGTH_REFUSALS = (
    re.compile(
        r"The (?:encoder|decoder) prompt \(length \d+\) (?:is|plus the number of requested output tokens "
        r"\(at least 1\) is) longer than the maximum model length of \d+\."
    ),
    re.compile(
        r"The (?:encoder|decoder) prompt contains a\(n\) \w+ item with \d+ embedding tokens, which exceeds the "
        r"pre-allocated encoder cache size \d+\."
    ),
)
"""The refusals of the pinned vLLM (0.32, `v1/engine/input_processor.py`) of a request too long for the model's context
or one item too large for the encoder cache; no other validation error is a request too long."""


class Refused(Exception):  # noqa: N818 - the engine's answer, as its callers name it
    """The engine refused a request as too long for its context or its encoder cache."""


class EngineStartFailed(InfrastructureFault):
    """The engine did not start: its env, the device or the model files, never an item's content."""


class RequestRefused(ValueError):
    """The engine refused a request for another reason than its length: a fault of the request."""


def too_long(message: str) -> bool:
    """Return whether a vLLM validation error's `message` refuses a request as too long (`LENGTH_REFUSALS`)."""
    return any(pattern.match(message) for pattern in LENGTH_REFUSALS)


class Generated(NamedTuple):
    """An engine's answer: its text, and why it ended as vLLM names it (`stop`, or `length` at the token limit)."""

    text: str
    finish_reason: str | None


class OfflineEngine:
    """vLLM's offline engine over a pinned hub model and its processor, one request at a time, greedy."""

    def __init__(self, model: Mapping[str, Any], dtype: str, settings: Mapping[str, Any]) -> None:
        """Start the engine of hub model `model` (`id`, `identity` a 40-hex commit) in `dtype` with the `settings`.

        Raises:
            PrecisionMismatch: the engine runs in another dtype, or the checkpoint is quantized; it is shut down.
        """
        os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "1" if settings["flashinfer_sampler"] else "0"
        from transformers import AutoProcessor  # noqa: PLC0415 - loads with the engine
        from vllm import LLM  # noqa: PLC0415 - as above

        name, commit = str(model["id"]), str(model["identity"])
        processors: Any = AutoProcessor  # untyped in some transformers releases
        self.processor = processors.from_pretrained(name, revision=commit)
        engine = {k: v for k, v in settings.items() if k != "flashinfer_sampler"}
        self.llm = LLM(model=name, revision=commit, tokenizer_revision=commit, seed=0, dtype=dtype, **engine)
        started = self.llm.llm_engine
        try:
            check_quantized(started.model_config.quantization is not None, False, name)
            check_precision([started.model_config.dtype], dtype, name)
        except PrecisionMismatch:
            started.engine_core.shutdown()
            raise

    def generate(
        self, request: Mapping[str, Any], schema: Mapping[str, Any] | None, max_new_tokens: int, what: str
    ) -> Generated:
        """Return the reply to `request`, constrained to the JSON `schema` unless it is None.

        `what` names the request in a refusal.

        Raises:
            Refused: if the engine refuses the request as too long for its context or encoder cache (`too_long`).
            RequestRefused: if it refuses the request for any other reason.
        """
        from vllm import SamplingParams  # noqa: PLC0415 - loads with the engine
        from vllm.exceptions import VLLMValidationError  # noqa: PLC0415 - as above
        from vllm.sampling_params import StructuredOutputsParams  # noqa: PLC0415 - as above

        sampling = SamplingParams(
            temperature=0,
            max_tokens=max_new_tokens,
            structured_outputs=None if schema is None else StructuredOutputsParams(json=dict(schema)),
        )
        try:
            [out] = self.llm.generate(dict(request), sampling, use_tqdm=False)
        except VLLMValidationError as error:
            if too_long(str(error)):
                raise Refused(str(error)) from error
            raise RequestRefused(f"the engine refused the request of {what}: {error}") from error
        [answer] = out.outputs
        return Generated(str(answer.text), answer.finish_reason)


Made = TypeVar("Made")


@dataclass
class EngineState(Generic[Made]):
    """The engine a worker holds: started once, at the first request, with that request's settings.

    `model` is the pinned hub model and `dtype` what it runs in, None for the stub. A subclass
    gives `stub_engine` and `real_engine`.
    """

    model: Mapping[str, Any] | None
    dtype: str | None
    engine: Made | None = field(default=None, kw_only=True)
    settings: dict[str, Any] = field(default_factory=dict, kw_only=True)

    def stub_engine(self) -> Made:
        """Return the fake stack's engine."""
        raise NotImplementedError

    def real_engine(self, model: Mapping[str, Any], dtype: str, settings: Mapping[str, Any]) -> Made:
        """Return the engine of `model`, started in `dtype` with `settings`."""
        raise NotImplementedError

    def started(self, settings: Mapping[str, Any]) -> Made:
        """Return the engine, started with `settings` on the first call.

        Raises:
            ValueError: if `settings` differ from those it started with: a worker holds one engine.
            ValueError: if the engine refuses its settings (a request's fault, not the infrastructure's).
            PrecisionMismatch: as `OfflineEngine`.
            EngineStartFailed: if the engine does not start for any other reason, naming the model and the error; the
                host adds the worker's last output (its engine core's log among it).
        """
        if self.engine is None:
            if self.model is None or self.dtype is None:
                self.engine = self.stub_engine()
            else:
                try:
                    self.engine = self.real_engine(self.model, self.dtype, settings)
                except (ValueError, PrecisionMismatch):
                    raise
                except Exception as error:
                    raise EngineStartFailed(
                        f"the engine of {self.model['id']}@{self.model['identity']} did not start: "
                        f"{type(error).__name__}: {error}"
                    ) from error
            self.settings = dict(settings)
        elif dict(settings) != self.settings:
            raise ValueError("this worker's engine started with other settings; a new worker starts the new engine")
        return self.engine


def settings_of(params: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the engine settings a request's `params` carry in `backend_params`.

    Raises:
        ValueError: if the backend params are not exactly `settings`.
    """
    backend = dict(params.get("backend_params") or {})
    if set(backend) != {"settings"}:
        raise ValueError(f"the backend params are the engine's `settings` alone, got {sorted(backend)}")
    settings: Mapping[str, Any] = backend["settings"]
    return settings
