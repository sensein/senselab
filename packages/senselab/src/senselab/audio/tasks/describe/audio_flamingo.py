"""Worker of backend `audio-flamingo-3` of `audio.describe`: Audio Flamingo 3 by transformers, greedy.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model); `handle` answers one
`text@1.0` wire form per item, or one typed fault, each item alone (`reply.describe_items`). `torch` and
`transformers` load when the model is built. The processor truncates audio past its `max_audio_len`, so a model
whose processor takes less than the task's longest input is refused at load.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy
from senselab_core.kernel.declare import BackendParams
from senselab_worker.fake import injected, without_fault
from senselab_worker.precision import check_module

from senselab.audio.tasks.describe.api import DescribeParams
from senselab.audio.tasks.describe.reply import (
    EXPECTED_RATE,
    MAX_AUDIO_SECONDS,
    Describer,
    Reply,
    StubModel,
    describe_items,
)
from senselab.audio.tasks.item_audio import mono_item_samples
from senselab.item_faults import init_model

__all__ = ["MODEL_ID", "State", "handle", "load", "ran_out"]

WORKER_MODULE = "senselab.audio.tasks.describe.audio_flamingo"
BACKEND = "audio-flamingo-3"
MODEL_ID = "nvidia/audio-flamingo-3-hf"
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})


class Model:
    """An Audio Flamingo 3 model and its processor on one device, in one dtype."""

    def __init__(self, model: Mapping[str, Any], device: str, dtype: str) -> None:
        """Load hub model `model` (`id`, `identity` a 40-hex commit) on `device` in `dtype`, in eval mode.

        Raises:
            ValueError: if the processor takes another rate than `EXPECTED_RATE`, or less than the longest input.
        """
        import torch  # noqa: PLC0415 - loads with the model
        from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor  # noqa: PLC0415 - as above

        name, commit = str(model["id"]), str(model["identity"])
        self.processor = AutoProcessor.from_pretrained(name, revision=commit)  # type: ignore[no-untyped-call]
        extractor = self.processor.feature_extractor
        if int(getattr(extractor, "sampling_rate", EXPECTED_RATE)) != EXPECTED_RATE:
            raise ValueError(f"the feature extractor takes {extractor.sampling_rate} Hz, not {EXPECTED_RATE} Hz")
        if int(self.processor.max_audio_len) < MAX_AUDIO_SECONDS:
            raise ValueError(f"the processor takes {self.processor.max_audio_len} s, not {MAX_AUDIO_SECONDS} s")
        loaded: Any = AudioFlamingo3ForConditionalGeneration.from_pretrained(
            name, revision=commit, dtype=getattr(torch, dtype)
        )
        self.model = loaded.to(device).eval()
        check_module(self.model, dtype, name)
        self.device, self.dtype = device, getattr(torch, dtype)

    def describe(self, samples: numpy.ndarray, prompt: str, max_new_tokens: int) -> Reply:
        """Return the greedy reply to `prompt` about mono 16 kHz `samples`."""
        import torch  # noqa: PLC0415 - loads with the model

        chat = self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "audio", "audio": samples}]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.processor(text=[chat], audio=[samples], sampling_rate=EXPECTED_RATE, return_tensors="pt")
        with torch.inference_mode():
            out = self.model.generate(
                **inputs.to(self.device, dtype=self.dtype), max_new_tokens=max_new_tokens, do_sample=False
            )
        answer = out[:, inputs["input_ids"].shape[1] :]
        [text] = self.processor.batch_decode(answer, skip_special_tokens=True)
        ends = self.model.generation_config.eos_token_id
        return Reply(str(text), cut_off=ran_out(answer[0].tolist(), max_new_tokens, ends))


def ran_out(answer: Sequence[int], limit: int, ends: int | Sequence[int]) -> bool:
    """Return whether the tokens of an `answer` stopped at the `limit` and not at one of the end tokens `ends`."""
    return len(answer) >= limit and answer[-1] not in ([ends] if isinstance(ends, int) else ends)


@dataclass(frozen=True)
class State:
    """A loaded backend: the model, a stub or the loaded one."""

    model: Describer


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`: `model` pinned by its commit, `device` and `dtype`, or `"stub": True`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, BACKEND)
    if model is None:
        return State(StubModel())
    return State(Model(model, str(init.get("device", "cpu")), str(init["dtype"])))


def state_bytes(state: State) -> int:
    """Return the bytes of the loaded model's parameters, 0 for the stub."""
    model = getattr(state.model, "model", None)
    return 0 if model is None else int(sum(p.numel() * p.element_size() for p in model.parameters()))


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one result per item, as `reply.describe_items`.

    `params` holds the task's `prompt` and `max_new_tokens`; the backend takes none of its own.

    Raises:
        ValueError: on an unknown or invalid param.
    """
    DescribeParams.model_validate({k: v for k, v in without_fault(params).items() if k != "backend_params"})
    BackendParams.model_validate(params.get("backend_params", {}))
    faults = injected(params)

    def read(item: dict[str, Any]) -> numpy.ndarray:
        return mono_item_samples(item, faults, EXPECTED_RATE, BACKEND, None)[0]

    return describe_items(BACKEND, state.model, read, items, params)
