"""`audio.describe`: the stub workers, the cut-off rule, the length refusal, and the declarations."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import numpy
import pytest
from senselab._api.packaged import CATALOGUE, packaged_registry
from senselab.audio.tasks.describe import audio_flamingo as worker
from senselab.audio.tasks.describe import (  # noqa: F401 - declares the backend
    audio_flamingo_backend,  # noqa: F401 - declares the backend
    vllm,
    vllm_backend,
)
from senselab.audio.tasks.describe import reply as shared
from senselab.audio.tasks.describe.api import DescribeParams, packaged_settings
from senselab_core.kernel.signals import Audio, PlainText
from senselab_core.kernel.wire import from_wire_form, wire_form

RATE = 16_000
logic = pytest.mark.logic


def _audio(seconds: float = 1.0, channels: int = 1, rate: int = RATE) -> Audio:
    return Audio.from_array(numpy.zeros((channels, round(seconds * rate)), dtype=numpy.float32), rate)


def _params(**given: Any) -> dict[str, Any]:  # noqa: ANN401
    found: dict[str, Any] = DescribeParams.model_validate(given).model_dump(mode="json")
    return found | {"backend_params": {}}


def _run(model: Any, audio: Audio, **params: Any) -> dict[str, Any]:  # noqa: ANN401
    state = worker.State(model) if model is not None else worker.load({"stub": True, "device": "cpu"})
    found: list[dict[str, Any]] = worker.handle(
        state, [{"id": "a", "inputs": {"audio": wire_form(audio)}}], _params(**params)
    )
    return found[0]


class _Canned:
    """A model giving one reply."""

    def __init__(self, reply: shared.Reply) -> None:
        self.reply = reply
        self.asked: list[tuple[str, int]] = []

    def describe(self, samples: numpy.ndarray, prompt: str, max_new_tokens: int) -> shared.Reply:  # noqa: ARG002
        self.asked.append((prompt, samples.size))
        return self.reply


@logic
def test_stub_gives_a_plain_text_for_the_prompt() -> None:
    """The stub answers with a `PlainText`, and the default prompt is the packaged one."""
    result = _run(None, _audio())
    found = from_wire_form(result["outputs"]["description"])
    assert isinstance(found, PlainText) and found.content.startswith("stub description ")
    assert result["notes"][0]["counts"] == {"cut_off": 0}
    assert packaged_settings().prompt == "Generate a detailed caption for the input audio."
    assert packaged_settings().max_new_tokens == 500


@logic
def test_a_cut_off_reply_is_absent_and_counted_never_a_short_answer() -> None:
    """A reply at the token limit gives no text, and the count says it was cut off."""
    result = _run(_Canned(shared.Reply("half an answer", cut_off=True)), _audio())
    assert result["outputs"]["description"] == {
        "format": "absent@1.0",
        "cause_class": "content",
        "cause": "cut-off",
        "source": None,
    }
    assert result["notes"][0]["counts"] == {"cut_off": 1}


@logic
def test_a_reply_past_the_longest_input_is_a_fault() -> None:
    """Audio past the processor's longest input is refused, not cut to its first part."""
    model = _Canned(shared.Reply("ok", cut_off=False))
    result = _run(model, _audio(seconds=shared.MAX_AUDIO_SECONDS + 1))
    assert "error" in result and model.asked == []


@logic
def test_non_mono_and_other_rates_are_faults() -> None:
    """The backend takes mono 16 kHz audio only."""
    assert "error" in _run(None, _audio(channels=2))
    assert "error" in _run(None, _audio(rate=8000))


@logic
@pytest.mark.parametrize("ends", [7, [7, 8]])
def test_ran_out_only_at_the_limit_without_an_end_token(ends: int | list[int]) -> None:
    """An answer of the allowed length ran out unless its last token ends it."""
    assert worker.ran_out([1, 2, 3], 3, ends)
    assert not worker.ran_out([1, 2, 7], 3, ends) and not worker.ran_out([1, 7], 3, ends)


@logic
def test_the_declarations_are_the_default_in_vllm_and_a_host_backend_for_the_other() -> None:
    """Two backends, Qwen3-Omni as default, both mono at 16 kHz, `cut_off` declared."""
    registry = packaged_registry()
    spec = registry.spec("audio.describe")
    backends = {b.name: b for b in registry.backends("audio.describe")}
    assert sorted(backends) == ["audio-flamingo-3", "vllm"]
    assert backends["audio-flamingo-3"].env.kind == "host" and backends["vllm"].env.kind != "host"
    assert all((b.audio_channels, b.audio_rate) == (1, RATE) for b in backends.values())
    assert spec.reply_changes == {"cut_off": "replies that ended at `max_new_tokens`"}
    assert CATALOGUE.default("audio.describe").id == vllm.QWEN3_OMNI
    other = CATALOGUE.entry(worker.MODEL_ID)
    assert other.revision == "7d4bae64ee29878af6504ae6f6bb3e40492838ad"
    assert other.license.commercial_use == "no" and not other.license.gated


@logic
def test_the_vllm_stub_answers_and_refuses_audio_past_the_longest_input() -> None:
    """The default backend gives a text for a recording, and a fault that names the limit for a longer one."""
    state = vllm.load({"stub": True, "device": "cpu"})
    items = [
        {"id": name, "inputs": {"audio": wire_form(_audio(seconds))}}
        for name, seconds in (("short", 1), ("long", shared.MAX_AUDIO_SECONDS + 1))
    ]
    params = _params() | {"backend_params": {"settings": {}}}
    short, long = vllm.handle(state, items, params)
    assert from_wire_form(short["outputs"]["description"]).content.startswith("stub description ")
    assert "at most 600 s" in str(long["error"])


@logic
def test_the_vllm_request_holds_the_prompt_and_the_audio_at_16_khz() -> None:
    """The engine is sent the chat prompt of one audio and the question, and the samples with their rate."""
    asked: list[Any] = []

    class Chat:
        def apply_chat_template(self, messages: list[Any], **_: Any) -> str:  # noqa: ANN401
            asked.extend(messages)
            return "chat"

    samples = numpy.zeros(RATE, dtype=numpy.float32)
    request = vllm.engine_request(Chat(), samples, "what is heard?")
    assert request["prompt"] == "chat" and request["multi_modal_data"]["audio"] == (samples, RATE)
    assert asked[0]["content"] == [{"type": "audio"}, {"type": "text", "text": "what is heard?"}]


class _Row:
    """One row of generated tokens, as `answer[0]` gives it."""

    def __init__(self, tokens: list[int]) -> None:
        self._tokens = tokens

    def tolist(self) -> list[int]:
        return self._tokens

    def __getitem__(self, index: int) -> "_Row":  # noqa: ARG002 - one row
        return self


class _Generated:
    """The output of `generate`: one prompt token, then the answer's tokens."""

    def __init__(self, answer: list[int]) -> None:
        self._answer = _Row(answer)

    def __getitem__(self, index: tuple[Any, Any]) -> _Row:  # noqa: ANN401 - a `[:, start:]` slice
        return self._answer


class _Ids:
    """A prompt of one token, with its shape."""

    shape = (1, 1)


class _Inputs(dict[str, Any]):
    """The processor's output: one prompt token, and `.to` keeping it."""

    def to(self, *args: Any, **kwargs: Any) -> "_Inputs":  # noqa: ANN401 - a device and dtype
        return self


class _Processor:
    """A processor with a 600 s longest input, recording how it is called."""

    def __init__(self) -> None:
        self.feature_extractor = SimpleNamespace(sampling_rate=RATE, chunk_length=30.0)
        self.max_audio_len = 600
        self.calls: list[tuple[Any, Any]] = []

    def apply_chat_template(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:  # noqa: ANN401
        return "chat"

    def __call__(self, **kwargs: Any) -> _Inputs:  # noqa: ANN401 - transformers' signature
        self.calls.append((kwargs, None))
        return _Inputs(input_ids=_Ids())

    def batch_decode(self, answer: _Row, **kwargs: Any) -> list[str]:  # noqa: ANN401
        return ["a description"]


def _model(monkeypatch: pytest.MonkeyPatch, answer: list[int]) -> worker.Model:
    """Build `Model` over fake `torch` and `transformers`, answering with `answer` tokens."""
    processor = _Processor()

    class Loaded:
        """The loaded model: greedy generation returning `answer`."""

        config = SimpleNamespace()
        generation_config = SimpleNamespace(eos_token_id=7)

        def parameters(self) -> list[Any]:
            return [SimpleNamespace(dtype="torch.bfloat16", is_floating_point=lambda: True)]

        def to(self, _: str) -> "Loaded":
            return self

        def eval(self) -> "Loaded":
            return self

        def generate(self, **kwargs: Any) -> _Generated:  # noqa: ANN401
            assert kwargs["do_sample"] is False
            return _Generated(answer)

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(bfloat16="bf16", inference_mode=nullcontext),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoProcessor=SimpleNamespace(from_pretrained=lambda *args, **kwargs: processor),
            AudioFlamingo3ForConditionalGeneration=SimpleNamespace(from_pretrained=lambda *args, **kwargs: Loaded()),
        ),
    )
    found = worker.Model({"id": "m", "identity": "c" * 40}, "cpu", "bfloat16")
    assert found.processor is processor
    return found


@logic
def test_the_loaded_model_answers_greedily_at_16_khz(monkeypatch: pytest.MonkeyPatch) -> None:
    """`describe` sends the prompt and the audio to the processor at 16 kHz, and an ended reply is not cut off."""
    model = _model(monkeypatch, [5, 7])
    reply = model.describe(numpy.zeros(RATE, dtype=numpy.float32), "describe it", 10)
    assert reply == shared.Reply("a description", cut_off=False)
    assert model.processor.calls[0][0]["sampling_rate"] == RATE


@logic
def test_the_loaded_model_reports_a_reply_at_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tokens of the allowed length with no end token are a cut-off reply."""
    model = _model(monkeypatch, [5, 6])
    assert model.describe(numpy.zeros(RATE, dtype=numpy.float32), "describe it", 2).cut_off


@logic
def test_a_blank_prompt_and_an_empty_reply_are_faults() -> None:
    """A blank prompt is refused by the params; an empty reply is a fault, not an empty text."""
    with pytest.raises(ValueError, match="prompt"):
        DescribeParams.model_validate({"prompt": "  "})
    assert "error" in _run(_Canned(shared.Reply("  ", cut_off=False)), _audio())
