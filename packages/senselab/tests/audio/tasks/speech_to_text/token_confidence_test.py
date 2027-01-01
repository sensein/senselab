"""Token confidence: entropy and no-speech probability scored from raw logits, as `avg_logprob` is."""

import math
from types import SimpleNamespace
from typing import Any

import numpy
import pytest
from limited_whisper_fixture import Limited
from senselab.audio.tasks.speech_to_text import huggingface as hf
from senselab.audio.tasks.speech_to_text.token_confidence import (
    _harvest,
    capture_token_confidence,
    logprob_block,
    merge_confidence_blocks,
    no_speech_token_id,
    token_confidence_from_logits,
)
from senselab_core.kernel.results import Transcript
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form


def _uniform(vocab: int, batch: int = 1) -> Any:  # noqa: ANN401 - a torch tensor, imported in the body
    torch = pytest.importorskip("torch")
    return torch.zeros(batch, vocab)


def _peaked(vocab: int, token: int, magnitude: float = 30.0) -> Any:  # noqa: ANN401 - a torch tensor
    torch = pytest.importorskip("torch")
    logits = torch.full((1, vocab), -magnitude)
    logits[0, token] = magnitude
    return logits


@pytest.mark.env
def test_entropy_is_the_natural_log_softmax_entropy_of_each_step() -> None:
    """A flat distribution over `vocab` tokens has entropy `log(vocab)` nats; a peaked one has entropy near 0."""
    torch = pytest.importorskip("torch")
    [block] = token_confidence_from_logits(
        logits=[_uniform(8), _peaked(8, 5)],
        sequences=torch.tensor([[1, 5]]),
    )
    assert block["token_entropy"] == pytest.approx([math.log(8), 0.0], abs=1e-5)
    assert block["tokens"] == [1, 5] and len(block["token_logprob"]) == len(block["token_entropy"])


@pytest.mark.env
def test_token_confidence_from_logits_gives_no_no_speech_prob() -> None:
    """`no_speech_prob` comes from the start-token position, not from a generated step, so scored steps give none."""
    torch = pytest.importorskip("torch")
    [block] = token_confidence_from_logits(
        logits=[torch.zeros(1, 4), _peaked(4, 1)],
        sequences=torch.tensor([[2, 1]]),
    )
    assert block["no_speech_prob"] is None
    assert block["token_entropy"] == pytest.approx([math.log(4), 0.0], abs=1e-5)


@pytest.mark.env
def test_entropy_is_reported_for_special_tokens_while_avg_logprob_excludes_them() -> None:
    """Every scored step has an entropy, as before; `avg_logprob` still excludes special tokens."""
    torch = pytest.importorskip("torch")
    [block] = token_confidence_from_logits(
        logits=[_uniform(4), _peaked(4, 2)],
        sequences=torch.tensor([[0, 2]]),
        special_token_ids={0},
    )
    assert block["token_entropy"] == pytest.approx([math.log(4), 0.0], abs=1e-5)
    assert block["avg_logprob"] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.env
def test_logits_of_another_batch_size_give_no_scores() -> None:
    """Beam-expanded logits hold one row per beam, not one per batch row: scoring them as batch rows would mix beams."""
    torch = pytest.importorskip("torch")
    [block] = token_confidence_from_logits(
        logits=[torch.cat([_uniform(4), _peaked(4, 1)]), torch.zeros(1, 4)],
        sequences=torch.tensor([[1, 2]]),
    )
    assert block == {
        "avg_logprob": None,
        "tokens": None,
        "token_logprob": None,
        "token_entropy": None,
        "no_speech_prob": None,
    }


@pytest.mark.env
def test_empty_logits_give_no_entropy_or_no_speech() -> None:
    """A call with no scored steps degrades to None for the new scores as for `avg_logprob`."""
    torch = pytest.importorskip("torch")
    [block] = token_confidence_from_logits(logits=[], sequences=torch.tensor([[1, 2]]))
    assert block == {
        "avg_logprob": None,
        "tokens": None,
        "token_logprob": None,
        "token_entropy": None,
        "no_speech_prob": None,
    }


@pytest.mark.logic
def test_logprob_block_holds_entropy_and_no_speech_when_given() -> None:
    """`logprob_block` passes the new scores through aligned with `tokens`; it gives none by default."""
    assert logprob_block([1, 2], [-0.1, -0.2]) == {
        "avg_logprob": pytest.approx(-0.15),
        "tokens": [1, 2],
        "token_logprob": [-0.1, -0.2],
        "token_entropy": None,
        "no_speech_prob": None,
    }
    block = logprob_block([1], [-0.5], token_entropy=[0.25], no_speech_prob=0.1)
    assert block["token_entropy"] == [0.25] and block["no_speech_prob"] == 0.1
    with pytest.raises(ValueError, match="token_entropy"):
        logprob_block([1, 2], [-0.1, -0.2], token_entropy=[0.25])


@pytest.mark.logic
def test_merge_concatenates_entropy_and_takes_the_least_no_speech() -> None:
    """Entropy concatenates in window order; `no_speech_prob` is the least of the windows."""
    merged = merge_confidence_blocks(
        [
            {
                "tokens": [1],
                "token_logprob": [-1.0],
                "avg_logprob": -1.0,
                "token_entropy": [0.5],
                "no_speech_prob": 0.1,
            },
            {
                "tokens": [2],
                "token_logprob": [-3.0],
                "avg_logprob": -3.0,
                "token_entropy": [1.5],
                "no_speech_prob": 0.7,
            },
        ]
    )
    assert merged["token_entropy"] == [0.5, 1.5]
    assert merged["no_speech_prob"] == pytest.approx(0.1)
    assert merged["avg_logprob"] == pytest.approx(-2.0)


@pytest.mark.logic
def test_merge_gives_no_entropy_when_a_window_has_none() -> None:
    """A merged entropy list must align with the merged tokens, so one window without one gives none."""
    merged = merge_confidence_blocks(
        [
            {
                "tokens": [1],
                "token_logprob": [-1.0],
                "avg_logprob": -1.0,
                "token_entropy": [0.5],
                "no_speech_prob": 0.1,
            },
            {
                "tokens": [2],
                "token_logprob": [-3.0],
                "avg_logprob": -3.0,
                "token_entropy": None,
                "no_speech_prob": None,
            },
        ]
    )
    assert merged["token_entropy"] is None and merged["no_speech_prob"] == pytest.approx(0.1)
    assert (
        merge_confidence_blocks(
            [
                {
                    "tokens": None,
                    "token_logprob": None,
                    "avg_logprob": None,
                    "token_entropy": None,
                    "no_speech_prob": None,
                }
            ]
        )["token_entropy"]
        is None
    )


class _Tokenizer:
    """A tokenizer stand-in: token strings map to ids, unknown ones to `unk_token_id`."""

    def __init__(self, mapping: dict[str, int], unk_token_id: int = 50257) -> None:
        self._mapping, self.unk_token_id = mapping, unk_token_id

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._mapping.get(token, self.unk_token_id)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("tokenizer", "config", "want"),
    [
        (_Tokenizer({"<" + "|nocaptions|" + ">": 50362}), None, 50362),
        (_Tokenizer({"<" + "|nospeech|" + ">": 50361, "<" + "|nocaptions|" + ">": 50362}), None, 50361),
        (_Tokenizer({"<" + "|nospeech|" + ">": 111}), SimpleNamespace(no_timestamps_token_id=50362), 50361),
        (_Tokenizer({}), SimpleNamespace(no_timestamps_token_id=50362, no_speech_token_id=99), 50361),
        (_Tokenizer({"<" + "|nospeech|" + ">": 50361}), SimpleNamespace(no_speech_token_id=99), 50361),
        (_Tokenizer({"<" + "|nospeech|" + ">": 50361}), SimpleNamespace(no_timestamps_token_id="50362"), 50361),
        (_Tokenizer({"<" + "|nocaptions|" + ">": 50362}), SimpleNamespace(), 50362),
        (_Tokenizer({}), None, None),
    ],
    ids=[
        "nocaptions-fallback",
        "nospeech-wins",
        "no-timestamps-minus-one",
        "no-timestamps-beats-removed-attribute",
        "removed-attribute-ignored",
        "non-int-no-timestamps-falls-through",
        "empty-config-falls-through",
        "no-spelling",
    ],
)
def test_no_speech_token_id_from_a_whisper_pipe(tokenizer: Any, config: Any, want: int | None) -> None:  # noqa: ANN401
    """The id is `no_timestamps_token_id` minus one, else the `nospeech` name, else the `nocaptions` name."""
    pipe = SimpleNamespace(tokenizer=tokenizer, model=SimpleNamespace(generation_config=config))
    assert no_speech_token_id(pipe) == want
    assert no_speech_token_id(SimpleNamespace(tokenizer=None)) is None


class _FakeGenerateOutput(dict[str, Any]):
    """A transformers `ModelOutput` stand-in: dict-like with attributes."""

    def __init__(self, **kwargs: Any) -> None:  # noqa: ANN401 - a ModelOutput's fields
        super().__init__(kwargs)
        self.__dict__.update(kwargs)


class _SegmentsModel:
    """A Whisper long-form stand-in: no top-level logits, one decode under `segments` for two chunks."""

    def __init__(self) -> None:
        self.calls = 0
        self.generation_config = SimpleNamespace(eos_token_id=99, no_timestamps_token_id=50)

    def generate(self, **kwargs: Any) -> _FakeGenerateOutput:  # noqa: ANN401 - a model's `generate`
        torch = pytest.importorskip("torch")
        self.calls += 1
        inner = {
            "sequences": torch.tensor([1, 2, 4, 6]),
            "logits": [_peaked(8, 4).squeeze(0), _uniform(8).squeeze(0)],
        }
        return _FakeGenerateOutput(
            sequences=torch.tensor([[1, 2, 4, 6]]),
            segments=[[{"result": inner, "idxs": [2, 3]}, {"result": inner, "idxs": [3, 4]}]],
        )


@pytest.mark.env
def test_harvest_scores_one_decode_once_and_keeps_its_entropy() -> None:
    """Two chunks cut from one decode are scored once; the kept tokens carry the decode's entropy."""
    pipe = SimpleNamespace(model=_SegmentsModel())
    with capture_token_confidence(pipe) as blocks:
        pipe.model.generate()
    [block] = blocks
    assert block["tokens"] == [4, 6]
    assert block["token_entropy"] == pytest.approx([0.0, math.log(8)], abs=1e-5)
    assert block["no_speech_prob"] is None


@pytest.mark.env
def test_harvest_gives_no_no_speech_for_a_chunk_after_the_first_token() -> None:
    """`_used` no longer reads a no-speech value from a scored decode, so a chunk after the first token has none."""
    torch = pytest.importorskip("torch")
    inner = {"sequences": torch.tensor([1, 2, 4, 6]), "logits": [_peaked(8, 4).squeeze(0), _uniform(8).squeeze(0)]}
    result = _FakeGenerateOutput(sequences=torch.tensor([[1, 2, 4, 6]]), segments=[[{"result": inner, "idxs": [3, 4]}]])
    [block] = _harvest(
        result,
        lambda logits, sequences: token_confidence_from_logits(logits=logits, sequences=sequences),
        {4},
    )
    assert block["tokens"] == [6] and block["token_entropy"] == pytest.approx([math.log(8)], abs=1e-5)
    assert block["no_speech_prob"] is None
    assert numpy.isfinite(block["token_entropy"][0])


def _small_whisper(torch: Any, transformers: Any) -> Any:  # noqa: ANN401 - imported by the caller
    """Return an untrained Whisper of one small layer, with the token ids that long recordings need."""
    vocabulary, no_timestamps = 1600, 90
    config = transformers.WhisperConfig(
        vocab_size=vocabulary,
        num_mel_bins=8,
        d_model=16,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=16,
        decoder_ffn_dim=16,
        max_target_positions=64,
        decoder_start_token_id=2,
        bos_token_id=1,
        pad_token_id=1,
        eos_token_id=1,
        suppress_tokens=None,
        begin_suppress_tokens=None,
    )
    model = transformers.WhisperForConditionalGeneration(config).eval()
    settings = {"no_timestamps_token_id": no_timestamps, "max_initial_timestamp_index": 50, "is_multilingual": False}
    for name, value in settings.items():
        setattr(model.generation_config, name, value)
    return model.to(torch.float32)


def _prompt_model(torch: Any) -> Any:  # noqa: ANN401 - a torch module, imported by the caller
    """Return a small torch model: position 0 of a start-token prompt differs from every later position.

    Even rows peak at the no-speech id and odd rows at id 0, so the start-token share is 1.0 for one row and
    0.0 for the other. Later positions, and the generated steps `generate` returns, are uniform: reading
    either gives 0.25 for every row.
    """

    class _Prompt(torch.nn.Module):  # type: ignore[misc]
        START, NO_SPEECH, VOCAB = 1, 3, 8

        def __init__(self) -> None:
            super().__init__()
            self.generation_config = SimpleNamespace(
                decoder_start_token_id=self.START,
                no_timestamps_token_id=self.NO_SPEECH + 1,
                eos_token_id=5,
            )

        def forward(self, *args: Any, decoder_input_ids: Any = None, **kwargs: Any) -> Any:  # noqa: ANN401
            ids = torch.as_tensor(decoder_input_ids)
            logits = torch.zeros(ids.shape[0], ids.shape[1], self.VOCAB)
            if bool((ids[:, 0] == self.START).all()):
                for row in range(ids.shape[0]):
                    logits[row, 0, :] = -30.0
                    logits[row, 0, self.NO_SPEECH if row % 2 == 0 else 0] = 30.0
            return SimpleNamespace(logits=logits)

        def generate(  # noqa: ANN401 - a model's `generate`
            self,
            batch: int = 1,
            language_first: bool = False,
            result_batch: int | None = None,
            fail: bool = False,
            **_: Any,  # noqa: ANN401
        ) -> Any:  # noqa: ANN401
            if language_first:
                self(decoder_input_ids=torch.tensor([[self.START]] * batch))
            self(decoder_input_ids=torch.tensor([[self.START, 2, 6, 7]] * batch))
            self(decoder_input_ids=torch.tensor([[4]] * batch))
            if fail:
                raise RuntimeError("generate failed")
            rows = batch if result_batch is None else result_batch
            return _FakeGenerateOutput(
                sequences=torch.tensor([[self.START, 2, 4, 5]] * rows),
                logits=[torch.zeros(rows, self.VOCAB), torch.zeros(rows, self.VOCAB)],
            )

    return _Prompt()


@pytest.mark.env
def test_no_speech_prob_is_the_start_token_position_for_each_row() -> None:
    """Position 0 of the prompt, not a later column or the first generated step, gives one value per row."""
    torch = pytest.importorskip("torch")
    model = _prompt_model(torch)
    with capture_token_confidence(SimpleNamespace(model=model, tokenizer=None)) as blocks:
        model.generate(batch=2)
    assert [block["no_speech_prob"] for block in blocks] == pytest.approx([1.0, 0.0], abs=1e-5)
    assert [block["tokens"] for block in blocks] == [[4, 5], [4, 5]]
    assert not model._forward_hooks


@pytest.mark.env
def test_no_speech_prob_is_the_same_when_a_language_call_comes_first() -> None:
    """A start-token-only call, as a language detection makes, gives the same value as the prompt call."""
    torch = pytest.importorskip("torch")
    model = _prompt_model(torch)
    with capture_token_confidence(SimpleNamespace(model=model, tokenizer=None)) as blocks:
        model.generate(batch=2, language_first=True)
    assert [block["no_speech_prob"] for block in blocks] == pytest.approx([1.0, 0.0], abs=1e-5)


@pytest.mark.env
def test_no_speech_prob_is_none_when_the_result_has_more_rows_than_the_call() -> None:
    """One forward row cannot be assigned to two result rows, so neither row gets a value of another."""
    torch = pytest.importorskip("torch")
    model = _prompt_model(torch)
    with capture_token_confidence(SimpleNamespace(model=model, tokenizer=None)) as blocks:
        model.generate(batch=1, result_batch=2)
    assert len(blocks) == 2 and all(block["no_speech_prob"] is None for block in blocks)
    assert [block["tokens"] for block in blocks] == [[4, 5], [4, 5]]


@pytest.mark.env
def test_the_hook_is_removed_when_generate_raises() -> None:
    """A failed generate still leaves the model without the forward hook on exit."""
    torch = pytest.importorskip("torch")
    model = _prompt_model(torch)
    with capture_token_confidence(SimpleNamespace(model=model, tokenizer=None)):
        with pytest.raises(RuntimeError, match="generate failed"):
            model.generate(batch=1, fail=True)
    assert not model._forward_hooks


@pytest.mark.env
@pytest.mark.parametrize(("rows", "want"), [(1, 0.25), (2, None)])
def test_a_recording_decoded_in_windows_gets_the_least_of_them(rows: int, want: float | None) -> None:
    """One recording has the least share of its windows; which window is whose is not known of several."""
    torch = pytest.importorskip("torch")
    model = _prompt_model(torch)
    shares = iter([0.5, 0.25, 0.75])

    def forward(*, decoder_input_ids: Any) -> Any:  # noqa: ANN401 - tensors
        share = next(shares)
        logits = torch.full((*decoder_input_ids.shape, model.VOCAB), -torch.inf)
        logits[..., 0], logits[..., model.NO_SPEECH] = math.log(1 - share), math.log(share)
        return SimpleNamespace(logits=logits)

    def generate(**_: Any) -> Any:  # noqa: ANN401 - a model's `generate`
        segments = []
        for _window in range(3):
            model(decoder_input_ids=torch.tensor([[model.START, 2]] * rows))
            result = {"sequences": torch.tensor([4, 5]), "logits": [torch.zeros(model.VOCAB)] * 2}
            segments.append({"idxs": (0, 2), "result": result})
        return {"sequences": torch.tensor([[4, 5]] * rows), "segments": [segments] * rows}

    model.forward, model.generate = forward, generate
    with capture_token_confidence(SimpleNamespace(model=model, tokenizer=None)) as blocks:
        model.generate()
    assert [block["no_speech_prob"] for block in blocks] == [want if want is None else pytest.approx(want)] * rows


@pytest.mark.env
@pytest.mark.parametrize("beams", [1, 3])
def test_a_recording_has_the_same_no_speech_prob_alone_and_in_a_batch(beams: int) -> None:
    """A real, untrained Whisper decodes three lengths together and alone, and gives each the same value."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    model = _small_whisper(torch, transformers)
    # Mel frames: one window, two windows, and three, so that rows leave the batch at different times.
    lengths = (3000, 6000, 9000)
    features = torch.randn(3, model.config.num_mel_bins, max(lengths)) * 5
    mask = torch.stack([(torch.arange(max(lengths)) < n).long() for n in lengths])

    def shares(rows: list[int]) -> list[float | None]:
        with capture_token_confidence(SimpleNamespace(model=model, tokenizer=None)) as blocks:
            model.generate(
                input_features=features[rows][..., : max(lengths[row] for row in rows)],
                attention_mask=mask[rows][..., : max(lengths[row] for row in rows)],
                return_timestamps=True,
                return_segments=True,
                max_new_tokens=6,
                num_beams=beams,
            )
        return [block["no_speech_prob"] for block in blocks]

    alone = [shares([row])[0] for row in range(3)]
    assert None not in alone and len(set(alone)) == 3
    assert shares([0, 1, 2]) == pytest.approx(alone, rel=1e-3)
    assert shares([2, 0, 1]) == pytest.approx([alone[2], alone[0], alone[1]], rel=1e-3)
    assert "generate_with_fallback" not in vars(model) and not model._forward_hooks


@pytest.mark.env
def test_a_model_without_a_no_speech_token_gets_no_hook() -> None:
    """No start or no-speech id in its config: no hook is registered and every block has no value."""
    torch = pytest.importorskip("torch")
    model = _prompt_model(torch)
    model.generation_config = SimpleNamespace(eos_token_id=99)
    with capture_token_confidence(SimpleNamespace(model=model, tokenizer=None)) as blocks:
        assert not model._forward_hooks
        model.generate(batch=1)
    assert [block["no_speech_prob"] for block in blocks] == [None]
    assert not model._forward_hooks


@pytest.mark.logic
def test_time_tokens_are_left_out_of_the_token_entropy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ids above `no_timestamps_token_id` are times, not text, though the tokenizer's special ids lack them."""
    block = {
        "tokens": [1, 2, 50365, 51865],
        "token_logprob": [-0.1, -0.2, -0.3, -0.4],
        "avg_logprob": -0.2,
        "token_entropy": [0.4, 0.8, 2.0, 3.0],
        "no_speech_prob": 0.03,
    }
    monkeypatch.setattr(hf, "_block", lambda *_: block)
    state = hf.State(Limited(10**9), 16000, 20_000_000)
    audio = Audio.from_array(numpy.zeros((1, 1600), numpy.float32), 16000)
    params: dict[str, Any] = {"language": None, "timestamps": "none", "backend_params": {}}
    (result,) = hf.handle(state, [{"id": "0", "inputs": {"audio": audio}}], params)
    transcript = from_wire_form(result["outputs"]["transcript"])
    assert isinstance(transcript, Transcript)
    (segment,) = transcript.segments
    assert segment.token_entropy == pytest.approx((0.4 + 0.8) / 2)
    assert segment.confidence == pytest.approx(math.exp(-0.2))
