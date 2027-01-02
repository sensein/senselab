"""Token-confidence extraction tests (T026) — pure math over synthetic logits.

These exercise the real tensors, no mocked models: a hand-built logit sequence has
a known entropy and log-probability, so the assertions pin the arithmetic rather
than an implementation detail. The pipeline-capture seam is covered separately
with a stand-in ``generate`` because the alternative is a Whisper download.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from senselab.audio.tasks.speech_to_text.token_confidence import (
    capture_token_confidence,
    merge_confidence_blocks,
    token_confidence_from_logits,
    whisper_token_ids,
)


def _uniform_logits(vocab: int) -> torch.Tensor:
    """One step of a perfectly flat distribution → entropy = log(vocab)."""
    return torch.zeros(1, vocab)


def _peaked_logits(vocab: int, token_id: int, magnitude: float = 30.0) -> torch.Tensor:
    """One step that is all but deterministic on ``token_id`` → entropy ≈ 0."""
    logits = torch.full((1, vocab), -magnitude)
    logits[0, token_id] = magnitude
    return logits


# ── Entropy ───────────────────────────────────────────────────────────


def test_uniform_distribution_yields_max_entropy() -> None:
    """A flat softmax over V tokens has entropy exactly log(V) nats."""
    vocab = 8
    out = token_confidence_from_logits(logits=[_uniform_logits(vocab)], sequences=torch.tensor([[3]]))
    assert out[0]["token_entropy"] == [pytest.approx(math.log(vocab), abs=1e-5)]


def test_peaked_distribution_yields_near_zero_entropy() -> None:
    """A near-deterministic step carries almost no entropy."""
    out = token_confidence_from_logits(logits=[_peaked_logits(8, 5)], sequences=torch.tensor([[5]]))
    assert out[0]["token_entropy"][0] == pytest.approx(0.0, abs=1e-6)


def test_entropy_reported_per_generated_token() -> None:
    """One entropy per decoding step, in order."""
    logits = [_peaked_logits(8, 1), _uniform_logits(8), _peaked_logits(8, 2)]
    out = token_confidence_from_logits(logits=logits, sequences=torch.tensor([[1, 4, 2]]))
    entropies = out[0]["token_entropy"]
    assert len(entropies) == 3
    assert entropies[0] == pytest.approx(0.0, abs=1e-6)
    assert entropies[1] == pytest.approx(math.log(8), abs=1e-5)
    assert entropies[2] == pytest.approx(0.0, abs=1e-6)


# ── avg_logprob ───────────────────────────────────────────────────────


def test_avg_logprob_of_confident_sequence_near_zero() -> None:
    """Picking the peaked token every step → log p ≈ 0."""
    logits = [_peaked_logits(8, 1), _peaked_logits(8, 2)]
    out = token_confidence_from_logits(logits=logits, sequences=torch.tensor([[1, 2]]))
    assert out[0]["avg_logprob"] == pytest.approx(0.0, abs=1e-6)


def test_avg_logprob_of_uniform_sequence_is_negative_log_vocab() -> None:
    """Under a flat distribution every chosen token has log p = -log(V)."""
    vocab = 4
    logits = [_uniform_logits(vocab), _uniform_logits(vocab)]
    out = token_confidence_from_logits(logits=logits, sequences=torch.tensor([[0, 3]]))
    assert out[0]["avg_logprob"] == pytest.approx(-math.log(vocab), abs=1e-5)


def test_special_tokens_excluded_from_avg_logprob() -> None:
    """Forced/special ids don't dilute the transcript's own confidence."""
    vocab = 4
    # Step 0 is a special token drawn from a flat distribution; step 1 is real
    # and fully confident. Skipping the special leaves avg_logprob ≈ 0.
    logits = [_uniform_logits(vocab), _peaked_logits(vocab, 2)]
    out = token_confidence_from_logits(
        logits=logits,
        sequences=torch.tensor([[0, 2]]),
        special_token_ids={0},
    )
    assert out[0]["avg_logprob"] == pytest.approx(0.0, abs=1e-6)
    # Entropy is still reported for every step — only avg_logprob filters.
    assert len(out[0]["token_entropy"]) == 2


def test_all_special_tokens_yields_none_avg_logprob() -> None:
    """No real tokens → no honest avg_logprob to report."""
    out = token_confidence_from_logits(
        logits=[_uniform_logits(4)],
        sequences=torch.tensor([[0]]),
        special_token_ids={0},
    )
    assert out[0]["avg_logprob"] is None


# ── no_speech_prob ────────────────────────────────────────────────────

_START, _NO_SPEECH, _VOCAB = 1, 3, 8


class _Decoder(torch.nn.Module):
    """A Whisper stand-in whose no-speech share at the start token is set per window."""

    def __init__(self, windows: list[list[float]], prefix: tuple[int, ...] = ()) -> None:
        super().__init__()
        self.generation_config = SimpleNamespace(decoder_start_token_id=_START)
        self.windows = windows  # one list of shares (one per batch row) for each forward prompt
        self.prefix = prefix

    def forward(self, decoder_input_ids: torch.Tensor, shares: list[float] | None = None) -> SimpleNamespace:
        logits = torch.zeros(*decoder_input_ids.shape, _VOCAB)
        if shares is not None:
            position = len(self.prefix)
            for row, share in enumerate(shares):
                logits[row, position, _NO_SPEECH] = math.log(share * (_VOCAB - 1) / (1 - share))
        return SimpleNamespace(logits=logits)

    def generate(self, **kwargs: object) -> _FakeGenerateOutput:
        rows = len(self.windows[0])
        for shares in self.windows:
            prompt = torch.tensor([[*self.prefix, _START, 2]] * rows)
            self(decoder_input_ids=prompt, shares=shares)
            self(decoder_input_ids=torch.full((rows, 1), 4))  # a later step has no start token
        return _FakeGenerateOutput(
            sequences=torch.full((rows, 1), 4), logits=(torch.cat([_peaked_logits(_VOCAB, 4)] * rows),)
        )


def _captured_shares(model: torch.nn.Module) -> list[object]:
    pipe = SimpleNamespace(model=model)
    with capture_token_confidence(pipe, no_speech_token_id=_NO_SPEECH) as captured:
        model.generate()
    assert not model._forward_hooks, "the hook is removed on exit"
    return [block["no_speech_prob"] for block in captured]


def test_no_speech_prob_read_at_the_start_token_not_the_generated_step() -> None:
    """The share comes from the start token's position, not from the first generated step."""
    assert _captured_shares(_Decoder([[0.25]])) == [pytest.approx(0.25, abs=1e-5)]


def test_no_speech_prob_found_behind_a_previous_text_prompt() -> None:
    """A window conditioned on earlier text has the start token further in."""
    assert _captured_shares(_Decoder([[0.3]], prefix=(5, 6))) == [pytest.approx(0.3, abs=1e-5)]


def test_no_speech_prob_is_the_least_over_windows() -> None:
    """One silent window does not make the recording silent."""
    assert _captured_shares(_Decoder([[0.9], [0.1], [0.95]])) == [pytest.approx(0.1, abs=1e-5)]


def test_no_speech_prob_per_batch_row() -> None:
    """A batched call gives each row its own share."""
    assert _captured_shares(_Decoder([[0.2, 0.7]])) == [
        pytest.approx(0.2, abs=1e-5),
        pytest.approx(0.7, abs=1e-5),
    ]


def test_no_speech_prob_none_when_it_cannot_be_read() -> None:
    """A model whose forward calls cannot be observed reports None."""
    pipe = _FakePipe()
    with capture_token_confidence(pipe, no_speech_token_id=_NO_SPEECH) as captured:
        pipe.model.generate(inputs=torch.zeros(1, 4))
    assert captured[0]["no_speech_prob"] is None


# ── Per-window release ───────────────────────────────────────────────

_END = 7


class _Encoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.asked: list[object] = []

    def forward(self, output_attentions: bool = False) -> None:
        self.asked.append(output_attentions)


class _WindowedModel:
    """A Whisper stand-in that decodes windows through ``generate_with_fallback`` and keeps their outputs."""

    def __init__(self, windows: int, ends: bool = True) -> None:
        self.windows, self.ends = windows, ends
        self.encoder = _Encoder()
        self.segments: list[dict] = []

    def get_encoder(self) -> _Encoder:
        return self.encoder

    def generate_with_fallback(self, generation_config: object) -> tuple:
        window = {
            "sequences": torch.tensor([1, 2, 4, _END if self.ends else 4]),
            "token_timestamps": torch.zeros(4),
            "logits": [_peaked_logits(8, 4).squeeze(0), _uniform_logits(8).squeeze(0)],
            "scores": [torch.zeros(1000)],
            "cross_attentions": ((torch.zeros(1000),),),
            "decoder_attentions": ((torch.zeros(1000),),),
        }
        return None, [window], [False], [False], dict

    def generate(self, **kwargs: object) -> _FakeGenerateOutput:
        self.encoder(output_attentions=True)
        config = SimpleNamespace(eos_token_id=_END, return_timestamps=True)
        self.segments = []
        for _ in range(self.windows):
            _, [window], *_ = self.generate_with_fallback(generation_config=config)
            self.segments += [{"result": window}, {"result": window}]
        return _FakeGenerateOutput(sequences=torch.tensor([[4]]), segments=[self.segments])


def _tensor_bytes(value: object, seen: set[int]) -> int:
    if isinstance(value, torch.Tensor):
        if id(value) in seen:
            return 0
        seen.add(id(value))
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        value = list(value.values())
    return sum(_tensor_bytes(v, seen) for v in value) if isinstance(value, (list, tuple)) else 0


def _decode(windows: int, **kwargs: object) -> tuple[_WindowedModel, list[dict]]:
    model = _WindowedModel(windows, **kwargs)  # type: ignore[arg-type]
    at_limit: list[int] = []
    with capture_token_confidence(SimpleNamespace(model=model), at_limit=at_limit) as captured:
        model.generate()
    assert len(at_limit) == (0 if model.ends else windows)
    return model, captured


def test_kept_tensors_do_not_grow_with_the_windows() -> None:
    """Each further window keeps only its tokens and token times."""
    two, eight = _decode(2)[0], _decode(8)[0]
    tokens_and_times = 4 * 8 + 4 * 4
    assert _tensor_bytes(eight.segments, set()) - _tensor_bytes(two.segments, set()) == 6 * tokens_and_times


def test_released_windows_keep_their_confidence() -> None:
    """Confidence made before the release is what the windows' logits give, once per segment."""
    _, [block] = _decode(2)
    assert block["token_entropy"] == [pytest.approx(0.0, abs=1e-6), pytest.approx(math.log(8), abs=1e-5)] * 4


def test_window_without_an_end_token_is_counted() -> None:
    """A decode that stopped at the token limit is reported."""
    _decode(3, ends=False)


def test_encoder_attentions_are_off_only_during_capture() -> None:
    """The encoder is told to return no attentions, and the hook is removed on exit."""
    model, _ = _decode(1)
    model.encoder(output_attentions=True)
    assert model.encoder.asked == [False, True]
    assert "generate_with_fallback" not in model.__dict__


# ── Batch + alignment ─────────────────────────────────────────────────


def test_batch_items_scored_independently() -> None:
    """Each batch row gets its own confidence block."""
    vocab = 8
    step0 = torch.cat([_peaked_logits(vocab, 1), _uniform_logits(vocab)], dim=0)
    out = token_confidence_from_logits(logits=[step0], sequences=torch.tensor([[1], [4]]))
    assert len(out) == 2
    assert out[0]["token_entropy"][0] == pytest.approx(0.0, abs=1e-6)
    assert out[1]["token_entropy"][0] == pytest.approx(math.log(vocab), abs=1e-5)


def test_forced_prefix_tokens_ignored_when_sequences_longer_than_logits() -> None:
    """Encoder-decoder sequences carry a forced prefix; only the tail is scored.

    ``sequences`` here is 4 long but only 2 decoding steps were recorded, so the
    scored tokens must be the final 2 — mirroring HF's transition-score alignment.
    """
    vocab = 8
    logits = [_peaked_logits(vocab, 6), _peaked_logits(vocab, 7)]
    out = token_confidence_from_logits(logits=logits, sequences=torch.tensor([[1, 2, 6, 7]]))
    # If alignment were wrong the chosen ids would be 1,2 (flat → very negative).
    assert out[0]["avg_logprob"] == pytest.approx(0.0, abs=1e-6)


def test_empty_logits_returns_none_fields() -> None:
    """A generate call that produced no scored steps degrades to None."""
    out = token_confidence_from_logits(logits=[], sequences=torch.tensor([[1, 2]]))
    assert out[0]["token_entropy"] is None
    assert out[0]["avg_logprob"] is None


# ── Pipeline capture seam ─────────────────────────────────────────────


class _FakeGenerateOutput(dict):
    """Stands in for a transformers ModelOutput (dict-like with attributes)."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.__dict__.update(kwargs)


class _FakeModel:
    """Minimal model whose ``generate`` returns logits alongside sequences."""

    def __init__(self) -> None:
        self.seen_kwargs: dict[str, object] = {}

    def generate(self, **kwargs: object) -> _FakeGenerateOutput:
        self.seen_kwargs = kwargs
        return _FakeGenerateOutput(
            sequences=torch.tensor([[4]]),
            logits=(_peaked_logits(8, 4),),
        )


class _FakePipe:
    def __init__(self) -> None:
        self.model = _FakeModel()


def test_capture_requests_logits_and_collects_confidence() -> None:
    """The seam turns on logit output and harvests one block per generate call."""
    pipe = _FakePipe()
    with capture_token_confidence(pipe, no_speech_token_id=None) as captured:
        pipe.model.generate(inputs=torch.zeros(1, 4))
    assert pipe.model.seen_kwargs["output_logits"] is True
    assert pipe.model.seen_kwargs["return_dict_in_generate"] is True
    assert len(captured) == 1
    assert captured[0]["avg_logprob"] == pytest.approx(0.0, abs=1e-6)


def test_capture_restores_original_generate() -> None:
    """The wrapper is removed on exit — no lasting mutation of the pipeline.

    Asserted behaviorally (does generate still inject ``output_logits``?) rather
    than by object speaker, since attribute access rebuilds a bound method each
    time and an speaker check could never hold.
    """
    pipe = _FakePipe()
    with capture_token_confidence(pipe, no_speech_token_id=None):
        pipe.model.generate(inputs=torch.zeros(1, 4))
        assert pipe.model.seen_kwargs["output_logits"] is True
    pipe.model.seen_kwargs = {}
    pipe.model.generate(inputs=torch.zeros(1, 4))
    assert "output_logits" not in pipe.model.seen_kwargs


def test_capture_tolerates_backend_without_logits() -> None:
    """A backend that ignores output_logits yields no confidence, not a crash."""

    class _SilentModel:
        """Returns a bare tensor, as a backend that ignores ``output_logits`` would."""

        def __init__(self) -> None:
            self.seen_kwargs: dict[str, object] = {}

        def generate(self, **kwargs: object) -> torch.Tensor:
            self.seen_kwargs = kwargs
            return torch.tensor([[1, 2]])

    pipe = _FakePipe()
    pipe.model = _SilentModel()  # type: ignore[assignment]
    with capture_token_confidence(pipe, no_speech_token_id=None) as captured:
        pipe.model.generate(inputs=torch.zeros(1, 4))
    assert captured == []


# ── Real Whisper shapes (long-form / return_timestamps="word") ────────
#     Verified against transformers 5.5.4 + openai/whisper-tiny: the top-level
#     generate output carries only ('sequences', 'token_timestamps', 'segments'),
#     and each segments[batch][seg]["result"] holds 1-D logits (vocab,) and 1-D
#     sequences (seq_len,) — not the batched 2-D shapes.


def test_one_dimensional_logits_and_sequences_supported() -> None:
    """Long-form per-segment results come back unbatched; treat them as batch of 1."""
    vocab = 8
    out = token_confidence_from_logits(
        logits=[_peaked_logits(vocab, 5).squeeze(0)],  # (vocab,)
        sequences=torch.tensor([5]),  # (seq_len,)
    )
    assert len(out) == 1
    assert out[0]["avg_logprob"] == pytest.approx(0.0, abs=1e-6)
    assert out[0]["token_entropy"][0] == pytest.approx(0.0, abs=1e-6)


def test_one_dimensional_alignment_drops_forced_prefix() -> None:
    """The unbatched path must apply the same trailing-token alignment."""
    vocab = 8
    out = token_confidence_from_logits(
        logits=[_peaked_logits(vocab, 6).squeeze(0), _peaked_logits(vocab, 7).squeeze(0)],
        sequences=torch.tensor([1, 2, 6, 7]),
    )
    assert out[0]["avg_logprob"] == pytest.approx(0.0, abs=1e-6)


def test_merge_confidence_blocks_combines_segments() -> None:
    """Entropies concatenate, log-probs average, no-speech takes the least."""
    merged = merge_confidence_blocks(
        [
            {"token_entropy": [0.0, 1.0], "avg_logprob": -0.2, "no_speech_prob": 0.1},
            {"token_entropy": [2.0], "avg_logprob": -0.4, "no_speech_prob": 0.7},
        ]
    )
    assert merged["token_entropy"] == [0.0, 1.0, 2.0]
    assert merged["avg_logprob"] == pytest.approx(-0.3)
    assert merged["no_speech_prob"] == pytest.approx(0.1)


def test_merge_confidence_blocks_all_none() -> None:
    """Nothing to merge → all-None block rather than zeros."""
    merged = merge_confidence_blocks([{"token_entropy": None, "avg_logprob": None, "no_speech_prob": None}])
    assert merged == {"token_entropy": None, "avg_logprob": None, "no_speech_prob": None}


class _LongFormModel:
    """Mimics Whisper's long-form output: no top-level logits, results under segments."""

    def __init__(self) -> None:
        self.seen_kwargs: dict[str, object] = {}

    def generate(self, **kwargs: object) -> _FakeGenerateOutput:
        self.seen_kwargs = kwargs
        segment = {
            "result": {
                "sequences": torch.tensor([1, 2, 4]),
                "logits": [_peaked_logits(8, 4).squeeze(0)],
            }
        }
        other = {
            "result": {
                "sequences": torch.tensor([1, 2, 6]),
                "logits": [_uniform_logits(8).squeeze(0)],
            }
        }
        return _FakeGenerateOutput(
            sequences=torch.tensor([[1, 2, 4, 6]]),
            token_timestamps=torch.zeros(1, 4),
            segments=[[segment, other]],
        )


def test_capture_extracts_from_longform_segments() -> None:
    """One merged block per batch item, harvested out of the segments nesting."""
    pipe = _FakePipe()
    pipe.model = _LongFormModel()  # type: ignore[assignment]
    with capture_token_confidence(pipe, no_speech_token_id=None) as captured:
        pipe.model.generate(inputs=torch.zeros(1, 4))
    assert len(captured) == 1, "one batch item → one merged confidence block"
    entropies = captured[0]["token_entropy"]
    assert entropies is not None and len(entropies) == 2  # one per segment step
    assert entropies[0] == pytest.approx(0.0, abs=1e-6)  # peaked segment
    assert entropies[1] == pytest.approx(math.log(8), abs=1e-5)  # uniform segment


# ── <|nospeech|> id resolution ────────────────────────────────────────
#     Vocab spelling differs across Whisper releases: openai/whisper-tiny uses
#     "<|nocaptions|>" (50362) and maps "<|nospeech|>" to the *unk* id (50257).
#     Verified directly against the checkpoint's tokenizer.


class _Tokenizer:
    def __init__(self, mapping: dict[str, int], unk_token_id: int | None = 50257) -> None:
        self._mapping = mapping
        self.unk_token_id = unk_token_id
        self.all_special_ids = [1, 2, 3]

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self._mapping.get(token, self.unk_token_id)


class _TokenizerPipe:
    def __init__(self, tokenizer: object, generation_config: object = None) -> None:
        self.tokenizer = tokenizer
        self.model = SimpleNamespace(generation_config=generation_config)


def test_nospeech_id_falls_back_to_nocaptions_spelling() -> None:
    """whisper-tiny's real layout: <|nospeech|> is unk, <|nocaptions|> is the token."""
    pipe = _TokenizerPipe(_Tokenizer({"<|nocaptions|>": 50362}))
    no_speech_id, special_ids = whisper_token_ids(pipe)
    assert no_speech_id == 50362
    assert special_ids == {1, 2, 3}


def test_nospeech_id_prefers_canonical_spelling() -> None:
    """When both exist, the canonical <|nospeech|> wins."""
    pipe = _TokenizerPipe(_Tokenizer({"<|nospeech|>": 50361, "<|nocaptions|>": 50362}))
    assert whisper_token_ids(pipe)[0] == 50361


def test_nospeech_id_prefers_generation_config() -> None:
    """An explicit generation_config value beats tokenizer lookup."""
    pipe = _TokenizerPipe(
        _Tokenizer({"<|nocaptions|>": 50362}),
        generation_config=SimpleNamespace(no_speech_token_id=99),
    )
    assert whisper_token_ids(pipe)[0] == 99


def test_nospeech_id_none_when_no_spelling_matches() -> None:
    """A non-Whisper tokenizer yields None rather than the unk id."""
    pipe = _TokenizerPipe(_Tokenizer({}))
    assert whisper_token_ids(pipe)[0] is None


def test_nospeech_id_none_without_tokenizer() -> None:
    """CTC/other backends without a tokenizer degrade to (None, None)."""
    assert whisper_token_ids(SimpleNamespace(tokenizer=None)) == (None, None)


# ── Return-type preservation (regression: CI cpu-tests) ───────────────
#     Injecting return_dict_in_generate=True changes what generate hands back.
#     Pipelines that never asked for a dict then treat a ModelOutput as a tensor
#     ("'ModelOutput' object has no attribute 'dtype'"), so the seam must restore
#     the type the caller would have received.


def test_capture_preserves_tensor_return_type() -> None:
    """Caller didn't request a dict → it must still receive the bare tensor."""
    pipe = _FakePipe()
    with capture_token_confidence(pipe, no_speech_token_id=None) as captured:
        result = pipe.model.generate(inputs=torch.zeros(1, 4))
    assert isinstance(result, torch.Tensor), "pipeline must not be handed a ModelOutput"
    assert result.tolist() == [[4]]
    assert len(captured) == 1, "confidence is still harvested"


def test_capture_preserves_dict_when_caller_requested_it() -> None:
    """Caller asked for dict output (Whisper word timestamps) → keep the dict."""
    pipe = _FakePipe()
    with capture_token_confidence(pipe, no_speech_token_id=None) as captured:
        result = pipe.model.generate(inputs=torch.zeros(1, 4), return_token_timestamps=True)
    assert not isinstance(result, torch.Tensor)
    assert "sequences" in result
    assert len(captured) == 1


def test_capture_leaves_unrecognized_result_untouched() -> None:
    """A stand-in (Mock-like) generate result passes through unchanged."""

    class _OpaqueModel:
        def generate(self, **kwargs: object) -> str:
            return "opaque"

    pipe = _FakePipe()
    pipe.model = _OpaqueModel()  # type: ignore[assignment]
    with capture_token_confidence(pipe, no_speech_token_id=None):
        assert pipe.model.generate(inputs=None) == "opaque"


def test_special_ids_ignored_when_not_iterable() -> None:
    """A Mock tokenizer must not blow up id resolution (CI regression)."""

    class _MockLike:
        unk_token_id = 0
        all_special_ids = object()  # not iterable, as Mock attributes are

        def convert_tokens_to_ids(self, token: str) -> object:
            return object()

    no_speech_id, special_ids = whisper_token_ids(_TokenizerPipe(_MockLike()))
    assert no_speech_id is None
    assert special_ids is None
