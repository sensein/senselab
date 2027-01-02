"""Per-token ASR confidence extraction (feature 20260722-175022, FR-017).

Whisper's decoder knows more about its own uncertainty than the transcript text
reveals: the per-step distribution over the vocabulary is peaked when the model is
sure and flat when it is guessing. That signal is what the asr axis needs —
pairwise transcript disagreement only fires when two backends actually differ,
while token entropy registers a single model's private doubt.

Why a capture seam rather than ``generate_kwargs``:
    Transformers' ``AutomaticSpeechRecognitionPipeline._forward`` keeps only
    ``sequences`` and ``token_timestamps`` from the generate output and drops the
    scores/logits before ``postprocess`` ever sees them. Passing
    ``output_scores=True`` through ``pipe(...)`` therefore has no observable
    effect. :func:`capture_token_confidence` instead wraps ``pipe.model.generate``
    for the duration of one call, reads the logits off the returned
    ``ModelOutput``, and restores the original method afterwards. The pipeline's
    own behavior is untouched — we only observe.

We request ``output_logits`` (raw, pre-processor) rather than ``output_scores``
(post-processor) on purpose: Whisper's logits processors suppress
``<|nospeech|>`` to ``-inf``, which would drive the no-speech probability to a
constant 0, and they distort the entropy of the remaining distribution.

``no_speech_prob`` is not read from the generated steps. It is the share of the
no-speech token at the position of the start token, before the first word, read
by a forward hook on the model.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence
from typing import Any, Optional

import torch

__all__ = [
    "capture_token_confidence",
    "merge_confidence_blocks",
    "token_confidence_from_logits",
    "whisper_token_ids",
]

_NO_SPEECH_TOKEN_SPELLINGS = ("<|nospeech|>", "<|nocaptions|>")
"""Vocabulary spellings of Whisper's no-speech marker, in preference order.

The spelling is not stable across releases: ``openai/whisper-tiny`` ships
``<|nocaptions|>`` (id 50362) and maps ``<|nospeech|>`` to the *unk* id, while other
checkpoints do the reverse. Both are tried, and any hit equal to ``unk_token_id`` is
rejected — otherwise we'd read the probability of an unrelated token.
"""


def whisper_token_ids(pipe: Any) -> tuple[Optional[int], Optional[set]]:  # noqa: ANN401 — a transformers pipeline
    """Resolve ``(no_speech_token_id, special_token_ids)`` for a pipeline's tokenizer.

    Returns ``(None, None)`` for backends without a tokenizer (e.g. raw CTC models),
    which is what makes the confidence fields degrade gracefully (FR-017).

    Args:
        pipe: A transformers pipeline, or any object exposing ``tokenizer`` and
            ``model.generation_config``.

    Returns:
        The ``<|nospeech|>`` vocabulary id (or ``None`` if this backend has none) and
        the set of special-token ids to exclude from ``avg_logprob`` (or ``None``).
    """
    tokenizer = getattr(pipe, "tokenizer", None)
    if tokenizer is None:
        return None, None

    no_speech_id: Optional[int] = None
    generation_config = getattr(getattr(pipe, "model", None), "generation_config", None)
    for attr in ("no_speech_token_id", "no_speech_token"):
        candidate = getattr(generation_config, attr, None)
        if isinstance(candidate, int):
            no_speech_id = candidate
            break

    if no_speech_id is None:
        unk = getattr(tokenizer, "unk_token_id", None)
        for spelling in _NO_SPEECH_TOKEN_SPELLINGS:
            try:
                candidate = tokenizer.convert_tokens_to_ids(spelling)
            except (AttributeError, KeyError, TypeError, ValueError):
                continue
            if isinstance(candidate, int) and candidate != unk:
                no_speech_id = candidate
                break

    # Guard the conversion: a stand-in/Mock tokenizer returns a non-iterable
    # attribute here, and blowing up would fail the whole transcription over a
    # purely additive signal.
    special_ids: Optional[set] = None
    raw_special = getattr(tokenizer, "all_special_ids", None)
    if raw_special is not None:
        try:
            candidates = {int(i) for i in raw_special if isinstance(i, int)}
        except TypeError:
            candidates = set()
        special_ids = candidates or None
    return no_speech_id, special_ids


def merge_confidence_blocks(blocks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Fold several confidence blocks for the *same* transcript into one.

    Used for Whisper long-form, where one transcript is produced by several
    ``generate`` calls (one per 30 s window) and each window yields its own block.
    Entropies concatenate (they're a per-token sequence), log-probabilities average,
    and the no-speech probability takes the least, as speech in one window is speech
    in the recording.

    Args:
        blocks: Confidence blocks as returned by :func:`token_confidence_from_logits`.

    Returns:
        A single merged block with the same three keys.
    """
    entropies: list[float] = []
    logprobs: list[float] = []
    no_speech: list[float] = []
    for block in blocks:
        raw_entropy = block.get("token_entropy")
        if isinstance(raw_entropy, (list, tuple)):
            entropies.extend(float(e) for e in raw_entropy)
        elif raw_entropy is not None:
            entropies.append(float(raw_entropy))
        if block.get("avg_logprob") is not None:
            logprobs.append(float(block["avg_logprob"]))
        if block.get("no_speech_prob") is not None:
            no_speech.append(float(block["no_speech_prob"]))
    return {
        "token_entropy": entropies or None,
        "avg_logprob": (sum(logprobs) / len(logprobs)) if logprobs else None,
        "no_speech_prob": min(no_speech) if no_speech else None,
    }


def token_confidence_from_logits(
    *,
    logits: Sequence[torch.Tensor],
    sequences: torch.Tensor,
    special_token_ids: Optional[set[int]] = None,
) -> list[dict[str, Any]]:
    """Derive per-token entropy and ``avg_logprob`` from logits.

    Args:
        logits: One tensor per decoding step, each shaped ``(batch, vocab)``, as
            returned by ``generate(..., output_logits=True)``. Raw (unprocessed)
            logits are expected.
        sequences: Generated token ids, shaped ``(batch, seq_len)``. For
            encoder-decoder models ``seq_len`` exceeds ``len(logits)`` because it
            carries the forced decoder prefix; the trailing ``len(logits)`` ids are
            the scored ones, matching HF's transition-score alignment.
        special_token_ids: Ids excluded from ``avg_logprob`` (forced language /
            task / timestamp markers). Entropy is still reported for every step.

    Returns:
        One dict per batch row with keys ``token_entropy`` (list of nats, or
        ``None``), ``avg_logprob`` (float or ``None``) and ``no_speech_prob``
        (always ``None``; :func:`capture_token_confidence` fills it in).

    Example:
        >>> import torch
        >>> flat = torch.zeros(1, 4)  # uniform over 4 tokens
        >>> out = token_confidence_from_logits(logits=[flat], sequences=torch.tensor([[2]]))
        >>> round(out[0]["token_entropy"][0], 4) == round(float(torch.log(torch.tensor(4.0))), 4)
        True
    """
    # Whisper's long-form path hands back unbatched per-segment tensors —
    # logits ``(vocab,)`` and sequences ``(seq_len,)``. Normalize to the batched
    # shapes so one code path serves both. Verified against transformers 5.5.4.
    if sequences.ndim == 1:
        sequences = sequences.unsqueeze(0)
    logits = [step.unsqueeze(0) if step.ndim == 1 else step for step in logits]

    batch_size = int(sequences.shape[0]) if sequences.ndim >= 1 else 1
    steps = len(logits)
    if steps == 0:
        return [{"token_entropy": None, "avg_logprob": None, "no_speech_prob": None} for _ in range(batch_size)]

    excluded = special_token_ids or set()

    # Align the scored ids to the recorded steps (drop any forced prefix).
    scored_ids = sequences[:, -steps:] if sequences.ndim == 2 and sequences.shape[1] >= steps else None

    entropies: list[list[float]] = [[] for _ in range(batch_size)]
    chosen_logprobs: list[list[float]] = [[] for _ in range(batch_size)]

    for step, step_logits in enumerate(logits):
        lg = step_logits.detach().float()
        if lg.ndim != 2:
            continue
        logprobs = torch.log_softmax(lg, dim=-1)
        # -Σ p·log p, computed from logprobs to avoid a second softmax.
        step_entropy = -(logprobs.exp() * logprobs).sum(dim=-1)
        for row in range(min(batch_size, lg.shape[0])):
            entropies[row].append(float(step_entropy[row]))
            if scored_ids is None:
                continue
            token_id = int(scored_ids[row, step])
            if token_id in excluded:
                continue
            chosen_logprobs[row].append(float(logprobs[row, token_id]))

    out: list[dict[str, Any]] = []
    for row in range(batch_size):
        row_logprobs = chosen_logprobs[row]
        out.append(
            {
                "token_entropy": entropies[row] or None,
                "avg_logprob": (sum(row_logprobs) / len(row_logprobs)) if row_logprobs else None,
                "no_speech_prob": None,
            }
        )
    return out


_WINDOW_TENSORS = (
    "logits",
    "scores",
    "cross_attentions",
    "decoder_attentions",
    "encoder_attentions",
    "decoder_hidden_states",
    "encoder_hidden_states",
    "past_key_values",
)
"""Entries of one window's generate output that nothing reads once its token times and confidence are made."""


@contextlib.contextmanager
def _without_encoder_attentions(model: Any) -> Iterator[None]:  # noqa: ANN401 — a transformers model
    """Make the model's encoder return no attentions; word times only read the decoder's cross-attentions."""
    get_encoder = getattr(model, "get_encoder", None)
    if not callable(get_encoder):
        yield
        return

    def _hook(_module: Any, args: Any, kwargs: dict[str, Any]) -> tuple[Any, dict[str, Any]]:  # noqa: ANN401
        return args, {**kwargs, "output_attentions": False}

    handle = get_encoder().register_forward_pre_hook(_hook, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


@contextlib.contextmanager
def _per_window(
    model: Any,  # noqa: ANN401 — a transformers model
    score: Any,  # noqa: ANN401 — (logits, sequences) -> confidence blocks
    at_limit: Optional[list[int]],
) -> Iterator[None]:
    """Score and then release each window's output as a Whisper model decodes it.

    A window of a decode with timestamps keeps its tokens, token times and ``confidence_blocks``; its
    tensors in :data:`_WINDOW_TENSORS` are dropped. ``at_limit`` gets one entry for each window whose
    decode has no end token. A model without ``generate_with_fallback`` is left alone.
    """
    original = getattr(model, "generate_with_fallback", None)
    if not callable(original):
        yield
        return

    def _wrapped(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 — passthrough
        result = original(*args, **kwargs)
        config = kwargs.get("generation_config")
        end = getattr(config, "eos_token_id", None)
        ends = set(end) if isinstance(end, (list, tuple)) else {end}
        for window in result[1]:
            if not isinstance(window, dict) or "sequences" not in window:
                continue
            # The first id is the start token, which some models share with the end token.
            if at_limit is not None and ends.isdisjoint(window["sequences"].tolist()[1:]):
                at_limit.append(1)
            if not getattr(config, "return_timestamps", False):
                continue  # this output is returned whole, and holds one window
            if "logits" in window:
                try:
                    window["confidence_blocks"] = score(window["logits"], window["sequences"])
                except (RuntimeError, ValueError, IndexError, TypeError, AttributeError, KeyError):
                    window["confidence_blocks"] = []
            for key in _WINDOW_TENSORS:
                window.pop(key, None)
        return result

    model.generate_with_fallback = _wrapped
    try:
        yield
    finally:
        del model.generate_with_fallback


def _start_token_id(model: Any) -> Optional[int]:  # noqa: ANN401 — a transformers model
    """Return the model's ``decoder_start_token_id``, or ``None``."""
    for holder in (getattr(model, "generation_config", None), getattr(model, "config", None)):
        candidate = getattr(holder, "decoder_start_token_id", None)
        if isinstance(candidate, int):
            return candidate
    return None


def _start_token_shares(
    kwargs: dict[str, Any],
    output: Any,  # noqa: ANN401 — a torch forward output
    start_id: int,
    no_speech_id: int,
) -> Optional[list[float]]:
    """Return each row's no-speech share at its start token, or ``None`` if this forward call has none."""
    ids, logits = kwargs.get("decoder_input_ids"), getattr(output, "logits", None)
    if ids is None or logits is None or ids.ndim != 2 or logits.ndim != 3 or logits.shape[:2] != ids.shape:
        return None
    is_start = ids == start_id
    if not bool(is_start.any(dim=1).all()) or not 0 <= no_speech_id < logits.shape[-1]:
        return None
    rows = torch.arange(ids.shape[0], device=logits.device)
    at_start = logits[rows, is_start.int().argmax(dim=1).to(logits.device)].detach().float()
    return [float(p) for p in torch.softmax(at_start, dim=-1)[:, no_speech_id]]


def _apply_no_speech(blocks: list[dict[str, Any]], shares: Sequence[list[float]]) -> None:
    """Fill ``no_speech_prob`` of one generate call's blocks from the shares of its forward calls.

    A call for one transcript takes the least over its windows. A batched call takes each row's share from
    the first forward call. Otherwise the blocks keep ``None``.
    """
    if not blocks or not shares:
        return
    if len(blocks) == 1 and all(len(s) == 1 for s in shares):
        blocks[0]["no_speech_prob"] = min(s[0] for s in shares)
    elif len(shares[0]) == len(blocks):
        for block, share in zip(blocks, shares[0]):
            block["no_speech_prob"] = share


@contextlib.contextmanager
def capture_token_confidence(
    pipe: Any,  # noqa: ANN401 — a transformers pipeline; typed loosely to avoid a hard import
    *,
    no_speech_token_id: Optional[int] = None,
    special_token_ids: Optional[set[int]] = None,
    at_limit: Optional[list[int]] = None,
) -> Iterator[list[dict[str, Any]]]:
    """Temporarily wrap ``pipe.model.generate`` to harvest per-token confidence.

    Yields a list that accumulates one confidence dict per generated sequence, in
    call order. The wrapper adds ``output_logits`` / ``return_dict_in_generate``
    to every generate call and is removed on exit, leaving the pipeline exactly as
    it was found. Backends that ignore those flags (returning a bare tensor)
    simply contribute nothing — the caller degrades to ``None`` fields.

    Args:
        pipe: A transformers ASR pipeline exposing ``.model.generate``.
        no_speech_token_id: Vocabulary id of Whisper's no-speech token. When given, and the model
            names its start token, ``no_speech_prob`` is read at the start token's position. With
            several windows of one transcript it is the least of them.
        special_token_ids: Passed through to :func:`token_confidence_from_logits`.
        at_limit: When given, gets one entry for each Whisper decoding window that ends without an
            end token.

    Yields:
        The accumulating list of per-sequence confidence dicts.
    """
    captured: list[dict[str, Any]] = []
    model = getattr(pipe, "model", None)
    if model is None or not callable(getattr(model, "generate", None)):
        yield captured
        return

    original = model.generate
    had_own_attr = "generate" in vars(model)

    def _score(step_logits: Any, sequences: Any) -> list[dict[str, Any]]:  # noqa: ANN401 — tensors
        return token_confidence_from_logits(
            logits=list(step_logits),
            sequences=sequences,
            special_token_ids=special_token_ids,
        )

    def _wrapped(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 — passthrough
        # Whether the *caller* wanted a dict back. Whisper's word-timestamp path
        # does (the pipeline sets return_token_timestamps / return_segments);
        # plain greedy decoding does not, and handing those callers a ModelOutput
        # where they expect a tensor breaks them downstream
        # ("'ModelOutput' object has no attribute 'dtype'").
        caller_wants_dict = bool(
            kwargs.get("return_dict_in_generate")
            or kwargs.get("return_token_timestamps")
            or kwargs.get("return_segments")
        )
        shares.clear()
        first_block = len(captured)
        try:
            result = original(*args, **{**kwargs, "output_logits": True, "return_dict_in_generate": True})
        except TypeError:
            # Backend's generate doesn't accept these kwargs — run it untouched.
            return original(*args, **kwargs)
        try:
            step_logits = _get(result, "logits")
            sequences = _get(result, "sequences")
            if step_logits is not None and sequences is not None:
                captured.extend(_score(step_logits, sequences))
            else:
                # Whisper long-form (the `return_timestamps="word"` default) reports
                # nothing at the top level; each window's generate output lives at
                # segments[batch][window]["result"]. Merge a batch item's windows into
                # one block so the count still matches one-per-transcript.
                segments = _get(result, "segments")
                for item in segments or []:
                    blocks: list[dict[str, Any]] = []
                    for window in item or []:
                        inner = window.get("result") if isinstance(window, dict) else None
                        if inner is None:
                            continue
                        scored = _get(inner, "confidence_blocks")
                        if scored is None:
                            inner_logits = _get(inner, "logits")
                            inner_sequences = _get(inner, "sequences")
                            if inner_logits is None or inner_sequences is None:
                                continue
                            scored = _score(inner_logits, inner_sequences)
                        blocks.extend(scored)
                    if blocks:
                        captured.append(merge_confidence_blocks(blocks))
            new_blocks = captured[first_block:]
            _apply_no_speech(new_blocks, shares)
        except (RuntimeError, ValueError, IndexError, TypeError, AttributeError, KeyError):
            # Confidence is strictly additive — never fail a transcription because
            # the logits came back in an unexpected shape.
            pass

        # Restore the return type the caller would have seen without our flags, so
        # observing the decoder stays invisible to the pipeline.
        if not caller_wants_dict:
            sequences = _get(result, "sequences")
            if isinstance(sequences, torch.Tensor):
                return sequences
        return result

    shares: list[list[float]] = []
    handle = None
    start_id = _start_token_id(model)
    if no_speech_token_id is not None and start_id is not None and hasattr(model, "register_forward_hook"):

        def _hook(_module: Any, _args: Any, kwargs: dict[str, Any], output: Any) -> None:  # noqa: ANN401 — torch hook
            found = _start_token_shares(kwargs, output, start_id, no_speech_token_id)
            if found is not None:
                shares.append(found)

        handle = model.register_forward_hook(_hook, with_kwargs=True)

    model.generate = _wrapped  # type: ignore[method-assign]
    try:
        with _without_encoder_attentions(model), _per_window(model, _score, at_limit):
            yield captured
    finally:
        if handle is not None:
            handle.remove()
        if had_own_attr:
            model.generate = original  # type: ignore[method-assign]
        else:
            with contextlib.suppress(AttributeError):
                del model.generate


def _get(obj: Any, key: str) -> Any:  # noqa: ANN401 — ModelOutput is dict-like *and* attr-like
    """Read ``key`` off a transformers ``ModelOutput`` (attribute or mapping)."""
    value = getattr(obj, key, None)
    if value is None and isinstance(obj, dict):
        value = obj.get(key)
    return value
