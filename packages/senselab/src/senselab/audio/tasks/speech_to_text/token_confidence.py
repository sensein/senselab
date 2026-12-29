"""Per-token ASR confidence: the log-probability of each decoded token, read off the decoder's own logits.

`capture_token_confidence` wraps `pipe.model.generate` for one call and scores its raw logits. The scored tokens give
one probability per word: `word_confidences` divides them at the spaces of their text, `spelled_confidences` by the
words they spell. `torch` is imported only where logits are scored, so importing this module loads no framework.
"""

from __future__ import annotations

import contextlib
import itertools
import math
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    import torch

__all__ = [
    "capture_token_confidence",
    "drop_encoder_attentions",
    "generate_with_logits",
    "logprob_block",
    "loses_the_end",
    "merge_confidence_blocks",
    "token_confidence_from_logits",
    "special_token_ids",
    "spelled_confidences",
    "word_confidences",
    "word_prefix",
]

_CONTROL_TOKEN = re.compile(r"<\|.*\|>")
"""A control token's text: language, task and timestamp markers, which no word contains."""
_INCOMPLETE = "\N{REPLACEMENT CHARACTER}"
"""What a letter is decoded to while some of its tokens are missing."""
_LOGIT_DIMS = 2
_BLOCK_KEYS = ("avg_logprob", "tokens", "token_logprob")


def special_token_ids(pipe: Any) -> Optional[set[int]]:  # noqa: ANN401 - a transformers pipeline
    """Return the special-token ids of a pipeline's tokenizer, excluded from `avg_logprob`; None without one."""
    raw = getattr(getattr(pipe, "tokenizer", None), "all_special_ids", None)
    if raw is None:
        return None
    try:
        return {int(i) for i in raw if isinstance(i, int)} or None
    except TypeError:
        return None


def drop_encoder_attentions(model: Any) -> None:  # noqa: ANN401 - a transformers Whisper model
    """Make `model`'s encoder return no attentions, whatever its caller asks for; the decoder's are not changed.

    Word times are read from the decoder's cross-attentions; `generate` passes its `output_attentions` to the encoder
    too, which then holds one `(batch, heads, 1500, 1500)` tensor per layer and window.
    """

    def without(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[tuple[Any, ...], dict[str, Any]]:  # noqa: ANN401 - a torch module
        return args, {**kwargs, "output_attentions": False}

    model.get_encoder().register_forward_pre_hook(without, with_kwargs=True)


def merge_confidence_blocks(blocks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Fold the blocks of one transcript's windows into one block.

    Token ids and token log-probabilities concatenate in window order and `avg_logprob` averages.

    Args:
        blocks: Blocks as returned by `token_confidence_from_logits`.

    Returns:
        One block with the same keys.
    """
    logprobs = [float(b["avg_logprob"]) for b in blocks if b.get("avg_logprob") is not None]
    tokens = [int(t) for b in blocks for t in b.get("tokens") or []]
    token_logprob = [float(p) for b in blocks for p in b.get("token_logprob") or []]
    return {
        "avg_logprob": (sum(logprobs) / len(logprobs)) if logprobs else None,
        "tokens": tokens or None,
        "token_logprob": token_logprob or None,
    }


def _word_tokens(tokens: Sequence[int], decode: Callable[[int], str], excluded: set[int]) -> Iterator[tuple[int, bool]]:
    """Yield `(index, starts_a_word)` of each token that belongs to a word."""
    started = False
    for index, token in enumerate(tokens):
        if token in excluded:
            continue
        text = decode(token)
        if _CONTROL_TOKEN.fullmatch(text.strip()):
            continue
        yield index, text.startswith(" ") or not started
        started = True


def word_prefix(
    tokens: Sequence[int],
    words: int,
    decode: Callable[[int], str],
    special_token_ids: Optional[set[int]] = None,
) -> int:
    """Return how many leading `tokens` make up the first `words` words, by the rule `word_confidences` groups by.

    Tokens that belong to no word after the last kept word's own tokens are not part of the prefix; `len(tokens)`
    when there are no more than `words` words.
    """
    count = 0
    for index, starts in _word_tokens(tokens, decode, special_token_ids or set()):
        count += starts
        if count > words:
            return index
    return len(tokens)


def word_confidences(
    tokens: Sequence[int],
    token_logprob: Sequence[float],
    decode: Callable[[int], str],
    special_token_ids: Optional[set[int]] = None,
) -> list[float]:
    """Return one probability per word: the joint probability of the word's tokens, each given its decoded prefix.

    Control tokens and `special_token_ids` belong to no word. A token whose decoded text begins with a space starts
    a word; any other token continues the current one, so punctuation attaches to the word before it.

    Args:
        tokens: The scored token ids of one transcript, in order.
        token_logprob: The log-probability of each of `tokens`.
        decode: The text of one token id.
        special_token_ids: Ids that belong to no word.

    Returns:
        One value in `[0, 1]` per word, in order.

    Raises:
        ValueError: if `tokens` and `token_logprob` differ in length.
    """
    if len(tokens) != len(token_logprob):
        raise ValueError(f"{len(tokens)} tokens but {len(token_logprob)} log-probabilities")
    sums: list[float] = []
    for index, starts in _word_tokens(tokens, decode, special_token_ids or set()):
        if starts:
            sums.append(0.0)
        sums[-1] += token_logprob[index]
    return [min(1.0, math.exp(total)) for total in sums]


def spelled_confidences(
    words: Sequence[str],
    tokens: Sequence[int],
    token_logprob: Sequence[float],
    decode: Callable[[Sequence[int]], str],
    special_token_ids: Optional[set[int]] = None,
) -> list[Optional[float]]:
    """Return the joint probability of the tokens that spell each of `words`; None for each when they spell others.

    Spaces and incomplete letters are not compared. Control tokens, `special_token_ids`, and tokens without text, such
    as times, belong to no word and end a letter. A letter that takes several tokens is one with all of them, and a
    token across two words counts for both. A word with an incomplete letter, or beside one in its tokens, has None.

    Args:
        words: The words of one transcript, in order.
        tokens: Its scored token ids, in order.
        token_logprob: The log-probability of each of `tokens`.
        decode: The text of token ids; a letter that is not complete is U+FFFD.
        special_token_ids: Ids that belong to no word.
    """
    parts: list[tuple[str, Optional[float]]] = []
    held: list[int] = []
    total, text = 0.0, ""
    for token, logprob in zip(tokens, token_logprob, strict=True):
        alone = decode([token])
        if token in (special_token_ids or ()) or not alone or _CONTROL_TOKEN.fullmatch(alone.strip()):
            parts.append((_letters(text), None))
            held, total, text = [], 0.0, ""
            continue
        held.append(token)
        total += logprob
        text = alone if len(held) == 1 else decode(held)
        if not text.endswith(_INCOMPLETE):
            parts.append((_letters(text), None if _INCOMPLETE in text else total))
            held, total, text = [], 0.0, ""
    parts.append((_letters(text), None))
    spelled = [_letters(word) for word in words]
    if "".join(text for text, _ in parts) != "".join(spelled):
        return [None] * len(words)
    owner = [k for k, (text, _) in enumerate(parts) for _ in text]
    ends = list(itertools.accumulate(map(len, spelled)))
    found: list[Optional[float]] = []
    for word, letters, end in zip(words, spelled, ends, strict=True):
        own = [parts[k][1] for k in sorted(set(owner[end - len(letters) : end]))]
        known = [p for p in own if p is not None]
        whole = own and len(known) == len(own) and _INCOMPLETE not in word
        found.append(min(1.0, math.exp(sum(known))) if whole else None)
    return found


def _letters(text: str) -> str:
    return "".join(text.split()).replace(_INCOMPLETE, "")


def token_confidence_from_logits(
    *,
    logits: Sequence[torch.Tensor],
    sequences: torch.Tensor,
    special_token_ids: Optional[set[int]] = None,
) -> list[dict[str, Any]]:
    """Derive each scored token's log-probability from raw logits.

    Args:
        logits: One tensor per decoding step, each `(batch, vocab)`, from `generate(..., output_logits=True)`.
        sequences: Generated token ids `(batch, seq_len)`; the trailing `len(logits)` ids are the scored ones.
        special_token_ids: Ids excluded from `avg_logprob`; `tokens` and `token_logprob` cover every step.

    Returns:
        One dict per batch row: `avg_logprob`, `tokens` (the scored ids) and `token_logprob` (each id's
        log-probability), each `None` when not available.
    """
    import torch  # noqa: PLC0415 - torch loads only where logits are scored

    if sequences.ndim == 1:
        sequences = sequences.unsqueeze(0)
    logits = [step.unsqueeze(0) if step.ndim == 1 else step for step in logits]
    batch_size = int(sequences.shape[0]) if sequences.ndim >= 1 else 1
    steps = len(logits)
    if steps == 0 or sequences.ndim != _LOGIT_DIMS or sequences.shape[1] < steps:
        return [dict.fromkeys(_BLOCK_KEYS) for _ in range(batch_size)]

    scored_ids = sequences[:, -steps:]
    scored: list[list[int]] = [[] for _ in range(batch_size)]
    chosen: list[list[float]] = [[] for _ in range(batch_size)]
    for step, step_logits in enumerate(logits):
        lg = step_logits.detach().float()
        if lg.ndim != _LOGIT_DIMS:
            continue
        logprobs = torch.log_softmax(lg, dim=-1)
        for row in range(min(batch_size, lg.shape[0])):
            token_id = int(scored_ids[row, step])
            scored[row].append(token_id)
            chosen[row].append(float(logprobs[row, token_id]))

    return [logprob_block(scored[row], chosen[row], special_token_ids) for row in range(batch_size)]


def logprob_block(
    tokens: Sequence[int], token_logprob: Sequence[float], special_token_ids: Optional[set[int]] = None
) -> dict[str, Any]:
    """Return the block of scored `tokens`: `avg_logprob` over the non-special ones, `tokens`, `token_logprob`."""
    excluded = special_token_ids or set()
    content = [p for t, p in zip(tokens, token_logprob) if t not in excluded]
    return {
        "avg_logprob": (sum(content) / len(content)) if content else None,
        "tokens": list(tokens) or None,
        "token_logprob": list(token_logprob) or None,
    }


class Blocks(list[dict[str, Any]]):
    """The blocks captured over one `capture_token_confidence`, in call order; `missed` counts the calls with none.

    `cut_off` says of each generated sequence, in call order, whether a decode of it lost its end at the token limit
    (`loses_the_end`); it is recorded for a sequence that has no block too.
    """

    missed: int = 0

    def __init__(self, blocks: Iterable[dict[str, Any]] = ()) -> None:
        super().__init__(blocks)
        self.cut_off: list[bool] = []


def loses_the_end(tokens: Sequence[int], ends: set[Any], first_timestamp: Optional[int] = None) -> bool:
    """Return whether a Whisper decode of one window stopped at the token limit and nothing decodes the rest.

    A decode that has one of `ends` stopped by itself. One without is complete only when Whisper goes on after it:
    in a decode with timestamps (tokens from `first_timestamp`), it decodes again from the last pair of adjacent
    timestamps. With no such pair, or with a single timestamp last, it takes the window as done.
    """
    if not ends.isdisjoint(tokens):
        return False
    if first_timestamp is None:
        return True
    timed = [token >= first_timestamp for token in tokens]
    return timed[-2:] == [False, True] or not any(a and b for a, b in itertools.pairwise(timed))


@contextlib.contextmanager
def capture_token_confidence(
    pipe: Any,  # noqa: ANN401 - a transformers pipeline
    *,
    special_token_ids: Optional[set[int]] = None,
    score: Callable[..., list[dict[str, Any]]] = token_confidence_from_logits,
) -> Iterator[Blocks]:
    """Wrap `pipe.model.generate` for the duration of the block to harvest per-token confidence.

    Yields a `Blocks` list that accumulates one block per generated sequence (one per transcript for a long-form
    call), in call order, and counts in `missed` the generate calls that added none. The wrapper is
    `generate_with_logits`. A backend that ignores its flags contributes nothing.

    Args:
        pipe: A transformers ASR pipeline exposing `.model.generate`.
        special_token_ids: Passed to `score`.
        score: Turns a call's `logits`, `sequences` and `special_token_ids` keywords into one block per row.

    Yields:
        The accumulating blocks.
    """
    captured = Blocks()

    def _score(step_logits: Any, sequences: Any) -> list[dict[str, Any]]:  # noqa: ANN401 - tensors
        return score(
            logits=list(step_logits),
            sequences=sequences,
            special_token_ids=special_token_ids,
        )

    config = getattr(getattr(pipe, "model", None), "generation_config", None)

    def _record(args: tuple[Any, ...], kwargs: dict[str, Any], result: Any) -> None:  # noqa: ANN401 - a ModelOutput
        captured.cut_off.extend(_cut_off(result, config))
        blocks = _harvest(result, _score, special_token_ids)
        captured.missed += not blocks
        captured.extend(blocks)

    def _missed() -> None:
        captured.missed += 1

    with generate_with_logits(getattr(pipe, "model", None), _record, _missed):
        yield captured


@contextlib.contextmanager
def generate_with_logits(
    model: Any,  # noqa: ANN401 - a transformers model
    record: Callable[[tuple[Any, ...], dict[str, Any], Any], None],
    missed: Callable[[], None] = lambda: None,
) -> Iterator[None]:
    """Wrap `model.generate` for the block so every call also returns its raw logits, handed to `record`.

    The wrapper adds `output_logits` and `return_dict_in_generate`, calls `record(args, kwargs, result)` with the
    caller's arguments, and returns what the caller would have received without the flags. A model that refuses
    the flags is called as asked and records nothing; a `record` that fails on an unexpected output records
    nothing; each such call is reported to `missed()`. The wrapper is removed on exit; a model without `generate`
    is left alone.
    """
    if model is None or not callable(getattr(model, "generate", None)):
        yield
        return

    original = model.generate
    had_own_attr = "generate" in vars(model)

    def _wrapped(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - passthrough
        caller_wants_dict = bool(
            kwargs.get("return_dict_in_generate")
            or kwargs.get("return_token_timestamps")
            or kwargs.get("return_segments")
        )
        try:
            result = original(*args, **{**kwargs, "output_logits": True, "return_dict_in_generate": True})
        except TypeError:
            missed()
            return original(*args, **kwargs)
        try:
            record(args, kwargs, result)
        except (RuntimeError, ValueError, IndexError, TypeError, AttributeError, KeyError):
            missed()
        return result if caller_wants_dict else _sequences_of(result)

    model.generate = _wrapped
    try:
        yield
    finally:
        if had_own_attr:
            model.generate = original
        else:
            with contextlib.suppress(AttributeError):
                del model.generate


def _harvest(
    result: Any,  # noqa: ANN401 - a ModelOutput
    score: Callable[[Any, Any], list[dict[str, Any]]],
    special_token_ids: Optional[set[int]],
) -> list[dict[str, Any]]:
    """Return the blocks of a generate output: its own, or one per batch item merged over that item's decodes."""
    step_logits, sequences = _get(result, "logits"), _get(result, "sequences")
    if step_logits is not None and sequences is not None:
        return score(step_logits, sequences)
    merged: list[dict[str, Any]] = []
    for item in _get(result, "segments") or []:
        decodes: dict[int, list[dict[str, Any]]] = {}
        for segment in item or []:
            inner = segment.get("result") if isinstance(segment, dict) else None
            if inner is not None and _get(inner, "logits") is not None and _get(inner, "sequences") is not None:
                decodes.setdefault(id(inner), []).append(segment)
        if decodes:
            merged.append(merge_confidence_blocks([_used(of, score, special_token_ids) for of in decodes.values()]))
    return merged


def _used(
    segments: Sequence[dict[str, Any]],
    score: Callable[[Any, Any], list[dict[str, Any]]],
    special_token_ids: Optional[set[int]],
) -> dict[str, Any]:
    """Return the block of the tokens that `segments`, cut from one Whisper decode, hold; the decode is scored once.

    Tokens after its last segment are left out: Whisper decodes them again.
    """
    inner = segments[0]["result"]
    [block] = score(_get(inner, "logits"), _get(inner, "sequences"))
    tokens, logprobs = block["tokens"] or [], block["token_logprob"] or []
    prompt = int(_get(inner, "sequences").shape[-1]) - len(tokens)
    kept = [k for s in segments for k in range(s["idxs"][0] - prompt, s["idxs"][1] - prompt)]
    return logprob_block([tokens[k] for k in kept], [logprobs[k] for k in kept], special_token_ids)


def _cut_off(result: Any, config: Any) -> list[bool]:  # noqa: ANN401 - a ModelOutput and a GenerationConfig
    """Return, per row of a generate output, whether a decode of it lost its end at the token limit.

    A Whisper output with timestamps has `segments`, each with the `result` of the decode it was cut from.
    The first id of a decode is the start token, which some models share with the end token, so it is not read.
    """
    end = getattr(config, "eos_token_id", None)
    ends = set(end) if isinstance(end, (list, tuple)) else {end}
    segments = _get(result, "segments")
    if segments is None:
        return [loses_the_end(row[1:], ends) for row in _get(result, "sequences").tolist()]
    first_timestamp = config.no_timestamps_token_id + 1
    return [
        any(loses_the_end(segment["result"]["sequences"].tolist()[1:], ends, first_timestamp) for segment in item)
        for item in segments
    ]


def _sequences_of(result: Any) -> Any:  # noqa: ANN401 - a ModelOutput
    """Return the bare token tensor the caller would have seen without the added flags, else `result`."""
    sequences = _get(result, "sequences")
    return sequences if hasattr(sequences, "shape") else result


def _get(obj: Any, key: str) -> Any:  # noqa: ANN401 - ModelOutput is dict-like and attr-like
    """Return `key` of a transformers `ModelOutput`, as an attribute or a mapping entry."""
    value = getattr(obj, key, None)
    if value is None and isinstance(obj, dict):
        value = obj.get(key)
    return value
