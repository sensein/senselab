"""Backend `transformers` of `audio.speech_to_text`: the transformers ASR pipeline over a Whisper model, in-process.

`load` builds the pipeline from the pinned model in `init["model"]`, or the stub pipeline under `init["stub"]`;
`handle` transcribes a batch of mono 16 kHz audio and answers one `Transcript` wire form, or one typed fault, per item.
`transformers` and `torch` are imported only inside `load` and the confidence engine's scoring.
"""

import contextlib
import functools
import hashlib
import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.declare import MODEL_RATE, BackendParams, Env, backend
from senselab_core.kernel.results import Transcript, TranscriptNode
from senselab_core.kernel.time import Span
from senselab_core.kernel.variations import Variation
from senselab_core.kernel.wire import wire_form
from senselab_worker.fake import FakeFaults, injected, without_fault
from senselab_worker.faults import ContentFault, FaultClass, InfrastructureFault, classify
from senselab_worker.notes import validation
from senselab_worker.precision import check_module
from senselab_worker.units import NS_PER_S

from senselab._api.declarations import SpeechToTextParams
from senselab.audio.tasks.item_audio import mono_item_samples
from senselab.audio.tasks.segment_times import TIMES_FILE, doubt_notes
from senselab.audio.tasks.speech_to_text.heard_language import Heard, Window, detections, heard, whisper_code
from senselab.audio.tasks.speech_to_text.pieces import PIECES, PIECES_FILE, CutWithin, pieces
from senselab.audio.tasks.speech_to_text.settings import SETTINGS, SETTINGS_FILE, AcceptCutOff, LanguageProbability
from senselab.audio.tasks.speech_to_text.token_confidence import (
    Blocks,
    capture_token_confidence,
    drop_encoder_attentions,
    merge_confidence_blocks,
    special_token_ids,
    spelled_confidences,
)
from senselab.audio.tasks.speech_to_text.whisper_frontend import (
    CHUNK_LENGTH_S,
    MAX_SOURCE_POSITIONS,
    MIN_INPUT_NS,
    POSITIONS,
    cut_off_message,
    cut_off_note,
    filled_note,
    missing_times,
    time_step_ns,
)
from senselab.item_faults import clamp_ns, init_model
from senselab.languages import ENGLISH
from senselab.text.tasks.pii_spans.profile import SLICE_SOURCE

WORKER_MODULE = "senselab.audio.tasks.speech_to_text.huggingface"
EXPECTED_RATE = 16_000
WITHOUT_CONFIDENCE = "words_without_confidence"
"""The count of the words of an item that the captured tokens gave no confidence."""
MOST_NEW_TOKENS = POSITIONS - 4  # invariant: the longest prompt of the pipeline: start, language, task, no timestamps
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})


class TransformersParams(BackendParams):
    """Backend params of `transformers`."""

    max_new_tokens: int = Field(
        default=MOST_NEW_TOKENS, ge=1, le=MOST_NEW_TOKENS, description="The most tokens generated for a piece."
    )
    accept_cut_off: AcceptCutOff = False
    cut_within_s: CutWithin = PIECES["cut_within_s"]
    batch_size: int | None = Field(
        default=None, ge=1, description="The pieces run at once. None: as many as the request has recordings."
    )
    min_language_probability: LanguageProbability = SETTINGS["min_language_probability"]


@backend(
    task="audio.speech_to_text",
    name="transformers",
    version="14",
    audio_channels=1,
    audio_rate=MODEL_RATE,
    stack="transformers",
    worker=WORKER_MODULE,
    load_stub={"stub": True, "device": "cpu"},
    batch_invariant=False,
    min_input_ns=MIN_INPUT_NS,
    output_affecting=("batch_formation",),
    devices=("cuda", "cpu"),
    varies=(Variation(on="cuda"),),
    precision={"cuda": "float16", "cpu": "float32"},
    env=Env.host(),
    requirements=("transformers>=5.8", "torch>=2.4", "numpy"),
    params=TransformersParams,
    data_sources=(SLICE_SOURCE, SETTINGS_FILE, PIECES_FILE, TIMES_FILE),
)
class Transformers:
    """The transformers ASR pipeline over the pinned catalogue model it is called with, one model per process."""


@dataclass(frozen=True)
class State:
    """A loaded backend: the pipeline, the sampling rate it takes and the step of its timestamps in ns."""

    pipe: Any
    sampling_rate: int
    time_step_ns: int


class StubPipeline:
    """The fake stack's model: deterministic words, evenly spaced over the audio, derived from its samples.

    It detects the language `detects`.
    """

    detects = ENGLISH

    class _Extractor:
        sampling_rate = EXPECTED_RATE
        chunk_length = CHUNK_LENGTH_S

    class _Model:
        class config:  # noqa: N801 - the attribute a transformers model holds its config under
            max_source_positions = MAX_SOURCE_POSITIONS

        @staticmethod
        def parameters() -> tuple[()]:
            return ()

    feature_extractor = _Extractor()
    model = _Model()

    def __call__(self, inputs: Sequence[Mapping[str, Any]], **kwargs: Any) -> list[dict[str, Any]]:  # noqa: ANN401
        """Return one `{"text", "chunks"}` per input, as the transformers ASR pipeline does."""
        words = kwargs.get("return_timestamps") == "word"
        return [self._one(numpy.asarray(i["array"]), words) for i in inputs]

    @staticmethod
    def _one(samples: numpy.ndarray, words: bool) -> dict[str, Any]:
        digest = hashlib.sha256(samples.astype(numpy.float32).tobytes()).hexdigest()
        seconds = samples.size / EXPECTED_RATE
        texts = [f" w{digest[4 * i : 4 * i + 4]}" for i in range(3)]
        step = seconds / len(texts)
        chunks = [{"text": t, "timestamp": (i * step, (i + 1) * step)} for i, t in enumerate(texts)]
        return {"text": "".join(texts), "chunks": chunks}


def pipeline_time_step_ns(pipe: Any) -> int:  # noqa: ANN401 - a transformers ASR pipeline or the stub
    """Return the step of `pipe`'s timestamps in ns, read as the pipeline reads its `time_precision`."""
    return time_step_ns(pipe.feature_extractor.chunk_length, pipe.model.config.max_source_positions)


def state_bytes(state: State) -> int:
    """Return the bytes of the loaded model's parameters, 0 for the stub."""
    model = getattr(state.pipe, "model", None)
    if model is None:
        return 0
    return int(sum(p.numel() * p.element_size() for p in model.parameters()))


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model` (`{"source": "hf", "id", "identity"}`, `identity` a 40-hex commit), `device` and `dtype`, or
    `"stub": True` for the stub pipeline; it may hold `array_dir`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, "transformers")
    if model is None:
        stub = StubPipeline()
        return State(stub, EXPECTED_RATE, pipeline_time_step_ns(stub))
    from transformers import pipeline  # noqa: PLC0415 - the framework loads in `load` only

    pipe = pipeline(
        "automatic-speech-recognition",
        model=str(model["id"]),
        revision=str(model["identity"]),
        device=init.get("device", "cpu"),
        dtype=init["dtype"],
    )
    check_module(pipe.model, str(init["dtype"]), str(model["id"]))
    extractor: Any = pipe.feature_extractor
    state = State(pipe, int(extractor.sampling_rate), pipeline_time_step_ns(pipe))
    drop_encoder_attentions(pipe.model)
    return state


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"transcript": <transcript@3 wire form>}}` per item, or its typed fault.

    The transcript holds the language: the call's, or the one the model detects, which a note says too.

    Items that pass the checks run in one pipeline call, in batches of as many pieces as items, or of `batch_size`.
    One that lost text at `max_new_tokens` is a content fault, or with `accept_cut_off` a transcript and a note.
    If it raises a content or unclassified fault, each runs alone so a fault stays with its item; a resource-class
    fault propagates for the pool to split.
    """
    task = SpeechToTextParams.model_validate({k: v for k, v in without_fault(params).items() if k != "backend_params"})
    faults = injected(params)
    tuning = TransformersParams.model_validate(params.get("backend_params", {}))
    results: list[dict[str, Any] | None] = [None] * len(items)
    ready: list[tuple[int, _Prepared]] = []
    for index, item in enumerate(items):
        try:
            ready.append((index, _prepare(state, item, faults)))
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results[index] = {"error": exc}
    try:
        for (index, _), result in zip(ready, _transcribe(state, [p for _, p in ready], task, tuning)):
            results[index] = result
    except Exception as batch_fault:  # noqa: BLE001 - re-run each item alone to find the one at fault
        if classify(batch_fault) is FaultClass.RESOURCE:
            raise
        for index, prepared in ready:
            try:
                [results[index]] = _transcribe(state, [prepared], task, tuning)
            except Exception as exc:  # noqa: BLE001 - as above
                results[index] = {"error": exc}
    return [r for r in results if r is not None]


@dataclass(frozen=True)
class _Prepared:
    samples: numpy.ndarray
    clock_id: str
    duration_ns: int


def _prepare(state: State, item: dict[str, Any], faults: FakeFaults) -> _Prepared:
    samples, clock_id = mono_item_samples(item, faults, state.sampling_rate, "whisper", MIN_INPUT_NS)
    return _Prepared(samples, clock_id, round(samples.size / state.sampling_rate * NS_PER_S))


def _transcribe(
    state: State, prepared: list[_Prepared], task: SpeechToTextParams, tuning: TransformersParams
) -> list[dict[str, Any]]:
    if not prepared:
        return []
    kwargs: dict[str, Any] = {
        "batch_size": len(prepared) if tuning.batch_size is None else tuning.batch_size,
        "generate_kwargs": {"max_new_tokens": tuning.max_new_tokens, "num_beams": 1}
        | ({"language": whisper_code(task.language)} if task.language else {}),
    }
    if task.timestamps != "none":
        kwargs["return_timestamps"] = "word" if task.timestamps == "word" else True
    longest, within, quiet, step = (
        round(s * state.sampling_rate)
        for s in (CHUNK_LENGTH_S, tuning.cut_within_s, PIECES["quiet_s"], state.time_step_ns / NS_PER_S)
    )
    cut = [pieces(p.samples, longest, within, quiet, step) for p in prepared]
    inputs = [
        {"array": p.samples[a:b], "sampling_rate": state.sampling_rate}
        for p, spans in zip(prepared, cut, strict=True)
        for a, b in spans
    ]
    special_ids = special_token_ids(state.pipe)
    first_time = _first_time_token_id(state.pipe)
    with (
        _attention_without_cudnn(state.pipe),
        capture_token_confidence(state.pipe, special_token_ids=special_ids) as blocks,
        detections(state.pipe.model) as windows,
    ):
        outputs = state.pipe(inputs, **kwargs)
    counts = [len(spans) for spans in cut]
    lost = _cut_off(state, blocks, cut)
    given = task.language
    detected = (
        [None] * len(prepared) if given else _detected(state.pipe, windows, counts, tuning.min_language_probability)
    )
    tokenizer = getattr(state.pipe, "tokenizer", None)
    decode = None if tokenizer is None else (lambda tokens: str(tokenizer.decode(list(tokens))))
    results: list[dict[str, Any]] = []
    ends = list(itertools.accumulate(counts))
    for i, (p, found) in enumerate(zip(prepared, detected, strict=True)):
        if lost[i] and not tuning.accept_cut_off:
            results.append({"error": ContentFault(cut_off_message(tuning.max_new_tokens, MOST_NEW_TOKENS))})
            continue
        own = slice(ends[i] - counts[i], ends[i])
        read = transcript(
            _joined(outputs[own], cut[i], state.sampling_rate),
            task.timestamps,
            p.clock_id,
            p.duration_ns,
            _block(blocks, counts, own),
            decode,
            special_ids,
            time_step_ns=state.time_step_ns,
            language=given if found is None else found.language,
            first_time_token_id=first_time,
        )
        notes = [] if found is None else [found.note("transformers")]
        without = _generates(state) * sum(w.confidence is None for s in read.segments for w in s.children)
        notes += [validation("transformers", {WITHOUT_CONFIDENCE: without})] if without else []
        notes += doubt_notes("transformers", read, p.samples, state.sampling_rate)
        notes += filled_note("transformers", *_filled_times(outputs[own], task.timestamps))
        notes += [cut_off_note("transformers", lost[i])] if tuning.accept_cut_off else []
        results.append({"outputs": {"transcript": wire_form(read)}, **({"notes": notes} if notes else {})})
    return results


def _joined(outputs: Sequence[Mapping[str, Any]], spans: Sequence[tuple[int, int]], rate: int) -> dict[str, Any]:
    """Return the outputs of a recording's pieces as one, their times from its start and none past its piece's end."""
    chunks: list[dict[str, Any]] = []
    for output, (start, end) in zip(outputs, spans, strict=True):
        for n, chunk in enumerate(output.get("chunks") or []):
            a, b = chunk["timestamp"]
            stamp = (
                None if a is None and n else min(end, start + (a or 0) * rate) / rate,
                None if b is None and end == spans[-1][1] else min(end, end if b is None else start + b * rate) / rate,
            )
            chunks.append({"text": chunk["text"], "timestamp": stamp})
    return {"text": "".join(str(o.get("text", "")) for o in outputs), "chunks": chunks}


def _filled_times(outputs: Sequence[Mapping[str, Any]], timestamps: str) -> tuple[int, int]:
    """Return `(starts, ends)` filled in for one item's pieces: the kept chunks with no start or end.

    At `none` no time is used, and with no text none is given.
    """
    if timestamps == "none" or not any(str(o.get("text", "")).strip() for o in outputs):
        return 0, 0
    return missing_times(
        (str(chunk["text"]), *chunk["timestamp"]) for output in outputs for chunk in output.get("chunks") or []
    )


def _attention_without_cudnn(pipe: Any) -> contextlib.AbstractContextManager[None]:  # noqa: ANN401 - as above
    """Keep a `pipe` on a GPU from cuDNN's attention, which compiles anew for every length a decode reaches."""
    if getattr(getattr(pipe, "device", None), "type", None) != "cuda":
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: PLC0415 - as in `load`

    kept = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    without: contextlib.AbstractContextManager[None] = sdpa_kernel(kept)
    return without


def _detected(
    pipe: Any,  # noqa: ANN401 - as above
    windows: Sequence[Window],
    counts: Sequence[int],
    least: float,
) -> list[Heard | None]:
    """Return the language heard in each item from the `windows` of all of them, a window per piece, `counts` of each.

    A window counts from the probability `least`.

    A model of English alone detects nothing and its items are English; any other model that detects none gives None.

    Raises:
        InfrastructureFault: the windows with a language are not the pieces the items were cut into.
    """
    if not windows:
        only = getattr(getattr(pipe.model, "generation_config", None), "is_multilingual", None) is False
        code = ENGLISH if only else getattr(pipe, "detects", None)
        return [None if code is None else heard([(code, 1.0)], least)] * len(counts)
    if sum(counts) != len(windows):
        raise InfrastructureFault(f"{len(windows)} windows with a language for items of {list(counts)} pieces")
    ends = list(itertools.accumulate(counts))
    return [heard(windows[end - count : end], least) for end, count in zip(ends, counts, strict=True)]


def _generates(state: State) -> bool:
    """Whether the model decodes by a `generate` whose tokens can be captured; a stub may not."""
    return callable(getattr(state.pipe.model, "generate", None))


def _cut_off(state: State, blocks: Blocks, cut: Sequence[Sequence[tuple[int, int]]]) -> list[list[tuple[int, int]]]:
    """Return the spans in ns of the pieces of each item that lost text at the token limit.

    `blocks` are those of all pieces and `cut` the pieces' spans in samples, per item.

    Raises:
        InfrastructureFault: the decodes recorded are not those of the pieces, so none can be called complete.
    """
    if not _generates(state):
        return [[] for _ in cut]
    if sum(map(len, cut)) != len(blocks.cut_off):
        raise InfrastructureFault(
            f"{len(blocks.cut_off)} decodes recorded for items of {[len(spans) for spans in cut]} pieces: "
            "whether the transcripts are complete is not known"
        )
    flags = iter(blocks.cut_off)
    return [
        [(a * NS_PER_S // state.sampling_rate, b * NS_PER_S // state.sampling_rate) for a, b in spans if next(flags)]
        for spans in cut
    ]


def _block(blocks: Blocks, counts: Sequence[int], own: slice) -> dict[str, Any] | None:
    """Return the confidence block of the item of `own` pieces, merged from theirs; None when no piece has one.

    `counts` are the pieces of each item.

    Raises:
        InfrastructureFault: if several items ran and some generate call recorded no block, so no block can be
            attributed to its item.
    """
    if len(counts) > 1 and blocks and blocks.missed:
        raise InfrastructureFault(f"{blocks.missed} generate calls recorded no confidence; blocks cannot be paired")
    if blocks.missed or len(blocks) != sum(counts):
        return None
    return merge_confidence_blocks(blocks[own])


def _span(stamp: Sequence[float | None], clock_id: str, floor_ns: int, duration_ns: int) -> Span:
    """Return the span of a pipeline `(start, end)` in seconds; a missing start is `floor_ns`, an end the audio end."""
    start, end = clamp_ns(stamp[0], stamp[1], floor_ns, duration_ns)
    return Span(start_ns=start, end_ns=end, clock_id=clock_id)


def transcript(  # noqa: PLR0913 - the pipeline output, its level, the audio's clock and length, and the confidence
    output: Mapping[str, Any],
    timestamps: str,
    clock_id: str,
    duration_ns: int,
    block: dict[str, Any] | None = None,
    decode: Callable[[Sequence[int]], str] | None = None,
    special_token_ids: set[int] | None = None,
    *,
    time_step_ns: int,
    language: str | None = None,
    first_time_token_id: int | None = None,
) -> Transcript:
    """Return the `Transcript` of one pipeline output at the `timestamps` level, its times on a `time_step_ns` grid.

    `word` gives one segment spanning the audio and dividing into words, `segment` one node per timed chunk (never
    shorter than the pipeline timed it; a chunk with no duration spans the gap between its neighbours), `none` one
    untimed segment; an empty text gives no segment. Spans are in integer ns on `clock_id`. A segment alone in the
    transcript carries `exp(avg_logprob)` as its confidence, `no_speech_prob` as scored, the share of the no-speech
    token right after the start token, before the first word, and `token_entropy` as the
    mean entropy, in nats, over the text tokens, without time or other control tokens (the time tokens are those
    from `first_time_token_id` up); each word carries its tokens' joint probability when the
    captured tokens spell the pipeline's words, and none otherwise. With several segments the block is the whole
    item's, not one chunk's, so no segment carries those scores.
    """
    extent = Span(start_ns=0, end_ns=duration_ns, clock_id=clock_id)
    over = functools.partial(Transcript, extent=extent, time_step_ns=time_step_ns, language=language)
    text = str(output.get("text", "")).strip()
    if not text:
        return over(segments=())
    chunks = [c for c in output.get("chunks") or [] if str(c["text"]).strip()]
    mean = None if block is None or block.get("avg_logprob") is None else min(1.0, math.exp(block["avg_logprob"]))
    no_speech = None if block is None else block.get("no_speech_prob")
    entropy = _segment_entropy(block, special_token_ids, first_time_token_id)
    if timestamps == "none" or not chunks:
        return over(
            segments=(TranscriptNode(text=text, confidence=mean, no_speech_prob=no_speech, token_entropy=entropy),)
        )
    timed: list[tuple[str, Span]] = []
    floor = 0
    for chunk in chunks:
        span = _span(chunk["timestamp"], clock_id, floor, duration_ns)
        timed.append((str(chunk["text"]).strip(), span))
        floor = span.end_ns
    if timestamps == "segment":
        spans = _segment_spans([c["timestamp"] for c in chunks], clock_id, duration_ns)
        texts = [t for t, _ in timed]
        alone = len(texts) == 1
        segments = tuple(
            TranscriptNode(
                text=t,
                span=sp,
                confidence=mean if alone else None,
                no_speech_prob=no_speech if alone else None,
                token_entropy=entropy if alone else None,
            )
            for t, sp in zip(texts, spans)
        )
        return over(segments=segments)
    scores = _word_scores(block, decode, special_token_ids, [t for t, _ in timed])
    words = tuple(TranscriptNode(text=t, span=s, confidence=c) for (t, s), c in zip(timed, scores))
    return over(
        segments=(
            TranscriptNode(
                text=text, span=extent, confidence=mean, no_speech_prob=no_speech, token_entropy=entropy, children=words
            ),
        )
    )


def _segment_spans(stamps: Sequence[Sequence[float | None]], clock_id: str, duration_ns: int) -> list[Span]:
    """Return the span of each chunk of `stamps` (the pipeline's `(start, end)` in seconds), never shorter than it says.

    A chunk with a duration, in order or overlapping the one before, keeps its own times; a missing start is the end
    of the chunks before, a missing end the audio's end. A chunk that starts before the end of the chunks before it and
    ends no later, or ends no later than it starts (the model did not time its speech), lies after the end of the
    chunks before it and before the next chunk that starts in order, or the audio's end: it spans that gap, from its
    own start when that is earlier and to its own start when that is later. A chunk with no duration in order and no gap
    around it keeps its span of no length.
    """
    raw: list[tuple[int, int]] = []
    floors: list[int] = []
    floor = 0
    for start_s, end_s in stamps:
        a = floor if start_s is None else min(duration_ns, max(0, round(start_s * NS_PER_S)))
        b = duration_ns if end_s is None else min(duration_ns, max(0, round(end_s * NS_PER_S)))
        raw.append((a, b))
        floors.append(floor)
        if b > a:
            floor = max(floor, b)
    spans: list[Span] = []
    for i, (a, b) in enumerate(raw):
        before = floors[i]
        after = next((a2 for j, (a2, b2) in enumerate(raw[i + 1 :], i + 1) if b2 > a2 >= floors[j]), duration_ns)
        gap_end = max(before, after)
        if b > a and (a >= before or b > before):
            lo, hi = a, b
        elif b > a:
            lo, hi = a, max(b, gap_end)
        elif a >= before:
            lo, hi = (before, max(gap_end, a)) if gap_end > before else (a, a)
        else:
            lo, hi = a, gap_end
        spans.append(Span(start_ns=lo, end_ns=hi, clock_id=clock_id))
    return spans


def _word_scores(
    block: dict[str, Any] | None,
    decode: Callable[[Sequence[int]], str] | None,
    special_token_ids: set[int] | None,
    words: Sequence[str],
) -> list[float | None]:
    if block is None or decode is None or not block.get("tokens"):
        return [None] * len(words)
    return spelled_confidences(words, block["tokens"], block["token_logprob"], decode, special_token_ids)


def _first_time_token_id(pipe: Any) -> int | None:  # noqa: ANN401 - as above
    """Return the id of the first time token of a Whisper pipeline, or None where it has none."""
    config = getattr(getattr(pipe, "model", None), "generation_config", None)
    no_timestamps = getattr(config, "no_timestamps_token_id", None)
    return None if no_timestamps is None else no_timestamps + 1


def _segment_entropy(
    block: dict[str, Any] | None, special_token_ids: set[int] | None, first_time_token_id: int | None
) -> float | None:
    """Return the mean `token_entropy` of `block` over its text tokens, or None where there is none.

    Time tokens (ids from `first_time_token_id` up) and other control tokens (`special_token_ids`) are not text.
    """
    if block is None:
        return None
    tokens, entropies = block.get("tokens") or [], block.get("token_entropy") or []
    if len(tokens) != len(entropies):
        return None
    control = special_token_ids or set()
    values = [
        e
        for t, e in zip(tokens, entropies)
        if t not in control and (first_time_token_id is None or t < first_time_token_id)
    ]
    return sum(values) / len(values) if values else None
