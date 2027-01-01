"""Worker of backend `crisperwhisper` of `audio.speech_to_text`: the CrisperWhisper library, verbatim and word-timed.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model) and builds nothing; `handle`
builds the engine `backend_params["engine"]` names (`ct2` or `transformers`) on first use and answers one
`transcript@3` wire form, or one typed fault, per item. Imports are stdlib, numpy and `senselab_worker`; the library,
`torch`, `soundfile` and `huggingface_hub` load inside the engine.
"""

import contextlib
import functools
import hashlib
import importlib
import importlib.metadata
import itertools
import json
import math
import os
import shutil
import tempfile
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast, get_args

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault, InfrastructureFault
from senselab_worker.precision import check_module, check_precision
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.speech_to_text.heard_language import (
    Heard,
    Window,
    detections,
    heard,
    whisper_code,
    window_starts,
)
from senselab.audio.tasks.speech_to_text.transcript_wire import (
    DECODED_AGAIN,
    REPEATS_REMOVED,
    Changes,
    changed_notes,
    doc,
    node,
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
from senselab.item_faults import clamp_ns, init_model, mono_samples
from senselab.languages import ENGLISH

WORKER_MODULE = "senselab.audio.tasks.speech_to_text.crisperwhisper"
MODEL_ID = "nyralabs/CrisperWhisper2.0_turbo"
Engine = Literal["ct2", "transformers"]
ENGINES: tuple[Engine, ...] = get_args(Engine)
DEFAULT_ENGINE: Engine = "transformers"
MAX_NEW_TOKENS = 256
MOST_NEW_TOKENS = POSITIONS - 9  # invariant: the prompt of a first window has 9 tokens; later ones have more
EXPECTED_RATE = 16_000
LONGFORM_STRATEGY = "continuation"
LOOPS = "crisperwhisper.hallucination"
"""The library module that finds the repeats a decode cuts."""
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})
DIAGNOSTICS_KEY = "_diagnostics"
"""The request param that adds the `diagnostics` output: windows, chunks, the worker's seconds per phase, and how
many scored windows reused the decode's encoder pass."""


@dataclass(frozen=True)
class Decoded:
    """One decode: `words` as `(text, start_s, end_s)`, a confidence per word (or none), and the mean confidence.

    A word's start or end is None when the model did not report it. `cut_off` holds the windows that lost their end at
    the token limit: the span in ns, or none when it is not known.
    `changes` says what the library changed in the text, and in which windows.
    """

    words: list[tuple[str, float | None, float | None]]
    confidences: list[float | None]
    mean: float | None
    windows: int = 0
    chunks: int | None = None
    decode_s: float = 0.0
    confidence_s: float = 0.0
    encode_reused: int = 0
    cut_off: tuple[tuple[int, int] | None, ...] = ()
    changes: Changes = field(default_factory=dict)


@dataclass(frozen=True)
class Edits:
    """What the library may do to a window's text: cut `copies` repeats and more down to one, and decode it again."""

    cut_repeats: bool = True
    copies: int | None = None
    decode_again: bool = True


def snapshot_time_step_ns(snapshot: Path) -> int:
    """Return the step of a Whisper snapshot's timestamps in ns, from its `chunk_length` and `max_source_positions`."""
    processor = json.loads((snapshot / "preprocessor_config.json").read_text("utf-8"))
    config = json.loads((snapshot / "config.json").read_text("utf-8"))
    return time_step_ns(processor["chunk_length"], config["max_source_positions"])


class StubModel:
    """The fake stack's model: deterministic words, evenly spaced over the audio, derived from its samples."""

    time_step_ns = time_step_ns(CHUNK_LENGTH_S, MAX_SOURCE_POSITIONS)

    def detect(self, samples: numpy.ndarray, least: float | None) -> Heard:  # noqa: ARG002 - the library's arguments
        """Return English, whatever `samples` holds."""
        return Heard(ENGLISH, ((ENGLISH, 1.0),))

    def transcribe(  # noqa: PLR0913 - the library's arguments
        self,
        samples: numpy.ndarray,
        language: str,  # noqa: ARG002
        max_new_tokens: int,  # noqa: ARG002
        confidence: bool,  # noqa: ARG002
        edits: Edits = Edits(),  # noqa: ARG002
    ) -> Decoded:
        """Return three words spaced over `samples`, whatever the others are."""
        digest = hashlib.sha256(samples.astype(numpy.float32).tobytes()).hexdigest()
        step = samples.size / EXPECTED_RATE / 3
        words: list[tuple[str, float | None, float | None]] = [
            (f"w{digest[4 * i : 4 * i + 4]}", i * step, (i + 1) * step) for i in range(3)
        ]
        return Decoded(words, [None] * 3, None)


@dataclass
class State:
    """A loaded backend: the pinned model, the device, the dtype and the engines built so far."""

    model: Mapping[str, Any] | None
    device: str
    dtype: str | None
    engines: dict[str, Any] = field(default_factory=dict)


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model` (`{"source": "hf", "id", "identity"}`, `identity` a 40-hex commit), `device` and `dtype`, or
    `"stub": True`; it may hold `array_dir`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    device = str(init.get("device", "cpu"))
    model = init_model(init, _INIT_KEYS, "crisperwhisper")
    if model is None:
        return State(None, device, None, {engine: StubModel() for engine in ENGINES})
    return State(model, device, str(init["dtype"]))


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"transcript": <transcript@3 wire form>}}` per item, or its typed fault.

    The transcript holds the language: the call's, or the one the model detects, which a note says too.
    One whose language could not be told is decoded in the likeliest. `params` holds the task's `language` and
    `timestamps` and `backend_params` (`engine`, `max_new_tokens`, `accept_cut_off`, `confidence`,
    `min_language_probability`, `cut_repeats`, `copies_to_cut`, `decode_again`). A note counts what was changed.

    Raises:
        ValueError: on an unknown engine or backend param, or an unknown `timestamps` level.
    """
    tuning = _backend_params(params.get("backend_params", {}))
    timestamps = str(params.get("timestamps", "word"))
    if timestamps not in ("word", "segment", "none"):
        raise ValueError(f"timestamps is word, segment or none, got {timestamps!r}")
    language = params.get("language") or None
    built = time.perf_counter()
    engine = _engine(state, tuning["engine"])
    engine_build_s = time.perf_counter() - built
    edits = Edits(tuning["cut_repeats"], tuning["copies_to_cut"], tuning["decode_again"])
    faults = injected(params)
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            samples, clock_id = mono_samples(item, faults, EXPECTED_RATE, "crisperwhisper", MIN_INPUT_NS)
            found = engine.detect(samples, tuning["min_language_probability"]) if language is None else None
            decode_in = whisper_code(language) if found is None else found.likeliest
            decoded = engine.transcribe(samples, decode_in, tuning["max_new_tokens"], tuning["confidence"], edits)
            if decoded.cut_off and not tuning["accept_cut_off"]:
                raise ContentFault(cut_off_message(tuning["max_new_tokens"], MOST_NEW_TOKENS))
            duration_ns = round(samples.size / EXPECTED_RATE * NS_PER_S)
            spoken = language if found is None else found.language
            outputs: dict[str, Any] = {
                "transcript": transcript(decoded, timestamps, clock_id, duration_ns, engine.time_step_ns, spoken)
            }
            if params.get(DIAGNOSTICS_KEY):
                outputs["diagnostics"] = {
                    "windows": decoded.windows,
                    "chunks": decoded.chunks,
                    "decode_s": decoded.decode_s,
                    "confidence_s": decoded.confidence_s,
                    "engine_build_s": engine_build_s,
                    "encode_reused": decoded.encode_reused,
                }
            notes = [] if found is None else [found.note("crisperwhisper")]
            notes += filled_note("crisperwhisper", *missing_times(decoded.words)) if timestamps == "word" else []
            notes += [cut_off_note("crisperwhisper", decoded.cut_off)] if tuning["accept_cut_off"] else []
            notes += changed_notes("crisperwhisper", decoded.changes)
            results.append({"outputs": outputs, **({"notes": notes} if notes else {})})
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results


def _backend_params(given: Mapping[str, Any]) -> dict[str, Any]:
    defaults = {
        "accept_cut_off": False,
        "confidence": True,
        "copies_to_cut": None,
        "cut_repeats": True,
        "decode_again": True,
        "engine": DEFAULT_ENGINE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "min_language_probability": None,
    }
    unknown = sorted(set(given) - set(defaults))
    if unknown:
        raise ValueError(f"unknown backend params {unknown}; known: {list(defaults)}")
    tuning = defaults | dict(given)
    if tuning["engine"] not in ENGINES:
        raise ValueError(f"engine is one of {list(ENGINES)}, got {tuning['engine']!r}")
    return tuning


def transcript(  # noqa: PLR0913 - the decode, its level, the audio's clock and length, the time step and the language
    decoded: Decoded, timestamps: str, clock_id: str, duration_ns: int, step_ns: int, language: str | None = None
) -> dict[str, Any]:
    """Return the `transcript@3` wire form of `decoded` at the `timestamps` level, its times on a `step_ns` grid.

    `word` gives one segment spanning the audio and dividing into words, `segment` the same segment without words,
    `none` one untimed segment; no words give no segment. A word with no start starts where the previous ended, and
    with no end ends at `duration_ns`; spans are integer ns clamped to `duration_ns`.
    """
    over = functools.partial(doc, extent=_span(0, duration_ns, clock_id), step_ns=step_ns, language=language)
    text = " ".join(w for w, _, _ in decoded.words).strip()
    if not text:
        return over([])
    mean = None if decoded.mean is None else min(1.0, decoded.mean)
    if timestamps == "none":
        return over([node(text, None, mean, [])])
    floor = 0
    children = []
    for (word, start, end), confidence in zip(decoded.words, decoded.confidences):
        begin, stop = clamp_ns(start, end, floor, duration_ns)
        children.append(node(word, _span(begin, stop, clock_id), confidence, []))
        floor = stop
    whole = _span(0, duration_ns, clock_id)
    return over([node(text, whole, mean, children if timestamps == "word" else [])])


def _span(start_ns: int, end_ns: int, clock_id: str) -> dict[str, Any]:
    return {"start_ns": start_ns, "end_ns": end_ns, "clock_id": clock_id}


def _engine(state: State, name: str) -> Any:  # noqa: ANN401 - a StubModel or a Library
    if name not in state.engines:
        assert state.model is not None and state.dtype is not None  # noqa: S101 - a stubbed state holds every engine from `load`
        state.engines[name] = Library(state.model, state.device, state.dtype, name)
    return state.engines[name]


class Library:
    """The CrisperWhisper library on one engine, loaded from the pinned snapshot of the model."""

    def __init__(self, model: Mapping[str, Any], device: str, dtype: str, engine: str) -> None:
        """Build the library model; `ct2` converts the snapshot once per model commit and compute type.

        Raises:
            ValueError: for `ct2` on `mps`.
            PrecisionMismatch: the engine does not run in `dtype`.
        """
        from crisperwhisper import CrisperWhisperModel  # noqa: PLC0415 - the library loads in the engine only
        from huggingface_hub import snapshot_download  # noqa: PLC0415 - as above

        if engine == "ct2" and device == "mps":
            raise ValueError("the ct2 engine runs on cuda or cpu, not mps")
        path = snapshot_download(str(model["id"]), revision=str(model["identity"]))
        self.time_step_ns = snapshot_time_step_ns(Path(path))
        if engine == "ct2":
            path = _converted(path, str(model["identity"]), dtype)
        if device == "mps":
            _disable_deferred_stop_check()
        self.engine = engine
        self.model = CrisperWhisperModel(path, backend=engine, device=device, compute_type=dtype)
        built = self.model._engine.model  # noqa: SLF001 - the library does not name the model it runs
        if engine == "ct2":
            check_precision([built.compute_type], dtype, str(model["id"]))
        else:
            from senselab.audio.tasks.speech_to_text.token_confidence import (  # noqa: PLC0415 - as above
                drop_encoder_attentions,
            )

            check_module(built, dtype, str(model["id"]))
            drop_encoder_attentions(built)

    def detect(self, samples: numpy.ndarray, least: float | None) -> Heard:
        """Return the language the model hears in `samples`, where a window counts from the probability `least`.

        Raises:
            ValueError: `least` was not given.
        """
        if least is None:
            raise ValueError("detecting a language needs the backend param min_language_probability")
        engine = self.model._engine
        window = CHUNK_LENGTH_S * EXPECTED_RATE
        cuts = (engine.extract_features(samples[at : at + window]) for at in window_starts(samples.size, window))
        if self.engine == "ct2":
            windows = [_ct2_language(engine, features) for features in cuts]
        else:
            with detections(engine.model) as windows:
                for features in cuts:
                    engine.model.detect_language(input_features=features)
        found = heard(windows, least)
        assert found is not None  # noqa: S101 - any audio has a window
        return found

    def transcribe(  # noqa: PLR0913 - the audio, and how it is decoded and scored
        self, samples: numpy.ndarray, language: str, max_new_tokens: int, confidence: bool, edits: Edits = Edits()
    ) -> Decoded:
        """Return the decode of `samples` under `edits`, with its mean and word confidences if `confidence`.

        Each window's final ids are scored by raw-logit log-probability, excluding the engine's `all_special_ids`:
        on `transformers` from the decode's own logits, on `ct2` from one decoder pass over the decode's own
        encoder output. With `confidence` false no logits are recorded, nothing is scored and every confidence is none.

        Raises:
            ValueError: the model does not know `language`, so the library would decode without one; or repeats are cut
                and the number of copies was not given.
            InfrastructureFault: as `_cut_off`.
        """
        from senselab.audio.tasks.speech_to_text.token_confidence import (  # noqa: PLC0415 - loads in the engine only
            logprob_block,
            merge_confidence_blocks,
            word_confidences,
        )
        from senselab.audio.tasks.speech_to_text.window_confidence import (  # noqa: PLC0415 - as above
            Capture,
            RepeatCut,
            Window,
            capture_decodes,
            capture_windows,
            ct2_window_logits,
            spliced_block,
            surviving_windows,
            window_confidence,
        )

        engine = self.model._engine
        _check_known(engine, language)
        special = {int(i) for i in engine.all_special_ids} or None
        logits_of_decode = confidence and self.engine == "transformers"
        capture = Capture()

        def score(window: Window) -> list[float]:
            began = time.perf_counter()
            [block] = window_confidence(engine, [window], ct2_window_logits, special)
            capture.scoring_s += time.perf_counter() - began
            return list(block["token_logprob"])

        score_now = score if confidence and not logits_of_decode else None
        cut = None if not edits.cut_repeats else RepeatCut(*_cut_from(edits), max_new_tokens, engine.eot_id)
        started = time.perf_counter()
        with contextlib.ExitStack() as stack, tempfile.TemporaryDirectory(prefix="senselab-crisperwhisper-") as scratch:
            if logits_of_decode:
                capture = stack.enter_context(capture_decodes(engine.model))
            windows = stack.enter_context(capture_windows(engine, score_now, cut))
            result = self._decode(samples, language, max_new_tokens, edits, Path(scratch) / "audio.wav")
        decode_s = time.perf_counter() - started - capture.scoring_s
        scoring = time.perf_counter()

        def decode(token: int) -> str:
            return str(engine.tokenizer.decode([token]))

        chunks = getattr(result, "chunks", None) or []
        spans = _window_spans(len(windows), chunks, samples.size)
        cut_off = _cut_off([w.ids for w in windows], engine.eot_id, max_new_tokens, spans)
        changes = _changes(windows, spans)
        kept = [len(chunk.text.split()) for chunk in chunks]
        captured = len(windows)
        if captured > 1 or kept:
            windows = surviving_windows(windows, kept, decode, special) if len(kept) == len(windows) else []
        scored_windows = [w for w in windows if w.ids]
        blocks: list[dict[str, Any]] = []
        encode_reused = 0
        if logits_of_decode:
            spliced = [spliced_block(w, capture.decodes, special) for w in scored_windows]
            blocks = [b for b in spliced if b is not None] if all(b is not None for b in spliced) else []
            encode_reused = len(blocks)
        elif confidence:
            blocks = [logprob_block(w.ids, w.token_logprob or [], special) for w in scored_windows]
            encode_reused = sum(w.reused for w in scored_windows)
        words = _timed_words(result)
        confidences, mean = cast("list[float | None]", [None] * len(words)), None
        if blocks:
            merged = merge_confidence_blocks(blocks)
            scored = [
                c
                for block in blocks
                for c in word_confidences(block["tokens"], block["token_logprob"], decode, special)
            ]
            if len(scored) == len(words) and (not kept or sum(kept) == len(words)):
                confidences = list(scored)
                mean = None if merged["avg_logprob"] is None else math.exp(merged["avg_logprob"])
        return Decoded(
            words,
            confidences,
            mean,
            captured,
            len(chunks) if chunks else None,
            decode_s,
            time.perf_counter() - scoring + capture.scoring_s if confidence else 0.0,
            encode_reused if blocks else 0,
            cut_off,
            changes,
        )

    def _decode(  # noqa: PLR0913 - as `transcribe`, and the file
        self, samples: numpy.ndarray, language: str, max_new_tokens: int, edits: Edits, wav: Path
    ) -> Any:  # noqa: ANN401
        """Return the library's result for `samples`, which it reads from the file `wav` this writes."""
        import soundfile  # noqa: PLC0415 - loads in the engine only

        soundfile.write(str(wav), samples, EXPECTED_RATE, subtype="FLOAT")
        return self.model.transcribe(
            str(wav),
            language=language,
            word_timestamps=True,
            longform_strategy=LONGFORM_STRATEGY,
            max_new_tokens=max_new_tokens,
            hallucination_mitigation=edits.cut_repeats,
            temperature_fallback=edits.decode_again,
            early_eot_recovery=edits.decode_again,
        )


def _timed_words(result: Any) -> list[tuple[str, float | None, float | None]]:  # noqa: ANN401 - the library's result
    """Return each word of `result` with its start and end in seconds, None where the library gave none."""
    return [
        (str(w.word or w.text), None if w.start is None else float(w.start), None if w.end is None else float(w.end))
        for w in getattr(result, "words", None) or []
    ]


def _window_spans(count: int, chunks: Sequence[Any], size: int) -> list[tuple[int, int] | None]:
    """Return the span in ns of each of `count` windows: of its chunk of `chunks`, or of all `size` samples for one.

    It is none when the chunks are not the windows.

    Raises:
        InfrastructureFault: no window was recorded, so whether one was cut off is not known.
    """
    if not count:
        raise InfrastructureFault("no window was recorded: whether the transcript is complete is not known")
    if count == 1:
        return [(0, round(size / EXPECTED_RATE * NS_PER_S))]
    if len(chunks) != count:
        return [None] * count
    return [(round(c.start_sec * NS_PER_S), round(c.end_sec * NS_PER_S)) for c in chunks]


def _cut_off(
    windows: Sequence[Sequence[int]], end: int | None, limit: int, spans: Sequence[tuple[int, int] | None]
) -> tuple[tuple[int, int] | None, ...]:
    """Return the `spans` of the windows of `limit` ids and no `end` among them: the text up to the next one is lost.

    The library does not go on from there: the next window starts at a fixed time.
    """
    from senselab.audio.tasks.speech_to_text.window_confidence import stopped_at_limit  # noqa: PLC0415 - as above

    return tuple(itertools.compress(spans, (stopped_at_limit(ids, end, limit) for ids in windows)))


def _cut_from(edits: Edits) -> tuple[Any, int]:
    """Return the library's module of repeats and the number of copies from which `edits` cuts.

    Raises:
        ValueError: the number was not given.
    """
    if edits.copies is None:
        raise ValueError("cutting repeats needs the backend param copies_to_cut")
    return importlib.import_module(LOOPS), edits.copies


def _changes(windows: Sequence[Any], spans: Sequence[tuple[int, int] | None]) -> Changes:
    """Return what the library changed in the text of `windows`, each at its span of `spans`."""
    removed = [w.repeats_removed for w in windows]
    again = [w.decoded_again for w in windows]
    return {
        REPEATS_REMOVED: (sum(removed), list(itertools.compress(spans, removed))),
        DECODED_AGAIN: (sum(again), list(itertools.compress(spans, again))),
    }


def _check_known(engine: Any, language: str) -> None:  # noqa: ANN401 - an engine of the library
    if engine.get_language_id(language) is None:
        raise ValueError(f"CrisperWhisper does not know language {language!r}; give an ISO 639-1 code, such as 'en'")


def _ct2_language(engine: Any, features: Any) -> Window:  # noqa: ANN401 - a CT2Engine and its features
    """Return the likeliest language of a window of `features` and its probability among all languages."""
    import ctranslate2  # noqa: PLC0415 - loads in the engine only

    _, first = engine.model.prefill(features, [engine.sot_id])
    logits = numpy.array(first.to(ctranslate2.DataType.float32).to_device(ctranslate2.Device.cpu))
    codes = list(engine._lang_ids)
    scores = logits.reshape(-1, logits.shape[-1])[-1][[engine._lang_ids[code] for code in codes]].astype(numpy.float64)
    shares = numpy.exp(scores - scores.max())
    best = int(shares.argmax())
    return codes[best], float(shares[best] / shares.sum())


def _converted(snapshot: str, identity: str, compute: str) -> str:
    """Return `snapshot` if it is already CT2, else its conversion, made privately and published by one rename.

    The cache entry is named by the model commit, compute type and converter version.
    """
    from crisperwhisper.converter import ensure_ct2_model  # noqa: PLC0415 - the library loads in the engine only

    if (Path(snapshot) / "model.bin").exists():
        return snapshot
    root = Path(os.environ.get("SENSELAB_CACHE") or Path.home() / ".cache" / "senselab") / "crisperwhisper-ct2"
    entry = root / f"{identity}-{compute}-{importlib.metadata.version('crisperwhisper')}"
    if (entry / "model.bin").exists():
        return str(entry)
    root.mkdir(parents=True, exist_ok=True)
    staging = root / f".staging-{uuid.uuid4().hex}"
    try:
        converted = Path(ensure_ct2_model(snapshot, quantization=compute, cache_dir=str(staging)))
        try:
            os.rename(converted, entry)
        except OSError:
            if not (entry / "model.bin").exists():
                raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return str(entry)


def _disable_deferred_stop_check() -> None:
    from transformers.generation import utils  # noqa: PLC0415 - loads in the engine only

    deferred = getattr(utils, "DeferredStopCheck", None)
    if deferred is not None:
        deferred.is_supported = staticmethod(lambda *args, **kwargs: False)
