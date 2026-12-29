"""Worker of backend `qwen-asr` of `audio.speech_to_text`: Qwen3-ASR and its fine-tunes in the `qwen_asr` library.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model) and builds it at once; `handle`
builds the forced-aligner companion on the first item that asks for word or segment times and answers one
`transcript@3` wire form, or one typed fault, per item, each item alone. Imports are stdlib, numpy and
`senselab_worker`; `huggingface_hub`, `torch` and `qwen_asr` load when the model is built.
"""

import hashlib
import importlib
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault
from senselab_worker.notes import language as language_note
from senselab_worker.notes import unplaced
from senselab_worker.precision import check_module
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.forced_alignment.common import (
    INIT_KEYS,
    Region,
    State,
    TooLong,
    Word,
    aligned,
    left_message,
    loaded,
    ns_of,
    samples_of,
    span,
    unspan_collapsed,
)
from senselab.audio.tasks.forced_alignment.qwen_aligner import MIN_INPUT_NS, SPLITTER, STEP_NS
from senselab.audio.tasks.speech_to_text.transcript_wire import REPEATS_REMOVED, Changes, changed_notes, doc, node
from senselab.item_faults import check_packaged, in_seconds, init_companion, max_new_tokens_params, mono_samples
from senselab.languages import DETECTED, UNDETERMINED

WORKER_MODULE = "senselab.audio.tasks.speech_to_text.qwen_asr"
MODEL_ID = "Qwen/Qwen3-ASR-1.7B"
ALIGNER = "aligner"
"""The companion that times the words."""
EXPECTED_RATE = 16_000
MAX_NEW_TOKENS = 512
"""The library's own limit on the generated tokens."""
BATCH_SIZE = 1
"""The chunks the library runs at once: one, so memory is bounded by a chunk, not by an item."""
REPEATED = re.compile(r"(.{1,20}?)\1{19,}", re.DOTALL)
"""What the library cuts to one copy: 20 or more copies on end of a piece of at most 20 characters."""
CUTTER = "detect_and_fix_repetitions"
"""The function of the library's `inference.utils` that cuts them."""
MAX_INPUT_SAMPLES = 120 * EXPECTED_RATE
"""The longest audio of one item, set by the memory of one pass."""
LANGUAGES = {
    "zh": "Chinese",
    "en": "English",
    "ar": "Arabic",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "pt": "Portuguese",
    "id": "Indonesian",
    "it": "Italian",
    "ko": "Korean",
    "ru": "Russian",
    "th": "Thai",
    "vi": "Vietnamese",
    "ja": "Japanese",
    "tr": "Turkish",
    "hi": "Hindi",
    "ms": "Malay",
    "nl": "Dutch",
    "sv": "Swedish",
    "da": "Danish",
    "fi": "Finnish",
    "pl": "Polish",
    "cs": "Czech",
    "fa": "Persian",
    "el": "Greek",
    "ro": "Romanian",
    "hu": "Hungarian",
    "mk": "Macedonian",
}
"""The languages of the library with an ISO 639-1 code, by code; the library names them in English."""
CODES = {name: code for code, name in LANGUAGES.items()} | {"Cantonese": "yue", "Filipino": "fil"}
"""The code of every language the library detects, by its name."""


@dataclass(frozen=True)
class Decoded:
    """One decode: the text, and the `(word, start_s, end_s)` the aligner placed (none when not asked).

    `languages` holds the codes of the languages the model wrote it in: none when it heard no speech.
    `changes` says how many repeats the library cut, and where.
    """

    text: str
    words: list[tuple[str, float, float]]
    languages: tuple[str, ...] = ()
    changes: Changes = field(default_factory=dict)


class StubModel:
    """The fake stack's model: a word derived from the samples, placed over the audio."""

    time_step_ns = STEP_NS

    def transcribe(  # noqa: PLR0913 - the library's arguments
        self,
        samples: numpy.ndarray,
        language: str | None,
        timed: bool,
        max_new_tokens: int,  # noqa: ARG002
        cut_repeats: bool = True,  # noqa: ARG002
    ) -> Decoded:
        """Return `w` and four hex digits of the samples' digest, placed over all of `samples` when `timed`.

        It detects English.
        """
        if not samples.size:
            return Decoded("", [])
        word = f"w{hashlib.sha256(samples.astype(numpy.float32).tobytes()).hexdigest()[:4]}"
        return Decoded(
            word, [(word, 0.0, samples.size / EXPECTED_RATE)] if timed else [], (CODES[language or "English"],)
        )


class Library:
    """Qwen3-ASR from a pinned snapshot, and its aligner built when first asked for, on one device and in one dtype."""

    def __init__(
        self, model: Mapping[str, Any], companions: Mapping[str, Mapping[str, str]], device: str, dtype: str
    ) -> None:
        """Download the model at its commit and load it from that local snapshot; hold which of `companions` aligns."""
        check_packaged(companions[SPLITTER])
        import huggingface_hub  # noqa: PLC0415 - loads when the model is built
        import torch  # noqa: PLC0415 - as above
        from qwen_asr import Qwen3ASRModel  # noqa: PLC0415 - as above

        self.device, self.dtype, self._aligner = device, dtype, companions[ALIGNER]
        self.asr = Qwen3ASRModel.from_pretrained(
            huggingface_hub.snapshot_download(str(model["id"]), revision=str(model["identity"])),
            dtype=getattr(torch, dtype),
            max_inference_batch_size=BATCH_SIZE,
        )
        self.asr.model = self.asr.model.to(device).eval()
        check_module(self.asr.model, dtype, str(model["id"]))
        self._cut_off = False
        self._record_cut_offs()
        self._cut_repeats = True
        self._removed: list[Removed] = []
        self._count_repeats()

    @property
    def time_step_ns(self) -> int:
        """The aligner's time step, from the loaded model's `timestamp_segment_time` (ms)."""
        return int(round(self.aligner().timestamp_segment_time * 1_000_000))

    def aligner(self) -> Any:  # noqa: ANN401 - a `Qwen3ForcedAligner`
        """Return the companion aligner, built at its pinned commit on first use."""
        if self.asr.forced_aligner is None:
            import huggingface_hub  # noqa: PLC0415 - loads when the model is built
            import torch  # noqa: PLC0415 - as above
            from qwen_asr import Qwen3ForcedAligner  # noqa: PLC0415 - as above

            path = huggingface_hub.snapshot_download(self._aligner["id"], revision=self._aligner["identity"])
            found = Qwen3ForcedAligner.from_pretrained(path, dtype=getattr(torch, self.dtype))
            found.model = found.model.to(self.device).eval()
            check_module(found.model, self.dtype, self._aligner["id"])
            self.asr.forced_aligner = found
        return self.asr.forced_aligner

    def _record_cut_offs(self) -> None:
        generate = self.asr.model.generate

        def recording(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - the library's signature
            out = generate(*args, **kwargs)
            made = out.sequences[:, kwargs["input_ids"].shape[1] :]
            ends = self.asr.model.generation_config.eos_token_id
            ends = set(ends) if isinstance(ends, list) else {ends}
            for row in made.tolist():
                if len(row) >= kwargs["max_new_tokens"] and not ends.intersection(row):
                    self._cut_off = True
            return out

        self.asr.model.generate = recording

    def _count_repeats(self) -> None:
        library = importlib.import_module("qwen_asr.inference.utils")
        cut = getattr(library, CUTTER)

        def counting(text: str) -> str:
            if not self._cut_repeats:
                return text
            kept = str(cut(text))
            self._removed += removed_repeats(text, kept)
            return kept

        setattr(library, CUTTER, counting)

    def transcribe(  # noqa: PLR0913 - the audio, and how it is decoded
        self,
        samples: numpy.ndarray,
        language: str | None,
        timed: bool,
        max_new_tokens: int,
        cut_repeats: bool = True,
    ) -> Decoded:
        """Return the decode of `samples`, its words placed by the aligner when `timed`.

        Without `cut_repeats` the text is what the model wrote, else the library cuts what `REPEATED` finds.

        Raises:
            ContentFault: the answer reached `max_new_tokens` with no end token.
        """
        if timed:
            self.aligner()
        self.asr.max_new_tokens = max_new_tokens
        self._cut_off, self._removed, self._cut_repeats = False, [], cut_repeats
        [result] = self.asr.transcribe(audio=(samples, EXPECTED_RATE), language=language, return_time_stamps=timed)
        if self._cut_off:
            raise ContentFault(f"the transcript was cut off at {max_new_tokens} tokens; raise max_new_tokens")
        words = [(i.text, float(i.start_time), float(i.end_time)) for i in result.time_stamps or []]
        names = dict.fromkeys(name.strip() for name in (result.language or "").split(",") if name.strip())
        text = result.text.strip()
        total = round(samples.size / EXPECTED_RATE * NS_PER_S)
        where = [_place(removed, text, words, total) for removed in self._removed]
        changes = {REPEATS_REMOVED: (sum(removed.copies for removed in self._removed), where)}
        return Decoded(text, words, tuple(CODES[name] for name in names), changes)


@dataclass(frozen=True)
class Removed:
    """`copies` of `piece` taken out of a text after the one that stands `from_end` characters before its end."""

    piece: str
    copies: int
    from_end: int


def removed_repeats(text: str, kept: str) -> list[Removed]:
    """Return what the library took out of `text` to give `kept`; it can leave a repeat near the end as it is."""
    found: list[Removed] = []
    gone = 0
    for match in REPEATED.finditer(text):
        repeats, piece = match.group(), match.group(1)
        at = match.start() - gone
        if not kept.startswith(repeats, at):
            found.append(Removed(piece, len(repeats) // len(piece) - 1, len(kept) - at))
            gone += len(repeats) - len(piece)
    return found


def _place(removed: Removed, text: str, words: list[tuple[str, float, float]], total_ns: int) -> tuple[int, int]:
    """Return the span in ns, of `total_ns` of audio, between the `words` of `text` that stand around `removed`.

    It is all the audio when they are not timed. A word that is part of the repeated piece is not one around it.
    """
    at = len(text) - removed.from_end
    start, end, place = 0, total_ns, 0
    for word, begins, ends in words:
        place = text.find(word, place)
        if place < 0:
            return 0, total_ns
        if place + len(word) <= at:
            start = round(ends * NS_PER_S)
        elif place >= at + len(removed.piece) and word not in removed.piece:
            end = round(begins * NS_PER_S)
            break
        place += len(word)
    return (start, min(end, total_ns)) if start < min(end, total_ns) else (0, total_ns)


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """

    def build(model: Mapping[str, Any], device: str, dtype: str) -> Library:
        companions = {role: init_companion(init, role, "qwen-asr") for role in (ALIGNER, SPLITTER)}
        return Library(model, companions, device, dtype)

    return loaded(init, "qwen-asr", StubModel, build, INIT_KEYS | {"companions"})


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"transcript": <transcript@3 wire form>}}` per item, or its typed fault.

    The transcript holds the language: the call's, or the one the model detects, which a note says too.
    `params` holds the task's `language` (an ISO 639-1 code of `LANGUAGES`, or none to detect) and `timestamps`, and
    `backend_params` (`max_new_tokens`, `cut_repeats`: a note counts the repeats it removed). `word` places each word,
    `segment` the text as one span, `none` neither.

    Raises:
        ValueError: on an unknown backend param, a `max_new_tokens` under 1, an unknown `timestamps` level or language.
        PrecisionMismatch: times are asked for and the aligner does not run in the declared dtype.
    """
    tuning = _backend_params(params.get("backend_params", {}))
    timestamps = str(params.get("timestamps", "word"))
    if timestamps not in ("word", "segment", "none"):
        raise ValueError(f"timestamps is word, segment or none, got {timestamps!r}")
    language = _language(params.get("language"))
    step = state.model.time_step_ns if timestamps != "none" else None
    faults = injected(params)
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            samples, clock_id = mono_samples(item, faults, EXPECTED_RATE, "qwen-asr", MIN_INPUT_NS)
            if samples.size > MAX_INPUT_SAMPLES:
                raise TooLong(
                    f"qwen-asr takes at most {in_seconds(MAX_INPUT_SAMPLES * NS_PER_S / EXPECTED_RATE)} of audio, "
                    f"got {in_seconds(samples.size * NS_PER_S / EXPECTED_RATE)}"
                )
            decoded = state.model.transcribe(samples, language, timestamps != "none", **tuning)
            wire, left = transcript(decoded, timestamps, clock_id, samples.size, step, params.get("language"))
            notes = [unplaced(0, "qwen-asr", ContentFault(left_message(left)))] if left else []
            if language is None and decoded.languages:
                notes.append(language_note("qwen-asr", DETECTED, decoded.languages))
            notes += changed_notes("qwen-asr", decoded.changes)
            results.append({"outputs": {"transcript": wire}, **({"notes": notes} if notes else {})})
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results


def transcript(  # noqa: PLR0913 - the decode, its level, the audio's clock and length, the time step and the language
    decoded: Decoded, timestamps: str, clock_id: str, total: int, step_ns: int | None, language: str | None = None
) -> tuple[dict[str, Any], list[str]]:
    """Return the `transcript@3` wire form of `decoded` at `timestamps`, and the text of the words with no span.

    `total` is the samples of audio, and `language` the call's, else the transcript has the decode's. `word` gives one
    segment dividing into words, `segment` the same segment without words, spanning all the audio, `none` one untimed
    segment on no grid; no text gives no segment. A word's times are clamped to the audio; a word of no length and the
    words that share its boundaries have none (`unspan_collapsed`).

    Raises:
        ContentFault: times were asked for and the aligner placed no word of a text.
    """
    step = step_ns or STEP_NS
    heard = decoded.languages
    spoken = language or (UNDETERMINED if len(heard) > 1 else next(iter(heard), None))
    if not decoded.text:
        return aligned([], [], total, EXPECTED_RATE, clock_id, step, spoken), []
    if timestamps == "none":
        return doc([node(decoded.text, None, None, [])], extent=None, step_ns=None, language=spoken), []
    if not decoded.words:
        raise ContentFault("the aligner placed no word of the transcript")
    timed = [Word(text, _clamped(start, total), _clamped(end, total)) for text, start, end in decoded.words]
    words, left = unspan_collapsed(timed)
    placed = aligned([Region(decoded.text, 0, total)], [words], total, EXPECTED_RATE, clock_id, step, spoken)
    if timestamps == "segment":
        placed["segments"][0]["children"] = []
        placed["segments"][0]["span"] = span(0, ns_of(total, EXPECTED_RATE), clock_id)
    return placed, left


def _clamped(seconds: float, total: int) -> int:
    return min(total, samples_of(round(seconds * NS_PER_S), EXPECTED_RATE))


def _language(code: Any) -> str | None:  # noqa: ANN401 - a task param
    if code is None:
        return None
    if code not in LANGUAGES:
        raise ValueError(f"qwen-asr takes language {sorted(LANGUAGES)} or none, got {code!r}")
    return LANGUAGES[code]


def _backend_params(given: Mapping[str, Any]) -> dict[str, Any]:
    limits = {name: value for name, value in given.items() if name != "cut_repeats"}
    return {**max_new_tokens_params(limits, MAX_NEW_TOKENS), "cut_repeats": bool(given.get("cut_repeats", True))}
