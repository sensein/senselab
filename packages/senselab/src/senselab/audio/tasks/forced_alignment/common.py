"""What the `audio.align` workers share: the regions of an item's transcript and the aligned transcript's wire form.

Imports are the standard library, numpy and `senselab_worker`, so an isolated backend's env needs nothing else.
"""

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy
from senselab_worker.fake import FakeFaults
from senselab_worker.faults import ContentFault
from senselab_worker.notes import unplaced, validation
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.speech_to_text.transcript_wire import doc, node
from senselab.item_faults import init_model
from senselab.languages import assumed_english, language_of, spoken


@dataclass(frozen=True)
class Region:
    """The text of one transcript segment and the samples `[start, end)` of the audio it is placed in.

    `spanned` is whether the transcript gave that span; else it is all the audio.
    """

    text: str
    start: int
    end: int
    spanned: bool = True


@dataclass(frozen=True)
class Word:
    """One placed unit: its text, its span in samples of the region (None: not placed), and its confidence.

    `own` is True when the model itself gave both times, False when a later step changed one, and None when the backend
    does not say.
    """

    text: str
    start: int | None
    end: int | None
    confidence: float | None = None
    children: tuple["Word", ...] = ()
    own: bool | None = None


def ns_of(samples: int, rate: int) -> int:
    """Return `samples` at `rate` as whole nanoseconds, rounded to the nearest."""
    return (samples * NS_PER_S + rate // 2) // rate


def samples_of(ns: int, rate: int) -> int:
    """Return `ns` as whole samples at `rate`, rounded to the nearest."""
    return (ns * rate + NS_PER_S // 2) // NS_PER_S


def regions(transcript: Any, total: int, rate: int) -> list[Region]:  # noqa: ANN401 - a wire form or a kernel value
    """Return a `Region` per segment of `transcript`: its span's samples, or all `total` when it has no span.

    `transcript` is a `transcript@3` wire form or the kernel value. A span is read as time from the start of the
    audio, whatever clock it names, and is clipped to the audio. A transcript with no segment gives no region.
    """
    segments = (transcript if isinstance(transcript, Mapping) else transcript.model_dump())["segments"]
    if not segments:
        return []
    found = []
    for segment in segments:
        span = segment.get("span")
        if span is None:
            found.append(Region(str(segment["text"]), 0, total, False))
            continue
        start, end = (min(total, samples_of(int(span[k]), rate)) for k in ("start_ns", "end_ns"))
        found.append(Region(str(segment["text"]), start, end))
    return found


def span(start_ns: int, end_ns: int, clock_id: str) -> dict[str, Any]:
    """Return the wire form of the span `[start_ns, end_ns)` on `clock_id`."""
    return {"start_ns": start_ns, "end_ns": end_ns, "clock_id": clock_id}


def _node(word: Word, offset: int, rate: int, clock_id: str) -> dict[str, Any]:
    placed = None if word.start is None or word.end is None else _span(word.start, word.end, offset, rate, clock_id)
    return node(word.text, placed, word.confidence, [_node(w, offset, rate, clock_id) for w in word.children])


def _span(start: int, end: int, offset: int, rate: int, clock_id: str) -> dict[str, Any]:
    return span(ns_of(offset + start, rate), ns_of(offset + end, rate), clock_id)


def aligned(  # noqa: PLR0913 - the regions and their words, the audio's length, rate and clock, and the time step
    regions_: Sequence[Region],
    words: Sequence[Sequence[Word]],
    total: int,
    rate: int,
    clock_id: str,
    step_ns: int,
    language: str | None = None,
) -> dict[str, Any]:
    """Return the `transcript@3` wire form, in `language`, with a segment per region, dividing into its `words`.

    A word's samples are relative to its region. A segment spans its region: the span the transcript gave it, or all
    the audio it was placed in when it gave none, and never the hull of the words placed in it, so a word left without
    a span is still inside it. The extent is the whole audio on its clock, the times on a `step_ns` grid.
    """
    segments = []
    for region, placed in zip(regions_, words, strict=True):
        whole = _span(0, region.end - region.start, region.start, rate, clock_id) if region.end > region.start else None
        segments.append(node(region.text, whole, None, [_node(w, region.start, rate, clock_id) for w in placed]))
    return doc(segments, extent=span(0, ns_of(total, rate), clock_id), step_ns=step_ns, language=language)


MARGIN_SAMPLES = 8000
"""The context decoded on each side of a segment: 0.5 s at 16 kHz."""
NOISE_RMS = 1e-4
"""The rms of the noise that stands for context where a padded window has no audio."""
NOISE_SEED = 0
"""The seed of that noise, so a segment is decoded the same every time."""


@dataclass(frozen=True)
class Window:
    """The samples a backend decodes for one region and the index in the audio of the first of them.

    The origin is negative where the window is padded before the start of the audio.
    """

    samples: numpy.ndarray
    origin: int


def window(samples: numpy.ndarray, region: Region, *, padded: bool) -> Window:
    """Return the `region` with `MARGIN_SAMPLES` of the audio on each side.

    Where the audio ends the window ends there, or with `padded` goes on as noise of `NOISE_RMS`.
    """
    before, after = (min(MARGIN_SAMPLES, region.start), min(MARGIN_SAMPLES, samples.size - region.end))
    parts = [samples[region.start - before : region.end + after]]
    if padded:
        noise = numpy.random.default_rng(NOISE_SEED)
        parts = [
            (NOISE_RMS * noise.standard_normal(MARGIN_SAMPLES - before)).astype(numpy.float32),
            *parts,
            (NOISE_RMS * noise.standard_normal(MARGIN_SAMPLES - after)).astype(numpy.float32),
        ]
        before = MARGIN_SAMPLES
    return Window(numpy.concatenate(parts).astype(numpy.float32), region.start - before)


def shifted(word: Word, origin: int) -> Word:
    """Return `word` and its parts with every span moved by `origin` samples."""
    return Word(
        word.text,
        None if word.start is None else word.start + origin,
        None if word.end is None else word.end + origin,
        word.confidence,
        tuple(shifted(c, origin) for c in word.children),
        word.own,
    )


Kind = Literal["aligner", "recogniser"]
"""What a backend does with the text: an aligner places the transcript's own words, a recogniser hears its own."""


def _unspanned(word: Word, region: Region) -> Word:
    """Return `word` with no span; a part that lies inside `region` keeps its own, in samples of the region."""
    parts = []
    for part in word.children:
        inside = part.start is not None and part.end is not None and region.start <= part.start < part.end <= region.end
        parts.append(shifted(part, -region.start) if inside else _unspanned(part, region))
    return Word(word.text, None, None, word.confidence, tuple(parts))


def unspan_collapsed(words: Sequence[Word]) -> tuple[list[Word], list[str]]:
    """Return `words` with no span on a word of no length, nor on a neighbor that may be stretched over it.

    An aligner that gives a word no length has not placed it. The word before it that ends where it is, and the word
    after it that starts there, keep their span only when the times of both are the model's `own`. The second value is
    the text of each word changed.
    """
    spanned = [w.start is not None and w.end is not None for w in words]
    collapsed = {i for i, w in enumerate(words) if spanned[i] and w.end <= w.start}  # type: ignore[operator]
    for i in sorted(collapsed):
        w = words[i]
        before, after = i - 1, i + 1
        if before >= 0 and spanned[before] and words[before].end == w.start and not (w.own and words[before].own):
            collapsed.add(before)
        if after < len(words) and spanned[after] and words[after].start == w.end and not (w.own and words[after].own):
            collapsed.add(after)
    out = [Word(w.text, None, None, w.confidence, w.children) if i in collapsed else w for i, w in enumerate(words)]
    return out, [words[i].text for i in sorted(collapsed)]


def confine(words: Sequence[Word], region: Region, kind: Kind) -> tuple[list[Word], list[str]]:
    """Return the `words` found in a window, in samples of the audio, as the `region` holds them, and what is left.

    A word inside the region is in its samples. One that reaches across its edge, or has no length, keeps its text and
    has no span; the parts of it that lie inside keep theirs. One wholly outside it is context: an aligner's word is
    the transcript's, so it stays with no span, and a recogniser's is dropped. A word given no span stays as it is.
    An aligner's word of no length has none, nor has a neighbor that may be stretched over it (`unspan_collapsed`).
    The second value is the text of each word left without a span.
    """
    kept: list[Word] = []
    left: list[str] = []
    if kind == "aligner":
        words, left = unspan_collapsed(words)
    for word in words:
        if word.start is None or word.end is None:
            kept.append(word)
        elif word.end <= word.start or word.start < region.start or word.end > region.end:
            outside = word.end <= region.start or word.start >= region.end
            if outside and kind == "recogniser":
                continue
            kept.append(_unspanned(word, region))
            left.append(word.text)
        else:
            kept.append(shifted(word, -region.start))
    return kept, left


CHANGED = "changed_times"
"""The count of the words whose span has a time that is not the model's own, in a note of the item."""
MAX_NAMED = 5
"""The words a note of words left without a span names."""
INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})
"""The keys of the `init` a worker of `audio.align` takes."""
Read = Callable[[dict[str, Any], FakeFaults], tuple[numpy.ndarray, str]]
"""An item and its injected faults to its mono samples and clock id, or a fault."""
Place = Callable[[numpy.ndarray, Region, str], tuple[str, list[Word]]]
"""An item's samples, a region and the item's language to the segment's text and its words, in samples of the audio.

A backend decodes the region's `window`, so the words it returns may lie in the margins; `confine` keeps what is the
segment's."""
SEGMENT_FIRST = "segment the audio first (for example by voice activity detection) and give each segment its span"


class TooLong(ContentFault):
    """A span longer than the backend places; it fails an item only when the transcript gave no span."""

    def __init__(self, message: str) -> None:
        """Say what the limit is and what to do."""
        super().__init__(f"{message}; {SEGMENT_FIRST}")


@dataclass(frozen=True)
class State:
    """A loaded backend: the model, a stub or a library's."""

    model: Any  # noqa: ANN401 - a stub or a library of the worker


def loaded(
    init: dict[str, Any],
    who: str,
    stub: Callable[[], Any],
    build: Callable[[Mapping[str, Any], str, str], Any],
    keys: Collection[str] = INIT_KEYS,
) -> State:
    """Return the worker `who`'s state from `init`: `stub()` under `"stub": True`, else `build(model, device, dtype)`.

    `init` holds `model` (`{"source": "hf", "id", "identity"}`, `identity` a 40-hex commit), `device` and `dtype`, or
    `"stub": True`; it may hold `array_dir`, and any other of `keys`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, keys, who)
    if model is None:
        return State(stub())
    return State(build(model, str(init.get("device", "cpu")), str(init["dtype"])))


def model_bytes(state: State) -> int:
    """Return the bytes of the loaded model's parameters, 0 for the stub."""
    model = getattr(state.model, "model", None)
    return 0 if model is None else int(sum(p.numel() * p.element_size() for p in model.parameters()))


def left_message(left: Sequence[str]) -> str:
    """Return the message of a note of the words `left` without a span: their count and the first `MAX_NAMED`."""
    shown = ", ".join(left[:MAX_NAMED])
    return (
        f"{len(left)} word(s) left without a span, being outside the segment, across its edge or of no length: "
        f"{shown}{', ...' if len(left) > MAX_NAMED else ''}"
    )


def _no_words(regions_: Sequence[Region], backend: str) -> dict[str, Any]:
    """Return the note of an item of `regions_` that `backend` found no word to place in."""
    timed = sum(region.spanned for region in regions_)
    why = f"{timed} segment(s) had a time and no words" if timed else "the transcript has no words"
    return unplaced(0, backend, ContentFault(f"no word to place: {why}"))


def _changed(
    regions_: Sequence[Region], words: Sequence[Sequence[Word]], rate: int, backend: str
) -> list[dict[str, Any]]:
    """Return the note of the `words` of each region whose span has a time that is not the model's own, if any."""
    spans = [
        (ns_of(region.start + w.start, rate), ns_of(region.start + w.end, rate))
        for region, placed in zip(regions_, words, strict=True)
        for w in placed
        if w.start is not None and w.end is not None and w.own is False
    ]
    return [validation(backend, {CHANGED: len(spans)}, {CHANGED: spans})] if spans else []


def serve(  # noqa: PLR0913 - the items and faults, how to read and place them, the backend and its kind, the rate, step
    items: list[dict[str, Any]],
    faults: FakeFaults,
    read: Read,
    place: Place,
    backend: str,
    kind: Kind,
    rate: int,
    step_ns: int,
    language: str | None,
    takes: Collection[str],
) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"transcript": <transcript@3 wire form>}}` per item, or its typed fault.

    A transcript with no segment, or for an aligner only segments without a word, gives an empty transcript over the
    whole audio, in the call's `language` else its own, with no segment placed, no language checked, and a note.

    An item is in the call's `language`, else in its transcript's, and then the output holds it. With neither it is
    taken for English, which a note says. One in another language than the backend `takes` is refused (`spoken`).

    Each segment of an item's transcript is placed alone. One that cannot be (a content fault of its own) keeps its
    words with no span, and the item carries a note of it beside its outputs: its index, `backend`, and why. A segment
    whose words `confine` left without a span, or in which a recogniser heard none, has a note too. A note of the item
    counts the words that have a `CHANGED` time, with their spans. The item fails when no segment is placed, and when a
    segment with no span is longer than the backend places.
    """
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            samples, clock_id = read(item, faults)
            transcript = item["inputs"]["transcript"]
            placeable = regions(transcript, samples.size, rate)
            if not placeable or (kind == "aligner" and not any(region.text.split() for region in placeable)):
                wire = aligned([], [], samples.size, rate, clock_id, step_ns, language or language_of(transcript))
                results.append({"outputs": {"transcript": wire}, "notes": [_no_words(placeable, backend)]})
                continue
            code, known = spoken(backend, language, transcript, takes)
            found, words, notes = [], [], [] if known else [assumed_english(backend)]
            first_fault: ContentFault | None = None
            faulted = 0
            for index, region in enumerate(placeable):
                try:
                    text, placed = place(samples, region, code)
                    placed, left = confine(placed, region, kind)
                    if left:
                        notes.append(unplaced(index, backend, ContentFault(left_message(left))))
                    if not text.split():
                        notes.append(unplaced(index, backend, ContentFault("no word heard in the segment")))
                except ContentFault as fault:
                    if isinstance(fault, TooLong) and not region.spanned:
                        raise
                    text, placed = region.text, [Word(w, None, None) for w in region.text.split()]
                    notes.append(unplaced(index, backend, fault))
                    first_fault = first_fault or fault
                    faulted += 1
                found.append(Region(text, region.start, region.end))
                words.append(placed)
            if first_fault is not None and faulted == len(found):
                raise first_fault
            notes += _changed(found, words, rate, backend)
            wire = aligned(found, words, samples.size, rate, clock_id, step_ns, known)
            outputs: dict[str, Any] = {"transcript": wire}
            results.append({"outputs": outputs, **({"notes": notes} if notes else {})})
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results
