"""What the `audio.align` workers share: the regions of an item's transcript and the aligned transcript's wire form.

Imports are the standard library, numpy and `senselab_worker`, so an isolated backend's env needs nothing else.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy
from senselab_worker.fake import FakeFaults
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.speech_to_text.transcript_wire import doc, node
from senselab.item_faults import init_model

DEFAULT_LANGUAGE = "en"
"""The language of a call that names none."""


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
    """One placed unit: its text, its span in samples of the region (None: not placed), and its confidence."""

    text: str
    start: int | None
    end: int | None
    confidence: float | None = None
    children: tuple["Word", ...] = ()


def ns_of(samples: int, rate: int) -> int:
    """Return `samples` at `rate` as whole nanoseconds, rounded to the nearest."""
    return (samples * NS_PER_S + rate // 2) // rate


def samples_of(ns: int, rate: int) -> int:
    """Return `ns` as whole samples at `rate`, rounded to the nearest."""
    return (ns * rate + NS_PER_S // 2) // NS_PER_S


def regions(transcript: Any, total: int, rate: int) -> list[Region]:  # noqa: ANN401 - a wire form or a kernel value
    """Return a `Region` per segment of `transcript`: its span's samples, or all `total` when it has no span.

    `transcript` is a `transcript@3.0` wire form or the kernel value. A span is read as time from the start of the
    audio, whatever clock it names, and is clipped to the audio.

    Raises:
        ContentFault: a transcript with no segment.
    """
    segments = (transcript if isinstance(transcript, Mapping) else transcript.model_dump())["segments"]
    if not segments:
        raise ContentFault("the transcript has no segment to place")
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
) -> dict[str, Any]:
    """Return the `transcript@3.0` wire form with a segment per region, dividing into its `words`.

    A word's samples are relative to its region; the segment spans its first placed word's start to its last's end,
    and has none when no word is placed. The extent is the whole audio on its clock, the times on a `step_ns` grid.
    """
    segments = []
    for region, placed in zip(regions_, words, strict=True):
        times = [(w.start, w.end) for w in placed if w.start is not None and w.end is not None]
        whole = (
            None
            if not times
            else _span(min(s for s, _ in times), max(e for _, e in times), region.start, rate, clock_id)
        )
        segments.append(node(region.text, whole, None, [_node(w, region.start, rate, clock_id) for w in placed]))
    return doc(segments, extent=span(0, ns_of(total, rate), clock_id), step_ns=step_ns)


def clip(samples: numpy.ndarray, region: Region) -> numpy.ndarray:
    """Return the samples of `region`."""
    return samples[region.start : region.end]


INIT_KEYS = frozenset({"stub", "model", "device", "array_dir"})
"""The keys of the `init` a worker of `audio.align` takes."""
Read = Callable[[dict[str, Any], FakeFaults], tuple[numpy.ndarray, str]]
"""An item and its injected faults to its mono samples and clock id, or a fault."""
Place = Callable[[numpy.ndarray, Region], tuple[str, list[Word]]]
"""All the samples of an item and a region to the text of its segment and its words, in samples of the region."""
DIAGNOSTICS_KEY = "_diagnostics"
"""The request param that adds the `diagnostics` output: why each unplaced segment was not placed."""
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
    build: Callable[[Mapping[str, Any], str], Any],
) -> State:
    """Return the worker `who`'s state from `init`: `stub()` under `"stub": True`, else `build(model, device)`.

    `init` holds `model` (`{"source": "hf", "id", "identity"}`, `identity` a 40-hex commit) and `device`, or
    `"stub": True`; it may hold `array_dir`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, INIT_KEYS, who)
    if model is None:
        return State(stub())
    return State(build(model, str(init.get("device", "cpu"))))


def model_bytes(state: State) -> int:
    """Return the bytes of the loaded model's parameters, 0 for the stub."""
    model = getattr(state.model, "model", None)
    return 0 if model is None else int(sum(p.numel() * p.element_size() for p in model.parameters()))


def serve(  # noqa: PLR0913 - the items and their faults, how to read and place them, the rate, the step, diagnostics
    items: list[dict[str, Any]],
    faults: FakeFaults,
    read: Read,
    place: Place,
    rate: int,
    step_ns: int,
    *,
    diagnostics: bool = False,
) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"transcript": <transcript@3.0 wire form>}}` per item, or its typed fault.

    Each segment of an item's transcript is placed alone. One that cannot be (a content fault of its own) keeps its
    words with no span, and `diagnostics` adds why. The item fails when no segment is placed, and when a segment with no
    span is longer than the backend places.
    """
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            samples, clock_id = read(item, faults)
            found, words, unplaced = [], [], []
            first_fault: ContentFault | None = None
            for index, region in enumerate(regions(item["inputs"]["transcript"], samples.size, rate)):
                try:
                    text, placed = place(samples, region)
                except ContentFault as fault:
                    if isinstance(fault, TooLong) and not region.spanned:
                        raise
                    text, placed = region.text, [Word(w, None, None) for w in region.text.split()]
                    unplaced.append({"segment": index, "reason": str(fault)})
                    first_fault = first_fault or fault
                found.append(Region(text, region.start, region.end))
                words.append(placed)
            if first_fault is not None and len(unplaced) == len(found):
                raise first_fault
            outputs: dict[str, Any] = {"transcript": aligned(found, words, samples.size, rate, clock_id, step_ns)}
            if diagnostics:
                outputs["diagnostics"] = {"unplaced": unplaced}
            results.append({"outputs": outputs})
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results
