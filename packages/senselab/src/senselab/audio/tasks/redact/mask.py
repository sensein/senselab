"""`audio.redact`: the words that text spans touch, masked in the audio, and the intervals that were masked.

The backend `numpy` and its worker (`load`, `handle`) are this module.
"""

import math
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

import numpy
from pydantic import Field, model_validator
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals, TextSpans, Transcript, TranscriptNode
from senselab_core.kernel.signals import Audio, PlainText
from senselab_core.kernel.time import Span
from senselab_core.kernel.wire import from_wire_form
from senselab_worker.canonical import canonical_text
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.audio.tasks.redact.mask"
Fill = Literal["silence", "bleep"]
LABEL_SEPARATOR = "+"
"""Joins the labels of spans whose masks merged."""


class RedactParams(TaskParams):
    """Params of `audio.redact`: the `pad_s` each mask grows by, the `fill` and for a bleep its `bleep_hz`."""

    pad_s: float = Field(
        ge=0,
        allow_inf_nan=False,
        description="Seconds each mask grows by on both sides; masks that then overlap or touch are one.",
        examples=[0.1],
        json_schema_extra={"contract_probe": 0.005},
    )
    fill: Fill = Field(
        description="`silence` writes zeros; `bleep` writes a sine at `bleep_hz` scaled to the peak of the samples it "
        "replaces.",
        examples=["silence"],
        json_schema_extra={"contract_probe": "silence"},
    )
    bleep_hz: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="The bleep's frequency in Hz, given with `fill` `bleep` and only then.",
        examples=[1000.0],
    )

    @model_validator(mode="after")
    def _a_bleep_has_its_frequency(self) -> "RedactParams":
        if (self.fill == "bleep") != (self.bleep_hz is not None):
            raise ValueError("bleep_hz is given with fill 'bleep' and only then")
        return self


@task(name="audio.redact", version="1", kind="transform")
class Redact:
    """Mask the audio where the words that `spans` touch are spoken, and return where.

    `spans` are character spans over the transcript's text, its segments' texts joined by one space. Letters and
    digits are compared casefolded under NFKC, punctuation and spaces ignored. Where a segment's words spell the
    same as its text, each letter is spoken where its word is; where the words' letters are a subsequence of the
    text's, every letter of the segment is spoken anywhere in the recording; a segment with no words is spoken from
    the start of the previous cluster of overlapping timed segments to the end of the next (the audio's ends for the
    first and last, the whole recording when any timed segments overlap). A span's mask runs from the earliest start
    to the latest end of the places it touches, grown by the transcript's `time_step_ns` (when coarser than a
    sample; that is the grid of the times, and a model's timing error is what `pad_s` covers) and by `pad_s`, and
    clamped to the recording. Masks that overlap or touch merge, their labels joined by `+`. A mask starts at the
    sample holding its start and ends after the sample holding its end, in every channel.

    A span that cannot be placed fails its item with no audio: one that touches no letter, a touched place with no
    time, no duration, another clock than the audio's or outside it, letters that no word matches (other content, not
    another spelling), words or segments whose times do not follow the text, and spans over another text. The error
    names offsets, never text. `masked` has one interval per merged mask, on the audio's clock.
    """

    inputs = {"audio": Audio, "spans": TextSpans, "transcript": Transcript}
    outputs = {"audio": Audio, "masked": Intervals}
    Params = RedactParams


@series.host_backend("audio.redact", WORKER_MODULE, requirements=("numpy",))
class Numpy:
    """The mask in numpy."""


@dataclass(frozen=True)
class Place:
    """Where some characters are spoken: the spans of the words that cover them, none when no word does."""

    words: tuple[Span | None, ...]


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _letters(text: str) -> list[tuple[str, int]]:
    """Return the letters and digits of `text` in order, each casefolded after NFKC, with its index in `text`."""
    return [(c, i) for i, ch in enumerate(text) for c in unicodedata.normalize("NFKC", ch).casefold() if c.isalnum()]


def _is_subsequence(part: str, whole: str) -> bool:
    rest = iter(whole)
    return all(c in rest for c in part)


def _place_segment(
    segment: TranscriptNode, text: str, offset: int, at: list[Place | None], reach: tuple[Span | None, Span | None]
) -> None:
    """Set `at[offset + i]` to where character `i` of the canonical `text` of `segment` is spoken.

    Without words the segment's span, widened to `reach[0]`, covers all of its letters. With words, when the letters of
    the text and of the words, in order, are the same, each letter has its word's span; when the words' letters are
    a subsequence of the text's, every letter has `reach[1]`, all of the recording; otherwise no word matches.

    Raises:
        ContentFault: the words' times decrease in the order of the text.
    """
    room, audio = reach
    letters = _letters(text)
    stream = "".join(c for c, _ in letters)
    if not segment.children:
        whole = Place((segment.span, room))
        for _, i in letters:
            at[offset + i] = whole
        return
    heard = [(c, k) for k, word in enumerate(segment.children) for c, _ in _letters(canonical_text(word.text))]
    spoken = "".join(c for c, _ in heard)
    if spoken == stream:
        starts = [w.span.start_ns for k in dict.fromkeys(k for _, k in heard) if (w := segment.children[k]).span]
        if any(b < a for a, b in zip(starts, starts[1:], strict=False)):
            raise ContentFault("the times of the words do not follow the order of the text: not in time order")
        places = [Place((word.span,)) for word in segment.children]
        for (_, i), (_, k) in zip(letters, heard, strict=True):
            at[offset + i] = places[k]
        return
    if _is_subsequence(spoken, stream):
        timed = tuple(w.span for w in segment.children if w.span is not None)
        found = Place((audio, *timed)) if segment.span is not None else Place((None,))
    else:
        found = Place(())
    for _, i in letters:
        at[offset + i] = found


def _rooms(transcript: Transcript, duration_ns: Fraction) -> list[Span | None]:
    """Return, per segment, the time from the start of the previous cluster to the end of the next one.

    Timed segments that overlap form a cluster; a segment's room runs from the start of the cluster before its own
    (the start of the audio for the first) to the end of the cluster after it (the end of the audio for the last), so
    that a word dropped at its edge and spoken over a neighbour is inside. An untimed segment has none.

    Raises:
        ContentFault: the timed segments do not start in order.
    """
    timed = [(i, s.span) for i, s in enumerate(transcript.segments) if s.span is not None]
    if any(b.start_ns < a.start_ns for (_, a), (_, b) in zip(timed, timed[1:], strict=False)):
        raise ContentFault("the segments do not follow one another in time: not in time order")
    clusters: list[list[tuple[int, Span]]] = []
    reach = 0
    for member in timed:
        if clusters and member[1].start_ns < reach:
            clusters[-1].append(member)
            reach = max(reach, member[1].end_ns)
        else:
            clusters.append([member])
            reach = member[1].end_ns
    rooms: list[Span | None] = [None] * len(transcript.segments)
    if any(len(cluster) > 1 for cluster in clusters):
        everywhere = math.floor(duration_ns)
        for i, own in timed:
            rooms[i] = Span(start_ns=0, end_ns=max(everywhere, own.end_ns), clock_id=own.clock_id)
        return rooms
    for k, cluster in enumerate(clusters):
        before = min(m.start_ns for _, m in clusters[k - 1]) if k else 0
        after = max(m.end_ns for _, m in clusters[k + 1]) if k + 1 < len(clusters) else math.floor(duration_ns)
        for i, own in cluster:
            rooms[i] = Span(start_ns=min(before, own.start_ns), end_ns=max(after, own.end_ns), clock_id=own.clock_id)
    return rooms


def _text_places(transcript: Transcript, duration_ns: Fraction) -> tuple[str, list[Place | None]]:
    """Return the text the spans are over and, for each of its characters, where it is spoken (None: not a letter)."""
    texts = [canonical_text(s.text) for s in transcript.segments]
    text = " ".join(texts)
    if PlainText(content=text).content != text:
        raise ContentFault("the transcript's text is not in canonical form, so span offsets over it have no meaning")
    at: list[Place | None] = [None] * len(text)
    offset = 0
    for segment, canonical, room in zip(transcript.segments, texts, _rooms(transcript, duration_ns), strict=True):
        every = (
            None
            if segment.span is None
            else Span(
                start_ns=0, end_ns=max(math.floor(duration_ns), segment.span.end_ns), clock_id=segment.span.clock_id
            )
        )
        _place_segment(segment, canonical, offset, at, (room, every))
        offset += len(canonical) + 1
    return text, at


def _reach(place: Place, where: str, clocks: frozenset[str], duration_ns: Fraction) -> tuple[int, int]:
    """Return the first and last ns of `place`, which the span `where` touches.

    Raises:
        ContentFault: a word has no time, no duration, a clock the audio does not have, or lies outside the audio.
    """
    if not place.words:
        raise ContentFault(f"{where}: letters or digits that no word of the transcript matches")
    if any(w is None for w in place.words):
        raise ContentFault(f"{where}: a word with no time")
    spans = [w for w in place.words if w is not None]
    if any(w.clock_id not in clocks for w in spans):
        raise ContentFault(f"{where}: a time on a clock the audio is not on, {sorted(clocks)}")
    low, high = min(w.start_ns for w in spans), max(w.end_ns for w in spans)
    if high <= low:
        raise ContentFault(f"{where}: a word with no duration")
    if low < 0 or high > duration_ns:
        raise ContentFault(f"{where}: a word outside the audio, which lasts {duration_ns} ns")
    return low, high


def _floor_samples(ns: int, rate: float) -> int:
    return math.floor(Fraction(ns) * Fraction(rate) / NS_PER_S)


def _ceil_samples(ns: int, rate: float) -> int:
    return math.ceil(Fraction(ns) * Fraction(rate) / NS_PER_S)


def _ceil_ns(frame: int, rate: float) -> int:
    return math.ceil(Fraction(frame) * NS_PER_S / Fraction(rate))


def _masks(
    spans: TextSpans, at: Sequence[Place | None], widen_ns: int, clocks: frozenset[str], duration_ns: Fraction
) -> list[tuple[int, int, str]]:
    """Return, per span, the ns it masks and its label, in span order, each widened by `widen_ns` before padding.

    Raises:
        ContentFault: a span touches no letter, or a place it touches cannot be used.
    """
    found: list[tuple[int, int, str]] = []
    for index, (first, last, label) in enumerate(
        zip(spans.start.tolist(), spans.end.tolist(), spans.label.tolist(), strict=True)
    ):
        where = f"span {index}, characters [{first}, {last})"
        touched = {id(p): p for p in at[first:last] if p is not None}
        if not touched:
            raise ContentFault(f"{where}: no word to mask")
        reaches = [_reach(p, where, clocks, duration_ns) for p in touched.values()]
        found.append((min(a for a, _ in reaches) - widen_ns, max(b for _, b in reaches) + widen_ns, str(label)))
    return found


def _joined(labels: list[str], more: Sequence[str]) -> list[str]:
    return [*labels, *(x for x in dict.fromkeys(more) if x not in labels)]


def _merged(rows: Sequence[tuple[int, int, str]], pad_ns: int) -> list[tuple[int, int, list[str]]]:
    """Return `rows` padded by `pad_ns`, joined where one starts at or before the reach so far, labels deduplicated."""
    joined: list[tuple[int, int, list[str]]] = []
    for low, high, label in sorted(((a - pad_ns, b + pad_ns, label) for a, b, label in rows), key=lambda r: r[0]):
        labels = label.split(LABEL_SEPARATOR)
        if joined and low <= joined[-1][1]:
            before = joined[-1]
            joined[-1] = (before[0], max(before[1], high), _joined(before[2], labels))
        else:
            joined.append((low, high, _joined([], labels)))
    return joined


def _ranges(rows: Sequence[tuple[int, int, list[str]]], rate: float, frames: int) -> list[tuple[int, int, list[str]]]:
    """Return `rows` as sample ranges `[first, stop)` clamped to the recording, those that share a sample joined."""
    ranges: list[tuple[int, int, list[str]]] = []
    for low, high, labels in rows:
        first, stop = max(0, _floor_samples(low, rate)), min(frames, _ceil_samples(high, rate))
        if ranges and first < ranges[-1][1]:
            before = ranges[-1]
            ranges[-1] = (before[0], max(before[1], stop), _joined(before[2], labels))
        else:
            ranges.append((first, stop, labels))
    return ranges


def _bleep(peak: float, frames: int, hz: float, rate: float) -> numpy.ndarray:
    t = numpy.arange(frames, dtype=numpy.float32) / rate
    return (peak * numpy.sin(2.0 * numpy.pi * hz * t)).astype(numpy.float32)


def _kernel(value: object) -> Any:  # noqa: ANN401 - a kernel value or its wire form
    return from_wire_form(value) if isinstance(value, Mapping) else value


def _work(inputs: Mapping[str, Any], params: RedactParams) -> dict[str, Any]:
    audio, spans, transcript = (_kernel(inputs[port]) for port in ("audio", "spans", "transcript"))
    rate = audio.sampling_rate
    source = series.samples_of(audio).astype(numpy.float32, copy=False)
    frames = source.shape[1]
    if params.fill == "bleep" and params.bleep_hz is not None and params.bleep_hz * 2 >= rate:
        raise ContentFault(
            f"a bleep at {params.bleep_hz} Hz aliases at a sampling rate of {rate} Hz: it must be under half"
        )
    duration_ns = Fraction(frames) * NS_PER_S / Fraction(rate)
    text, at = _text_places(transcript, duration_ns)
    if spans.text != PlainText(content=text).identity or spans.length != len(text):
        raise ContentFault("the spans are over another text than the transcript's segments joined by one space")
    step = transcript.time_step_ns or 0
    rows = _masks(spans, at, step if step > series.step_ns(rate) else 0, series.clocks_of(audio), duration_ns)
    ranges = _ranges(_merged(rows, series.seconds_ns(params.pad_s)), rate, frames)
    x = numpy.array(source, dtype=numpy.float32, copy=True)
    for first, stop, _ in ranges:
        peak = float(numpy.abs(source[:, first:stop]).max())
        x[:, first:stop] = 0.0 if params.fill == "silence" else _bleep(peak, stop - first, params.bleep_hz or 0.0, rate)
    masked = Intervals(
        start_ns=numpy.array([series.ns_at(f, rate) for f, _, _ in ranges], dtype=numpy.int64),
        end_ns=numpy.array([_ceil_ns(s, rate) for _, s, _ in ranges], dtype=numpy.int64),
        label=numpy.array([LABEL_SEPARATOR.join(labels) for _, _, labels in ranges], dtype=str),
        clock_id=series.clock_of(audio),
        time_step_ns=series.step_ns(rate),
    )
    return {"audio": series.like_series(audio, audio.channels, rate, x), "masked": masked}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"audio": <wire form>, "masked": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, RedactParams, _work)
