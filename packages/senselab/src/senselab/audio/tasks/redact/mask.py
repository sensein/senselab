"""`audio.redact`: the words that text spans touch, masked in the audio, and the intervals that were masked.

The backend `numpy` and its worker (`load`, `handle`) are this module.
"""

import math
import unicodedata
from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate
from typing import Any, Literal

import numpy
from pydantic import Field, model_validator
from senselab_core.kernel.declare import InputsAgree, TaskParams, task
from senselab_core.kernel.results import Intervals, TextSpans, Transcript, TranscriptNode
from senselab_core.kernel.signals import Audio, PlainText
from senselab_core.kernel.time import Span
from senselab_core.kernel.wire import from_wire_form
from senselab_worker.canonical import canonical_text
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.segment_times import TIMES_FILE, Doubts, doubts
from senselab.signal.tasks import series

WORKER_MODULE = "senselab.audio.tasks.redact.mask"
Fill = Literal["silence", "bleep"]
LABEL_SEPARATOR = "+"
"""Joins the labels of spans whose masks merged."""
UNRECOGNIZED = "UNRECOGNIZED_SPEECH"
"""The label of a mask over speech that no segment holds."""


class RedactParams(TaskParams):
    """Params of `audio.redact`: how far a mask reaches, its `fill`, and whether doubtful times widen it."""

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
    expand_to_neighbors: bool = Field(
        default=False,
        description="Mask from the end of the word before to the start of the word after in time, whoever speaks "
        "them, widened by `pad_s`. With no such word, the mask goes to the start or the end of the recording.",
        examples=[True],
    )
    mask_doubtful_times: bool = Field(
        default=False,
        description="Mask more where the times of the segments cannot be right. A span in a segment too short for its "
        "text, or that starts before the one before it, is masked from the end of the segment before to the start of "
        "the segment after; speech outside every segment is masked whole, as no span can be in it.",
        examples=[True],
    )

    untimed_within: int | None = Field(
        default=None,
        ge=1,
        description="Mask a word without a time from the start of this many timed words before it in its segment to "
        "the end of as many after it, and not over the whole segment. With fewer on a side, to the segment's edge.",
        examples=[3],
    )

    @model_validator(mode="after")
    def _a_bleep_has_its_frequency(self) -> "RedactParams":
        if (self.fill == "bleep") != (self.bleep_hz is not None):
            raise ValueError("bleep_hz is given with fill 'bleep' and only then")
        return self


@task(
    name="audio.redact",
    version="3",
    kind="transform",
    constraints=(InputsAgree(ports=("audio", "transcript"), property="clock_id"),),
    data_sources=(TIMES_FILE,),
)
class Redact:
    """Mask the audio where the words that `spans` touch are spoken, and return where.

    `spans` are character spans over the transcript's text, its segments' texts joined by one space. Masking is at
    the resolution of the transcript: letters and digits are compared casefolded under NFKC, punctuation and spaces
    ignored. Where a segment's words spell the same as its text, each letter is spoken where its word is; otherwise
    (a segment with no words, or words that spell something else), and for a word with no time, a letter is spoken
    within the segment's span joined with the times of all its words. So a segment span must cover all of the
    segment's speech; for word-precise masks, align the transcript first. A span's mask runs from the earliest start
    to the latest end of the places it touches, grown by the transcript's `time_step_ns` (when coarser than a sample;
    that is the grid of the times, and a model's timing error is what `pad_s` covers) and by `pad_s`, and clamped to
    the recording. Masks that overlap or touch merge, their labels joined by `+`. A mask starts at the sample holding
    its start and ends after the sample holding its end, in every channel.

    With `expand_to_neighbors` a span's mask runs instead from the last word that ends before those places to the first
    word that starts after them, in time and whoever speaks, grown in the same way. A silence there is masked, however
    long. A word that overlaps the places, has no time, no duration or no letter is passed over, and so is a segment
    without words; when no word is left, the mask goes to the start or the end of the recording. So masked words in a
    row are one mask, and a transcript without words is masked whole.

    With `untimed_within` a word with no time, in a segment whose words spell its text, is spoken instead from the start
    of that many timed words before it to the end of as many after it, in the order of the text, or to the segment's
    edge where there are fewer.

    With `mask_doubtful_times` the times of the segments are checked against the text and the sound (`segment_times`).
    A span that touches a segment whose time cannot be right is masked from the last segment before it that has a right
    one to the first after it, or the edge of the recording. A stretch outside every segment that is as loud as speech
    is masked whole, labeled `UNRECOGNIZED_SPEECH`.

    A span that cannot be placed fails its item with no audio: one that touches no letter, a touched place with no
    time, no duration or outside the audio, words whose times do not follow the text, and spans over another text.
    The error names offsets, never text. A transcript on another clock than the audio's is refused before the item
    runs. `masked` has one interval per merged mask, on the audio's clock.
    """

    inputs = {"audio": Audio, "spans": TextSpans, "transcript": Transcript}
    outputs = {"audio": Audio, "masked": Intervals}
    Params = RedactParams


@series.host_backend("audio.redact", WORKER_MODULE, requirements=("numpy",), version="3", data_sources=(TIMES_FILE,))
class Numpy:
    """The mask in numpy."""


@dataclass(frozen=True)
class Place:
    """Where some characters are spoken: the earliest start to the latest end of `spans` (None: no time)."""

    spans: tuple[Span | None, ...]


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _letters(text: str) -> list[tuple[str, int]]:
    """Return the letters and digits of `text` in order, each casefolded after NFKC, with its index in `text`."""
    return [(c, i) for i, ch in enumerate(text) for c in unicodedata.normalize("NFKC", ch).casefold() if c.isalnum()]


def _between(words: Sequence[TranscriptNode], k: int, within: int, whole: Place) -> Place:
    """Return the part of `whole` from the `within`th timed word before word `k` to the `within`th after it."""
    before = [w.span for w in words[:k] if w.span is not None]
    after = [w.span for w in words[k + 1 :] if w.span is not None]
    spans = [w for w in whole.spans if w is not None]
    if len(spans) < len(whole.spans):
        return whole
    low = before[-within].start_ns if len(before) >= within else min(w.start_ns for w in spans)
    high = after[within - 1].end_ns if len(after) >= within else max(w.end_ns for w in spans)
    return Place((spans[0].model_copy(update={"start_ns": low, "end_ns": high}),)) if low < high else whole


def _place_segment(segment: TranscriptNode, text: str, offset: int, at: list[Place | None], within: int | None) -> None:
    """Set `at[offset + i]` to where character `i` of the canonical `text` of `segment` is spoken.

    When the letters of the text and of the words, in order, are the same, each letter has its word's span, or the
    whole segment's for a word with no time (with `within`, the part around it: `_between`); otherwise every letter has
    the whole segment's: its span joined with the times of all its words, nowhere when it has no span.

    Raises:
        ContentFault: the words' times decrease in the order of the text.
    """
    letters = _letters(text)
    timed = tuple(w.span for w in segment.children if w.span is not None)
    whole = Place((segment.span, *timed) if segment.span is not None else (None,))
    heard = [(c, k) for k, word in enumerate(segment.children) for c, _ in _letters(canonical_text(word.text))]
    if not heard or "".join(c for c, _ in heard) != "".join(c for c, _ in letters):
        for _, i in letters:
            at[offset + i] = whole
        return
    starts = [w.span.start_ns for k in dict.fromkeys(k for _, k in heard) if (w := segment.children[k]).span]
    if any(b < a for a, b in zip(starts, starts[1:], strict=False)):
        raise ContentFault("the times of the words do not follow the order of the text: not in time order")
    words = segment.children
    places = [
        Place((word.span,)) if word.span is not None else _between(words, k, within, whole) if within else whole
        for k, word in enumerate(words)
    ]
    for (_, i), (_, k) in zip(letters, heard, strict=True):
        at[offset + i] = places[k]


def _text_places(transcript: Transcript, within: int | None = None) -> tuple[str, list[Place | None]]:
    """Return the text the spans are over and, for each of its characters, where it is spoken (None: not a letter)."""
    texts = [canonical_text(s.text) for s in transcript.segments]
    text = transcript.content
    if PlainText(content=text).content != text:
        raise ContentFault("the transcript's text is not in canonical form, so span offsets over it have no meaning")
    at: list[Place | None] = [None] * len(text)
    offset = 0
    for segment, canonical in zip(transcript.segments, texts, strict=True):
        _place_segment(segment, canonical, offset, at, within)
        offset += len(canonical) + len(Transcript.SEGMENT_SEPARATOR)
    return text, at


def _reach(place: Place, where: str, duration_ns: Fraction) -> tuple[int, int]:
    """Return the first and last ns of `place`, which the span `where` touches.

    Raises:
        ContentFault: the place has no time, no duration, or lies outside the audio.
    """
    spans = [w for w in place.spans if w is not None]
    if len(spans) < len(place.spans):
        raise ContentFault(f"{where}: a word or segment with no time")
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


@dataclass(frozen=True)
class _Neighbors:
    """The words of a transcript that a mask may reach to, as their sorted `ends` and sorted `starts` in ns."""

    ends: list[int]
    starts: list[int]

    @classmethod
    def of(cls, transcript: Transcript) -> "_Neighbors":
        """Return the words of `transcript` that hold a letter or digit and have a time of some duration."""
        spans = [
            word.span
            for segment in transcript.segments
            for word in segment.children
            if word.span is not None and word.span.end_ns > word.span.start_ns and _letters(canonical_text(word.text))
        ]
        return cls(sorted(w.end_ns for w in spans), sorted(w.start_ns for w in spans))

    def between(self, low: int, high: int, duration_ns: Fraction) -> tuple[int, int]:
        """Return the last end at or before `low` and the first start at or after `high`, or the recording's edges."""
        before, after = bisect_right(self.ends, low), bisect_left(self.starts, high)
        return (
            self.ends[before - 1] if before else 0,
            self.starts[after] if after < len(self.starts) else math.ceil(duration_ns),
        )


def _masks(
    spans: TextSpans, at: Sequence[Place | None], duration_ns: Fraction, neighbors: _Neighbors | None
) -> list[tuple[int, int, str]]:
    """Return, per span, the ns it masks before widening and its label, in span order; `neighbors` expands each.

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
        reaches = [_reach(p, where, duration_ns) for p in touched.values()]
        low, high = min(a for a, _ in reaches), max(b for _, b in reaches)
        if neighbors is not None:
            low, high = neighbors.between(low, high, duration_ns)
        found.append((low, high, str(label)))
    return found


def _doubted(
    rows: Sequence[tuple[int, int, str]], spans: TextSpans, transcript: Transcript, found: Doubts, duration_ns: Fraction
) -> list[tuple[int, int, str]]:
    """Return `rows`, one per span, each wide enough for the doubtful segments it touches, and one per unheard span."""
    wrong = {*found.crowded, *found.unordered}
    right = {k: s.span for k, s in enumerate(transcript.segments) if s.span is not None and k not in wrong}
    ends = [
        0,
        *accumulate(len(canonical_text(s.text)) + len(Transcript.SEGMENT_SEPARATOR) for s in transcript.segments),
    ]
    places = [
        (
            ends[k],
            ends[k + 1],
            max((w.end_ns for j, w in right.items() if j < k), default=0),
            min((w.start_ns for j, w in right.items() if j > k), default=math.ceil(duration_ns)),
        )
        for k in sorted(wrong)
    ]
    wider: list[tuple[int, int, str]] = []
    for (low, high, label), first, last in zip(rows, spans.start.tolist(), spans.end.tolist(), strict=True):
        touched = [(a, b) for start, stop, a, b in places if first < stop and start < last]
        wider.append((min([low, *(a for a, _ in touched)]), max([high, *(b for _, b in touched)]), label))
    return [*wider, *((a, b, UNRECOGNIZED) for a, b in found.unheard)]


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
    text, at = _text_places(transcript, params.untimed_within)
    if spans.text != PlainText(content=text).identity or spans.length != len(text):
        raise ContentFault("the spans are over another text than the transcript's segments joined by one space")
    step = transcript.time_step_ns or 0
    neighbors = _Neighbors.of(transcript) if params.expand_to_neighbors else None
    rows = _masks(spans, at, duration_ns, neighbors)
    if params.mask_doubtful_times:
        rows = _doubted(rows, spans, transcript, doubts(transcript, source, rate), duration_ns)
    widen_ns = series.seconds_ns(params.pad_s) + (step if step > series.step_ns(rate) else 0)
    ranges = _ranges(_merged(rows, widen_ns), rate, frames)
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
