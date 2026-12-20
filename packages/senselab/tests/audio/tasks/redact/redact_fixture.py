"""Items of `audio.redact` for its tests: audio on a named clock, timed transcripts, spans and the item holding them."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy
from senselab.audio.tasks.redact import mask
from senselab.signal.tasks import series
from senselab_core.kernel.results import Intervals, TextSpans, Transcript, TranscriptNode
from senselab_core.kernel.signals import Audio, PlainText, RegularGroup, audio_channels
from senselab_core.kernel.time import Span, TimeAnchor
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.audio_io import READER
from senselab_worker.faults import ContentFault

MS = 1_000_000
CLOCK = "clock-a"
FRAMES = 2000
RATE = 1000.0
SECRET = "Zebediah"
"""A name no message of a refusal may carry."""
Spans = Sequence[tuple[int, int, str]]


def audio_of(samples: numpy.ndarray, rate: float = RATE) -> Audio:
    """Return `samples` `(channels, n)` as audio at `rate` on the clock `CLOCK`."""
    x = numpy.asarray(samples, dtype=numpy.float32)
    group = RegularGroup(channels=audio_channels(x.shape[0]), sampling_rate=rate, data=x)
    return series.recording_of(Audio, group, TimeAnchor(clock_id=CLOCK, absolute_start_ns=None))  # type: ignore[no-any-return]


def audio(frames: int = FRAMES, rate: float = RATE, channels: int = 1, seed: int = 0) -> Audio:
    """Return noise of `frames` samples whose magnitude is in [0.1, 0.9], so that no sample is zero."""
    rng = numpy.random.default_rng(seed)
    x = rng.uniform(0.1, 0.9, (channels, frames)) * rng.choice([-1.0, 1.0], (channels, frames))
    return audio_of(x, rate)


def samples(a: Audio) -> numpy.ndarray:
    """Return the samples of `a` as `(channels, n)`."""
    return numpy.asarray(series.samples_of(a))


def _span(start_ns: int, end_ns: int, clock: str) -> Span:
    return Span(start_ns=start_ns, end_ns=end_ns, clock_id=clock)


def _transcript(segments: Sequence[TranscriptNode], extent_ns: int, step_ns: int, clock: str) -> Transcript:
    timed = [n.span for s in segments for n in s.nodes() if n.span is not None]
    end = max([extent_ns, *(s.end_ns for s in timed)])
    return Transcript(
        segments=tuple(segments),
        extent=_span(0, end, clock) if timed else None,
        time_step_ns=step_ns if timed else None,
    )


def words(  # noqa: PLR0913 - one argument per thing a test varies
    text: str,
    *,
    words: Sequence[str] | None = None,
    times: Mapping[str, tuple[int, int] | None] | None = None,
    step_ns: int = 1,
    frames: int = FRAMES,
    rate: float = RATE,
    word_ms: int = 100,
    clock: str = CLOCK,
    segment_timed: bool = True,
) -> Transcript:
    """Return one segment `text` whose words, each `word_ms` long from 0, are `words` (the tokens of `text`).

    `times` gives a word's `(start_ns, end_ns)`, or `None` for an untimed word.
    """
    names = list(text.split() if words is None else words)
    given = dict(times or {})
    children = []
    for i, name in enumerate(names):
        when = given.get(name, (i * word_ms * MS, (i + 1) * word_ms * MS))
        children.append(TranscriptNode(text=name, span=None if when is None else _span(*when, clock)))
    placed = [c.span for c in children if c.span is not None]
    whole = _span(min(s.start_ns for s in placed), max(s.end_ns for s in placed), clock) if placed else None
    segment = TranscriptNode(text=text, span=whole if segment_timed else None, children=tuple(children))
    return _transcript([segment], round(frames / rate * 1e9), step_ns, clock)


def segments(*parts: tuple[str, int | None, int | None], step_ns: int = 1) -> Transcript:
    """Return segments `(text, start_ms, end_ms)` with no words; a `None` start leaves the segment untimed."""
    nodes = [
        TranscriptNode(text=t, span=None if a is None or b is None else _span(a * MS, b * MS, CLOCK))
        for t, a, b in parts
    ]
    return _transcript(nodes, 0, step_ns, CLOCK)


def words_in_segments(texts: Sequence[str], start_ms: int, word_ms: int) -> Transcript:
    """Return one segment per entry of `texts`, each word `word_ms` long, one after another from `start_ms`."""
    nodes, at = [], start_ms
    for text in texts:
        children = []
        for token in text.split():
            children.append(TranscriptNode(text=token, span=_span(at * MS, (at + word_ms) * MS, CLOCK)))
            at += word_ms
        first, last = children[0].span, children[-1].span
        assert first is not None and last is not None
        nodes.append(
            TranscriptNode(text=text, span=_span(first.start_ns, last.end_ns, CLOCK), children=tuple(children))
        )
    return _transcript(nodes, 0, 1, CLOCK)


def timed_words(
    a: Audio, spoken: Sequence[tuple[str, float, float]], exact_ns: Sequence[tuple[int, int]] | None = None
) -> Transcript:
    """Return one segment of the words `(text, start_s, end_s)` on `a`'s clock, or at `exact_ns` when given."""
    ns = list(exact_ns) if exact_ns is not None else [(round(s * 1e9), round(e * 1e9)) for _, s, e in spoken]
    children = tuple(
        TranscriptNode(text=w, span=_span(s, e, a.anchor.clock_id))
        for (w, _, _), (s, e) in zip(spoken, ns, strict=True)
    )
    whole = _span(min(s for s, _ in ns), max(e for _, e in ns), a.anchor.clock_id)
    segment = TranscriptNode(text=" ".join(w for w, _, _ in spoken), span=whole, children=children)
    frames = series.samples_of(a).shape[1]
    return _transcript([segment], round(frames / a.sampling_rate * 1e9), 1, a.anchor.clock_id)


def chars(text: str, start: int, end: int, label: str) -> tuple[int, int, str]:
    """Return the span of characters `[start, end)` of `text` with `label`."""
    assert 0 <= start <= end <= len(text)
    return start, end, label


def over(text: str, part: str, label: str) -> tuple[int, int, str]:
    """Return the span of the first occurrence of `part` in `text`."""
    at = text.index(part)
    return at, at + len(part), label


def text_spans(text: str, spans: Spans) -> TextSpans:
    """Return `spans` as a `TextSpans` over `text`."""
    return TextSpans.over(
        PlainText(content=text),
        start=numpy.array([s for s, _, _ in spans], dtype=numpy.int64),
        end=numpy.array([e for _, e, _ in spans], dtype=numpy.int64),
        label=numpy.array([lab for _, _, lab in spans], dtype=str) if spans else numpy.array([], dtype=str),
    )


def joined(transcript: Transcript) -> str:
    """Return the text the spans of a transcript are over: its segments' texts joined by one space."""
    return " ".join(s.text for s in transcript.segments)


def item(name: str, a: Audio, transcript: Transcript, spans: Spans, text: str | None = None) -> dict[str, Any]:
    """Return the item `name` over `a`, `transcript` and `spans`, which are over the transcript's text or `text`."""
    given = text_spans(joined(transcript) if text is None else text, spans)
    return {
        "id": name,
        "inputs": {
            "audio": wire_form(a, READER),
            "transcript": wire_form(transcript, READER),
            "spans": wire_form(given, READER),
        },
    }


def _request(params: Mapping[str, Any]) -> dict[str, Any]:
    return {"pad_s": 0.0, "fill": "silence", **params, "backend_params": {}}


def redact(a: Audio, transcript: Transcript, spans: Spans, **params: Any) -> tuple[Audio, Intervals]:  # noqa: ANN401
    """Return the redacted audio and its masked intervals from the worker on one item."""
    [result] = mask.handle(None, [item("a", a, transcript, spans)], _request(params))
    assert "error" not in result, result["error"]
    out, masked = (from_wire_form(result["outputs"][port]) for port in ("audio", "masked"))
    assert isinstance(out, Audio) and isinstance(masked, Intervals)
    return out, masked


def refused(a: Audio, transcript: Transcript, spans: Spans, text: str | None = None, **params: Any) -> BaseException:  # noqa: ANN401
    """Return the error the worker reports for one item."""
    [result] = mask.handle(None, [item("a", a, transcript, spans, text)], _request(params))
    assert "outputs" not in result, result["outputs"]
    error = result["error"]
    assert isinstance(error, BaseException)
    return error


def unplaceable(case: str) -> tuple[Transcript, Spans, str | None]:
    """Return a transcript, spans and the text they are over (None: the transcript's) where `SECRET` has no place.

    `case` names the reason.
    """
    text = f"my name is {SECRET} today"
    spans = [over(text, SECRET, "NAME")]
    cases: dict[str, tuple[Transcript, str | None]] = {
        "untimed word": (words(text, times={SECRET: None}), None),
        "unmatched token": (words(text, words=["my", "name", "is", "something", "else", "today"]), None),
        "other text": (words(text), text + " and more"),
        "other clock": (words(text, clock="elsewhere"), None),
        "beyond the audio": (
            words(text, times={SECRET: (3000 * MS, 3100 * MS), "today": (3100 * MS, 3200 * MS)}),
            None,
        ),
        "no duration": (words(text, times={SECRET: (300 * MS, 300 * MS)}), None),
        "untimed segment": (segments((text, None, None)), None),
    }
    transcript, over_text = cases[case]
    return transcript, spans, over_text


def same(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Return whether two results of the worker hold the same redacted audio and the same masked intervals."""
    out_a, masked_a = (from_wire_form(a["outputs"][p]) for p in ("audio", "masked"))
    out_b, masked_b = (from_wire_form(b["outputs"][p]) for p in ("audio", "masked"))
    assert isinstance(out_a, Audio) and isinstance(out_b, Audio)
    assert isinstance(masked_a, Intervals) and isinstance(masked_b, Intervals)
    return bool(
        out_a.identity == out_b.identity
        and numpy.array_equal(samples(out_a), samples(out_b))
        and numpy.array_equal(masked_a.start_ns, masked_b.start_ns)
        and numpy.array_equal(masked_a.end_ns, masked_b.end_ns)
        and numpy.array_equal(masked_a.label, masked_b.label)
    )


def timed_segment(
    text: str, entries: Sequence[tuple[str, int, int]], step_ns: int = 1, whole_ms: tuple[int, int] | None = None
) -> Transcript:
    """Return one segment `text` whose words are `entries` `(word, start_ms, end_ms)`, in the order given.

    The segment spans the words, or `whole_ms` when given.
    """
    children = tuple(TranscriptNode(text=w, span=_span(a * MS, b * MS, CLOCK)) for w, a, b in entries)
    first, last = whole_ms or (min(a for _, a, _ in entries), max(b for _, _, b in entries))
    whole = _span(first * MS, last * MS, CLOCK)
    return _transcript(
        [TranscriptNode(text=text, span=whole, children=children)], round(FRAMES / RATE * 1e9), step_ns, CLOCK
    )


def attempt(a: Audio, transcript: Transcript, spans: Spans, **params: Any) -> Audio | None:  # noqa: ANN401
    """Return the redacted audio, or None when the worker refuses the item with a content fault."""
    [result] = mask.handle(None, [item("a", a, transcript, spans)], _request(params))
    if "error" in result:
        assert isinstance(result["error"], ContentFault), result["error"]
        return None
    out = from_wire_form(result["outputs"]["audio"])
    assert isinstance(out, Audio)
    return out


def segmented(
    parts: Sequence[tuple[str, tuple[int, int], Sequence[tuple[str, int, int]]]],
    extent_ms: tuple[int, int] | None = None,
    step_ns: int = 1,
) -> Transcript:
    """Return segments `(text, (start_ms, end_ms), words)`, a word being `(text, start_ms, end_ms)`."""
    nodes = [
        TranscriptNode(
            text=text,
            span=_span(a * MS, b * MS, CLOCK),
            children=tuple(TranscriptNode(text=w, span=_span(x * MS, y * MS, CLOCK)) for w, x, y in words),
        )
        for text, (a, b), words in parts
    ]
    if extent_ms is None:
        return _transcript(nodes, round(FRAMES / RATE * 1e9), step_ns, CLOCK)
    return Transcript(
        segments=tuple(nodes), extent=_span(extent_ms[0] * MS, extent_ms[1] * MS, CLOCK), time_step_ns=step_ns
    )
