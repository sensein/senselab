"""The `speech_pii` pipeline on a public CC-BY video: its soundtrack is redacted at the words the PII spans touch.

`SPEECH_PII_CLIP` names the video and `SPEECH_PII_RESULTS` the JSON file the run's evidence is written to; unset, the
test skips (the ORCD step sets both). `SPEECH_PII_STACK` names the stack of `text.pii_spans`, `vllm` or
`transformers`; unset, the profile's own order places it. The test asserts that the run succeeded, that the redacted
audio is the soundtrack as demuxed and that every mask lies inside it; what was found is evidence, not asserted.
"""

import json
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab.pipelines import speech_pii
from senselab.signal.tasks import series
from senselab_core.kernel.results import Intervals, TextSpans, Transcript, TranscriptNode
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.time import Span
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.layers import load_profile
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_worker.canonical import canonical_text
from senselab_worker.units import NS_PER_S

import senselab as sl

CLIP, RESULTS, STACK = "SPEECH_PII_CLIP", "SPEECH_PII_RESULTS", "SPEECH_PII_STACK"
SETTINGS = {"pad_s": 0.1, "fill": "silence"}
"""A margin of 100 ms, the 1.x parity run's, and silence; a usecase choice, not a default of the pipeline."""


def _word_ranges(transcript: Transcript) -> tuple[list[int], list[tuple[int, int, bool]]]:
    """Return per segment the words left without a span, and each word's range in `transcript.content`.

    A range carries whether its word has no span; a word is found in its segment's canonical text in order.
    """
    offset, left, ranges = 0, [], []
    for segment in transcript.segments:
        canonical = canonical_text(segment.text)
        cursor, count = 0, 0
        for word in segment.children:
            text = canonical_text(word.text)
            at = canonical.find(text, cursor)
            if at < 0:
                continue
            cursor = at + len(text)
            count += word.span is None
            ranges.append((offset + at, offset + cursor, word.span is None))
        left.append(count)
        offset += len(canonical) + len(Transcript.SEGMENT_SEPARATOR)
    return left, ranges


def unplaced_evidence(transcript: Transcript, spans: TextSpans) -> dict[str, Any]:
    """Return the words per segment the aligner left without a span, and per span whether it touches such a word."""
    left, ranges = _word_ranges(transcript)
    touches = [
        any(a < end and start < b and unplaced for start, end, unplaced in ranges)
        for a, b in zip(spans.start.tolist(), spans.end.tolist(), strict=True)
    ]
    return {"unplaced_words_per_segment": left, "span_touches_unplaced_word": touches}


def _evidence(transcript: Transcript, spans: TextSpans, masked: Intervals) -> dict[str, Any]:
    words = [w for s in transcript.segments for w in s.children]
    text = transcript.content
    return {
        "segments": len(transcript.segments),
        "words": len(words),
        "spans": [
            {"label": str(label), "quote": text[a:b]}
            for a, b, label in zip(spans.start, spans.end, spans.label, strict=True)
        ],
        "masked_s": [[a / NS_PER_S, b / NS_PER_S] for a, b in zip(masked.start_ns, masked.end_ns, strict=True)],
        **unplaced_evidence(transcript, spans),
    }


@pytest.mark.logic
def test_the_evidence_names_the_words_without_a_span_and_the_spans_that_touch_one() -> None:
    """Two segments, the second with a word left without a span: the count per segment, and which spans touch it."""
    placed = Span(start_ns=0, end_ns=1, clock_id="c")
    first = TranscriptNode(
        text="call me", children=(TranscriptNode(text="call", span=placed), TranscriptNode(text="me", span=placed))
    )
    second = TranscriptNode(
        text="Smith runs", children=(TranscriptNode(text="Smith"), TranscriptNode(text="runs", span=placed))
    )
    transcript = Transcript(segments=(first, second), extent=placed, time_step_ns=1)
    assert transcript.content == "call me Smith runs"
    spans = TextSpans(
        text=transcript.identity,
        length=len(transcript.content),
        start=numpy.array([0, 8, 14]),
        end=numpy.array([4, 13, 18]),
        label=numpy.array(["A", "B", "C"]),
        score=numpy.array([0.5, 0.5, 0.5]),
    )
    found = unplaced_evidence(transcript, spans)
    assert found == {"unplaced_words_per_segment": [0, 1], "span_touches_unplaced_word": [False, True, False]}


@pytest.mark.usecase
@pytest.mark.model
def test_speech_pii_redacts_the_soundtrack_of_a_public_video(
    tmp_path: Path, site_profile: Callable[..., ExecutionProfile]
) -> None:
    """The pipeline runs on the clip; the masked audio keeps the soundtrack's channels and rate, each mask inside it."""
    clip, out = os.environ.get(CLIP), os.environ.get(RESULTS)
    if not clip or not out:
        pytest.skip(f"set {CLIP} and {RESULTS}; the ORCD step does")
    stack = os.environ.get(STACK)
    config = load_profile("run", "default", overrides={"pipelines": {speech_pii.NAME: SETTINGS}})
    outer = sl.Pipeline("redacted_clips")
    found = outer.add(speech_pii.build(config), video=outer.map(outer.input("video", "list[Video]")))
    outer.output(audio=found.out.audio, masked=found.out.masked, spans=found.out.spans, transcript=found.out.transcript)
    preferences = {"text.pii_spans": [stack]} if stack else {}
    execution = site_profile({"devices": ["cuda", "cpu"], "stack_preferences": preferences})
    with sl.use(execution=execution, store=tmp_path / "store"):
        results = sl.run(outer, sl.Dataset.from_records([{"id": "clip", "inputs": {"video": clip}}]))
    assert not results.failures, results.failures
    parts: dict[str, Any] = {}
    for port in ("audio", "masked", "spans", "transcript"):
        form = results.outputs(port)["clip"]
        assert isinstance(form, Mapping), (port, form)
        parts[port] = from_wire_form(form)
    audio, masked = parts["audio"], parts["masked"]
    assert isinstance(audio, Audio) and isinstance(masked, Intervals)
    samples = numpy.asarray(series.samples_of(audio))
    duration_ns = samples.shape[1] * NS_PER_S / audio.sampling_rate
    assert all(0 <= a < b <= duration_ns + 1 for a, b in zip(masked.start_ns, masked.end_ns, strict=True))
    for a, b in zip(masked.start_ns, masked.end_ns, strict=True):
        first, stop = int(a * audio.sampling_rate // NS_PER_S), int(-(-b * audio.sampling_rate // NS_PER_S))
        assert not samples[:, first:stop].any()
    evidence = _evidence(parts["transcript"], parts["spans"], masked)
    evidence["stack"] = stack or "declared order"
    evidence["audio"] = {"channels": samples.shape[0], "rate": audio.sampling_rate, "seconds": duration_ns / NS_PER_S}
    Path(out).write_text(json.dumps(evidence, indent=1, sort_keys=True))
