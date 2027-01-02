"""The `transformers` backend of `audio.speech_to_text`: transcript construction, typed faults and batch isolation."""

import gc
import importlib
from collections.abc import Iterator, Sequence
from types import SimpleNamespace
from typing import Any

import numpy
import pytest
from limited_whisper_fixture import END, Late, Limited
from pydantic import ValidationError
from senselab.audio.tasks.speech_to_text import huggingface as hf
from senselab.audio.tasks.speech_to_text.crisperwhisper_backend import CrisperWhisperParams
from senselab.audio.tasks.speech_to_text.token_confidence import (
    Blocks,
    capture_token_confidence,
    drop_encoder_attentions,
    loses_the_end,
    merge_confidence_blocks,
    spelled_confidences,
)
from senselab.audio.tasks.speech_to_text.whisper_frontend import FILLED_END, FILLED_START, MIN_INPUT_NS, cut_off_message
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, InfrastructureFault, ResourceFault, error_record
from senselab_worker.serve import call_handle
from tiny_whisper_fixture import tiny_whisper

LOCK_RECORDS = packaged_lock_records("senselab")

CLOCK = "content:" + "a" * 64
PIPE_OUT = {
    "text": " hello there.",
    "chunks": [{"text": " hello", "timestamp": (0.0, 0.5)}, {"text": " there.", "timestamp": (0.5, None)}],
}
PARAMS: dict[str, Any] = {"language": None, "timestamps": "word", "backend_params": {}}
WHISPER_FRAME_NS = 20_000_000  # invariant: the pipeline's `time_precision` of a Whisper, 30 s over 1500 positions
PINNED_CHUNK_LENGTH = 30  # invariant: `chunk_length` of the pinned model's preprocessor_config.json
PINNED_MAX_SOURCE_POSITIONS = 1500  # invariant: `max_source_positions` of the pinned model's config.json


def _bounds(node: Any) -> tuple[int, int, str]:  # noqa: ANN401 - a TranscriptNode
    """Return the node's span as `(start_ns, end_ns, clock_id)`, integers."""
    assert node.span is not None
    assert type(node.span.start_ns) is int and type(node.span.end_ns) is int
    return node.span.start_ns, node.span.end_ns, node.span.clock_id


def _audio(samples: int = 1600, rate: int = 16000, channels: int = 1) -> Audio:
    x = numpy.sin(numpy.arange(samples) / 7.0).astype(numpy.float32)
    return Audio.from_array(numpy.tile(x, (channels, 1)), rate)


def _run(items: list[dict[str, Any]], params: dict[str, Any] = PARAMS, faults: dict[str, Any] | None = None) -> Any:  # noqa: ANN401
    state = hf.load({"stub": True, "device": "cpu"})
    return hf.handle(state, items, {**params, **({FAULT_KEY: faults} if faults else {})})


@pytest.mark.logic
def test_word_transcript_has_integer_ns_spans_and_children() -> None:
    """A word transcript is one segment over its words, spans in integer ns on the audio's clock."""
    t = hf.transcript(PIPE_OUT, "word", CLOCK, 1_000_000_000, time_step_ns=WHISPER_FRAME_NS)
    (segment,) = t.segments
    assert segment.text == "hello there." and [w.text for w in segment.children] == ["hello", "there."]
    assert _bounds(segment) == (0, 1_000_000_000, CLOCK)
    assert [_bounds(w)[:2] for w in segment.children] == [(0, 500_000_000), (500_000_000, 1_000_000_000)]
    assert all(_bounds(w)[2] == CLOCK for w in segment.children)


@pytest.mark.logic
def test_a_word_segment_spans_the_audio_it_was_decoded_from_not_its_timed_words() -> None:
    """Words timed from 0.2 s to 0.8 s of a second of audio: the segment spans the second.

    A word the pipeline dropped from `children` therefore stays inside the segment.
    """
    out = {
        "text": "hello there.",
        "chunks": [{"text": "hello", "timestamp": (0.2, 0.5)}, {"text": "there.", "timestamp": (0.5, 0.8)}],
    }
    (segment,) = hf.transcript(out, "word", CLOCK, 1_000_000_000, time_step_ns=WHISPER_FRAME_NS).segments
    assert _bounds(segment) == (0, 1_000_000_000, CLOCK)


@pytest.mark.logic
def test_a_segment_the_pipeline_timed_with_no_duration_spans_the_gap_between_its_neighbours() -> None:
    """Chunks timed `(10, 10)` hold speech the model did not time; each spans from the chunk before to the next."""
    out = {
        "text": "a b c d",
        "chunks": [
            {"text": "a", "timestamp": (0.0, 2.0)},
            {"text": "b", "timestamp": (10.0, 10.0)},
            {"text": "c", "timestamp": (10.0, 10.0)},
            {"text": "d", "timestamp": (20.0, 22.0)},
        ],
    }
    ns = 1_000_000_000
    segments = hf.transcript(out, "segment", CLOCK, 30 * ns, time_step_ns=WHISPER_FRAME_NS).segments
    assert [_bounds(s)[:2] for s in segments] == [(0, 2 * ns), (2 * ns, 20 * ns), (2 * ns, 20 * ns), (20 * ns, 22 * ns)]


@pytest.mark.logic
def test_a_timed_segment_after_no_duration_ones_and_a_final_one_with_no_duration_are_bounded_by_the_audio() -> None:
    """A degenerate chunk with nothing after it runs to the end of the audio."""
    out = {"text": "a b", "chunks": [{"text": "a", "timestamp": (0.0, 2.0)}, {"text": "b", "timestamp": (5.0, 5.0)}]}
    ns = 1_000_000_000
    segments = hf.transcript(out, "segment", CLOCK, 9 * ns, time_step_ns=WHISPER_FRAME_NS).segments
    assert [_bounds(s)[:2] for s in segments] == [(0, 2 * ns), (2 * ns, 9 * ns)]


NS = 1_000_000_000


def _segments_of(stamps: list[tuple[float | None, float | None]], seconds: int = 30) -> list[tuple[int, int]]:
    """Return the `(start, end)` ns of the segments of one chunk per stamp, at segment level over `seconds` of audio."""
    out = {"text": "x", "chunks": [{"text": f"w{i}", "timestamp": t} for i, t in enumerate(stamps)]}
    got = hf.transcript(out, "segment", CLOCK, seconds * NS, time_step_ns=WHISPER_FRAME_NS).segments
    return [_bounds(g)[:2] for g in got]


@pytest.mark.logic
def test_a_chunk_timed_before_the_end_of_the_chunk_before_it_covers_its_raw_speech_and_the_gap() -> None:
    """`NAME (1, 3)` after `(0, 10)` and before `(20, 22)` is not in 1 to 3 s alone, nor in 10 to 20 s alone: both."""
    assert _segments_of([(0.0, 10.0), (1.0, 3.0), (20.0, 22.0)]) == [
        (0, 10 * NS),
        (1 * NS, 20 * NS),
        (20 * NS, 22 * NS),
    ]


@pytest.mark.logic
def test_the_chunks_whisper_timed_around_68_s_of_the_usecase_clip_are_each_covered() -> None:
    """A chunk ending before it starts, then two starting before the end of the one before: all speech stays inside.

    These are the stamps of `whisper-large-v3-turbo` on the CC-BY clip of the `speech_pii` usecase, from 48.68 s on.
    """
    stamps: list[tuple[float | None, float | None]] = [
        (48.68, 68.64),
        (68.64, 65.16),
        (65.16, 66.16),
        (66.16, 70.12),
        (70.12, 75.94),
        (75.94, 125.78),
    ]
    spans = _segments_of(stamps, seconds=130)
    for (start, end), (low, high) in zip(stamps, spans, strict=True):
        if start is not None and end is not None and end > start:
            assert low <= round(start * NS) and high >= round(end * NS), (start, end, low, high)
    assert spans[1] == (round(68.64 * NS), round(70.12 * NS))
    assert spans[2] == (round(65.16 * NS), round(70.12 * NS))
    assert spans[3] == (round(66.16 * NS), round(70.12 * NS))


@pytest.mark.logic
def test_a_chunk_with_no_duration_stamped_after_the_next_chunks_start_still_covers_its_own_time() -> None:
    """`Z (15, 15)` before `c (12, 14)` spans from the end of the chunk before it to 15 s, not only to 12 s."""
    got = _segments_of([(0.0, 10.0), (15.0, 15.0), (12.0, 14.0), (20.0, 22.0)])
    assert got == [(0, 10 * NS), (10 * NS, 15 * NS), (12 * NS, 14 * NS), (20 * NS, 22 * NS)]


@pytest.mark.logic
def test_a_chunk_that_starts_before_the_end_of_the_chunk_before_it_and_ends_after_keeps_its_own_times() -> None:
    """`(8, 12)` after `(0, 10)` overlaps it and is not shortened to `(10, 12)`."""
    assert _segments_of([(0.0, 10.0), (8.0, 12.0), (20.0, 22.0)]) == [
        (0, 10 * NS),
        (8 * NS, 12 * NS),
        (20 * NS, 22 * NS),
    ]


@pytest.mark.logic
def test_a_run_of_chunks_timed_with_no_duration_at_the_start_spans_from_the_start_of_the_audio() -> None:
    """Nothing before the run: the gap is from 0 to the start of the next chunk."""
    assert _segments_of([(0.0, 0.0), (0.0, 0.0), (5.0, 6.0)]) == [(0, 5 * NS), (0, 5 * NS), (5 * NS, 6 * NS)]


@pytest.mark.logic
def test_a_chunk_with_no_duration_and_no_gap_around_it_keeps_its_span_of_no_length() -> None:
    """`(10, 10)` between `(0, 10)` and `(10, 12)` has no room; it stays as it is and redaction refuses its speech."""
    assert _segments_of([(0.0, 10.0), (10.0, 10.0), (10.0, 12.0)]) == [
        (0, 10 * NS),
        (10 * NS, 10 * NS),
        (10 * NS, 12 * NS),
    ]


@pytest.mark.logic
def test_a_last_chunk_that_ends_at_none_runs_to_the_end_of_the_audio_and_one_with_no_start_begins_at_the_floor() -> (
    None
):
    """The pipeline's open-ended last chunk, and a chunk with no start, as before."""
    assert _segments_of([(0.0, 4.0), (6.0, None)], seconds=9) == [(0, 4 * NS), (6 * NS, 9 * NS)]
    assert _segments_of([(0.0, 4.0), (None, 6.0)]) == [(0, 4 * NS), (4 * NS, 6 * NS)]


@pytest.mark.logic
def test_segment_and_none_levels() -> None:
    """`segment` keeps timed chunks without children; `none` is one untimed segment; empty text has no segment."""
    seg = hf.transcript(PIPE_OUT, "segment", CLOCK, 10**9, time_step_ns=WHISPER_FRAME_NS)
    assert [s.text for s in seg.segments] == ["hello", "there."] and all(not s.children for s in seg.segments)
    (plain,) = hf.transcript(PIPE_OUT, "none", CLOCK, 10**9, time_step_ns=WHISPER_FRAME_NS).segments
    assert plain.span is None and plain.text == "hello there."
    assert (
        hf.transcript({"text": "  ", "chunks": []}, "word", CLOCK, 10**9, time_step_ns=WHISPER_FRAME_NS).segments == ()
    )


@pytest.mark.logic
def test_negative_and_inverted_timestamps_are_clamped() -> None:
    """A tiny negative start is 0 and an end before its start is its start."""
    out = {"text": "a", "chunks": [{"text": "a", "timestamp": (-0.02, -0.5)}]}
    (word,) = hf.transcript(out, "word", CLOCK, 10**9, time_step_ns=WHISPER_FRAME_NS).segments[0].children
    assert _bounds(word)[:2] == (0, 0)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("pieces", "words", "each"),
    [
        (["", " he", "llo", " there", ".", ""], ["hello", "there."], [(1, 2), (3, 4)]),
        (["<|0.00|>", " cross", "-", "talk", ",", " no"], ["cross", "-talk,", "no"], [(1,), (2, 3, 4), (5,)]),
        ([" caf", b"\xc3", b"\xa9", " no"], ["café", "no"], [(0, 1, 2), (3,)]),
        (["", " he", b"\xc3", "", " no"], ["he\N{REPLACEMENT CHARACTER}", "no"], [None, (4,)]),
        ([" he", b"\xc3", " no", ""], ["he", "\N{REPLACEMENT CHARACTER}", "no"], [(0,), None, None]),
        ([" a", " b", " c"], ["a", "b"], None),
        ([" a", " x"], ["a", "b"], None),
    ],
    ids=[
        "a-time-is-no-word",
        "a-hyphen",
        "a-letter-in-two-tokens",
        "a-cut-letter",
        "a-broken-letter",
        "more-tokens-than-words",
        "another-text",
    ],
)
def test_a_word_has_the_joint_probability_of_the_tokens_that_spell_it(
    pieces: list[str | bytes], words: list[str], each: list[tuple[int, ...] | None] | None
) -> None:
    """A token that decodes to no text, such as a time, is of no word; tokens of another text give no confidence."""
    raw = [p if isinstance(p, bytes) else p.encode() for p in pieces]
    logprobs = [-0.1 * (n + 1) for n in range(len(pieces))]
    out = {"text": " ".join(words), "chunks": [{"text": f" {w}", "timestamp": (n, n + 1)} for n, w in enumerate(words)]}
    t = hf.transcript(
        out,
        "word",
        CLOCK,
        10**10,
        {"tokens": list(range(len(pieces))), "token_logprob": logprobs, "avg_logprob": -0.75},
        lambda ids: b"".join(raw[k] for k in ids).decode(errors="replace"),
        time_step_ns=WHISPER_FRAME_NS,
    )
    want = [at and pytest.approx(numpy.exp(sum(logprobs[k] for k in at))) for at in each or [None] * len(words)]
    assert [w.confidence for w in t.segments[0].children] == want
    assert t.segments[0].confidence == pytest.approx(numpy.exp(-0.75))


@pytest.mark.logic
def test_a_letter_cut_off_is_decoded_no_more_after_the_next_time() -> None:
    """The work grows with the tokens, not with their square."""
    raw = [b"\xc3", b"", *[b" a"] * 500]
    asked: list[int] = []

    def decode(ids: Sequence[int]) -> str:
        asked.append(len(ids))
        return b"".join(raw[k] for k in ids).decode(errors="replace")

    found = spelled_confidences(["a"] * 500, range(len(raw)), [0.0] * len(raw), decode)
    assert found == [1.0] * 500 and max(asked) == 1


@pytest.mark.logic
def test_words_without_a_confidence_are_counted() -> None:
    """The stub gives words and no scores: the note says of how many; without words there is none."""
    item = {"id": "a", "inputs": {"audio": _long(5, 3)}}
    state = hf.State(_Hearing(), 16000, WHISPER_FRAME_NS)
    for level in ("word", "segment"):
        [out] = hf.handle(state, [item], {**PARAMS, "timestamps": level})
        words = [w for s in out["outputs"]["transcript"]["segments"] for w in s.get("children") or []]
        counts = [n.get("counts", {}) for n in out.get("notes", [])]
        noted = [c["words_without_confidence"] for c in counts if "words_without_confidence" in c]
        assert noted == ([len(words)] if words else []) and bool(words) == (level == "word")


class _MissingTimes:
    """A pipeline whose chunks omit the first start and the last end, as the model may."""

    feature_extractor = hf.StubPipeline.feature_extractor
    model = hf.StubPipeline.model

    def __call__(self, inputs: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - as the transformers pipeline
        return [
            {
                "text": " hello there.",
                "chunks": [
                    {"text": " hello", "timestamp": (None, 0.5)},
                    {"text": " there.", "timestamp": (0.5, None)},
                ],
            }
            for _ in inputs
        ]


@pytest.mark.logic
@pytest.mark.parametrize("level", ["word", "segment"])
def test_missing_starts_and_ends_are_counted_and_the_times_do_not_change(level: str) -> None:
    """A start and an end the pipeline did not give are filled in, and the note counts both."""
    item = {"id": "a", "inputs": {"audio": _audio(16000)}}
    [out] = hf.handle(hf.State(_MissingTimes(), 16000, WHISPER_FRAME_NS), [item], {**PARAMS, "timestamps": level})
    segments = out["outputs"]["transcript"]["segments"]
    spans = [c["span"] for c in segments[0].get("children") or segments]
    assert [(s["start_ns"], s["end_ns"]) for s in spans] == [(0, 500_000_000), (500_000_000, 1_000_000_000)]
    assert {"backend": "transformers", "counts": {FILLED_START: 1, FILLED_END: 1}} in out.get("notes", [])


@pytest.mark.logic
def test_no_missing_time_adds_no_filled_note() -> None:
    """The stub times every chunk, so no filled count is added at any level."""
    item = {"id": "a", "inputs": {"audio": _audio()}}
    for level in ("word", "segment", "none"):
        [out] = _run([item], {**PARAMS, "timestamps": level})
        assert all(
            FILLED_START not in n.get("counts", {}) and FILLED_END not in n.get("counts", {})
            for n in out.get("notes", [])
        )


@pytest.mark.logic
def test_missing_times_at_none_level_are_not_counted() -> None:
    """`none` gives no times at all, so nothing is filled in to count."""
    item = {"id": "a", "inputs": {"audio": _audio(16000)}}
    [out] = hf.handle(hf.State(_MissingTimes(), 16000, WHISPER_FRAME_NS), [item], {**PARAMS, "timestamps": "none"})
    assert all(
        FILLED_START not in n.get("counts", {}) and FILLED_END not in n.get("counts", {}) for n in out.get("notes", [])
    )


@pytest.mark.logic
@pytest.mark.parametrize("level", ["word", "segment"])
def test_a_chunk_with_no_start_and_no_end_is_counted_for_both(level: str) -> None:
    """One chunk with neither time is one filled start and one filled end, at either timed level."""

    class _BothMissing:
        feature_extractor = hf.StubPipeline.feature_extractor
        model = hf.StubPipeline.model

        def __call__(self, inputs: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - as the transformers pipeline
            return [{"text": " hello", "chunks": [{"text": " hello", "timestamp": (None, None)}]} for _ in inputs]

    item = {"id": "a", "inputs": {"audio": _audio(16000)}}
    [out] = hf.handle(hf.State(_BothMissing(), 16000, WHISPER_FRAME_NS), [item], {**PARAMS, "timestamps": level})
    segments = out["outputs"]["transcript"]["segments"]
    spans = [c["span"] for c in segments[0].get("children") or segments]
    assert [(s["start_ns"], s["end_ns"]) for s in spans] == [(0, 1_000_000_000)]
    assert {"backend": "transformers", "counts": {FILLED_START: 1, FILLED_END: 1}} in out.get("notes", [])


@pytest.mark.logic
def test_an_end_reported_past_the_audio_is_cut_not_filled() -> None:
    """A reported end past the recording is cut to its end, not counted as filled in."""

    class _PastEnd:
        feature_extractor = hf.StubPipeline.feature_extractor
        model = hf.StubPipeline.model

        def __call__(self, inputs: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - as the transformers pipeline
            return [{"text": " hello", "chunks": [{"text": " hello", "timestamp": (0.0, 9.0)}]} for _ in inputs]

    item = {"id": "a", "inputs": {"audio": _audio(16000)}}
    [out] = hf.handle(hf.State(_PastEnd(), 16000, WHISPER_FRAME_NS), [item], PARAMS)
    (word,) = out["outputs"]["transcript"]["segments"][0]["children"]
    assert (word["span"]["start_ns"], word["span"]["end_ns"]) == (0, 1_000_000_000)
    assert all(
        FILLED_START not in n.get("counts", {}) and FILLED_END not in n.get("counts", {}) for n in out.get("notes", [])
    )


@pytest.mark.logic
def test_a_missing_end_on_a_piece_is_counted_for_each_piece() -> None:
    """An end the pipeline omits on each piece is filled to that piece's end and counted for each piece."""

    class _PieceEnds:
        feature_extractor = hf.StubPipeline.feature_extractor
        model = hf.StubPipeline.model

        def __call__(self, inputs: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - as the transformers pipeline
            return [{"text": " word", "chunks": [{"text": " word", "timestamp": (0.0, None)}]} for _ in inputs]

    [out] = hf.handle(
        hf.State(_PieceEnds(), 16000, WHISPER_FRAME_NS),
        [{"id": "a", "inputs": {"audio": _long(50, 24)}}],
        {**PARAMS, "language": "en", "timestamps": "word"},
    )
    words = out["outputs"]["transcript"]["segments"][0]["children"]
    assert len(words) == 2 and words[-1]["span"]["end_ns"] == 50 * 10**9 and words[0]["span"]["end_ns"] < 50 * 10**9
    assert {"backend": "transformers", "counts": {FILLED_END: 2}} in out.get("notes", [])


@pytest.mark.logic
def test_a_chunk_timed_with_no_duration_at_segment_level_is_not_filled() -> None:
    """A chunk with both times reported, however degenerate, is not counted as filled in."""

    class _NoDuration:
        feature_extractor = hf.StubPipeline.feature_extractor
        model = hf.StubPipeline.model

        def __call__(self, inputs: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - as the transformers pipeline
            return [{"text": " a", "chunks": [{"text": " a", "timestamp": (0.5, 0.5)}]} for _ in inputs]

    item = {"id": "a", "inputs": {"audio": _audio(16000)}}
    [out] = hf.handle(hf.State(_NoDuration(), 16000, WHISPER_FRAME_NS), [item], {**PARAMS, "timestamps": "segment"})
    assert all(
        FILLED_START not in n.get("counts", {}) and FILLED_END not in n.get("counts", {}) for n in out.get("notes", [])
    )


@pytest.mark.logic
def test_a_chunk_with_no_text_and_no_time_is_not_counted() -> None:
    """A chunk with no text is dropped, so its missing times are not filled in to count."""

    class _EmptyChunk:
        feature_extractor = hf.StubPipeline.feature_extractor
        model = hf.StubPipeline.model

        def __call__(self, inputs: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - as the transformers pipeline
            return [
                {
                    "text": " hi",
                    "chunks": [
                        {"text": "  ", "timestamp": (None, None)},
                        {"text": " hi", "timestamp": (0.0, 0.5)},
                    ],
                }
                for _ in inputs
            ]

    item = {"id": "a", "inputs": {"audio": _audio(16000)}}
    [out] = hf.handle(hf.State(_EmptyChunk(), 16000, WHISPER_FRAME_NS), [item], PARAMS)
    (word,) = out["outputs"]["transcript"]["segments"][0]["children"]
    assert (word["span"]["start_ns"], word["span"]["end_ns"]) == (0, 500_000_000)
    assert all(
        FILLED_START not in n.get("counts", {}) and FILLED_END not in n.get("counts", {}) for n in out.get("notes", [])
    )


@pytest.mark.logic
def test_a_missing_start_on_a_later_piece_is_counted() -> None:
    """Each piece is timed on its own: a start the pipeline omits on either piece is filled in and counted."""

    class _PieceStarts:
        feature_extractor = hf.StubPipeline.feature_extractor
        model = hf.StubPipeline.model

        def __call__(self, inputs: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - as the transformers pipeline
            return [{"text": " word", "chunks": [{"text": " word", "timestamp": (None, 1.0)}]} for _ in inputs]

    [out] = hf.handle(
        hf.State(_PieceStarts(), 16000, WHISPER_FRAME_NS),
        [{"id": "a", "inputs": {"audio": _long(50, 24)}}],
        {**PARAMS, "language": "en", "timestamps": "word"},
    )
    words = out["outputs"]["transcript"]["segments"][0]["children"]
    assert len(words) == 2 and words[0]["span"]["start_ns"] == 0 and words[1]["span"]["start_ns"] > 0
    assert {"backend": "transformers", "counts": {FILLED_START: 2}} in out.get("notes", [])


@pytest.mark.logic
def test_merge_concatenates_tokens_in_window_order() -> None:
    """Windows of one transcript concatenate tokens and log-probabilities and average `avg_logprob`."""
    a = {"tokens": [1], "token_logprob": [-1.0], "avg_logprob": -1.0}
    b = {"tokens": [2], "token_logprob": [-3.0], "avg_logprob": -3.0}
    merged = merge_confidence_blocks([a, b])
    assert merged["tokens"] == [1, 2] and merged["token_logprob"] == [-1.0, -3.0]
    assert merged["avg_logprob"] == -2.0


@pytest.mark.logic
@pytest.mark.parametrize("timestamps", ["none", "word"])
def test_a_single_segment_carries_no_speech_and_mean_token_entropy(timestamps: str) -> None:
    """One segment carries `no_speech_prob` as scored and `token_entropy` as the mean over its non-special tokens."""
    block = {
        "tokens": [1, 2, 3],
        "token_logprob": [-0.1, -0.2, -0.3],
        "avg_logprob": -0.2,
        "token_entropy": [0.4, 0.8, 1.2],
        "no_speech_prob": 0.03,
    }
    out = {"text": " hello", "chunks": [{"text": " hello", "timestamp": (0.0, 0.5)}]}
    t = hf.transcript(out, timestamps, CLOCK, 10**9, block, special_token_ids={3}, time_step_ns=WHISPER_FRAME_NS)
    (segment,) = t.segments
    assert segment.no_speech_prob == pytest.approx(0.03)
    assert segment.token_entropy == pytest.approx((0.4 + 0.8) / 2)
    assert segment.confidence == pytest.approx(numpy.exp(-0.2))
    assert all(w.no_speech_prob is None and w.token_entropy is None for w in segment.children)
    assert t.format == "transcript@3.2"


@pytest.mark.logic
def test_several_segments_carry_no_no_speech_or_entropy() -> None:
    """At `segment` level the block is the whole item's, not one chunk's, so several segments get neither."""
    block = {
        "tokens": [1, 2],
        "token_logprob": [-0.1, -0.2],
        "avg_logprob": -0.15,
        "token_entropy": [0.4, 0.8],
        "no_speech_prob": 0.03,
    }
    t = hf.transcript(PIPE_OUT, "segment", CLOCK, 10**9, block, time_step_ns=WHISPER_FRAME_NS)
    assert len(t.segments) == 2
    assert all(s.no_speech_prob is None and s.token_entropy is None and s.confidence is None for s in t.segments)
    assert t.format == "transcript@3.0"


@pytest.mark.logic
def test_a_block_with_only_special_tokens_gives_no_token_entropy() -> None:
    """No non-special token: `avg_logprob` and the mean entropy are both undefined, and neither is made up."""
    block = {
        "tokens": [3],
        "token_logprob": [-0.1],
        "avg_logprob": None,
        "token_entropy": [0.4],
        "no_speech_prob": 0.03,
    }
    out = {"text": " hello", "chunks": []}
    (segment,) = hf.transcript(
        out, "none", CLOCK, 10**9, block, special_token_ids={3}, time_step_ns=WHISPER_FRAME_NS
    ).segments
    assert segment.token_entropy is None and segment.confidence is None
    assert segment.no_speech_prob == pytest.approx(0.03)


@pytest.mark.logic
def test_capture_leaves_a_generate_that_refuses_the_flags_untouched() -> None:
    """The wrapper falls back to the plain call and is removed on exit."""

    class Model:
        def generate(self, x: int) -> int:
            return x + 1

    class Pipe:
        model = Model()

    pipe = Pipe()
    with capture_token_confidence(pipe) as blocks:
        assert pipe.model.generate(1) == 2
    assert blocks == [] and blocks.missed == 1 and "generate" not in vars(pipe.model)


def _scored(*, logits: list[Any], sequences: Any, special_token_ids: object = None) -> list[dict[str, Any]]:  # noqa: ANN401
    """One block per row, its token the row's id; `logits` of `["unreadable"]` cannot be scored."""
    if logits == ["unreadable"]:
        raise ValueError("unreadable logits")
    return [{"tokens": [int(row[0])], "token_logprob": [-0.5], "avg_logprob": -0.5} for row in sequences]


class _Generating:
    """A pipeline whose model generates for the rows it is given; a call marked `bad` returns unreadable logits."""

    def __init__(self) -> None:
        self.model = SimpleNamespace(generate=self._generate)

    @staticmethod
    def _generate(rows: list[int], bad: bool, **flags: bool) -> Any:  # noqa: ANN401
        return SimpleNamespace(logits=["unreadable"] if bad else [rows], sequences=numpy.array(rows).reshape(-1, 1))


@pytest.mark.logic
def test_a_confidence_block_is_never_paired_with_an_item_by_position_when_a_call_recorded_none() -> None:
    """Two items over three windows, the call holding the second item's window unreadable: the blocks are not paired."""
    pipe = _Generating()
    with capture_token_confidence(pipe, score=_scored) as blocks:
        pipe.model.generate([0, 1], False)
        pipe.model.generate([2], True)
    assert len(blocks) == 2 and blocks.missed == 1
    with pytest.raises(InfrastructureFault, match="cannot be paired"):
        hf._block(blocks, [1, 2], slice(1, 3))


@pytest.mark.logic
def test_a_call_whose_output_has_no_logits_or_segments_is_a_missed_call() -> None:
    """A generate output with nothing to score adds no block and counts as missed."""
    model = SimpleNamespace(generate=lambda rows, **flags: SimpleNamespace(sequences=numpy.array(rows).reshape(-1, 1)))
    with capture_token_confidence(SimpleNamespace(model=model), score=_scored) as blocks:
        model.generate([0])
    assert list(blocks) == [] and blocks.missed == 1


@pytest.mark.logic
def test_blocks_of_calls_that_all_recorded_pair_with_their_items() -> None:
    """Items of one and two pieces, every call recorded: each takes the blocks of its own pieces, as one."""
    pipe = _Generating()
    with capture_token_confidence(pipe, score=_scored) as blocks:
        pipe.model.generate([0, 1], False)
        pipe.model.generate([2], False)
    assert blocks.missed == 0
    first, second = (hf._block(blocks, [1, 2], own) for own in (slice(0, 1), slice(1, 3)))
    assert first == {
        "tokens": [0],
        "token_logprob": [-0.5],
        "avg_logprob": -0.5,
        "token_entropy": None,
        "no_speech_prob": None,
    }
    assert second == {
        "tokens": [1, 2],
        "token_logprob": [-0.5, -0.5],
        "avg_logprob": -0.5,
        "token_entropy": None,
        "no_speech_prob": None,
    }


@pytest.mark.logic
def test_a_lone_items_partial_blocks_are_not_merged_into_a_confidence() -> None:
    """One window of a lone item recorded and another not: the mean over the one is not the item's confidence."""
    blocks = Blocks([{"tokens": [1], "token_logprob": [-1.0], "avg_logprob": -1.0}])
    blocks.missed = 1
    assert hf._block(blocks, [2], slice(0, 2)) is None


FIRST = 50365
"""The first timestamp of the multilingual Whisper models."""


@pytest.mark.logic
@pytest.mark.parametrize(
    ("tokens", "timed", "lost"),
    [
        ([1, 2, END], False, False),
        ([1, 2, 3], False, True),
        ([FIRST, 1, FIRST + 4, END], True, False),
        ([FIRST, 1, FIRST + 4, FIRST + 4, 2], True, False),
        ([FIRST, 1, FIRST + 4, FIRST + 4], True, False),
        ([FIRST, 1, 2, 3], True, True),
        ([FIRST, 1, FIRST + 4], True, True),
        ([FIRST, 1, FIRST + 4, FIRST + 4, 2, FIRST + 6], True, True),
    ],
    ids=["ended", "stopped", "ended-timed", "goes-on", "goes-on-at-the-pair", "no-pair", "single", "pair-then-single"],
)
def test_a_decode_loses_its_end_unless_it_ended_or_whisper_goes_on(tokens: list[int], timed: bool, lost: bool) -> None:
    """With no end token, only a decode with a pair of timestamps that is not followed by a single last one goes on."""
    assert loses_the_end(tokens, {END}, FIRST if timed else None) is lost


def _scripted(decodes: list[list[list[int]]]) -> tuple[Any, Any]:
    """Return a real Whisper and a logits processor that make its `n`-th decode emit `decodes[n]`, one list per row."""
    model = tiny_whisper("en")
    model.generation_config.eos_token_id = model.generation_config.pad_token_id = END
    torch = importlib.import_module("torch")
    left = list(decodes)
    starts: list[int] = []

    def script(input_ids: Any, scores: Any) -> Any:  # noqa: ANN401 - tensors
        if not starts or input_ids.shape[1] <= starts[0]:
            starts[:] = [input_ids.shape[1]]
            script.rows = left.pop(0)  # type: ignore[attr-defined]
        step = input_ids.shape[1] - starts[0]
        out = torch.full_like(scores, float("-inf"))
        for i, row in enumerate(script.rows):  # type: ignore[attr-defined]
            out[i, row[step] if step < len(row) else END] = 0.0
        return out

    return model, script


@pytest.mark.env
@pytest.mark.parametrize(
    ("timestamps", "decodes", "lost"),
    [
        (False, [[[1, 2, 3, 4], [1, 2, END]]], [True, False]),
        (False, [[[1, 2, 3, END]]], [False]),
        (True, [[[FIRST, 1, FIRST + 3, FIRST + 3]], [[FIRST, 2, FIRST + 5, END]]], [False]),
        (True, [[[FIRST, 1, FIRST + 3, FIRST + 3]], [[FIRST, 2, 3, 4]]], [True]),
        (True, [[[FIRST, 1, FIRST + 8, END], [FIRST, 1, 2, 3]]], [False, True]),
    ],
    ids=["a-row-cut-off", "ends-at-the-limit", "goes-on", "goes-on-and-is-cut-off", "a-timed-row-cut-off"],
)
def test_the_pinned_whisper_says_which_row_lost_its_end(
    timestamps: bool, decodes: list[list[list[int]]], lost: list[bool]
) -> None:
    """At a limit of four tokens, on the library's own decode loop and output; every scripted decode is used."""
    model, script = _scripted(decodes)
    transformers, torch = importlib.import_module("transformers"), importlib.import_module("torch")
    with torch.no_grad(), capture_token_confidence(SimpleNamespace(model=model)) as blocks:
        out = model.generate(
            torch.randn(len(lost), 80, 16),
            max_new_tokens=4,
            return_timestamps=timestamps,
            logits_processor=transformers.LogitsProcessorList([script]),
        )
    assert blocks.cut_off == lost and len(blocks) == len(lost)
    said = {t for decode in decodes for row in decode for t in row if t < END}
    assert said <= set((out["sequences"] if isinstance(out, dict) else out).flatten().tolist())


@pytest.mark.env
@pytest.mark.parametrize(
    ("decodes", "kept"),
    [
        ([[[FIRST, 1, FIRST + 3, FIRST + 3, 2, FIRST + 5, END]]], [FIRST, 1, FIRST + 3, FIRST + 3, 2, FIRST + 5]),
        (
            [[[FIRST, 1, FIRST + 3, FIRST + 3, 2, 3, 4]], [[FIRST, 2, 3, FIRST + 5, END]]],
            [FIRST, 1, FIRST + 3, FIRST + 3, FIRST, 2, 3, FIRST + 5],
        ),
    ],
    ids=["two-segments-of-one-decode", "the-rest-is-decoded-again"],
)
def test_a_token_is_scored_once_however_many_segments_its_decode_has(
    decodes: list[list[list[int]]], kept: list[int]
) -> None:
    """The pinned Whisper gives each segment the whole decode; the block has the tokens of the segments, each once."""
    model, script = _scripted(decodes)
    transformers, torch = importlib.import_module("transformers"), importlib.import_module("torch")
    with torch.no_grad(), capture_token_confidence(SimpleNamespace(model=model), special_token_ids={END}) as blocks:
        model.generate(
            torch.randn(1, 80, 16),
            max_new_tokens=7,
            return_timestamps=True,
            return_segments=True,
            logits_processor=transformers.LogitsProcessorList([script]),
        )
    [block] = blocks
    assert [t for t in block["tokens"] if t != END] == kept
    assert len(block["token_logprob"]) == len(block["tokens"])


@pytest.mark.logic
def test_a_transcript_that_lost_its_end_is_a_content_fault_and_the_others_are_kept() -> None:
    """The fault names the limit and the parameter that raises it, for the one item of the batch it is about."""
    items = [{"id": str(n), "inputs": {"audio": _audio(n)}} for n in (1600, 1700, 1600)]
    params = {**PARAMS, "backend_params": {"max_new_tokens": 2}}
    first, cut, last = hf.handle(hf.State(Limited(1650), 16000, WHISPER_FRAME_NS), items, params)
    assert "outputs" in first and "outputs" in last
    assert isinstance(cut["error"], ContentFault)
    assert str(cut["error"]) == (
        "the transcript was cut off at 2 tokens; raise max_new_tokens (at most 444), shorten the audio, "
        "or in a call of your own set accept_cut_off to take it as it is"
    )


@pytest.mark.env
@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_a_decode_on_a_gpu_runs_without_cudnn_attention(device: str) -> None:
    """The process's own setting is as before after the call."""
    enabled = pytest.importorskip("torch").backends.cuda.cudnn_sdp_enabled
    seen: list[bool] = []

    pipe = Limited(1650)
    generate = pipe.model.generate

    def watched(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - passthrough
        seen.append(enabled())
        return generate(*args, **kwargs)

    pipe.model.generate = watched
    pipe.device = SimpleNamespace(type=device)
    before = enabled()
    [done] = hf.handle(
        hf.State(pipe, 16000, WHISPER_FRAME_NS), [{"id": "a", "inputs": {"audio": _audio(1600)}}], PARAMS
    )
    assert "outputs" in done and enabled() == before
    assert seen == [before and device == "cpu"]


@pytest.mark.logic
def test_a_caller_may_accept_a_cut_off_transcript_and_is_told_what_was_cut() -> None:
    """Every item has a transcript and a note that counts its cut-off windows and says where they are."""
    items = [{"id": str(n), "inputs": {"audio": _audio(n)}} for n in (1600, 3200)]
    params = {**PARAMS, "backend_params": {"accept_cut_off": True}}
    whole, cut = hf.handle(hf.State(Limited(1650), 16000, WHISPER_FRAME_NS), items, params)
    assert whole["notes"][-1] == {"backend": "transformers", "counts": {"cut_off_windows": 0}}
    assert cut["outputs"]["transcript"]["segments"]
    assert cut["notes"][-1] == {
        "backend": "transformers",
        "counts": {"cut_off_windows": 1},
        "spans_ns": {"cut_off_windows": [[0, 200_000_000]]},
    }


@pytest.mark.logic
@pytest.mark.parametrize(("params", "most"), [(hf.TransformersParams, 444), (CrisperWhisperParams, 439)])
def test_a_limit_the_model_can_never_take_is_refused_with_the_largest_one(params: type[Any], most: int) -> None:
    """At the largest limit the fault does not advise a higher one."""
    assert params(max_new_tokens=most).accept_cut_off is False
    with pytest.raises(ValidationError, match=f"less than or equal to {most}"):
        params(max_new_tokens=most + 1)
    told = cut_off_message(most, most)
    assert "raise" not in told and "accept_cut_off" in told and f"{most} tokens" in told


@pytest.mark.logic
def test_a_model_that_generates_and_records_no_decode_is_not_taken_as_complete() -> None:
    """Whether its transcript lost text is not known, so it is a fault and not a transcript."""
    pipe = Limited(1650)
    pipe.model.generate = lambda sizes: sizes
    [out] = hf.handle(hf.State(pipe, 16000, WHISPER_FRAME_NS), [{"id": "a", "inputs": {"audio": _audio()}}], PARAMS)
    assert isinstance(out["error"], InfrastructureFault) and "not known" in str(out["error"])


@pytest.mark.logic
def test_stub_handle_returns_a_transcript_wire_form_per_item() -> None:
    """The result is the wire form of a transcript on the audio's own clock."""
    audio = _audio()
    [result] = _run([{"id": "a", "inputs": {"audio": audio}}])
    out = from_wire_form(result["outputs"]["transcript"])
    assert out.segments[0].span.clock_id == audio.anchor.clock_id  # type: ignore[attr-defined]
    assert wire_form(out) == result["outputs"]["transcript"]


@pytest.mark.logic
@pytest.mark.parametrize(
    ("audio", "fault", "text"),
    [(_audio(channels=2), ContentFault, "mono"), (_audio(rate=8000), ContentFault, "16000 Hz")],
)
def test_unsupported_audio_is_a_content_fault_without_a_gap(audio: Audio, fault: type, text: str) -> None:
    """Stereo or a wrong rate fails that item as a typed content fault."""
    [result] = _run([{"id": "a", "inputs": {"audio": audio}}])
    assert isinstance(result["error"], fault) and text in str(result["error"])


@pytest.mark.logic
def test_input_below_the_declared_minimum_is_a_content_fault() -> None:
    """The front end shared with crisperwhisper sets the minimum: one sample under 25 ms fails, 25 ms transcribes."""
    n = MIN_INPUT_NS * hf.EXPECTED_RATE // 1_000_000_000
    short, ok = _run([{"id": "s", "inputs": {"audio": _audio(n - 1)}}, {"id": "o", "inputs": {"audio": _audio(n)}}])
    assert n == 400 and isinstance(short["error"], ContentFault) and "outputs" in ok


@pytest.mark.logic
def test_faults_stay_with_their_item() -> None:
    """A content fault and an out of memory on two items leave the third unchanged and are typed."""
    items = [{"id": i, "inputs": {"audio": _audio(1600 + n)}} for n, i in enumerate("abc")]
    clean = _run(items)
    faulted = _run(items, faults={"fail_items": ["a"], "oom_items": ["b"]})
    assert isinstance(faulted[0]["error"], ContentFault) and isinstance(faulted[1]["error"], ResourceFault)
    assert faulted[2] == clean[2]


@pytest.mark.logic
def test_a_pipeline_failure_is_isolated_by_rerunning_items_alone() -> None:
    """When a batch call raises, only the item whose own run raises carries the fault, with `gap: true`."""

    class Picky:
        feature_extractor = hf.StubPipeline.feature_extractor
        model = hf.StubPipeline.model

        def __call__(self, inputs: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            if any(len(i["array"]) == 1700 for i in inputs):
                raise RuntimeError("bad window")
            return hf.StubPipeline()(inputs, **kwargs)

    state = hf.State(Picky(), 16000, WHISPER_FRAME_NS)
    items = [{"id": i, "inputs": {"audio": _audio(n)}} for i, n in (("a", 1600), ("b", 1700), ("c", 1800))]
    out = hf.handle(state, items, PARAMS)
    assert "outputs" in out[0] and "outputs" in out[2]
    assert (error_record(out[1]["error"])["fault"], error_record(out[1]["error"])["gap"]) == ("infrastructure", True)


class _Recording:
    """A pipeline that records the `batch_size` of each call and raises `error` when it is given one."""

    feature_extractor = hf.StubPipeline.feature_extractor
    model = hf.StubPipeline.model

    def __init__(self, error: BaseException | None = None) -> None:
        self.batch_sizes: list[int] = []
        self.error = error

    def __call__(self, inputs: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        self.batch_sizes.append(kwargs["batch_size"])
        if self.error is not None and len(inputs) > 1:
            raise self.error
        return hf.StubPipeline()(inputs, **kwargs)


def _three() -> list[dict[str, Any]]:
    return [{"id": i, "inputs": {"audio": _audio(1600 + n)}} for n, i in enumerate("abc")]


@pytest.mark.logic
def test_the_placed_batch_is_the_pipeline_batch() -> None:
    """A request of three items is one pipeline call of batch three."""
    pipe = _Recording()
    out = hf.handle(hf.State(pipe, 16000, WHISPER_FRAME_NS), _three(), PARAMS)
    assert pipe.batch_sizes == [3] and all("outputs" in o for o in out)


@pytest.mark.logic
@pytest.mark.parametrize(("cap", "expected"), [(2, 2), (1, 1), (8, 8)])
def test_a_declared_batch_size_passes_to_the_pipeline_unchanged(cap: int, expected: int) -> None:
    """An explicit `batch_size` counts windows and reaches the pipeline as given, whatever the item count."""
    pipe = _Recording()
    hf.handle(hf.State(pipe, 16000, WHISPER_FRAME_NS), _three(), {**PARAMS, "backend_params": {"batch_size": cap}})
    assert pipe.batch_sizes == [expected]


@pytest.mark.logic
def test_a_batched_resource_fault_reaches_the_pool_through_call_handle() -> None:
    """A torch-style out of memory in the batched call is a resource failure of the request, not per-item ok."""
    torch_oom = type("OutOfMemoryError", (RuntimeError,), {})("CUDA out of memory")
    pipe = _Recording(torch_oom)
    state: object = hf.State(pipe, 16000, WHISPER_FRAME_NS)
    out = call_handle(
        lambda _, items, params: hf.handle(hf.State(pipe, 16000, WHISPER_FRAME_NS), items, params),
        state,
        _three(),
        PARAMS,
    )
    assert pipe.batch_sizes == [3]
    assert [error_record(o["error"])["fault"] for o in out] == ["resource"] * 3


@pytest.mark.logic
@pytest.mark.parametrize("error", [ResourceFault("device lost memory"), MemoryError(), TimeoutError()])
def test_every_resource_class_fault_propagates_from_handle(error: BaseException) -> None:
    """The worker's classification decides: a resource-class exception is not re-run per item."""
    pipe = _Recording(error)
    with pytest.raises(type(error)):
        hf.handle(hf.State(pipe, 16000, WHISPER_FRAME_NS), _three(), PARAMS)
    assert pipe.batch_sizes == [3]


@pytest.mark.logic
def test_load_refuses_a_ref_an_unknown_key_and_both_stub_and_model() -> None:
    """A model loads by commit only; init takes its documented keys."""
    model = {"source": "hf", "id": "openai/whisper-tiny", "identity": "main"}
    for init in ({"model": model}, {"stub": True, "bogus": 1}, {"stub": True, "model": model}, {}):
        with pytest.raises(ValueError):
            hf.load(init)


CASES = {
    name: c
    for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
    if name.startswith(("audio.speech_to_text::", "audio.speech_to_text/transformers::"))
}


@pytest.mark.contract
@pytest.mark.parametrize("case", [pytest.param(c, id=name) for name, c in CASES.items()])
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract, the worker running on its load stub."""
    case()


@pytest.mark.contract
def test_contract_selects_the_backend() -> None:
    """The backend's cases, `output_affecting_produced` among them, are selected, not filtered away."""
    assert "audio.speech_to_text/transformers::output_affecting_produced" in CASES


@pytest.mark.contract
def test_backend_is_a_host_backend_the_senselab_lock_covers() -> None:
    """The backend declares its requirements and the root lock covers them."""
    from senselab._api.packaged import host_lock
    from senselab_core.runtime.envs import host_lock_gaps

    (spec,) = [b for b in REGISTRY.backends("audio.speech_to_text") if b.name == "transformers"]
    assert spec.env.kind == "host" and spec.requirements and not spec.batch_invariant
    lock = host_lock()
    assert lock is not None and host_lock_gaps(lock, spec.requirements) == []


@pytest.fixture
def real_state() -> Iterator[Any]:
    """Load the catalogue's default `audio.speech_to_text` model by its pinned commit on CUDA; skip the test without it.

    The default is Whisper large, which a CPU does not run in bounded time. The model is released at teardown,
    with the allocator's cache, so the next test on the card finds it free.
    """
    from senselab._api.packaged import CATALOGUE

    torch = importlib.import_module("torch")
    if not torch.cuda.is_available():
        pytest.skip("the default speech_to_text model is Whisper large: real weights need a GPU")

    entry = CATALOGUE.default("audio.speech_to_text")
    model = {"source": "hf", "id": entry.id, "identity": entry.revision}
    state = hf.load({"model": model, "device": "cuda", "dtype": "float16"})
    yield state
    del state
    gc.collect()
    torch.cuda.empty_cache()


def _timed(result: dict[str, Any]) -> list[tuple[Any, ...]]:
    """Return a result's segments and words as `(text, span, child texts)`, without confidences."""
    segments = result["outputs"]["transcript"]["segments"]
    return [(g["text"], g["span"], [(w["text"], w["span"]) for w in g["children"]]) for g in segments]


def _tone(seconds: float, rate: int = 16000, *, gain: float = 0.3) -> Audio:
    t = numpy.arange(max(1, round(seconds * rate))) / rate
    return Audio.from_array((gain * numpy.sin(2 * numpy.pi * 220 * t)).astype(numpy.float32), rate)


@pytest.mark.env
@pytest.mark.model
def test_transformers_backend_content_fault_isolated_with_real_weights(real_state: Any) -> None:  # noqa: ANN401
    """On the pinned model a content fault on one item is typed and leaves its batch-mates' text and spans unchanged.

    The backend is declared non-batch-invariant, so confidences are not compared.
    """
    items = [{"id": i, "inputs": {"audio": _tone(1.0 + n)}} for n, i in enumerate("abc")]
    state = real_state
    clean = hf.handle(state, items, PARAMS)
    faulted = hf.handle(state, items, {**PARAMS, FAULT_KEY: {"fail_items": ["b"]}})
    assert all("outputs" in r for r in clean)
    assert isinstance(faulted[1]["error"], ContentFault)
    assert [_timed(faulted[i]) for i in (0, 2)] == [_timed(clean[i]) for i in (0, 2)]


@pytest.mark.limits
@pytest.mark.model
def test_transformers_backend_edge_inputs_with_real_weights(real_state: Any) -> None:  # noqa: ANN401
    """One sample, silence, clipping, long input and every rate each give a transcript or a typed fault, never a gap."""
    state = real_state
    cases = {
        "one-sample": _tone(1 / 16000),
        "silence": _tone(2.0, gain=0.0),
        "clipping": _tone(2.0, gain=40.0),
        "long": _tone(70.0),
        **{f"rate-{r}": _tone(1.0, r) for r in (8000, 11025, 22050, 32000, 44100, 48000)},
    }
    for name, audio in cases.items():
        [result] = hf.handle(state, [{"id": name, "inputs": {"audio": audio}}], PARAMS)
        if "error" in result:
            assert isinstance(result["error"], (ContentFault, ResourceFault)), (name, result["error"])
            assert audio.sampling_rate != 16000 or name == "one-sample", name
        else:
            assert from_wire_form(result["outputs"]["transcript"]) is not None


@pytest.mark.env
def test_token_confidence_from_logits_scores_every_step() -> None:
    """A uniform step gives the chosen token's id and log-probability."""
    torch = pytest.importorskip("torch")
    from senselab.audio.tasks.speech_to_text.token_confidence import token_confidence_from_logits

    [block] = token_confidence_from_logits(logits=[torch.zeros(1, 4)], sequences=torch.tensor([[7, 2]]))
    assert block["tokens"] == [2] and block["token_logprob"] == pytest.approx([float(numpy.log(0.25))])


@pytest.mark.contract
def test_torch_extra_is_the_backends_requirements() -> None:
    """The root `torch` extra lists only requirements the host backend declares, so the two cannot drift."""
    import tomllib
    from pathlib import Path

    root = Path(__file__).resolve().parents[6]
    extra = tomllib.loads((root / "pyproject.toml").read_text("utf-8"))["project"]["optional-dependencies"]["torch"]
    (spec,) = [b for b in REGISTRY.backends("audio.speech_to_text") if b.name == "transformers"]
    assert set(extra) <= set(spec.requirements)


@pytest.mark.logic
def test_a_chunk_ending_past_the_audio_is_clamped_to_its_extent() -> None:
    """A pipeline chunk (1.0 s, 9.0 s) of a 2 s recording ends at 2 s, as the other backend's spans do."""
    out = {"text": "late", "chunks": [{"text": "late", "timestamp": (1.0, 9.0)}]}
    (word,) = hf.transcript(out, "word", CLOCK, 2 * 10**9, time_step_ns=WHISPER_FRAME_NS).segments[0].children
    assert (getattr(word.span, "start_ns"), getattr(word.span, "end_ns")) == (10**9, 2 * 10**9)


@pytest.mark.logic
def test_the_backend_takes_the_wire_form_of_audio_too() -> None:
    """The one input check reads an `Audio` and its wire form alike."""
    audio = _audio()
    [kernel] = _run([{"id": "a", "inputs": {"audio": audio}}])
    [wire] = _run([{"id": "a", "inputs": {"audio": wire_form(audio)}}])
    assert kernel == wire


@pytest.mark.logic
def test_every_transcript_states_the_models_timestamp_step() -> None:
    """The step is read as the pipeline reads `time_precision`; the stub's is Whisper's, and every level carries it."""
    state = hf.load({"stub": True, "device": "cpu"})
    assert state.time_step_ns == hf.pipeline_time_step_ns(state.pipe) == WHISPER_FRAME_NS
    for level in ("word", "segment", "none"):
        [result] = _run([{"id": "a", "inputs": {"audio": _audio()}}], {**PARAMS, "timestamps": level})
        assert result["outputs"]["transcript"]["time_step_ns"] == WHISPER_FRAME_NS


@pytest.mark.logic
def test_the_step_of_the_pinned_models_config_is_one_whisper_frame() -> None:
    """The pinned model's `chunk_length` over its `max_source_positions` is one 20 ms frame."""
    pipe = SimpleNamespace(
        feature_extractor=SimpleNamespace(chunk_length=PINNED_CHUNK_LENGTH),
        model=SimpleNamespace(config=SimpleNamespace(max_source_positions=PINNED_MAX_SOURCE_POSITIONS)),
    )
    assert hf.pipeline_time_step_ns(pipe) == WHISPER_FRAME_NS


@pytest.mark.env
@pytest.mark.model
def test_time_step_is_the_loaded_models_timestamp_precision(real_state: Any) -> None:  # noqa: ANN401
    """On the pinned model the step is its processor's window over its encoder positions: one 20 ms frame."""
    assert real_state.time_step_ns == WHISPER_FRAME_NS


@pytest.mark.env
@pytest.mark.parametrize("asked", [{}, {"output_attentions": True}], ids=["transformers", "crisperwhisper"])
def test_word_times_are_made_without_the_encoders_attentions(asked: dict[str, bool]) -> None:
    """The encoder returns no attentions; the ids, the word times and the decoder's cross-attentions stay the same.

    `asked` is what each backend's library adds to `generate`. When the first assertion fails for `transformers`, its
    release has huggingface/transformers#51058 and that backend needs `drop_encoder_attentions` no longer;
    `crisperwhisper` still does, because its library asks for the attentions.
    """
    model = tiny_whisper("en")
    torch = importlib.import_module("torch")
    returned: list[Any] = []
    model.get_encoder().register_forward_hook(lambda _module, _args, output: returned.append(output.attentions))
    features = torch.randn(1, 80, 16)

    def generate() -> Any:  # noqa: ANN401 - the dict of a Whisper generate
        with torch.no_grad():
            return model.generate(
                features, max_new_tokens=8, return_token_timestamps=True, return_dict_in_generate=True, **asked
            )

    before = generate()
    assert returned and all(returned)
    returned.clear()
    drop_encoder_attentions(model)
    after = generate()
    assert returned and not any(returned)
    assert after["sequences"].numel() and torch.equal(after["sequences"], before["sequences"])
    assert after["token_timestamps"].numel() and torch.equal(after["token_timestamps"], before["token_timestamps"])
    crossed = [[layer for step in out["cross_attentions"] for layer in step] for out in (before, after)]
    assert crossed[0] and all(torch.equal(a, b) for a, b in zip(*crossed, strict=True))


@pytest.mark.env
def test_a_model_that_is_no_whisper_is_refused_for_its_timestamps_before_its_encoder_is_touched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A CTC model has no `max_source_positions` to read a timestamp step from; its load fails there."""
    transformers = pytest.importorskip("transformers")
    config = transformers.Wav2Vec2Config(
        hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, vocab_size=8
    )
    pipe = SimpleNamespace(
        model=transformers.Wav2Vec2ForCTC(config), feature_extractor=transformers.WhisperFeatureExtractor()
    )
    monkeypatch.setattr(transformers, "pipeline", lambda *_, **__: pipe)
    model = {"source": "hf", "id": "m", "identity": "a" * 40}
    with pytest.raises(AttributeError, match="max_source_positions"):
        hf.load({"model": model, "device": "cpu", "dtype": "float32"})
    assert not pipe.model.get_encoder()._forward_pre_hooks


@pytest.mark.logic
def test_the_languages_of_a_batch_are_given_back_to_their_recordings() -> None:
    """Three recordings of three, one and two pieces, detected in one call: each has the languages of its own."""
    pipe, counts = hf.StubPipeline(), [3, 1, 2]
    windows = [("fr", 0.99), ("en", 0.3), ("fr", 0.98), ("de", 0.9), ("en", 0.95), ("fr", 0.95)]
    found = hf._detected(pipe, windows, counts, 0.8)
    assert [h.language for h in found if h is not None] == ["fr", "de", "und"]
    assert found[2] is not None and [code for code, _ in found[2].found] == ["en", "fr"]
    with pytest.raises(InfrastructureFault, match="5 windows with a language"):
        hf._detected(pipe, windows[:5], counts, 0.8)


S = 1_000_000_000


def _long(seconds: float, pause_s: float) -> Audio:
    """Return a loud recording that is silent for 0.4 s around `pause_s`."""
    samples = numpy.full(round(seconds * 16000), 0.5, numpy.float32)
    samples[round((pause_s - 0.2) * 16000) : round((pause_s + 0.2) * 16000)] = 0
    return Audio.from_array(samples, 16000)


class _Hearing(Limited):
    """A model whose decode ends on every piece but those longer than `most` samples; it keeps what it was given."""

    def __init__(self, most: int = 30 * 16000) -> None:
        super().__init__(most)
        self.given: list[int] = []
        self.settings: dict[str, Any] = {}

    def __call__(self, inputs: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - as the transformers pipeline
        self.given = [len(i["array"]) for i in inputs]
        self.settings = kwargs
        return super().__call__(inputs, **kwargs)


@pytest.mark.logic
@pytest.mark.parametrize("level", ["segment", "word", "none"])
def test_a_long_recording_is_heard_in_pieces_cut_in_a_pause_and_has_their_times(level: str) -> None:
    """The library gets pieces it hears at once and no windows to join; a segment's time is its piece's start later."""
    pipe = _Hearing()
    params = {**PARAMS, "timestamps": level}
    [out] = hf.handle(
        hf.State(pipe, 16000, WHISPER_FRAME_NS), [{"id": "a", "inputs": {"audio": _long(50, 24)}}], params
    )
    assert sum(pipe.given) == 50 * 16000 and max(pipe.given) <= 30 * 16000 and len(pipe.given) == 2
    assert not {"chunk_length_s", "stride_length_s"} & set(pipe.settings)
    read: Any = from_wire_form(out["outputs"]["transcript"])
    assert len(read.segments[0].text.split()) == (6 if level != "segment" else 1)
    if level == "none":
        return
    timed = read.segments if level == "segment" else read.segments[0].children
    cut = pipe.given[0] / 16000
    assert abs(cut - 24) < 0.4
    starts = [t.span.start_ns / S for t in timed]
    second = (50 - cut) / 3
    assert starts == pytest.approx([0, cut / 3, 2 * cut / 3, cut, cut + second, cut + 2 * second])
    assert timed[-1].span.end_ns == 50 * S


@pytest.mark.logic
def test_the_decode_is_greedy_so_the_scored_logits_are_the_models_distribution() -> None:
    """One beam, and no sampling setting: a tempered or beam-expanded decode would not give the model's own shares."""
    pipe = _Hearing()
    [out] = hf.handle(hf.State(pipe, 16000, WHISPER_FRAME_NS), [{"id": "a", "inputs": {"audio": _long(5, 3)}}], PARAMS)
    assert "outputs" in out
    assert pipe.settings["generate_kwargs"]["num_beams"] == 1 and "do_sample" not in pipe.settings["generate_kwargs"]


@pytest.mark.logic
def test_a_recording_reads_the_same_alone_and_beside_longer_and_shorter_ones() -> None:
    """Each piece is an input of its own, so the recordings of a batch share nothing."""
    items = [{"id": str(n), "inputs": {"audio": _long(s, 10)}} for n, s in enumerate((70, 3 * 10, 31))]
    params = {**PARAMS, "timestamps": "segment"}
    together = hf.handle(hf.State(_Hearing(), 16000, WHISPER_FRAME_NS), items, params)
    alone = [hf.handle(hf.State(_Hearing(), 16000, WHISPER_FRAME_NS), [i], params)[0] for i in items]
    assert together == alone


@pytest.mark.logic
def test_only_the_piece_that_lost_text_is_named() -> None:
    """The span of the note is the piece's own, on the recording's clock."""
    params = {**PARAMS, "backend_params": {"accept_cut_off": True, "cut_within_s": 0}}
    pipe = _Hearing(most=20 * 16000)
    [out] = hf.handle(hf.State(pipe, 16000, WHISPER_FRAME_NS), [{"id": "a", "inputs": {"audio": _long(67, 5)}}], params)
    assert pipe.given == [30 * 16000, 296_000, 296_000]
    assert out["notes"][-1]["spans_ns"] == {"cut_off_windows": [[0, 30 * S]]}


@pytest.mark.logic
def test_times_that_cannot_be_right_are_noted_with_where_they_are() -> None:
    """One segment is too short for its text, and the speech before it is in none; right times give no note."""
    item = {"id": "a", "inputs": {"audio": _long(20, 10)}}
    params = {**PARAMS, "timestamps": "segment"}
    [late] = hf.handle(hf.State(Late(30 * 16000), 16000, WHISPER_FRAME_NS), [item], params)
    assert late["notes"][-1] == {
        "backend": "transformers",
        "counts": {"doubtful_times": 2, "crowded_segments": 1, "speech_outside_segments": 1},
        "spans_ns": {
            "crowded_segments": [[199 * S // 10, 20 * S]],
            "speech_outside_segments": [[0, 199 * S // 10]],
        },
    }
    [right] = hf.handle(hf.State(_Hearing(), 16000, WHISPER_FRAME_NS), [item], params)
    assert all("doubtful_times" not in n.get("counts", {}) for n in right.get("notes", []))


@pytest.mark.logic
def test_a_time_after_the_end_of_a_piece_is_its_end() -> None:
    """The model can time the last words of a short piece after its end, and a last segment may have no end."""
    outputs = [
        {"text": " a b", "chunks": [{"text": " a", "timestamp": (0.0, 2.0)}, {"text": " b", "timestamp": (2.0, 11.0)}]},
        {"text": " c", "chunks": [{"text": " c", "timestamp": (1.0, None)}]},
        {"text": " d", "chunks": [{"text": " d", "timestamp": (0.5, None)}]},
    ]
    read = hf._joined(outputs, [(0, 100), (100, 200), (200, 250)], 10)
    assert read["text"] == " a b c d"
    assert [c["timestamp"] for c in read["chunks"]] == [(0.0, 2.0), (2.0, 10.0), (11.0, 20.0), (20.5, None)]


@pytest.mark.logic
def test_a_model_that_detects_no_language_leaves_it_out_unless_it_knows_only_english() -> None:
    """`is_multilingual` false is an English model; anything else that detected nothing says nothing."""
    only = SimpleNamespace(model=SimpleNamespace(generation_config=SimpleNamespace(is_multilingual=False)))
    [english] = hf._detected(only, [], [1], 0.8)
    assert english is not None and english.language == "en"
    unknown = SimpleNamespace(model=SimpleNamespace(generation_config=SimpleNamespace(is_multilingual=True)))
    assert hf._detected(unknown, [], [1], 0.8) == [None]


@pytest.mark.logic
@pytest.mark.parametrize("language", ["fr", "FR"])
def test_a_given_language_is_the_transcripts_and_needs_no_note(language: str) -> None:
    """The transcript names it by its lower-case code."""
    [result] = _run([{"id": "a", "inputs": {"audio": _audio(16000)}}], {**PARAMS, "language": language})
    assert result["outputs"]["transcript"]["language"] == "fr" and "notes" not in result
