"""What the `audio.align` workers share: regions of a transcript and the aligned transcript's wire form."""

import importlib
import itertools
from collections.abc import Callable
from types import ModuleType
from typing import Any

import align_fixture as fx
import numpy
import pytest
from hypothesis import given
from hypothesis import strategies as st
from senselab._api.packaged import register
from senselab.audio.tasks.forced_alignment import mms, pasketti_phonetic, qwen_aligner
from senselab.audio.tasks.forced_alignment.common import (
    MARGIN_SAMPLES,
    NOISE_RMS,
    SEGMENT_FIRST,
    Region,
    TooLong,
    Word,
    aligned,
    confine,
    ns_of,
    regions,
    samples_of,
    serve,
    window,
)
from senselab_core.kernel.declare import Registry
from senselab_core.kernel.results import Transcript
from senselab_core.kernel.wire import from_wire_form
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault

CLOCK = "clock-a"
RATE = 16000


def _wire(*segments: dict) -> dict:  # type: ignore[type-arg]
    return fx.transcript(*segments)


@pytest.mark.logic
def test_a_segment_with_no_span_is_all_the_audio_and_one_with_a_span_is_its_samples() -> None:
    """A region is the segment's text and its span in samples, or `0..total` when it has no span."""
    found = regions(_wire(fx.segment("a b"), fx.segment("c", (250_000_000, 500_000_000), CLOCK)), 32000, RATE)
    assert found == [Region("a b", 0, 32000, False), Region("c", 4000, 8000)]


@pytest.mark.logic
def test_a_span_is_clipped_to_the_audio_its_clock_is_not_read_and_no_segment_gives_no_region() -> None:
    """A span is time from the start whatever clock it names, clipped to the audio; no segment gives no region."""
    assert regions(_wire(fx.segment("a", (0, 1_000_000_000), "other")), 32000, RATE) == [Region("a", 0, 16000)]
    assert regions(_wire(fx.segment("a", (500_000_000, 9_000_000_000), CLOCK)), 32000, RATE) == [
        Region("a", 8000, 32000)
    ]
    assert regions(_wire(fx.segment("a", (5_000_000_000, 9_000_000_000), CLOCK)), 32000, RATE) == [
        Region("a", 32000, 32000)
    ]
    assert regions(_wire(), 32000, RATE) == []


@pytest.mark.logic
def test_a_kernel_transcript_reads_as_its_wire_form_does() -> None:
    """The in-process host runs hand the worker the kernel value; it gives the same regions."""
    wire = _wire(fx.segment("a b", (0, 500_000_000), CLOCK))
    wire["extent"] = {"start_ns": 0, "end_ns": 2_000_000_000, "clock_id": CLOCK}
    wire["time_step_ns"] = 20_000_000
    value = from_wire_form(wire)
    assert isinstance(value, Transcript) and regions(value, 32000, RATE) == regions(wire, 32000, RATE)


@pytest.mark.logic
def test_words_are_placed_by_their_regions_offset_and_the_segment_keeps_its_own_span() -> None:
    """A word at samples 100..200 of a region starting at 1600 is at 1700..1800; unplaced words have no span."""
    found = [Region("x y z", 1600, 8000)]
    words = [[Word("x", 100, 200, 0.5), Word("y", None, None), Word("z", 300, 400, None, (Word("z1", 300, 400),))]]
    out = from_wire_form(aligned(found, words, 16000, RATE, CLOCK, 20_000_000))
    assert isinstance(out, Transcript) and out.time_step_ns == 20_000_000
    assert out.extent is not None and (out.extent.start_ns, out.extent.end_ns) == (0, 1_000_000_000)
    [segment] = out.segments
    x, y, z = segment.children
    assert (x.span.start_ns, x.span.end_ns) == (ns_of(1700, RATE), ns_of(1800, RATE))  # type: ignore[union-attr]
    assert y.span is None and z.children[0].span == z.span and x.confidence == 0.5
    assert segment.span is not None
    assert (segment.span.start_ns, segment.span.end_ns) == (ns_of(1600, RATE), ns_of(8000, RATE))


@pytest.mark.logic
def test_an_untimed_segment_spans_all_the_audio_it_was_placed_in_whatever_words_are_placed() -> None:
    """With no span given the segment spans its whole region, never the hull of the words placed in it."""
    for words in ([Word("x", 100, 200), Word("y", 300, 400), Word("z", None, None)], [Word("x", None, None)], []):
        out = from_wire_form(aligned([Region("x y z", 0, 8000, False)], [words], 16000, RATE, CLOCK, 20_000_000))
        assert isinstance(out, Transcript) and out.segments[0].span is not None
        assert (out.segments[0].span.start_ns, out.segments[0].span.end_ns) == (0, ns_of(8000, RATE))


@pytest.mark.logic
def test_an_untimed_segment_whose_edge_word_is_unplaced_spans_the_whole_audio() -> None:
    """`call` is placed and `me Smith` collapsed: the segment has no span from the transcript and spans the audio."""

    def place(samples: numpy.ndarray, region: Region, code: str) -> tuple[str, list[Word]]:  # noqa: ARG001
        return "call me Smith", [Word("call", 1600, 6400), Word("me", 19200, 19200), Word("Smith", 19200, 19200)]

    result = _serve(fx.segment("call me Smith"), place=place, kind="aligner")
    [segment] = fx.read(result).segments
    assert [w.span is None for w in segment.children] == [False, True, True]
    assert segment.span is not None and (segment.span.start_ns, segment.span.end_ns) == (0, 2 * fx.NS)


@pytest.mark.logic
def test_a_segment_with_a_span_keeps_it_whatever_words_are_placed() -> None:
    """A segment's given span is never shrunk to the placed words: none placed, one placed or an edge word unplaced."""
    region = Region("call me Smith", 1600, 8000)
    for words in (
        [Word("call", None, None), Word("me", None, None), Word("Smith", None, None)],
        [Word("call", 100, 400), Word("me", None, None), Word("Smith", None, None)],
        [Word("call", 100, 400), Word("me", 4000, 4400), Word("Smith", None, None)],
    ):
        [segment] = from_wire_form(aligned([region], [words], 16000, RATE, CLOCK, 20_000_000)).segments  # type: ignore[attr-defined]
        assert segment.span is not None
        assert (segment.span.start_ns, segment.span.end_ns) == (ns_of(1600, RATE), ns_of(8000, RATE))


@pytest.mark.logic
def test_a_word_crossing_the_segments_edge_leaves_the_segment_span_whole() -> None:
    """A word that reaches across the edge has no span after `serve`, and the segment still spans the region."""

    def place(samples: numpy.ndarray, region: Region, code: str) -> tuple[str, list[Word]]:  # noqa: ARG001
        return "call me", [Word("call", 1000, 1400), Word("me", region.end - 100, region.end + 300)]

    result = _serve(fx.segment("call me", (0, fx.NS // 2)), place=place, kind="aligner")
    [segment] = fx.read(result).segments
    assert [w.span is None for w in segment.children] == [False, True]
    assert segment.span is not None and (segment.span.start_ns, segment.span.end_ns) == (0, fx.NS // 2)


@pytest.mark.logic
@given(st.integers(0, 10**7), st.sampled_from([8000, 16000, 22050, 44100, 48000]))
def test_samples_and_nanoseconds_round_trip(samples: int, rate: int) -> None:
    """Whole samples go to nanoseconds and back to the same samples at any rate."""
    assert samples_of(ns_of(samples, rate), rate) == samples


def _serve(
    *segments: dict[str, Any],
    place: Callable[..., object],
    kind: str = "recogniser",
    language: str | None = "en",
    spoken: str | None = None,
) -> dict[str, Any]:
    item = fx.item("a", fx.tone(2.0), *segments)
    if spoken is not None:
        item["inputs"]["transcript"] |= {"format": "transcript@3.1", "language": spoken}
    return serve(
        [item],
        injected({}),
        lambda i, faults: (numpy.zeros(32000, dtype=numpy.float32), "clock"),
        place,  # type: ignore[arg-type]
        "toy",
        kind,  # type: ignore[arg-type]
        RATE,
        20_000_000,
        language=language,
        takes=("en", "fr"),
    )[0]


def _words_of(text: str) -> list[Word]:
    return [Word(w, 0, 160) for w in text.split()]


@pytest.mark.logic
def test_a_segment_that_cannot_be_placed_keeps_its_words_unplaced_and_the_others_are_placed() -> None:
    """One bad segment among good ones: its words have no span, the rest are placed, the item succeeds."""

    def place(samples: numpy.ndarray, region: Region, code: str) -> tuple[str, list[Word]]:  # noqa: ARG001
        if region.text == "bad":
            raise ContentFault("too short")
        return region.text, _words_of(region.text)

    result = _serve(fx.segment("good one", (0, fx.NS)), fx.segment("bad", (fx.NS, 2 * fx.NS)), place=place)
    first, second = fx.read(result).segments
    assert first.span is not None and all(w.span is not None for w in first.children)
    assert second.text == "bad" and [(w.text, w.span) for w in second.children] == [("bad", None)]
    assert second.span is not None and (second.span.start_ns, second.span.end_ns) == (fx.NS, 2 * fx.NS)


@pytest.mark.logic
def test_the_reason_of_each_unplaced_segment_is_a_note_of_the_item_and_a_placed_item_has_none() -> None:
    """The item's outputs carry a note per unplaced segment: its index, the backend, the fault class and the message."""

    def place(samples: numpy.ndarray, region: Region, code: str) -> tuple[str, list[Word]]:  # noqa: ARG001
        if region.text == "bad":
            raise TooLong("takes at most 1 ns")
        return region.text, _words_of(region.text)

    segments = (fx.segment("good", (0, fx.NS)), fx.segment("bad", (fx.NS, 2 * fx.NS)))
    assert _serve(*segments, place=place)["notes"] == [
        {
            "segment": 1,
            "backend": "toy",
            "fault": "content",
            "message": f"takes at most 1 ns; {SEGMENT_FIRST}",
        }
    ]
    assert "notes" not in _serve(*segments[:1], place=place)


@pytest.mark.logic
def test_an_item_fails_only_when_no_segment_is_placed() -> None:
    """Every segment unplaceable is the item's content fault, with the first reason."""

    def place(samples: numpy.ndarray, region: Region, code: str) -> tuple[str, list[Word]]:  # noqa: ARG001
        raise ContentFault(f"cannot place {region.text}")

    result = _serve(fx.segment("a", (0, fx.NS)), fx.segment("b", (fx.NS, 2 * fx.NS)), place=place)
    assert isinstance(result["error"], ContentFault) and "cannot place a" in str(result["error"])


@pytest.mark.logic
def test_a_segment_with_no_span_over_the_limit_fails_the_item_telling_to_segment_the_audio_first() -> None:
    """An untimed transcript longer than the backend takes is refused, and the message says what to do."""

    def place(samples: numpy.ndarray, region: Region, code: str) -> tuple[str, list[Word]]:  # noqa: ARG001
        if region.text == "long":
            raise TooLong("takes at most 1 ns")
        return region.text, _words_of(region.text)

    result = _serve(fx.segment("long"), place=place)
    assert isinstance(result["error"], ContentFault) and "segment the audio first" in str(result["error"])
    spanned = _serve(fx.segment("good", (0, fx.NS)), fx.segment("long", (fx.NS, 2 * fx.NS)), place=place)
    long = fx.read(spanned).segments[1]
    assert long.span is not None and (long.span.start_ns, long.span.end_ns) == (fx.NS, 2 * fx.NS)


@pytest.mark.logic
def test_a_segment_is_spanned_only_when_the_transcript_gave_it_a_span() -> None:
    """`regions` says whether a span was given."""
    found = regions(_wire(fx.segment("a b"), fx.segment("c", (0, 500_000_000), CLOCK)), 32000, RATE)
    assert [r.spanned for r in found] == [False, True]


@pytest.mark.logic
def test_a_segment_with_no_span_over_the_limit_fails_the_item_even_beside_placed_ones() -> None:
    """The whole recording is too long for a segment that names no span, whatever the other segments are."""

    def place(samples: numpy.ndarray, region: Region, code: str) -> tuple[str, list[Word]]:  # noqa: ARG001
        if region.text == "long":
            raise TooLong("takes at most 1 ns")
        return region.text, _words_of(region.text)

    result = _serve(fx.segment("good", (0, fx.NS)), fx.segment("long"), place=place)
    assert isinstance(result["error"], ContentFault) and "segment the audio first" in str(result["error"])


REGION = Region("x", 1000, 2000)


@pytest.mark.logic
def test_a_word_inside_the_segment_is_placed_in_samples_of_the_segment() -> None:
    """Absolute samples 1200..1500, with phones inside, are 200..500 of the segment; touching its edges is inside."""
    word = Word("w", 1200, 1500, 0.5, (Word("p", 1200, 1300), Word("q", 1300, 1500)))
    edge = Word("e", 1000, 2000)
    [placed, touching], left = confine([word, edge], REGION, "recogniser")
    assert left == []
    assert (placed.start, placed.end, placed.confidence) == (200, 500, 0.5)
    assert [(c.start, c.end) for c in placed.children] == [(200, 300), (300, 500)]
    assert (touching.start, touching.end) == (0, 1000)


@pytest.mark.logic
def test_a_word_that_reaches_into_a_margin_keeps_its_text_and_has_no_span_at_all() -> None:
    """A word across either edge has no span; its parts that lie inside keep theirs, in samples of the segment."""
    before = Word("b", 900, 1100, None, (Word("b1", 900, 950), Word("b2", 1050, 1100)))
    after = Word("a", 1900, 2100, None, (Word("a1", 1900, 1950), Word("a2", 2050, 2100)))
    [cut_before, cut_after], left = confine([before, after], REGION, "recogniser")
    assert left == ["b", "a"]
    for cut, text in ((cut_before, "b"), (cut_after, "a")):
        assert cut.text == text and (cut.start, cut.end) == (None, None) and len(cut.children) == 2
    assert [(c.start, c.end) for c in cut_before.children] == [(None, None), (50, 100)]
    assert [(c.start, c.end) for c in cut_after.children] == [(900, 950), (None, None)]


@pytest.mark.logic
def test_a_word_only_in_a_margin_is_dropped_and_an_unplaced_word_stays() -> None:
    """Speech wholly before or after the segment is context; a word given no span is not a margin word."""
    words = [Word("early", 100, 900), Word("kept", 1100, 1200), Word("late", 2000, 2500), Word("none", None, None)]
    kept, left = confine(words, REGION, "recogniser")
    assert [w.text for w in kept] == ["kept", "none"] and left == []


@pytest.mark.logic
def test_a_word_of_a_forced_aligner_outside_the_segment_is_kept_with_no_span_and_left_a_note() -> None:
    """The text is the transcript's, so an aligner's word the audio places in the context stays, spanless."""
    words = [Word("early", 100, 900), Word("kept", 1100, 1200), Word("late", 2000, 2500), Word("none", None, None)]
    kept, left = confine(words, REGION, "aligner")
    assert [(w.text, w.start) for w in kept] == [("early", None), ("kept", 100), ("late", None), ("none", None)]
    assert left == ["early", "late"]


@pytest.mark.logic
@pytest.mark.parametrize("kind", ["aligner", "recogniser"])
def test_a_word_of_no_length_is_no_placement_and_has_no_span(kind: str) -> None:
    """A span from 1500 to 1500 inside the segment is no placement: the word stays with no span."""
    kept, left = confine([Word("to", 1500, 1500), Word("on", 1200, 1300)], REGION, kind)  # type: ignore[arg-type]
    assert [(w.text, w.start) for w in kept] == [("to", None), ("on", 200)] and left == ["to"]


@pytest.mark.logic
def test_the_words_left_without_a_span_are_one_note_of_their_segment() -> None:
    """A segment's note names its index and the words, and the item is placed, not failed."""

    def place(samples: numpy.ndarray, region: Region, code: str) -> tuple[str, list[Word]]:  # noqa: ARG001
        return "a b", [Word("a", 100, 900), Word("b", 4000, 5000)]

    result = _serve(fx.segment("a b", (250_000_000, 500_000_000)), place=place, kind="aligner")
    [note] = result["notes"]
    assert (note["segment"], note["backend"], note["fault"]) == (0, "toy", "content")
    assert "a" in note["message"] and "without a span" in note["message"]
    assert [w.span is None for w in fx.read(result).segments[0].children] == [True, False]
    dropped = _serve(fx.segment("a b", (250_000_000, 500_000_000)), place=place)
    assert "notes" not in dropped


@pytest.mark.logic
def test_serve_places_what_confine_keeps_of_the_words_a_backend_found_in_its_window() -> None:
    """A backend gives words in samples of the audio; the item holds the ones in the segment, the cut one unplaced."""

    def place(samples: numpy.ndarray, region: Region, code: str) -> tuple[str, list[Word]]:  # noqa: ARG001
        return "a b c", [Word("a", 100, 900), Word("b", 4000, 5000), Word("c", 7900, 8100), Word("d", 9000, 9100)]

    result = _serve(fx.segment("a b c", (250_000_000, 500_000_000)), place=place)
    [segment] = fx.read(result).segments
    b, c = segment.children
    assert (b.text, b.span is not None, c.text, c.span) == ("b", True, "c", None)
    assert [n["segment"] for n in result["notes"]] == [0]
    assert segment.span is not None and segment.span.start_ns == 250_000_000


@pytest.mark.logic
def test_a_window_is_the_segment_with_its_real_context_and_noise_only_where_asked_and_past_the_audio() -> None:
    """The context is `MARGIN_SAMPLES` each side from the audio, clipped at its ends; padding fills the rest."""
    assert (MARGIN_SAMPLES, NOISE_RMS) == (8000, 1e-4)
    x = numpy.arange(40000, dtype=numpy.float32) / 40000
    middle = window(x, Region("m", 20000, 24000), padded=False)
    assert middle.origin == 20000 - MARGIN_SAMPLES and middle.samples.size == 4000 + 2 * MARGIN_SAMPLES
    numpy.testing.assert_array_equal(middle.samples, x[middle.origin : 24000 + MARGIN_SAMPLES])
    clipped = window(x, Region("e", 0, 4000), padded=False)
    assert clipped.origin == 0 and clipped.samples.size == 4000 + MARGIN_SAMPLES
    padded = window(x, Region("e", 0, 4000), padded=True)
    assert padded.origin == -MARGIN_SAMPLES and padded.samples.size == 4000 + 2 * MARGIN_SAMPLES
    numpy.testing.assert_array_equal(padded.samples[MARGIN_SAMPLES:], clipped.samples)
    assert abs(float(numpy.sqrt(numpy.mean(padded.samples[:MARGIN_SAMPLES] ** 2))) - NOISE_RMS) < NOISE_RMS * 0.1
    numpy.testing.assert_array_equal(padded.samples, window(x, Region("e", 0, 4000), padded=True).samples)


@pytest.mark.logic
def test_a_note_names_the_first_words_left_and_how_many_there_are() -> None:
    """Seven words left are counted, five are named, and the list says it goes on."""
    words = [Word(f"w{i}", 100 + i, 110 + i) for i in range(7)]
    _, left = confine(words, REGION, "aligner")
    assert len(left) == 7

    def place(samples: numpy.ndarray, region: Region, code: str) -> tuple[str, list[Word]]:  # noqa: ARG001
        return "w", words

    [note] = _serve(fx.segment("w", (250_000_000, 500_000_000)), place=place, kind="aligner")["notes"]
    assert note["message"].startswith("7 word(s)") and note["message"].endswith("w0, w1, w2, w3, w4, ...")


@pytest.mark.logic
def test_an_item_with_a_placed_segment_that_left_a_word_without_a_span_succeeds_beside_a_faulted_one() -> None:
    """Segment 0 is 10 ms, too short; segment 1 is placed, one word spanned and one crossing its end: not a failure."""

    def place(samples: numpy.ndarray, region: Region, code: str) -> tuple[str, list[Word]]:  # noqa: ARG001
        if region.text == "short":
            raise ContentFault("holds 10 ms")
        return "in out", [Word("in", 20000, 21000), Word("out", 23000, 25000)]

    result = _serve(
        fx.segment("short", (0, 10_000_000)), fx.segment("in out", (fx.NS, 3 * fx.NS // 2)), place=place, kind="aligner"
    )
    assert "outputs" in result
    short, placed = fx.read(result).segments
    assert short.span is not None and (short.span.start_ns, short.span.end_ns) == (0, 10_000_000)
    assert [(w.text, w.span is None) for w in placed.children] == [("in", False), ("out", True)]
    assert [n["segment"] for n in result["notes"]] == [0, 1]


@pytest.mark.logic
def test_a_word_of_no_length_and_the_words_that_share_its_boundaries_have_no_span_and_are_named() -> None:
    """ITS ends where PLACE of no length is, and AMIDST starts there: neither is a placement. TO and THE are."""
    region = Region("x", 0, 1000)
    words = [
        Word("TO", 100, 200),
        Word("ITS", 200, 500),
        Word("PLACE", 500, 500),
        Word("AMIDST", 500, 800),
        Word("THE", 850, 900),
    ]
    kept, left = confine(words, region, "aligner")
    assert [(w.text, w.start) for w in kept] == [
        ("TO", 100),
        ("ITS", None),
        ("PLACE", None),
        ("AMIDST", None),
        ("THE", 850),
    ]
    assert sorted(left) == ["AMIDST", "ITS", "PLACE"]
    far = confine([Word("a", 100, 200), Word("b", 500, 500), Word("c", 600, 700)], region, "aligner")[0]
    assert [w.start for w in far] == [100, None, 600]


@pytest.mark.logic
@pytest.mark.parametrize("own", list(itertools.product((True, False), repeat=3)))
def test_the_neighbors_of_a_word_of_no_length_keep_their_spans_when_the_model_gave_both_times(
    own: tuple[bool, bool, bool],
) -> None:
    """ITS and AMIDST keep the times the model gave beside PLACE, which the model gave no length."""
    words = [
        Word(text, start, end, own=mine)
        for (text, start, end), mine in zip((("ITS", 200, 500), ("PLACE", 500, 500), ("AMIDST", 500, 800)), own)
    ]
    kept, left = confine(words, Region("x", 100, 1000), "aligner")
    stand = [own[0] and own[1], False, own[1] and own[2]]
    assert [w.start is not None for w in kept] == stand
    assert left == [w.text for w, stands in zip(words, stand) if not stands]


@pytest.mark.logic
@pytest.mark.parametrize(
    ("given", "held", "aligned_in", "known", "noted"),
    [
        ("fr", None, "fr", "fr", False),
        (None, "fr", "fr", "fr", False),
        ("fr", "fr", "fr", "fr", False),
        ("fr", "und", "fr", "fr", False),
        (None, None, "en", None, True),
    ],
    ids=["given", "from-the-transcript", "both", "given-for-a-mixed-one", "neither"],
)
def test_an_item_is_aligned_in_the_language_given_else_in_its_transcripts(
    given: str | None, held: str | None, aligned_in: str, known: str | None, noted: bool
) -> None:
    """The result holds a language somebody named or detected; with neither, English is assumed and a note says so."""
    seen: list[str] = []

    def place(samples: numpy.ndarray, region: Region, code: str) -> tuple[str, list[Word]]:  # noqa: ARG001
        seen.append(code)
        return region.text, _words_of(region.text)

    result = _serve(fx.segment("a b", (0, fx.NS)), place=place, language=given, spoken=held)
    assert seen == [aligned_in]
    assert result["outputs"]["transcript"].get("language") == known
    assert result.get("notes", []) == (
        [{"backend": "toy", "language_from": "assumed", "languages": ["en"]}] if noted else []
    )


@pytest.mark.logic
@pytest.mark.parametrize("backend", [mms, qwen_aligner, pasketti_phonetic])
@pytest.mark.parametrize("held", ["und", "ja"])
def test_every_backend_gives_an_empty_transcript_for_no_segment_whatever_its_language(
    backend: ModuleType, held: str
) -> None:
    """A recording without speech has nothing to align, whatever language was heard in it."""
    item = fx.item("a", fx.tone())
    item["inputs"]["transcript"] = {**fx.transcript(), "format": "transcript@3.1", "language": held}
    [result] = backend.handle(backend.load({"stub": True}), [item], fx.PARAMS)
    assert "outputs" in result and fx.read(result).segments == ()
    [note] = result["notes"]
    assert note["message"] == "no word to place: the transcript has no words"


@pytest.mark.logic
@pytest.mark.parametrize(
    ("spans", "why"),
    [
        (((0, fx.NS), (fx.NS, 2 * fx.NS)), "2 segment(s) had a time and no words"),
        (((0, fx.NS), None), "1 segment(s) had a time and no words"),
        ((None, None), "the transcript has no words"),
    ],
    ids=["both-timed", "one-timed", "untimed"],
)
def test_an_aligner_places_nothing_of_segments_without_a_word_and_gives_an_empty_transcript(
    spans: tuple[tuple[int, int] | None, ...], why: str
) -> None:
    """`place` is not called, the extent is the audio, and a note says how many segments had a time and no words."""

    def place(samples: numpy.ndarray, region: Region, code: str) -> tuple[str, list[Word]]:  # noqa: ARG001
        raise AssertionError("placed")

    result = _serve(*(fx.segment(t, s) for t, s in zip(("  ", ""), spans, strict=True)), place=place, kind="aligner")
    out = fx.read(result)
    assert out.segments == () and out.extent is not None and out.extent.end_ns == 2 * fx.NS
    [note] = result["notes"]
    assert (note["backend"], note["message"]) == ("toy", f"no word to place: {why}")


@pytest.mark.logic
def test_a_recogniser_hears_a_segment_without_a_word_since_it_reads_only_the_span() -> None:
    """A spanned segment with no text, as voice activity detection gives one, is recognised."""

    def place(samples: numpy.ndarray, region: Region, code: str) -> tuple[str, list[Word]]:  # noqa: ARG001
        return "a", [Word("a", 100, 900)]

    result = _serve(fx.segment("", (0, fx.NS)), place=place)
    assert [s.text for s in fx.read(result).segments] == ["a"]


@pytest.mark.logic
@pytest.mark.parametrize(
    ("given", "held", "says"),
    [
        (None, "und", "this recording's could not be told: the speech recognition was not sure of one, or heard"),
        (None, "ja", "takes language ['en', 'fr'], and the transcript is in 'ja'"),
        ("en", "fr", "was given language='en', and the transcript is in language 'fr'"),
    ],
    ids=["undetermined", "not-taken", "contradicted"],
)
def test_an_item_that_would_be_aligned_in_a_wrong_language_is_refused(given: str | None, held: str, says: str) -> None:
    """The fault is the item's own, and nothing is placed."""

    def place(samples: numpy.ndarray, region: Region, code: str) -> tuple[str, list[Word]]:  # noqa: ARG001
        raise AssertionError("placed")

    result = _serve(fx.segment("a b", (0, fx.NS)), place=place, language=given, spoken=held)
    assert isinstance(result["error"], ContentFault) and says in str(result["error"])


@pytest.mark.logic
def test_every_backend_keeps_the_given_words_unless_it_declares_that_it_replaces_them() -> None:
    """What a pipeline reads of `replaces_text` is what each backend's worker does."""
    registry = Registry()
    register(registry)
    for backend in registry.backends("audio.align"):
        worker = importlib.import_module(backend.worker)
        item = fx.item("a", fx.tone(), fx.segment("one two"))
        [result] = worker.handle(worker.load({"stub": True}), [item], fx.PARAMS)
        assert (fx.read(result).content != "one two") is backend.replaces_text, backend.name
