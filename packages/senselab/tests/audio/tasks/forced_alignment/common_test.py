"""What the `audio.align` workers share: regions of a transcript and the aligned transcript's wire form."""

import align_fixture as fx
import pytest
from hypothesis import given
from hypothesis import strategies as st
from senselab.audio.tasks.forced_alignment.common import Region, Word, aligned, ns_of, regions, samples_of
from senselab_core.kernel.results import Transcript
from senselab_core.kernel.wire import from_wire_form
from senselab_worker.faults import ContentFault

CLOCK = "clock-a"
RATE = 16000


def _wire(*segments: dict) -> dict:  # type: ignore[type-arg]
    return fx.transcript(*segments)


@pytest.mark.logic
def test_a_segment_with_no_span_is_all_the_audio_and_one_with_a_span_is_its_samples() -> None:
    """A region is the segment's text and its span in samples, or `0..total` when it has no span."""
    found = regions(_wire(fx.segment("a b"), fx.segment("c", (250_000_000, 500_000_000), CLOCK)), 32000, RATE)
    assert found == [Region("a b", 0, 32000), Region("c", 4000, 8000)]


@pytest.mark.logic
def test_a_span_is_clipped_to_the_audio_its_clock_is_not_read_and_no_segment_is_a_content_fault() -> None:
    """A span is time from the start whatever clock it names, clipped to the audio; no segment is a fault."""
    assert regions(_wire(fx.segment("a", (0, 1_000_000_000), "other")), 32000, RATE) == [Region("a", 0, 16000)]
    assert regions(_wire(fx.segment("a", (500_000_000, 9_000_000_000), CLOCK)), 32000, RATE) == [
        Region("a", 8000, 32000)
    ]
    assert regions(_wire(fx.segment("a", (5_000_000_000, 9_000_000_000), CLOCK)), 32000, RATE) == [
        Region("a", 32000, 32000)
    ]
    with pytest.raises(ContentFault, match="no segment"):
        regions(_wire(), 32000, RATE)


@pytest.mark.logic
def test_a_kernel_transcript_reads_as_its_wire_form_does() -> None:
    """The in-process host runs hand the worker the kernel value; it gives the same regions."""
    wire = _wire(fx.segment("a b", (0, 500_000_000), CLOCK))
    wire["extent"] = {"start_ns": 0, "end_ns": 2_000_000_000, "clock_id": CLOCK}
    wire["time_step_ns"] = 20_000_000
    value = from_wire_form(wire)
    assert isinstance(value, Transcript) and regions(value, 32000, RATE) == regions(wire, 32000, RATE)


@pytest.mark.logic
def test_words_are_placed_by_their_regions_offset_and_the_segment_spans_the_placed_ones() -> None:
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
    assert segment.span is not None and (segment.span.start_ns, segment.span.end_ns) == (x.span.start_ns, z.span.end_ns)  # type: ignore[union-attr]


@pytest.mark.logic
def test_a_segment_with_no_placed_word_has_no_span() -> None:
    """Unplaced words give no segment span, and the transcript is still valid."""
    out = from_wire_form(aligned([Region("x", 0, 100)], [[Word("x", None, None)]], 16000, RATE, CLOCK, 20_000_000))
    assert isinstance(out, Transcript) and out.segments[0].span is None


@pytest.mark.logic
@given(st.integers(0, 10**7), st.sampled_from([8000, 16000, 22050, 44100, 48000]))
def test_samples_and_nanoseconds_round_trip(samples: int, rate: int) -> None:
    """Whole samples go to nanoseconds and back to the same samples at any rate."""
    assert samples_of(ns_of(samples, rate), rate) == samples
