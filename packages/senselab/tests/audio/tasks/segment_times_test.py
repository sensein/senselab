"""Times of segments that cannot be right, found without a reference."""

import tracemalloc

import numpy
import pytest
from senselab.audio.tasks.segment_times import Doubts, doubts
from senselab_core.kernel.results import Transcript, TranscriptNode
from senselab_core.kernel.time import Span

RATE = 1000
S = 1_000_000_000


def _transcript(*segments: tuple[str, float | None, float | None]) -> Transcript:
    nodes = [
        TranscriptNode(
            text=text,
            span=None if a is None or b is None else Span(start_ns=round(a * S), end_ns=round(b * S), clock_id="c"),
        )
        for text, a, b in segments
    ]
    timed = any(n.span for n in nodes)
    extent = Span(start_ns=0, end_ns=60 * S, clock_id="c") if timed else None
    return Transcript(segments=tuple(nodes), extent=extent, time_step_ns=1 if timed else None)


def _sound(*loud: tuple[float, float]) -> numpy.ndarray:
    """Return a minute of faint noise that is loud from each start to its end."""
    x = numpy.random.default_rng(0).normal(0, 0.001, 60 * RATE)
    for start, end in loud:
        x[round(start * RATE) : round(end * RATE)] *= 100
    return x


WORDS = "some words of speech that fill three seconds"


@pytest.mark.logic
def test_right_times_raise_no_doubt() -> None:
    """Segments that hold their text, in order, overlapping or apart in silence, are as they should be."""
    found = doubts(_transcript((WORDS, 0, 3), (WORDS, 2.5, 6), (WORDS, 50, 60)), _sound((0, 6), (50, 60)), RATE)
    assert found == Doubts((), (), ())


@pytest.mark.logic
def test_a_segment_too_short_for_its_text_is_crowded() -> None:
    """37 letters fit in 2 s and not in 1 s, and none fit in no time; a text without letters fits anywhere."""
    found = doubts(_transcript((WORDS, 0, 2), (WORDS, 2, 3), ("a", 3, 3), ("...", 4, 4)), _sound((0, 4)), RATE)
    assert found.crowded == (1, 2)


@pytest.mark.logic
def test_both_segments_of_a_pair_out_of_order_are_doubted() -> None:
    """Either can be the wrong one; a segment without a time is passed over."""
    found = doubts(_transcript((WORDS, 10, 13), (WORDS, None, None), (WORDS, 5, 8)), _sound((5, 13)), RATE)
    assert found.unordered == (0, 2)


@pytest.mark.logic
def test_speech_outside_every_segment_is_unheard() -> None:
    """A loud stretch before, between or after the segments counts, a quiet or a short one does not."""
    sound = _sound((0, 13), (16, 19), (40, 60))
    found = doubts(_transcript((WORDS, 10, 13), (WORDS, 16, 19), (WORDS, 40, 43)), sound, RATE)
    assert found.unheard == ((0, 10 * S), (43 * S, 60 * S))
    assert (
        doubts(_transcript((WORDS, 10, 13), (WORDS, 16, 19), (WORDS, 40, 43)), numpy.stack([sound] * 2), RATE) == found
    )


@pytest.mark.logic
def test_finding_doubts_holds_no_second_copy_of_the_sound() -> None:
    """The sound of an hour is hundreds of megabytes; what is held beside it is a small part of it."""
    sound = numpy.tile(_sound((0, 60)).astype(numpy.float32), (2, 20))
    transcript = _transcript((WORDS, 0, 60))
    doubts(transcript, sound, RATE)
    tracemalloc.start()
    doubts(transcript, sound, RATE)
    _, most = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert most < sound.nbytes / 4


@pytest.mark.logic
@pytest.mark.parametrize("samples", [_sound(), numpy.zeros(60 * RATE), numpy.zeros(10)])
def test_nothing_to_compare_with_raises_no_doubt(samples: numpy.ndarray) -> None:
    """No segments, none with a time, silence, and sound shorter than a frame are not taken for speech."""
    assert doubts(_transcript(), samples, RATE).unheard == ()
    assert doubts(_transcript((WORDS, None, None)), samples, RATE) == Doubts((), (), ())
    assert doubts(_transcript((WORDS, 0, 3)), numpy.zeros_like(samples), RATE).unheard == ()
