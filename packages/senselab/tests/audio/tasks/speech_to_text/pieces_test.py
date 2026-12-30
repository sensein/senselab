"""Where a recording is cut for a model that hears 30 s at once."""

import numpy
import pytest
from senselab.audio.tasks.speech_to_text.pieces import pieces

RATE = 1000
LONGEST = 30 * RATE
WITHIN = 5 * RATE
QUIET = RATE // 5
STEP = RATE // 50


def _speech(seconds: float, *quiet_at: float) -> numpy.ndarray:
    """Return a loud signal with 0.4 s of silence centered at each of `quiet_at`."""
    samples = numpy.random.default_rng(0).choice([-0.5, 0.5], round(seconds * RATE)).astype(numpy.float32)
    for second in quiet_at:
        samples[round((second - 0.2) * RATE) : round((second + 0.2) * RATE)] = 0
    return samples


@pytest.mark.logic
@pytest.mark.parametrize("seconds", [0.001, 12, 30])
def test_what_the_model_hears_at_once_is_not_cut(seconds: float) -> None:
    """A recording of at most the longest piece is one piece."""
    samples = _speech(seconds)
    assert pieces(samples, LONGEST, WITHIN, QUIET, STEP) == [(0, samples.size)]


@pytest.mark.logic
def test_a_cut_is_in_the_pause_and_not_in_a_word() -> None:
    """The pause at 10 s is too early; those within the last 5 s of a piece are, each count from its start."""
    samples = _speech(80, 10, 27, 53)
    first, second, third = pieces(samples, LONGEST, WITHIN, QUIET, STEP)
    assert first[0] == 0 and abs(first[1] - 27 * RATE) <= QUIET
    assert second[0] == first[1] and abs(second[1] - 53 * RATE) <= QUIET
    assert third == (second[1], samples.size)


@pytest.mark.logic
def test_the_last_two_pieces_are_of_like_length() -> None:
    """A recording a little too long is not cut into 30 s and a rest too short to hold a word."""
    [first, second] = pieces(_speech(30.1, 29.9, 14), LONGEST, WITHIN, QUIET, STEP)
    assert abs(first[1] - 14 * RATE) <= QUIET and second == (first[1], 30_100)


@pytest.mark.logic
@pytest.mark.parametrize("within", [0, 50, WITHIN, LONGEST // 2])
@pytest.mark.parametrize("seconds", [30.02, 30.001, 31, 54.9, 55, 55.1, 60, 60.001, 61, 90, 600])
@pytest.mark.parametrize("silent", [False, True])
def test_the_pieces_are_the_whole_recording_in_order(seconds: float, within: int, silent: bool) -> None:
    """No sample is lost or heard twice, no piece is too long, and none is shorter than a quarter of the longest."""
    samples = _speech(seconds) * (not silent)
    cut = pieces(samples, LONGEST, within, QUIET, STEP)
    assert cut[0][0] == 0 and cut[-1][1] == samples.size
    assert all(a[1] == b[0] for a, b in zip(cut, cut[1:]))
    assert all(start % STEP == 0 for start, _ in cut)
    assert all(LONGEST // 4 <= end - start <= LONGEST for start, end in cut)
