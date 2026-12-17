"""FCPE's memory does not grow with the recording: what one model call holds is bounded by the chunk, not the item."""

import math

import numpy
import pytest
from senselab.audio.tasks.voice_features import praat as pr

HOP = 160
CHUNK, OVERLAP = 100, 100


@pytest.mark.limits
@pytest.mark.parametrize("seconds", [10, 100, 1000])
def test_no_model_call_holds_more_than_a_chunk_and_its_overlap_whatever_the_length(seconds: int) -> None:
    """The longest slice given to the model is the chunk plus an overlap on each side; the calls number the chunks."""
    sizes: list[int] = []

    def infer(x: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
        sizes.append(x.size)
        frames = numpy.zeros(x.size // HOP + 1)
        return frames, frames

    samples = numpy.zeros(seconds * 100 * HOP, dtype=numpy.float32)
    frames = pr.frames_inside(samples.size, HOP)
    pr.stitched(infer, samples, HOP, frames, CHUNK, OVERLAP)
    assert max(sizes) <= (CHUNK + 2 * OVERLAP) * HOP + HOP
    assert len(sizes) == math.ceil(frames / CHUNK)
