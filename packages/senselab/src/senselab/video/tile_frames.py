"""Reading a video at a rate for the tiles on screen: the loop a worker over tiles runs.

Imports are numpy and the frame and tile readers, so a worker's env needs `av` besides.
"""

import math
from collections.abc import Callable, Mapping
from fractions import Fraction
from typing import Any, NamedTuple

import numpy
from senselab_worker.faults import UnsupportedInput

from senselab.multimodal.frames import PyAvFrames, StubFrames, Timeline, native_rate, stride_or_refuse
from senselab.video.tile_rows import TILE_ROWS, Placement, crop, placements, rows_wire, widest

TILE_FRAMES = ("senselab.video.tile_frames", "senselab.multimodal.frames", *TILE_ROWS)
"""This module and the ones it imports, which a worker that imports it is given the source of."""


class Sample(NamedTuple):
    """One tile in one analysed frame: its `place`, the frame's time, and the end of the row it gives."""

    place: Placement
    start_ns: int
    end_ns: int


class Sampling(NamedTuple):
    """Which frames are taken, and the width in pixels the widest tile is scaled down to.

    `fps` is a rate that divides the video's exactly; when None, it is the fastest such rate that is at most `max_fps`.
    """

    fps: str | None
    max_fps: float
    tile_width: int


class Analysed(NamedTuple):
    """What was read: the samples in time order, the step between analysed frames, and the scale of the frames."""

    samples: list[Sample]
    step_ns: int
    scale: float

    def wire(self, columns: Mapping[str, str], values: list[list[float]], clock_id: str) -> dict[str, Any]:
        """Return the `intervals@3.0` wire form of a row of `values` per sample, labelled by its tile."""
        spans = [(s.start_ns, s.end_ns) for s in self.samples]
        return rows_wire([s.place.tile for s in self.samples], spans, columns, values, clock_id, self.step_ns)


def taken_every(line: Timeline, sampling: Sampling) -> int:
    """Return how many frames of `line` apart the frames taken are.

    Raises:
        UnsupportedInput: when `sampling.fps` does not divide the video's frame rate, or its frame times tell no rate.
    """
    if sampling.fps is not None:
        return stride_or_refuse(line, Fraction(sampling.fps))
    rate = native_rate(line)
    if rate is None:
        raise UnsupportedInput("the video's frame times tell no frame rate; resample it to a constant rate first")
    return max(1, math.ceil(rate / Fraction(str(sampling.max_fps))))


def each(
    frames: StubFrames | PyAvFrames,
    video: Mapping[str, Any],
    tiles: Mapping[str, Any],
    sampling: Sampling,
    visit: Callable[[Sample, numpy.ndarray], None],
) -> Analysed:
    """Give `visit` the RGB crop of each tile on screen in each frame of `video` taken at the rate, in time order.

    The first frame is taken, then every `taken_every`th. A row starts at its frame and lasts until the next frame
    taken, within its tile's row and the video.
    """
    line = frames.timeline(video)
    rows = placements(tiles)
    stride = taken_every(line, sampling)
    step = stride * line.step_ns
    taken = numpy.arange(0, line.times_ns.size, stride)
    times = line.times_ns[taken]
    ends = numpy.append(times[1:], min(times[-1] + step, line.end_ns))
    shown: dict[int, list[Sample]] = {
        position: [Sample(p, t, min(end, p.end_ns)) for p in rows if p.start_ns <= t < p.end_ns]
        for position, t, end in zip(taken.tolist(), times.tolist(), ends.tolist(), strict=True)
    }
    scale = min(1.0, sampling.tile_width / widest(rows, frames.size(video)[0]))

    def read(position: int, pixels: numpy.ndarray) -> None:
        for one in shown[position]:
            visit(one, crop(pixels, one.place, scale))

    wanted = numpy.array([p for p, held in shown.items() if held], dtype=numpy.int64)
    frames.scan(video, line, wanted, read, scale=scale)
    return Analysed([s for held in shown.values() for s in held], step, scale)
