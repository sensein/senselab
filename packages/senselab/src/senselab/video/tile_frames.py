"""Reading a video at a rate for the tiles on screen: the loop a worker over tiles runs.

Imports are numpy and the frame and tile readers, so a worker's env needs `av` besides.
"""

import math
from array import array
from collections.abc import Callable, Iterable, Mapping
from fractions import Fraction
from typing import Any, NamedTuple

import numpy
from senselab_worker.faults import ContentFault, UnsupportedInput

from senselab.multimodal.frames import PyAvFrames, StubFrames, Timeline, native_rate, no_rate, rgb, stride_or_refuse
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


class Rows:
    """The rows measured so far, one or more per sample in time order, eight bytes a value."""

    def __init__(self) -> None:
        """Hold no row."""
        self._held = array("d")
        self._per_sample = array("q")

    def add(self, *rows: Iterable[float]) -> None:
        """Add the rows of one sample."""
        for row in rows:
            self._held.extend(row)
        self._per_sample.append(len(rows))

    def values(self) -> numpy.ndarray:
        """Return every value in the order added, in the memory it is held in; no row can be added while it is."""
        return numpy.frombuffer(self._held, dtype=numpy.float64)

    def per_sample(self) -> numpy.ndarray:
        """Return how many rows each sample gave."""
        return numpy.frombuffer(self._per_sample, dtype=numpy.int64)


class Analysed:
    """What was read: the tile and the time span of each sample in time order, and the step between analysed frames."""

    def __init__(self, step_ns: int) -> None:
        """Hold no sample; `step_ns` is the time between analysed frames."""
        self.step_ns = step_ns
        self.tiles: list[Any] = []
        self._spans = array("q")

    def add(self, sample: Sample) -> None:
        """Add one sample."""
        self.tiles.append(sample.place.tile)
        self._spans.extend((sample.start_ns, sample.end_ns))

    def spans(self) -> numpy.ndarray:
        """Return the start and end of each sample, `(samples, 2)`."""
        return numpy.frombuffer(self._spans, dtype=numpy.int64).reshape(-1, 2)

    def wire(self, columns: Mapping[str, str], rows: Rows, clock_id: str) -> dict[str, Any]:
        """Return the `intervals@3.0` wire form of `rows`, with the tile and the span of its sample."""
        given = rows.per_sample()
        labels, spans = numpy.repeat(self.tiles, given).tolist(), numpy.repeat(self.spans(), given, axis=0)
        return rows_wire(labels, spans, columns, rows.values(), clock_id, self.step_ns)


def taken_every(line: Timeline, sampling: Sampling) -> int:
    """Return how many frames of `line` apart the frames taken are.

    Raises:
        UnsupportedInput: when `sampling.fps` does not divide the video's frame rate, or its frame times tell no rate.
    """
    if sampling.fps is not None:
        return stride_or_refuse(line, Fraction(sampling.fps))
    rate = native_rate(line)
    if rate is None:
        raise UnsupportedInput(no_rate(line))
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
    taken, within its tile's row and the video. Frames are reduced so that the widest tile has `sampling.tile_width`.

    Raises:
        ContentFault: if the video ends before a frame its timeline holds.
    """
    line = frames.timeline(video)
    rows = placements(tiles)
    stride = taken_every(line, sampling)
    times = line.times_ns[::stride]
    ends = numpy.append(times[1:], min(times[-1] + stride * line.step_ns, line.end_ns))
    found = Analysed(stride * line.step_ns)
    shown = numpy.zeros(times.size, dtype=bool)
    for place in rows:
        shown |= (place.start_ns <= times) & (times < place.end_ns)
    if not shown.any():
        return found
    size, last = frames.size(video), int(numpy.flatnonzero(shown)[-1]) * stride
    scale = min(1.0, sampling.tile_width / widest(rows, size[0]))
    long_side, reached = max(size) * scale, -1

    def see(index: int, _: int, frame: Any) -> bool:  # noqa: ANN401 - a frame reader's `See`
        nonlocal reached
        reached = index
        at, between = divmod(index, stride)
        if not between and shown[at]:
            pixels, start, end = rgb(frame, long_side), int(times[at]), int(ends[at])
            for place in rows:
                if place.start_ns <= start < place.end_ns:
                    sample = Sample(place, start, min(end, place.end_ns))
                    found.add(sample)
                    visit(sample, crop(pixels, place, scale))
        return index < last

    frames.visit(video, see, line)
    if reached < last:
        raise ContentFault(f"the video ends after {reached + 1} of the {line.times_ns.size} frames its index holds")
    return found
