"""Reading a video at a rate for the tiles on screen: the loop a worker over tiles runs.

Imports are numpy and the frame and tile readers, so a worker's env needs `av` besides.
"""

from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

import numpy
from senselab_worker.units import NS_PER_S

from senselab.multimodal.frames import PyAvFrames, StubFrames, sample
from senselab.video.tile_rows import TILE_ROWS, Placement, crop, placements, rows_wire, widest

TILE_FRAMES = ("senselab.video.tile_frames", "senselab.multimodal.frames", *TILE_ROWS)
"""This module and the ones it imports, which a worker that imports it is given the source of."""


class Sample(NamedTuple):
    """One tile in one analysed frame: its `place`, the frame's time, and the end of the row it gives."""

    place: Placement
    start_ns: int
    end_ns: int


class Sampling(NamedTuple):
    """Frames per second, and the width in pixels the widest tile is scaled down to."""

    fps: float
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


def each(
    frames: StubFrames | PyAvFrames,
    video: Mapping[str, Any],
    tiles: Mapping[str, Any],
    sampling: Sampling,
    visit: Callable[[Sample, numpy.ndarray], None],
) -> Analysed:
    """Give `visit` the RGB crop of each tile on screen in each frame of `video` taken at the rate, in time order.

    A frame is taken as `sample` takes it, once, and the first always. A row starts at its frame and lasts until the
    next frame taken, at most a step, within its tile's row and the video.
    """
    line = frames.timeline(video)
    rows = placements(tiles)
    taken = numpy.union1d([0], sample(line.times_ns, sampling.fps, line.end_ns)).astype(numpy.int64)
    step = max(round(NS_PER_S / sampling.fps), line.step_ns)
    times = line.times_ns[taken]
    ends = numpy.minimum(times + step, numpy.append(times[1:], line.end_ns))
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
