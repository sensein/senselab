"""Reading a video at a rate for the tiles on screen: the loop a worker over tiles runs.

Imports are numpy and the frame and tile readers, so a worker's env needs `av` besides.
"""

from array import array
from collections.abc import Callable, Iterable, Mapping
from fractions import Fraction
from typing import Any, NamedTuple

import numpy
from senselab_worker.faults import ContentFault
from senselab_worker.notes import validation
from senselab_worker.units import NS_PER_S

from senselab.multimodal.frame_notes import COVERED_NS, counted
from senselab.multimodal.frames import PyAvFrames, StubFrames, at_rate, fitted, rgb
from senselab.video.tile_rows import (
    TILE_ROWS,
    WHOLE_FRAME,
    Box,
    Placement,
    check_inside,
    crop,
    placements,
    rows_wire,
    widest,
)

TILE_FRAMES = (
    "senselab.video.tile_frames",
    "senselab.multimodal.frame_notes",
    "senselab.multimodal.frames",
    *TILE_ROWS,
)
"""This module and the ones it imports, which a worker that imports it is given the source of."""


class Sample(NamedTuple):
    """One tile in one analyzed frame: its `place`, the frame's time, and the end of the row it gives."""

    place: Placement
    start_ns: int
    end_ns: int
    at: int
    """The frame's position among those the rate takes, with or without a tile on screen."""
    last: bool
    """Whether the tile is not seen in this box again."""
    region: Box
    """The part of the frame it shows, in the video's pixels: its box, or the whole frame."""


class Sampling(NamedTuple):
    """Which frames are taken, and the width in pixels the widest tile is scaled down to.

    `fps` is an exact rate; when None, it is `max_fps`.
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


class Analyzed:
    """What was read: the tile and the time span of each sample in time order, and the step between analyzed frames.

    `counts` and `where` are the instants without a frame of their own (`counted`) and the time covered, while a tile
    was on screen.
    """

    def __init__(self, step_ns: int, counts: dict[str, int], where: dict[str, list[tuple[int, int]]]) -> None:
        """Hold no sample; `step_ns` is the time between analyzed frames."""
        self.step_ns, self.counts, self.where = step_ns, counts, where
        self.tiles: list[Any] = []
        self._spans = array("q")

    def add(self, sample: Sample) -> None:
        """Add one sample."""
        self.tiles.append(sample.place.tile)
        self._spans.extend((sample.start_ns, sample.end_ns))

    def spans(self) -> numpy.ndarray:
        """Return the start and end of each sample, `(samples, 2)`."""
        return numpy.frombuffer(self._spans, dtype=numpy.int64).reshape(-1, 2)

    def note(self, backend: str, counts: Mapping[str, int] | None = None) -> dict[str, Any]:
        """Return the note of `backend` with `counts` and what was left out and covered."""
        return validation(backend, {**self.counts, **(counts or {})}, self.where)

    def wire(self, columns: Mapping[str, str], rows: Rows, clock_id: str) -> dict[str, Any]:
        """Return the `intervals@3.0` wire form of `rows`, with the tile and the span of its sample."""
        given = rows.per_sample()
        labels, spans = numpy.repeat(self.tiles, given).tolist(), numpy.repeat(self.spans(), given, axis=0)
        return rows_wire(labels, spans, columns, rows.values(), clock_id, self.step_ns)


def _joined(spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return the spans, in order of their starts, with those that meet as one."""
    found: list[tuple[int, int]] = []
    for start, end in spans:
        if found and start <= found[-1][1]:
            found[-1] = (found[-1][0], max(end, found[-1][1]))
        else:
            found.append((start, end))
    return found


def each(
    frames: StubFrames | PyAvFrames,
    video: Mapping[str, Any],
    tiles: Mapping[str, Any] | None,
    sampling: Sampling,
    visit: Callable[[Sample, numpy.ndarray], None],
) -> Analyzed:
    """Give `visit` the RGB crop of each tile on screen in each frame of `video` taken at the rate, in time order.

    The frames taken are those of `at_rate`. A row starts at its frame and lasts until the next frame taken, within its
    tile's row and the video. Without `tiles` the whole frame is one tile, `WHOLE_FRAME`, for the whole video. Frames
    are reduced so that the widest tile has `sampling.tile_width`; one of another size than the first is read at the
    first one's.

    Raises:
        ContentFault: if the video ends before a frame its timeline holds.
        UnsupportedInput: if a box is not inside the frame, or the frames change their shape.
    """
    line = frames.timeline(video)
    rows = placements(tiles) if tiles is not None else [Placement(WHOLE_FRAME, 0, line.end_ns, None, None)]
    fps = Fraction(str(sampling.max_fps) if sampling.fps is None else sampling.fps)
    taken = at_rate(line, fps)
    indices = taken.frames
    times, step_ns = line.times_ns[indices], max(round(NS_PER_S / fps), line.step_ns)
    ends = numpy.append(times[1:], min(times[-1] + step_ns, line.end_ns))
    shown: dict[int, list[Placement]] = {}
    seen_last: dict[tuple[Any, Box | None], int] = {}
    for place in rows:
        on = range(*numpy.searchsorted(times, [place.start_ns, place.end_ns]).tolist())
        for at in on:
            shown.setdefault(at, []).append(place)
        if on:
            key = (place.tile, place.box)
            seen_last[key] = max(on[-1], seen_last.get(key, 0))
    counts, where = counted(line, taken, fps, used=numpy.isin(numpy.arange(indices.size), list(shown)))
    where[COVERED_NS] = _joined(
        (int(times[at]), min(int(ends[at]), max(place.end_ns for place in shown[at]))) for at in sorted(shown)
    )
    counts[COVERED_NS] = sum(end - start for start, end in where[COVERED_NS])
    found = Analyzed(step_ns, counts, where)
    if not shown:
        return found
    read = {int(indices[at]): at for at in shown}
    size, last = frames.size(video), max(read)
    check_inside(rows, size)
    scale = min(1.0, sampling.tile_width / widest(rows, size[0]))
    long_side, reached = max(size) * scale, -1

    def see(index: int, _: int, frame: Any, __: Fraction) -> bool:  # noqa: ANN401 - a frame reader's `See`
        nonlocal reached
        reached = index
        if (at := read.get(index)) is not None:
            pixels, start, end = rgb(fitted(frame, size), long_side), int(times[at]), int(ends[at])
            for place in shown[at]:
                gone = seen_last[place.tile, place.box] == at
                sample = Sample(place, start, min(end, place.end_ns), at, gone, place.box or (0, 0, *size))
                found.add(sample)
                visit(sample, crop(pixels, place, scale))
        return index < last

    frames.visit(video, see, line)
    if reached < last:
        raise ContentFault(f"the video ends after {reached + 1} of the {line.times_ns.size} frames its index holds")
    return found
