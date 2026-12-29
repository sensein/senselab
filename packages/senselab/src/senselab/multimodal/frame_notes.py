"""What a worker's choice of frames leaves out and covers, as the note of the result; imports are of `frames`."""

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import numpy
from senselab_worker.notes import validation
from senselab_worker.units import NS_PER_S

from senselab.multimodal.frames import Span, Taken, Timeline

HELD_FRAMES = "held_frames"
"""The count of the instants no frame is taken for, the frame before being on screen still: a gap in the frame times,
or a rate above the frames' own. `video.localize_events` sends that frame again. The spans run from the first of
consecutive ones to the next instant with a frame."""
LATE_FRAMES = "late_frames"
"""The count of the instants whose frame may be one too late, by the rounding of the frame times (`Taken.late`); the
spans run from each instant to its frame."""
PASSED_OVER = "passed_over"
"""The count of the instants that a frame reads just too early for, so that the next one is taken
(`Taken.passed_over`); the spans run from each instant to its frame."""
COVERED_NS = "covered_ns"
"""The time the frames taken cover, in ns; the spans say where."""
Spans = dict[str, list[Span]]


def all_frames(line: Timeline) -> Taken:
    """Return every frame of `line`, each its own instant."""
    each, none = numpy.arange(line.times_ns.size), numpy.empty(0, dtype=numpy.int64)
    return Taken(each, each, each.size, none, none)


def first_of(taken: Taken, count: int) -> Taken:
    """Return the first `count` frames of `taken`, up to the instant of the last; itself when it has no more."""
    if taken.frames.size <= count:
        return taken
    whole = int(taken.instants[count - 1]) + 1
    late, passed_over = (k[k < whole] for k in (taken.late, taken.passed_over))
    return Taken(taken.frames[:count], taken.instants[:count], whole, late, passed_over)


def counted(
    line: Timeline, taken: Taken, fps: Fraction, zero_ns: int | None = None, used: numpy.ndarray | None = None
) -> tuple[dict[str, int], Spans]:
    """Return how many instants of `taken` are `HELD_FRAMES`, `LATE_FRAMES`, and `PASSED_OVER`, and their spans.

    Spans are in ns from the item's start. `zero_ns` is the time of instant 0, the first frame's when None. With
    `used`, a mask over `taken.frames`, only the instants at which one of those is on screen count.
    """
    zero = int(line.times_ns[0]) if zero_ns is None else zero_ns
    source, period = line.on_source()[0], NS_PER_S / fps
    first, stop = int(taken.instants[0]), max(int(taken.instants[-1]) + 1, taken.whole)
    held = numpy.ones(stop - first, dtype=bool)
    held[taken.instants - first] = False
    if used is not None:
        held &= used[numpy.searchsorted(taken.instants, numpy.arange(first, stop), side="right") - 1]
    edges = first + numpy.flatnonzero(numpy.diff(held, prepend=False, append=False)).reshape(-1, 2)
    spans: Spans = {HELD_FRAMES: [(zero + round(int(a) * period), zero + round(int(b) * period)) for a, b in edges]}
    for name, instants in ((LATE_FRAMES, taken.late), (PASSED_OVER, taken.passed_over)):
        at = numpy.searchsorted(taken.instants, instants)
        spans[name] = [
            (zero + round(int(k) * period), int(line.times_ns[0] + source[taken.frames[i]] - source[0]))
            for k, i in zip(instants, at, strict=True)
            if used is None or used[i]
        ]
    return {HELD_FRAMES: int(held.sum()), **{n: len(spans[n]) for n in (LATE_FRAMES, PASSED_OVER)}}, spans


def covered(line: Timeline, first: int, last: int, period_ns: int = 0) -> tuple[dict[str, int], Spans]:
    """Return the time from frame `first` of `line` to the end of frame `last` as the count `COVERED_NS`, and its span.

    The last frame lasts until the next one, or for a frame's step in a gap, and at least `period_ns`, within the item.
    """
    start, at = int(line.times_ns[first]), int(line.times_ns[last])
    following = int(line.times_ns[last + 1]) if last + 1 < line.times_ns.size else line.end_ns
    end = min(max(at + period_ns, min(at + line.step_ns, following)), line.end_ns)
    return {COVERED_NS: end - start}, {COVERED_NS: [(start, end)]}


def read_note(backend: str, line: Timeline, taken: Taken, fps: Fraction | None) -> dict[str, Any]:
    """Return the note of `backend` with what `taken` leaves out (`counted`) and covers, at `fps` or every frame."""
    counts, spans = counted(line, taken, fps or Fraction(1))
    time, where = covered(line, int(taken.frames[0]), int(taken.frames[-1]), round(NS_PER_S / fps) if fps else 0)
    return validation(backend, counts | time, spans | where)


def noted(
    items: Sequence[Mapping[str, Any]], results: list[dict[str, Any]], notes: Mapping[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Return the `results` of `items`, each that is no fault with its item's note of `notes`, by id, if it has one."""
    return [
        {**result, "notes": [notes[item["id"]]]} if "outputs" in result and item["id"] in notes else result
        for item, result in zip(items, results, strict=True)
    ]
