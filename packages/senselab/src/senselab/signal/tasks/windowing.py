"""The window plan and the interval wire form, in integer ns: what `signal.windows` and its video worker share.

Imports are stdlib, numpy and `senselab_worker`, so a worker in an isolated env loads it.
"""

from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import numpy
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

__all__ = ["intervals_wire", "plan", "seconds_ns", "snap_to_frames"]


def seconds_ns(seconds: float) -> int:
    """Return `seconds` as integer ns, to the nearest: a user's `0.001` is 1 000 000 ns, not 1 000 000.0000000000208."""
    return round(Fraction(seconds) * NS_PER_S)


def plan(  # noqa: PLR0913 - the end, the length, the hop, the tail rule and the shortest tail kept
    end_ns: int, length_ns: int, hop_ns: int | None, tail: str, min_tail_ns: int
) -> tuple[list[int], list[int]]:
    """Return the start and end of each window of `length_ns` over `[0, end_ns)`, hopping `hop_ns` (the length if None).

    A span no longer than a window is one window over all of it. `tail` `pin` ends a last window at `end_ns`; `fold`
    and `drop` tile the span, and a tail of at least `min_tail_ns` (and one ns) is a window of its own, else it joins
    the last window or is dropped.
    """
    hop = length_ns if hop_ns is None else hop_ns
    if end_ns <= length_ns:
        return [0], [end_ns]
    if tail == "pin":
        starts = list(range(0, end_ns - length_ns + 1, hop))
        if starts[-1] != end_ns - length_ns:
            starts.append(end_ns - length_ns)
        return starts, [s + length_ns for s in starts]
    full, rest = divmod(end_ns, length_ns)
    starts = [i * length_ns for i in range(full)]
    ends = [s + length_ns for s in starts]
    if rest >= max(1, min_tail_ns):
        starts.append(full * length_ns)
        ends.append(end_ns)
    elif rest and tail == "fold":
        ends[-1] = end_ns
    return starts, ends


def snap_to_frames(edges_ns: Sequence[int], times_ns: numpy.ndarray, end_ns: int) -> list[int]:
    """Return each edge moved to the first frame time at or after it, or to `end_ns` past the last frame."""
    at = numpy.searchsorted(times_ns, numpy.asarray(edges_ns, dtype=numpy.int64), side="left")
    return [int(times_ns[i]) if i < times_ns.size else end_ns for i in at]


def intervals_wire(
    starts_ns: Sequence[int], ends_ns: Sequence[int], labels: Sequence[Any] | numpy.ndarray, clock_id: str, step_ns: int
) -> dict[str, Any]:
    """Return the `intervals@3.0` wire form of `[starts_ns[i], ends_ns[i])` labelled `labels[i]` on `clock_id`.

    Raises:
        ContentFault: if an interval is empty or ends before it starts.
    """
    start, end = numpy.array(starts_ns, dtype=numpy.int64), numpy.array(ends_ns, dtype=numpy.int64)
    if numpy.any(end <= start):
        raise ContentFault(
            "a window holds no frame: its length is under the frame step, or its edges fall on one frame"
        )
    return {
        "format": "intervals@3.0",
        "start_ns": start,
        "end_ns": end,
        "label": numpy.asarray(labels),
        "clock_id": clock_id,
        "time_step_ns": step_ns,
        "value_names": [],
        "value_units": [],
        "values": None,
    }
