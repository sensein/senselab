"""A voice-activity projection's frames as arrays, and the readings the turn-taking read-out takes of them."""

import bisect
from dataclasses import dataclass

import numpy
from scipy.signal import find_peaks
from senselab_core.kernel.results import Intervals
from senselab_worker.faults import ContentFault

SPEAKERS = 2  # invariant: the projection is of a dyad
FLOOR = "p_now"
MEASURES = (FLOOR, "p_future")
BACKCHANNEL = "p_bc"


@dataclass(frozen=True)
class Projection:
    """Frames ending at `ends_ns`, `step_ns` apart, with a track of each speaker by measure.

    `tracks[measure][k]` is the column of `speakers[k]`; `p_bc` is there only when it was predicted.
    """

    speakers: tuple[str, ...]
    ends_ns: numpy.ndarray
    step_ns: int
    tracks: dict[str, tuple[numpy.ndarray, ...]]

    @classmethod
    def of(cls, frames: Intervals) -> "Projection":
        """Return the projection that `frames` of `audio.turn_taking` hold.

        Raises:
            ContentFault: `frames` has no row, or not the columns of two speakers.
        """
        names = frames.value_names
        speakers = tuple(n.removeprefix(f"{FLOOR}.") for n in names if n.startswith(f"{FLOOR}."))
        needed = [f"{m}.{s}" for m in MEASURES for s in speakers]
        if (
            len(speakers) != SPEAKERS
            or not set(needed) <= set(names)
            or frames.values is None
            or not len(frames.values)
        ):
            raise ContentFault(f"the frames are no projection of two speakers from audio.turn_taking: {list(names)}")
        columns = dict(zip(names, frames.values.T, strict=True))
        found = [m for m in (*MEASURES, BACKCHANNEL) if all(f"{m}.{s}" in columns for s in speakers)]
        tracks = {m: tuple(columns[f"{m}.{s}"] for s in speakers) for m in found}
        return cls(speakers, frames.end_ns, frames.time_step_ns, tracks)

    def index(self, at_ns: int) -> int:
        """Return the last frame that ended at or before `at_ns`, -1 before the first."""
        return int(numpy.searchsorted(self.ends_ns, at_ns, side="right")) - 1

    def at(self, track: numpy.ndarray, at_ns: int) -> float:
        """Return what `track` read at `at_ns`: its last frame ended by then, NaN before the first."""
        k = self.index(at_ns)
        return float(track[k]) if k >= 0 else float("nan")

    def mean(self, track: numpy.ndarray, low_ns: int, high_ns: int) -> float:
        """Return the mean of `track` over the frames ending in `(low_ns, high_ns]`, else its reading at the end."""
        first, stop = self.index(low_ns) + 1, self.index(high_ns) + 1
        return float(track[first:stop].mean()) if stop > first else self.at(track, high_ns)

    def lead_ns(self, track: numpy.ndarray, since_ns: int, at_ns: int, threshold: float) -> int:
        """Return how long before `at_ns` `track` had stayed above `threshold`, looking back to `since_ns` at most."""
        window = track[self.index(since_ns) + 1 : self.index(at_ns) + 1]
        low = numpy.flatnonzero(window <= threshold)
        run = window.size - (int(low[-1]) + 1 if low.size else 0)
        return at_ns - int(self.ends_ns[self.index(at_ns) - run + 1]) + self.step_ns if run else 0


def peaks(track: numpy.ndarray, threshold: float, separation: int) -> numpy.ndarray:
    """Return the local maxima of `track` above `threshold`, the tallest kept first, each `separation` frames apart.

    Of equal maxima the earlier is kept. The first and last frames may be maxima; a flat top is one maximum, at its
    middle frame (the earlier of two).
    """
    padded = numpy.pad(track, 1, constant_values=-numpy.inf)
    found, shape = find_peaks(padded, height=numpy.nextafter(threshold, numpy.inf))
    kept: list[int] = []
    for at in found[numpy.lexsort((found, -shape["peak_heights"]))].tolist():
        place = bisect.bisect(kept, at)
        if all(abs(at - near) >= separation for near in kept[max(0, place - 1) : place + 1]):
            kept.insert(place, at)
    return numpy.array(kept, dtype=numpy.int64) - 1
