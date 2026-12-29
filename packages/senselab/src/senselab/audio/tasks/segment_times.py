"""Which times of a transcript's segments cannot be right, told from the transcript and the sound alone."""

from dataclasses import dataclass
from importlib import resources
from itertools import accumulate, pairwise
from typing import Any

import numpy
from senselab_core.kernel.results import Transcript
from senselab_core.runtime.config import load_yaml
from senselab_worker.notes import validation
from senselab_worker.units import NS_PER_S

TIMES_FILE = "audio/data/segment_times.yaml"
TIMES: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(TIMES_FILE), "segment_times.yaml")

DOUBTFUL = "doubtful_times"
"""The count of all that is doubtful in a note; the others are its parts."""
CROWDED = "crowded_segments"
UNORDERED = "unordered_segments"
UNHEARD = "speech_outside_segments"


@dataclass(frozen=True)
class Doubts:
    """The indices of the `crowded` and the `unordered` segments, and the `unheard` spans in ns.

    A crowded segment is too short for its text. Of two neighbors of which the second starts first, both are unordered,
    as either can have the wrong time. An unheard span
    is outside every segment and as loud as speech.
    """

    crowded: tuple[int, ...]
    unordered: tuple[int, ...]
    unheard: tuple[tuple[int, int], ...]


def doubts(transcript: Transcript, samples: numpy.ndarray, rate: float) -> Doubts:
    """Return what cannot be right in the times of `transcript`, of `samples` `(n,)` or `(channels, n)` at `rate`.

    A segment without a time is passed over; a transcript with no timed segment has no doubts.
    """
    timed = [(k, s.span, sum(c.isalnum() for c in s.text)) for k, s in enumerate(transcript.segments) if s.span]
    crowded = tuple(
        k for k, w, letters in timed if letters * NS_PER_S > TIMES["most_letters_per_s"] * (w.end_ns - w.start_ns)
    )
    unordered = {k for (i, w, _), (j, after, _) in pairwise(timed) if after.start_ns < w.start_ns for k in (i, j)}
    return Doubts(
        crowded, tuple(sorted(unordered)), _unheard([(w.start_ns, w.end_ns) for _, w, _ in timed], samples, rate)
    )


def doubt_notes(backend: str, transcript: Transcript, samples: numpy.ndarray, rate: float) -> list[dict[str, Any]]:
    """Return the note of what `backend` gave a time that cannot be right (`doubts`), and where; none without doubts."""
    found = doubts(transcript, samples, rate)
    times = {k: (s.span.start_ns, s.span.end_ns) for k, s in enumerate(transcript.segments) if s.span}
    spans = {
        CROWDED: [times[k] for k in found.crowded],
        UNORDERED: [times[k] for k in found.unordered],
        UNHEARD: found.unheard,
    }
    counts = {name: len(where) for name, where in spans.items() if where}
    return [validation(backend, {DOUBTFUL: sum(counts.values()), **counts}, spans)] if counts else []


def _unheard(spans: list[tuple[int, int]], samples: numpy.ndarray, rate: float) -> tuple[tuple[int, int], ...]:
    if not spans:
        return ()
    size = max(1, round(TIMES["frame_s"] * rate))
    channels = numpy.atleast_2d(samples)
    whole = channels.shape[1] // size * size
    framed = (channel[:whole].reshape(-1, size) for channel in channels)
    energy = sum(numpy.einsum("ij,ij->i", x, x, dtype=numpy.float64) for x in framed) / (len(channels) * size)
    step = size * NS_PER_S / rate
    inside = numpy.zeros(energy.size, bool)
    for start, end in spans:
        inside[int(start / step) : int(numpy.ceil(end / step))] = True
    if not inside.any():
        return ()
    loud = (energy >= numpy.median(energy[inside])) & (energy > 0)
    ordered = sorted(spans)
    ends = accumulate((end for _, end in ordered), max, initial=0)
    starts = [*(start for start, _ in ordered), round(channels.shape[1] * NS_PER_S / rate)]
    return tuple(
        (end, start)
        for end, start in zip(ends, starts, strict=True)
        if start - end > TIMES["longest_gap_s"] * NS_PER_S
        and loud[int(end / step) : int(start / step)].mean() > TIMES["least_loud_share"]
    )
