"""What the tasks that take several series check before they combine them: one rate, one length, and one start."""

from collections.abc import Sequence
from typing import Any

from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

from senselab.signal.tasks import series


def require_one_rate(sources: Sequence[Any]) -> None:
    """Raise unless there is a series and all of `sources` are at one sampling rate.

    Raises:
        ContentFault: there is no series, or one is at another rate than the first.
    """
    if not sources:
        raise ContentFault("no series to combine; give at least one")
    rate = sources[0].sampling_rate
    for i, source in enumerate(sources):
        if source.sampling_rate != rate:
            raise ContentFault(
                f"series {i} is at {source.sampling_rate} Hz and series 0 at {rate} Hz; bring them to one rate with "
                "signal.resample"
            )


def require_aligned(sources: Sequence[Any]) -> None:
    """Raise unless sample `n` of each of `sources` can be of one instant: one rate, one length, one known start.

    A start is known when the series has an absolute start. Two are one when at most half a sample apart.

    Raises:
        ContentFault: as `require_one_rate`, or a length differs, or two known starts do.
    """
    require_one_rate(sources)
    frames = sources[0].frames
    starts = [(i, s.anchor.absolute_start_ns) for i, s in enumerate(sources) if hasattr(s, "anchor")]
    known = [(i, start) for i, start in starts if start is not None]
    for i, source in enumerate(sources):
        if source.frames != frames:
            raise ContentFault(
                f"series {i} has {source.frames} samples and series 0 {frames}; bring them to one length with "
                "signal.crop, or with signal.pad, which adds zeros"
            )
    for i, start in known:
        first, origin = known[0]
        if 2 * abs(start - origin) > series.step_ns(sources[0].sampling_rate):
            raise ContentFault(
                f"series {i} starts {(start - origin) / NS_PER_S:g} s after series {first}; cut them to one start with "
                "signal.crop"
            )
