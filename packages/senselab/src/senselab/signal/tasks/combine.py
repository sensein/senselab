"""What the tasks that take several series check before they combine them: one rate and one length."""

from collections.abc import Sequence
from typing import Any

from senselab_worker.faults import ContentFault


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


def require_one_length(sources: Sequence[Any]) -> None:
    """Raise unless all of `sources` are at one sampling rate and have as many samples.

    Raises:
        ContentFault: as `require_one_rate`, or a length differs.
    """
    require_one_rate(sources)
    frames = sources[0].frames
    for i, source in enumerate(sources):
        if source.frames != frames:
            raise ContentFault(
                f"series {i} has {source.frames} samples and series 0 {frames}; bring them to one length with "
                "signal.crop, or with signal.pad, which adds zeros"
            )
