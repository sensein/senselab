"""The forms the video tasks' contract inputs take, each made of any value of the port's type (`input_forms`)."""

import numpy
from senselab_core.kernel.results import Intervals

from senselab.video.tasks import gaze

DIVISOR = 10.0  # invariant: keeps the angles of a planted value apart and far from a right angle
"""What each value of the contract's column is divided by."""


def posed(turns: Intervals) -> Intervals:
    """Return the rows of `turns` with the columns `video.gaze` reads, each the first column of `turns` over `DIVISOR`.

    Raises:
        ValueError: `turns` has no column.
    """
    if turns.values is None:
        raise ValueError("the rows have no column to pose a face by")
    return Intervals(
        start_ns=turns.start_ns,
        end_ns=turns.end_ns,
        label=turns.label,
        clock_id=turns.clock_id,
        time_step_ns=turns.time_step_ns,
        value_names=gaze.READS,
        value_units=gaze.READ_UNITS,
        values=numpy.repeat(turns.values[:, :1] / DIVISOR, len(gaze.READS), axis=1),
    )


def timed(turns: Intervals) -> Intervals:
    """Return the rows of `turns` without columns, which a tool that takes tiles reads as the whole frame."""
    return turns.model_copy(update={"value_names": (), "value_units": (), "values": None})
