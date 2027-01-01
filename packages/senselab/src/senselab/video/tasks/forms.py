"""The forms the video tasks' contract inputs take, each made of any value of the port's type (`input_forms`)."""

import numpy
from senselab_core.kernel.results import Intervals

from senselab.video.tasks import gaze
from senselab.video.tile_rows import BOX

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


def body_points(turns: Intervals) -> Intervals:
    """Return the rows of `turns` with four body points, each with a place and a score of 1, under one label.

    The places are offsets from the first column of `turns`, so distinct inputs stay distinct.
    """
    if turns.values is None:
        raise ValueError("the rows have no column to place the body points by")
    place = turns.values[:, 0]
    offsets = {
        "left_shoulder": (0.0, 0.0),
        "left_elbow": (10.0, 10.0),
        "left_wrist": (20.0, 0.0),
        "right_shoulder": (40.0, 0.0),
    }
    names: list[str] = []
    units: list[str] = []
    columns: list[numpy.ndarray] = []
    for point, (dx, dy) in offsets.items():
        names += [f"{point}_x", f"{point}_y", f"{point}_score"]
        units += ["px", "px", "1"]
        columns += [place + dx, place + dy, numpy.ones(len(place))]
    return turns.model_copy(
        update={
            "label": numpy.array([turns.label[0]] * len(turns.label)) if len(turns.label) else turns.label,
            "value_names": tuple(names),
            "value_units": tuple(units),
            "values": numpy.column_stack(columns),
        }
    )


def timed(turns: Intervals) -> Intervals:
    """Return the rows of `turns` without columns, which a tool that takes tiles reads as the whole frame."""
    return turns.model_copy(update={"value_names": (), "value_units": (), "values": None})


def pointed(turns: Intervals) -> Intervals:
    """Return the rows of `turns` with a nose at the place that the first column of `turns` says, and an area.

    Raises:
        ValueError: `turns` has no column.
    """
    if turns.values is None:
        raise ValueError("the rows have no column to place a point by")
    place = turns.values[:, 0]
    return turns.model_copy(
        update={
            "value_names": ("nose_x", "nose_y", "area"),
            "value_units": ("px", "px", "px^2"),
            "values": numpy.column_stack([place, place, numpy.full(len(place), 1e4)]),
        }
    )


def boxed(turns: Intervals) -> Intervals:
    """Return the rows of `turns` with a box of 100 by 100 at the place that the first column of `turns` says.

    Raises:
        ValueError: `turns` has no column.
    """
    if turns.values is None:
        raise ValueError("the rows have no column to place a box by")
    place = turns.values[:, 0]
    return turns.model_copy(
        update={
            "value_names": BOX,
            "value_units": ("px",) * len(BOX),
            "values": numpy.column_stack([place, place, numpy.full((len(place), 2), 100.0)]),
        }
    )


def numbered(turns: Intervals) -> Intervals:
    """Return `boxed` rows of `turns` that are of person 1 and of track 1.

    Raises:
        ValueError: as `boxed`.
    """
    rows = boxed(turns)
    return rows.model_copy(
        update={
            "value_names": (*BOX, "person", "track"),
            "value_units": (*rows.value_units, "1", "1"),
            "values": numpy.pad(numpy.asarray(rows.values), ((0, 0), (0, 2)), constant_values=1),
        }
    )
