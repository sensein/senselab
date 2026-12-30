"""The rows of a tiles `Intervals`: writing them, and reading which part of a frame each tile takes at a time.

Imports are stdlib, numpy and `senselab_worker`, so a worker's env needs nothing else.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal, NamedTuple

import numpy
from senselab_worker.faults import UnsupportedInput

from senselab.video.tasks.rows import rows_wire as wire_of

TILE_ROWS = ("senselab.video.tile_rows", "senselab.video.tasks.rows", "senselab.signal.tasks.windowing")
"""This module and the ones it imports, which a worker that imports it is given the source of."""
BOX = ("x", "y", "width", "height")
LABEL_BOX = ("label_x", "label_y", "label_width", "label_height")
WHOLE_FRAME = "T0"
"""The label of the one tile of a video looked at whole, which `video.tiles` gives it too."""
FILL_STRIDE = 8
"""The step, in pixels each way, of the pixels whose mean color a blanked label takes."""
Box = tuple[int, int, int, int]
"""A rectangle `(x, y, width, height)` in pixels."""
Overlap = Literal["union", "smaller"]
TRACK = "track"
"""The column of the number of each box's track."""


class Placement(NamedTuple):
    """Where the tile named `tile` is during `[start_ns, end_ns)`."""

    tile: Any
    start_ns: int
    end_ns: int
    box: Box | None
    """In the video's pixels; None for the whole frame."""
    label: Box | None
    """The name label to blank, in the pixels of `box`; None for none."""


def box_columns(
    names: Sequence[str], units: Sequence[str], start: str | None, param: str = "box"
) -> tuple[str, list[int]]:
    """Return what the names of the box's columns start with, and their positions in `BOX`'s order.

    `param` is the param that `start` is of.

    Raises:
        UnsupportedInput: `names` has no such box, or several and `start` is None, or its `units` differ.
    """
    held = [n.removesuffix(BOX[0]) for n in names if n.endswith(BOX[0])]
    held = [s for s in held if all(s + side in names for side in BOX)]
    if start is None and len(held) != 1:
        choice = (
            f"name one with `{param}`: {held}" if held else f"a box is the columns {', '.join(BOX)}, as in `face_x`"
        )
        raise UnsupportedInput(f"the rows have the columns {list(names)}; {choice}")
    start = held[0] if start is None else start
    if start not in held:
        raise UnsupportedInput(
            f"the rows have no box whose columns start with {start!r}, only {held}: `{param}` names one"
        )
    columns = [names.index(start + side) for side in BOX]
    if len({units[c] for c in columns}) != 1:
        raise UnsupportedInput(f"the four columns of the box {start!r} are not of one unit")
    return start, columns


def with_box(boxes: numpy.ndarray) -> numpy.ndarray:
    """Return which rows of `boxes`, `(n, 4)`, are a box: four numbers, and an area."""
    held: numpy.ndarray = numpy.isfinite(boxes).all(axis=1) & (boxes[:, 2:] > 0).all(axis=1)
    return held


def shared_area(some: numpy.ndarray, others: numpy.ndarray) -> numpy.ndarray:
    """Return the area that each box `x, y, width, height` of `some` has in common with each of `others`."""
    low = numpy.maximum(some[:, None, :2], others[None, :, :2])
    high = numpy.minimum((some[:, :2] + some[:, 2:])[:, None], (others[:, :2] + others[:, 2:])[None])
    area: numpy.ndarray = (high - low).clip(0).prod(axis=2)
    return area


def overlaps(some: numpy.ndarray, others: numpy.ndarray, over: Overlap) -> numpy.ndarray:
    """Return the area each two boxes share, over the area of both together (`union`) or of the `smaller` one."""
    shared = shared_area(some, others)
    mine, theirs = some[:, 2:].prod(axis=1)[:, None], others[:, 2:].prod(axis=1)[None]
    whole: numpy.ndarray = mine + theirs - shared if over == "union" else numpy.minimum(mine, theirs)
    overlap: numpy.ndarray = shared / whole
    return overlap


def nearest(some: numpy.ndarray, others: numpy.ndarray) -> numpy.ndarray:
    """Return for each of `some` the position of the nearest of the ascending `others`, of two as near the earlier."""
    after = numpy.searchsorted(others, some).clip(0, len(others) - 1)
    before = (after - 1).clip(0)
    near: numpy.ndarray = numpy.where(
        numpy.abs(others[before] - some) <= numpy.abs(others[after] - some), before, after
    )
    return near


def rows_wire(  # noqa: PLR0913 - the columns of the rows, their clock and their time step
    labels: Sequence[Any],
    spans: numpy.ndarray | Sequence[tuple[int, int]],
    columns: Mapping[str, str],
    values: numpy.ndarray | Sequence[Sequence[float]],
    clock_id: str,
    step_ns: int,
) -> dict[str, Any]:
    """Return the `intervals@3.0` wire form of rows `labels` over `spans`, `values` in `columns` (name to unit)."""
    held = numpy.asarray(spans, dtype=numpy.int64).reshape(-1, 2)
    names = numpy.asarray(labels) if len(held) else numpy.zeros(0, dtype="<U1")
    starts, ends = held.T.tolist() if len(held) else ([], [])
    return wire_of(starts, ends, names, clock_id, step_ns, list(columns.items()), values)


def placements(tiles: Mapping[str, Any]) -> list[Placement]:
    """Return the rows of the `intervals@` wire form `tiles`, tile by tile as first given, each tile's in time order.

    A row's box is its `BOX` columns and its name label its `LABEL_BOX` columns. Rows without any column, and a row with
    a NaN in each of the four, are the whole frame. A row without a label's columns, with a NaN in each of them, or with
    a label of no area has none.

    Raises:
        UnsupportedInput: when the rows have columns but not the four of a box, some but not all of a label's, a box has
            no area or a negative corner, or two rows of one tile overlap in time.
    """
    names = list(tiles["value_names"])
    starts, ends = (numpy.asarray(tiles[k]).tolist() for k in ("start_ns", "end_ns"))
    labels = numpy.asarray(tiles["label"]).tolist()
    if names and not set(BOX) <= set(names):
        raise UnsupportedInput(
            f"the rows given as tiles have the columns {names}, and a tile's box is the columns {list(BOX)}, in pixels "
            "of the video. For the whole frame at the times of these rows, give rows without columns, as "
            '`signal.spans` with `op="union"` makes them'
        )
    boxes = _boxes(tiles, names, BOX)
    masks = _boxes(tiles, names, LABEL_BOX)
    found = [
        Placement(label, start, end, box, None if mask is None or not mask[2] * mask[3] else mask)
        for label, start, end, box, mask in zip(labels, starts, ends, boxes, masks, strict=True)
    ]
    for one in found:
        if one.box is not None and (min(one.box[:2]) < 0 or min(one.box[2:]) < 1):
            raise UnsupportedInput(
                f"a tile at {one.start_ns} ns has the box {list(one.box)}: a box is inside the frame"
            )
    given = {tile: position for position, tile in reversed(list(enumerate(labels)))}
    found.sort(key=lambda p: (given[p.tile], p.start_ns))
    until: dict[Any, int] = {}
    for one in found:
        if one.start_ns < until.get(one.tile, one.start_ns):
            raise UnsupportedInput(f"two rows of one tile overlap in time at {one.start_ns} ns")
        until[one.tile] = one.end_ns
    return found


def _boxes(tiles: Mapping[str, Any], names: Sequence[str], columns: Sequence[str]) -> list[Box | None]:
    count = len(tiles["start_ns"])
    given = [c for c in columns if c in names]
    if not given:
        return [None] * count
    values = numpy.asarray(tiles["values"], dtype=numpy.float64)
    missing = [c for c in columns if c not in names]
    picked = values[:, [names.index(c) for c in given]]
    blank = numpy.isnan(picked)
    if missing or (blank.any(axis=1) != blank.all(axis=1)).any():
        raise UnsupportedInput(f"a tile's box is the columns {list(columns)}, all given or none; {missing} are missing")
    return [
        None if empty else (round(x), round(y), round(w), round(h))
        for empty, (x, y, w, h) in zip(blank.any(axis=1), picked.tolist(), strict=True)
    ]


def check_inside(rows: Iterable[Placement], size: tuple[int, int]) -> None:
    """Refuse a box that ends past the right or lower edge of a video's frames of `size` (width, height).

    Raises:
        UnsupportedInput: naming the first such box and its time.
    """
    for one in rows:
        if one.box is not None and (one.box[0] + one.box[2] > size[0] or one.box[1] + one.box[3] > size[1]):
            raise UnsupportedInput(
                f"the box {list(one.box)} of a tile at {one.start_ns} ns is not inside the video's frames of "
                f"{size[0]} x {size[1]} pixels"
            )


def in_video(pairs: numpy.ndarray, shown: Sequence[float], region: Box) -> numpy.ndarray:
    """Return the points `pairs`, `(n, 2)`, of a picture of size `shown` (width, height) in the video's pixels.

    `region` is the part of the video's frame that the picture shows.
    """
    placed: numpy.ndarray = numpy.asarray(region[:2]) + lengths_in_video(pairs, shown, region)
    return placed


def lengths_in_video(pairs: numpy.ndarray, shown: Sequence[float], region: Box) -> numpy.ndarray:
    """Return the widths and heights `pairs`, `(n, 2)`, as `in_video` does points."""
    scaled: numpy.ndarray = pairs * (numpy.asarray(region[2:], dtype=numpy.float64) / shown)
    return scaled


def widest(rows: Iterable[Placement], frame_width: int) -> int:
    """Return the width in pixels of the widest box, a whole frame's being `frame_width`; at least 1."""
    return max((frame_width if p.box is None else p.box[2] for p in rows), default=1)


def crop(frame: numpy.ndarray, place: Placement, scale: float) -> numpy.ndarray:
    """Return a copy of the part of `frame`, read at `scale`, that `place` takes, its name label blanked.

    The label is filled with the mean color of every `FILL_STRIDE`th pixel of the tile each way.

    Raises:
        UnsupportedInput: when the box is less than a pixel at `scale`.
    """
    if place.box is None:
        return numpy.array(frame)
    x, y, w, h = (round(v * scale) for v in place.box)
    part = numpy.array(frame[y : y + h, x : x + w])
    if not part.size:
        raise UnsupportedInput(f"the box {list(place.box)} has no pixel in frames read at {scale:.3g} of their size")
    if place.label is not None:
        across, down, width, height = (round(v * scale) for v in place.label)
        mean = part[::FILL_STRIDE, ::FILL_STRIDE].mean(axis=(0, 1))
        part[down : down + height, across : across + width] = mean.astype(part.dtype)
    return part
