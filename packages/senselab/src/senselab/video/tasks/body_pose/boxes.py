"""The loop of the workers of `video.body_pose`: the frame of each box, and its rows with what was measured added.

Imports are numpy, `senselab_worker`, and the frame and tile readers, so a worker's env needs `av` besides.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault, UnsupportedInput
from senselab_worker.notes import validation

from senselab.item_faults import per_item
from senselab.multimodal.frame_notes import noted
from senselab.multimodal.frames import PyAvFrames, StubFrames, Timeline, fitted, rgb
from senselab.video.tile_rows import box_columns, with_box

BOXES = "senselab.video.tasks.body_pose.boxes"
"""This module, which the workers import."""
PIXEL = "px"
LONG_ROWS = "rows_of_several_frames"
"""The note's count of the boxes measured whose row holds more than one frame."""
LEFT_OUT = "frames_not_measured"
"""The note's count of the frames in those rows after the first, which was measured."""
NO_FRAME = "rows_without_a_frame"
"""The note's count of the boxes in whose row no frame starts."""
NOT_SQUARE = "boxes_in_pixels_not_square"
"""The note's count of the boxes measured in a video whose pixels are not as wide as high; it is read as stored."""


@dataclass(frozen=True)
class State:
    """A loaded backend: its model, and the frame reader."""

    model: Any  # noqa: ANN401 - the model of the backend
    frames: StubFrames | PyAvFrames


def crop_of(box: numpy.ndarray, scale: float, aspect: float) -> tuple[numpy.ndarray, float]:
    """Return the middle and the width of the crop for `box`, `(x, y, width, height)`.

    The crop is the smallest of width over height `aspect` that holds the box, made `scale` times larger.
    """
    x, y, width, height = box
    return numpy.array([x + width / 2, y + height / 2]), float(max(width, height * aspect) * scale)


def warped(  # noqa: PLR0913 - the picture, the part of it, and how it is read
    library: Any,  # noqa: ANN401 - the cv2 module
    pixels: numpy.ndarray,
    corners: numpy.ndarray,
    size: tuple[int, int],
    border: int,
) -> numpy.ndarray:
    """Return the part of the RGB `pixels` with the upper left, upper right and lower left `corners`, at `size`.

    `size` is a width and a height, and `border` what `library` fills the places past the edge with.
    """
    first, right, lower = corners
    placing = numpy.column_stack([(right - first) / size[0], (lower - first) / size[1], first])
    how = library.INTER_LINEAR | library.WARP_INVERSE_MAP
    part: numpy.ndarray = library.warpAffine(pixels, placing, size, flags=how, borderMode=border)
    return part


def _check_seen(boxes: numpy.ndarray, size: tuple[int, int]) -> None:
    """Refuse a box that no part of the video's frames, of `size` (width, height), is in.

    Raises:
        UnsupportedInput: naming the first such box.
    """
    out = (boxes[:, :2] >= size).any(axis=1) | (boxes[:, :2] + boxes[:, 2:] <= 0).any(axis=1)
    if out.any():
        raise UnsupportedInput(
            f"the box {boxes[out][0].tolist()} lies outside the video's frames of {size[0]} x {size[1]} pixels"
        )


def _read(
    frames: StubFrames | PyAvFrames,
    video: Mapping[str, Any],
    line: Timeline,
    rows: Mapping[int, list[int]],
    see_row: Callable[[int, numpy.ndarray], None],
) -> None:
    """Give `see_row` each of `rows`, which are under the index of their frame, with that frame's RGB pixels.

    Raises:
        ContentFault: the video ends before the last of them.
    """
    size, last, reached = frames.size(video), max(rows), -1

    def see(index: int, _: int, frame: Any, __: Fraction) -> bool:  # noqa: ANN401 - a frame reader's `See`
        nonlocal reached
        reached = index
        if index in rows:
            pixels = rgb(fitted(frame, size))
            for row in rows[index]:
                see_row(row, pixels)
        return index < last

    frames.visit(video, see, line)
    if reached < last:
        raise ContentFault(f"the video ends after {reached + 1} of the {line.times_ns.size} frames its index holds")


def posed(  # noqa: PLR0913 - the video and its reader, the boxes and their columns, and the model
    frames: StubFrames | PyAvFrames,
    video: Mapping[str, Any],
    rows: Mapping[str, Any],
    start: str | None,
    columns: Mapping[str, str],
    measure: Callable[[numpy.ndarray, numpy.ndarray], Sequence[float]],
) -> tuple[dict[str, Any], dict[str, int]]:
    """Return the wire form of `rows` with `columns`, a name and its unit each, added, and what was left out.

    `measure` gives the values of `columns` for the box `(x, y, width, height)` in the RGB frame. The frame of a row
    is the first that starts in it. A row without a box, or without a frame, has none of the values (NaN).

    Raises:
        ContentFault: the video ends before a frame its timeline holds.
        UnsupportedInput: as `box_columns`; the box is not in pixels, or lies outside the frames; or the rows have one
            of `columns` already.
    """
    names, units = list(rows["value_names"]), list(rows["value_units"])
    start, at = box_columns(names, units, start)
    if units[at[0]] != PIXEL:
        raise UnsupportedInput(f"the box {start!r} is in {units[at[0]]!r}, and a pose is read in pixels, {PIXEL!r}")
    if twice := [name for name in names if name in columns]:
        raise UnsupportedInput(f"the rows have the columns {twice} already: give the rows of a finder of people")
    values = numpy.asarray(rows["values"], dtype=numpy.float64).reshape(-1, len(names))
    boxes = values[:, at]
    line = frames.timeline(video)
    held = numpy.searchsorted(line.times_ns, [numpy.asarray(rows["start_ns"]), numpy.asarray(rows["end_ns"])])
    given, inside = with_box(boxes), held[1] - held[0]
    use = given & (inside > 0)
    _check_seen(boxes[use], frames.size(video))
    found = numpy.full((len(values), len(columns)), numpy.nan)
    of: dict[int, list[int]] = {}
    for row in numpy.flatnonzero(use).tolist():
        of.setdefault(int(held[0][row]), []).append(row)

    def see_row(row: int, pixels: numpy.ndarray) -> None:
        found[row] = measure(pixels, boxes[row])

    if of:
        _read(frames, video, line, of, see_row)
    counts = {
        LONG_ROWS: int((inside[use] > 1).sum()),
        LEFT_OUT: int((inside[use] - 1).sum()),
        NO_FRAME: int((given & (inside == 0)).sum()),
        NOT_SQUARE: 0 if frames.square(video) else int(use.sum()),
    }
    added = {
        "value_names": [*names, *columns],
        "value_units": [*units, *columns.values()],
        "values": numpy.column_stack([values, found]),
    }
    return {**rows, **added}, counts


def handled(  # noqa: PLR0913 - what a worker is given, and what is its own
    state: State,
    items: list[dict[str, Any]],
    params: dict[str, Any],
    backend: str,
    columns: Mapping[str, str],
    pose_in: Callable[[Any, numpy.ndarray, numpy.ndarray, Mapping[str, Any]], Sequence[float]],
) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"poses": <intervals@3.0 wire form>}}` per item with its note, or its typed fault.

    `pose_in` gives the values of `columns` from the model, the RGB frame, the box, and the settings.
    """
    settings = params["backend_params"]["settings"]
    notes: dict[str, dict[str, Any]] = {}

    def outputs(item: dict[str, Any]) -> dict[str, Any]:
        def measure(pixels: numpy.ndarray, box: numpy.ndarray) -> Sequence[float]:
            return pose_in(state.model, pixels, box, settings)

        video, boxes = item["inputs"]["video"], item["inputs"]["boxes"]
        wire, counts = posed(state.frames, video, boxes, params["box"], columns, measure)
        notes[item["id"]] = validation(backend, counts)
        return {"poses": wire}

    return noted(items, per_item(items, injected(params), outputs, ("poses",)), notes)
