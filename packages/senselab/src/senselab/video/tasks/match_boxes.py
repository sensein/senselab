"""`video.match_boxes`: which followed box each row of measures belongs to, from places and times alone.

The backend `numpy` and its worker (`load`, `handle`) are this module. It runs no model.
"""

from collections.abc import Mapping
from importlib import resources
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.declare import InputsAgree, TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import UnsupportedInput
from senselab_worker.notes import validation
from senselab_worker.units import NS_PER_S

from senselab.signal.tasks import series
from senselab.video.tile_rows import TRACK, Overlap, box_columns, nearest, overlaps, with_box

WORKER_MODULE = "senselab.video.tasks.match_boxes"
ADDED = (TRACK, "track_overlap", "track_next_overlap")
"""The columns added to the rows, each without a unit."""
NO_FRAME = "rows_without_a_frame_near"
NO_FIT = "rows_that_fit_no_box"
UNCLEAR = "rows_that_fit_two_alike"
NO_TRACK = "rows_of_a_box_without_a_track"
"""The counts in the result's note: why rows with a box have no track."""
_SETTINGS_FILE = "video/data/match_boxes.yaml"
SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(_SETTINGS_FILE), "match_boxes.yaml")
"""The packaged settings, and the tag of their file under `format`."""
ROUNDING = 1e-9  # invariant: a difference of two shares that is the margin may read this much less


class MatchBoxesParams(TaskParams):
    """Params of `video.match_boxes`; `tolerance_s`, `min_overlap`, and `margin` have the packaged value when None."""

    rows_box: str | None = Field(
        default=None,
        description="What the names of the box's columns in `rows` start with: `face_` for `face_x`, `face_y`, "
        "`face_width`, and `face_height`, an empty text for `x`, `y`, `width`, and `height`. None: the only box the "
        "rows have.",
        examples=["face_"],
    )
    boxes_box: str | None = Field(
        default=None, description="The same for the box in `boxes`. None: the only box they have.", examples=["face_"]
    )
    overlap: Overlap = Field(
        default="union",
        description="What two boxes share is measured against the area that both cover together (`union`), for two "
        "boxes of faces or two of whole people, or against the `smaller` one, for a face in the box of a whole person. "
        "By the `smaller`, a face within a larger one, whose own box was missed, gets the track of the larger.",
    )
    tolerance_s: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="The most seconds between the frame of a row and the nearest frame of `boxes`, from start to "
        "start. Longer gives more rows a track where the two were read at different rates, and more often the wrong "
        "one of people who move. None: the packaged value.",
        examples=[0.1],
    )
    min_overlap: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description="The least overlap of a row's box with the one whose track it gets. None: the packaged value for "
        "`overlap`.",
        examples=[0.5],
    )
    margin: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="How much larger that overlap must be than the next best one of the same row, and of the same box. "
        "A row where it is less has no track. 0 takes the best, and none only where two are equal. None: the packaged "
        "value.",
        examples=[0.25],
    )


@task(
    name="video.match_boxes",
    version="1",
    kind="transform",
    constraints=(InputsAgree(ports=("rows", "boxes"), property="clock_id"),),
    data_sources=(_SETTINGS_FILE,),
    input_forms={"rows": "senselab.video.tasks.forms:boxed", "boxes": "senselab.video.tasks.forms:numbered"},
    other_counts={
        NO_FRAME: "rows without a track, since `boxes` has no frame near enough in time",
        NO_FIT: "rows without a track, since they overlap no box enough",
        UNCLEAR: "rows without a track, since they fit two boxes alike",
        NO_TRACK: "rows without a track, since their box has none",
    },
)
class MatchBoxes:
    """Give each row of measures the track of the box it belongs to, by their places at the same time.

    `rows` are measures with a box, such as those of `video.facial_affect`, `video.face_landmarks`, `video.gaze`, or
    `video.face_embeddings`, and `boxes` the output of that name of `video.track`. The output has the same rows in the
    same order with three columns more, so embeddings paired with them still match. `signal.summarize` with
    `over_column="track"` then gives the measures of each person.

    A row is compared with the boxes of the nearest frame of its tile, no further off than `tolerance_s`, and never
    with those of another tile. `track_overlap` is how much it overlaps the box that it overlaps most, as `overlap`
    says. `track_next_overlap` is the largest overlap of any other match of this row or of that box. `track` is the
    box's number where `track_overlap` is at least `min_overlap` and larger than `track_next_overlap` by `margin`; each
    box then goes to one row of a frame at most.

    Where nothing fits or two fit alike, such as the face of a child on a lap in the boxes of two bodies, `track` is
    missing (NaN), and nothing is chosen. A row without a box, or without a frame of `boxes` near, has none of the
    three. The result's record, under `senselab:validation`, counts the rows with a box and no track by reason:
    `rows_without_a_frame_near`, `rows_that_fit_no_box`, `rows_that_fit_two_alike`, and
    `rows_of_a_box_without_a_track`.
    """

    inputs = {"rows": Intervals, "boxes": Intervals}
    outputs = {"rows": Intervals}
    Params = MatchBoxesParams


@series.host_backend(
    "video.match_boxes", WORKER_MODULE, requirements=("numpy", "pyyaml"), data_sources=(_SETTINGS_FILE,)
)
class Numpy:
    """The one box that fits by a margin."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def best(share: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Return for each row of `share`, `(rows, boxes)`, its best box, their share, and the next best of either."""
    each = numpy.arange(len(share))
    box = share.argmax(axis=1)
    top = share[each, box]
    beside, below = share.copy(), share[:, box]
    beside[each, box] = 0
    below[each, each] = 0
    return box, top, numpy.maximum(beside.max(axis=1), below.max(axis=0))


def _read(rows: Intervals, start: str | None, param: str) -> tuple[numpy.ndarray, numpy.ndarray, str]:
    """Return the box of every row, which of them have one, and its unit."""
    columns = box_columns(rows.value_names, rows.value_units, start, param)[1]
    assert rows.values is not None
    boxes = rows.values[:, columns].astype(numpy.float64)
    return boxes, with_box(boxes), rows.value_units[columns[0]]


def _check(rows: Intervals, boxes: Intervals) -> None:
    """Refuse rows that have a track, boxes that have none, and two that share no tile.

    Raises:
        UnsupportedInput: naming the columns or the tiles.
    """
    if there := [name for name in ADDED if name in rows.value_names]:
        raise UnsupportedInput(f"the rows have the columns {there} already: give the rows of the measuring tool")
    if TRACK not in boxes.value_names:
        raise UnsupportedInput(f"`boxes` have no column {TRACK!r}: give the output `boxes` of video.track")
    some, others = (sorted({str(one) for one in given.label.tolist()}) for given in (rows, boxes))
    if some and others and not set(some) & set(others):
        raise UnsupportedInput(f"no tile of `rows` is in `boxes`: {some} and {others}")


def _of_frame(
    places: numpy.ndarray, boxes: numpy.ndarray, numbers: numpy.ndarray, overlap: Overlap, settings: Mapping[str, float]
) -> tuple[numpy.ndarray, dict[str, int]]:
    """Return the values of `ADDED` for the rows at `places`, against the `boxes` of one frame, and why some fail.

    `numbers` are the tracks of the boxes.
    """
    if not len(boxes):
        return numpy.tile([numpy.nan, 0, 0], (len(places), 1)), {NO_FIT: len(places)}
    box, top, following = best(overlaps(places, boxes, overlap))
    fits = top >= settings["min_overlap"]
    clear = (top > following) & (top - following >= settings["margin"] - ROUNDING)
    number = numpy.where(fits & clear, numbers[box], numpy.nan)
    why = {NO_FIT: ~fits, UNCLEAR: fits & ~clear, NO_TRACK: fits & clear & numpy.isnan(number)}
    return numpy.column_stack([number, top, following]), {name: int(which.sum()) for name, which in why.items()}


def with_tracks(rows: Intervals, boxes: Intervals, params: MatchBoxesParams) -> tuple[Intervals, dict[str, int]]:
    """Return `rows` with the columns `ADDED`, and how many rows with a box have no track, by reason.

    Raises:
        UnsupportedInput: as `_check` and `box_columns`, or the two boxes are of different units.
    """
    _check(rows, boxes)
    places, held, unit = _read(rows, params.rows_box, "rows_box")
    at, use, its = _read(boxes, params.boxes_box, "boxes_box")
    if unit != its:
        raise UnsupportedInput(f"the box in `rows` is in {unit!r} and the one in `boxes` in {its!r}: give one unit")
    given = params.model_dump(exclude={"rows_box", "boxes_box", "overlap"}, exclude_none=True)
    settings = SETTINGS | {"min_overlap": SETTINGS["min_overlap"][params.overlap]} | given
    assert boxes.values is not None and rows.values is not None
    numbers = boxes.values[:, boxes.value_names.index(TRACK)]
    added = numpy.full((len(places), len(ADDED)), numpy.nan)
    counts = dict.fromkeys((NO_FRAME, NO_FIT, UNCLEAR, NO_TRACK), 0)
    for tile in dict.fromkeys(rows.label.tolist()):
        mine, near = numpy.flatnonzero(held & (rows.label == tile)), boxes.label == tile
        theirs = numpy.flatnonzero(near & use)
        theirs = theirs[numpy.argsort(boxes.start_ns[theirs], kind="stable")]
        frames = _frames(rows.start_ns[mine], numpy.unique(boxes.start_ns[near]), settings["tolerance_s"])
        counts[NO_FRAME] += int((frames < 0).sum())
        mine, frames = mine[frames >= 0], frames[frames >= 0]
        order = mine[numpy.argsort(rows.start_ns[mine], kind="stable")]
        frames = numpy.sort(frames)
        for one in numpy.split(numpy.arange(len(order)), numpy.flatnonzero(numpy.diff(rows.start_ns[order])) + 1):
            if len(one):
                low, high = numpy.searchsorted(boxes.start_ns[theirs], [frames[one[0]], frames[one[0]] + 1])
                found = theirs[low:high]
                added[order[one]], why = _of_frame(
                    places[order[one]], at[found], numbers[found], params.overlap, settings
                )
                counts = {name: count + why.get(name, 0) for name, count in counts.items()}
    with_track = rows.model_copy(
        update={
            "value_names": (*rows.value_names, *ADDED),
            "value_units": (*rows.value_units, *("1",) * len(ADDED)),
            "values": numpy.column_stack([rows.values, added]),
        }
    )
    return with_track, counts


def _frames(starts: numpy.ndarray, frames: numpy.ndarray, tolerance_s: float) -> numpy.ndarray:
    """Return the start of the nearest of the ascending `frames` to each of `starts`, -1 for none in `tolerance_s`."""
    if not len(frames):
        return numpy.full(len(starts), -1, dtype=numpy.int64)
    found: numpy.ndarray = frames[nearest(starts, frames)]
    return numpy.where(numpy.abs(found - starts) <= round(tolerance_s * NS_PER_S), found, -1)


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"rows": ...}}` per item with its note, or its error."""
    made: list[Intervals] = []

    def notes(inputs: Mapping[str, Any], given: MatchBoxesParams) -> list[dict[str, Any]]:
        found, counts = with_tracks(series.series_of(inputs["rows"]), series.series_of(inputs["boxes"]), given)
        made[:] = [found]
        return [validation("video.match_boxes", counts)]

    return series.run_items(items, params, MatchBoxesParams, lambda _inputs, _given: {"rows": made.pop()}, notes)
