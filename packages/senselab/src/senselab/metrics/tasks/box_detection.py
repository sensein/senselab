"""`metrics.box_detection`: the boxes a tool found in the labeled frames of a video, missed, and gave falsely."""

from collections.abc import Mapping
from typing import Any, Literal, NamedTuple

import numpy
from pydantic import Field
from senselab_core.kernel.declare import InputsAgree, TaskParams, backend, task
from senselab_core.kernel.results import Intervals, Metric
from senselab_worker.faults import ContentFault
from senselab_worker.notes import validation

from senselab.metrics.tasks import _worker
from senselab.metrics.tasks._boxes import SETTINGS_FILE, Boxes, Overlap, frames, least_overlap, overlaps, read_both
from senselab.metrics.tasks._detection import SETTINGS_FILE as COUNTS_FILE
from senselab.metrics.tasks._detection import prf_metric
from senselab.video.tile_rows import shared_area

WORKER_MODULE = "senselab.metrics.tasks.box_detection"
load = _worker.load
NAME = "box_detection"
IGNORE = "ignore"
"""The column of the reference that marks what is neither to be found nor false."""


class BoxDetectionParams(TaskParams):
    """Params of `metrics.box_detection`; `min_overlap` and `tolerance_s` have the packaged value when None."""

    measure: Literal["recall", "precision", "f1", "false_per_frame", "frames"] = Field(
        description="What to score: `recall`, the share of the labeled boxes that were found; `precision`, the share "
        "of the boxes given that are right; `f1`, both in one; `false_per_frame`, the false boxes over the frames "
        "counted, each tile of a picture being one; or `frames`, the share of the labeled frames that the tool looked "
        "at.",
        examples=["recall", "false_per_frame"],
        json_schema_extra={"contract_probe": "f1"},
    )
    reference_box: str | None = Field(
        default=None,
        description="What the names of the box's columns in `reference` start with: `face_` for `face_x`, `face_y`, "
        "`face_width`, and `face_height`, an empty text for `x`, `y`, `width`, and `height`. None: the only box the "
        "rows have.",
        examples=["face_"],
    )
    hypothesis_box: str | None = Field(
        default=None,
        description="The same for the box in `hypothesis`. None: the only box they have.",
        examples=["face_"],
    )
    overlap: Overlap = Field(
        default="union",
        description="How much two boxes overlap: the area they share over the area they cover together (`union`), or "
        "over that of the `smaller` one, for tools that box more or less of a person than the labels do.",
    )
    min_overlap: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description="The least overlap of a box with a labeled one for it to have found it. None: the packaged value.",
        examples=[0.5],
    )
    min_score: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="The lowest score of a box that counts, in the column `score` of the same start as the box's. "
        "None: every box the tool gave.",
        examples=[0.7],
    )
    only: str | None = Field(
        default=None,
        description="A column of `reference`, such as `child`: only the labeled boxes where it is above 0 are to be "
        "found. The others are neither missed nor, when found, false. None: all of them.",
        examples=["child"],
    )
    min_height: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="The least height of the labeled boxes that are to be found, in the unit of the box. A lower box "
        "of the tool that finds none is not false. None: any.",
        examples=[32.0],
    )
    max_height: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="The same for the height that a box is under. None: any.",
        examples=[64.0],
    )
    tolerance_s: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="The most seconds between the start of a labeled frame and that of the tool's for them to be one. "
        "None: the packaged value.",
        examples=[0.005],
    )
    skipped: Literal["left_out", "missed"] = Field(
        default="left_out",
        description="What a labeled frame is that the tool did not look at, one where it has no row: `left_out` of the "
        "count, or its boxes `missed`.",
    )


@task(
    name="metrics.box_detection",
    version="1",
    kind="transform",
    constraints=(InputsAgree(ports=("reference", "hypothesis"), property="clock_id"),),
    data_sources=(SETTINGS_FILE, COUNTS_FILE),
    input_forms={
        "reference": "senselab.video.tasks.forms:boxed",
        "hypothesis": "senselab.video.tasks.forms:boxed",
    },
)
class BoxDetection:
    """Score the boxes of a tool, such as faces or people, against labeled ones, frame by frame.

    Both sides are rows with the four columns of a box, as the video tools give them: a row for each box and frame,
    whose label is the tile. A frame that was looked at and has no box is a row with a missing (NaN) box. A frame
    without a row was not looked at. `skipped` says whether such a labeled frame is left out or its boxes are missed.
    The misses of a tool that writes no row where it finds nothing are so not counted: give it such rows, or set
    `skipped="missed"`. Frames that have no label count nowhere. The labeled frame and the tool's that are each other's
    nearest in time, within `tolerance_s`, are one.

    In each frame the tool's boxes go in the order of their `score`, the highest first, or as given without one. Each
    takes the labeled box that it overlaps most, by `min_overlap` or more, and that no other has taken. One that takes
    none is false, a second box on one face too. This is how COCO counts, at one overlap.

    A labeled box with a value above 0 in a column `ignore`, such as a crowd or a drawing, is not to be found. Any
    number of boxes that find nobody else, and have at least `min_overlap` of their own area in it, count nowhere.

    Each measure but `frames` pools over recordings as counts. Average precision does not, and is not given here. The
    result's record, under `senselab:validation`, counts the labeled frames (`labeled_frames`), those the tool did not
    look at (`labeled_frames_not_looked_at`) with the boxes to be found in them (`boxes_in_them`), the tool's frames
    that have no label (`frames_without_a_label`), and its boxes that count nowhere (`boxes_ignored`).
    """

    inputs = {"reference": Intervals, "hypothesis": Intervals}
    outputs = {"metric": Metric}
    Params = BoxDetectionParams


@backend(
    task="metrics.box_detection",
    name="numpy-box-detection",
    worker=WORKER_MODULE,
    data_sources=(SETTINGS_FILE, COUNTS_FILE),
    **_worker.HOST_BACKEND,
)
class NumpyBoxDetection:
    """Greedy one-to-one matching by score and overlap, in numpy."""


class Counts(NamedTuple):
    """What was counted in one recording."""

    labeled: int
    """The boxes to be found, in the frames that count."""
    found: int
    false: int
    ignored: int
    """The boxes given that count nowhere."""
    frames: int
    """The frames that count."""
    seen: int
    """The labeled frames the tool looked at."""
    skipped: int
    """The labeled frames it did not look at."""
    in_skipped: int
    """The boxes to be found in those."""
    unlabeled: int
    """The tool's frames without a label."""


def taken(overlap: numpy.ndarray, wanted: numpy.ndarray, least: float) -> numpy.ndarray:
    """Return for each row of `overlap`, `(given, labeled)` and best first, the labeled box it takes, -1 for none.

    It takes the free one it overlaps most, `least` or more, of those `wanted`, else of the others.
    """
    takes, free = numpy.full(len(overlap), -1), numpy.ones(overlap.shape[1], dtype=bool)
    for i in numpy.flatnonzero((overlap >= least).any(axis=1)).tolist():
        for which in (wanted & free, ~wanted & free):
            fits = numpy.where(which, overlap[i], 0)
            if fits.max() >= least:
                takes[i] = fits.argmax()
                free[takes[i]] = False
                break
    return takes


def _wanted(ours: Boxes, params: BoxDetectionParams) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return which labeled boxes are to be found, and which are to be ignored with what lies in them."""
    ignore = numpy.zeros(len(ours.held), dtype=bool)
    if IGNORE in ours.rows.value_names:
        ignore = ours.held & (ours.column(IGNORE, IGNORE) > 0)
    wanted = ours.held & ~ignore & _in_range(ours.places, params)
    if params.only is not None:
        wanted = wanted & (ours.column(params.only, "`only`") > 0)
    return wanted, ignore


def _in_range(places: numpy.ndarray, params: BoxDetectionParams) -> numpy.ndarray:
    """Return which boxes have a height from `min_height` up to under `max_height`."""
    low = 0.0 if params.min_height is None else params.min_height
    high = numpy.inf if params.max_height is None else params.max_height
    within: numpy.ndarray = (places[:, 3] >= low) & (places[:, 3] < high)
    return within


def _given(theirs: Boxes, params: BoxDetectionParams) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return which rows of the tool are a box that counts, and the rank of each row, the best first.

    Raises:
        ContentFault: a box has no score, and others have.
        UnsupportedInput: `min_score` is given and there is no score.
    """
    name = f"{theirs.start}score"
    if name not in theirs.rows.value_names and params.min_score is None:
        return theirs.held, numpy.arange(len(theirs.held))
    scores = theirs.column(name, "`min_score`")
    if numpy.isnan(scores[theirs.held]).any():
        raise ContentFault(f"a box of the hypothesis has no value in {name!r}, the score it is ranked by")
    rank = numpy.empty(len(scores), dtype=numpy.int64)
    rank[numpy.argsort(-scores, kind="stable")] = numpy.arange(len(scores))
    return theirs.held if params.min_score is None else theirs.held & (scores >= params.min_score), rank


def counts(inputs: Mapping[str, Any], params: BoxDetectionParams) -> Counts:
    """Return what is found, missed, and false in one recording.

    Raises:
        ContentFault: no frame is labeled, or a box has no score and others have.
        UnsupportedInput: the two sides cannot be compared, or a column that a param names is not there.
    """
    ours, theirs = read_both(inputs["reference"], inputs["hypothesis"], params.reference_box, params.hypothesis_box)
    wanted, ignore = _wanted(ours, params)
    given, rank = _given(theirs, params)
    both = frames(ours.rows, theirs.rows, params.tolerance_s)
    least = least_overlap(params.min_overlap)
    labeled = found = false = ignored = 0
    for some, all_given in both.paired:
        labeled += int(wanted[some].sum())
        others = all_given[given[all_given]]
        if not len(others):
            continue
        others, real = others[numpy.argsort(rank[others])], some[ours.held[some] & ~ignore[some]]
        takes = taken(overlaps(theirs.places[others], ours.places[real], params.overlap), wanted[real], least)
        right = numpy.append(wanted[real], False)[takes]
        apart = (takes >= 0) & ~right
        apart |= (takes < 0) & ~_in_range(theirs.places[others], params)
        apart |= (takes < 0) & _inside(theirs.places[others], ours.places[some[ignore[some]]], least)
        found, ignored = found + int(right.sum()), ignored + int(apart.sum())
        false += len(others) - int(right.sum()) - int(apart.sum())
    in_skipped = sum(int(wanted[rows].sum()) for rows in both.skipped)
    missed = params.skipped == "missed"
    seen, skipped = len(both.paired), len(both.skipped)
    return Counts(
        labeled + in_skipped * missed,
        found,
        false,
        ignored,
        seen + skipped * missed,
        seen,
        skipped,
        in_skipped,
        both.unlabeled,
    )


def _inside(boxes: numpy.ndarray, areas: numpy.ndarray, least: float) -> numpy.ndarray:
    """Return which of `boxes` have at least the share `least` of their own area in one of `areas`."""
    share = shared_area(boxes, areas) / boxes[:, 2:].prod(axis=1)[:, None]
    inside: numpy.ndarray = (share >= least).any(axis=1)
    return inside


def metric(held: Counts, params: BoxDetectionParams) -> Metric:
    """Return `params.measure` of `held`.

    Raises:
        ContentFault: the tool looked at none of the labeled frames, and they are left out.
    """
    if params.measure == "frames":
        return _ratio("frames", held.seen, held.seen + held.skipped)
    if not held.frames:
        raise ContentFault(
            f"the tool looked at none of the {held.skipped} labeled frames: compare the times of both, or give "
            "`tolerance_s`"
        )
    if params.measure == "false_per_frame":
        return _ratio("false_per_frame", held.false, held.frames)
    return prf_metric(NAME, params.measure, held.found, held.labeled, held.found + held.false)


def _ratio(measure: str, numerator: int, denominator: int) -> Metric:
    return Metric(
        name=f"{NAME}_{measure}",
        value=numerator / denominator,
        unit="ratio",
        items=denominator,
        numerator=float(numerator),
        denominator=float(denominator),
    )


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `metric@2.0` wire form per item, with the note of the frames and boxes left out, or its fault."""
    made: list[Counts] = []

    def notes(inputs: Mapping[str, Any], given: BoxDetectionParams) -> list[dict[str, Any]]:
        held = counts(inputs, given)
        made[:] = [held]
        said = {
            "labeled_frames": held.seen + held.skipped,
            "labeled_frames_not_looked_at": held.skipped,
            "boxes_in_them": held.in_skipped,
            "frames_without_a_label": held.unlabeled,
            "boxes_ignored": held.ignored,
        }
        return [validation("metrics.box_detection", said)]

    return _worker.serve(state, items, params, BoxDetectionParams, lambda _, given: metric(made.pop(), given), notes)
