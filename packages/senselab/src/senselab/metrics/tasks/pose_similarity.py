"""`metrics.pose_similarity`: how alike the body points a tool gives are to labeled ones, person by person."""

from collections.abc import Mapping, Sequence
from importlib import resources
from typing import Annotated, Any, Literal, NamedTuple

import numpy
from pydantic import Field
from senselab_core.kernel.declare import InputsAgree, TaskParams, backend, task
from senselab_core.kernel.results import Intervals, Metric
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import ContentFault, UnsupportedInput
from senselab_worker.notes import validation

from senselab.metrics.tasks import _worker
from senselab.metrics.tasks._boxes import (
    IGNORE,
    SKIPPED,
    TOLERANCE_S,
    Skipped,
    check_frames,
    check_seen,
    column,
    frames,
    ratio,
    read,
)
from senselab.metrics.tasks._boxes import SETTINGS_FILE as FRAMES_FILE
from senselab.metrics.tasks._detection import EMPTY_VALUE
from senselab.metrics.tasks._detection import SETTINGS_FILE as COUNTS_FILE

WORKER_MODULE = "senselab.metrics.tasks.pose_similarity"
load = _worker.load
NAME = "pose_similarity"
SETTINGS_FILE = "metrics/data/poses.yaml"
SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(SETTINGS_FILE), "poses.yaml")
AREA = "area"
"""The column of the reference with the area of each person."""


class PoseSimilarityParams(TaskParams):
    """Params of `metrics.pose_similarity`. None is the packaged value where there is one."""

    measure: Literal["oks", "recall", "without_pose", "frames"] = Field(
        description="What to score: `oks`, the mean likeness of the people's poses, 0 for a person without one; "
        "`recall`, the share of the people whose pose is alike by `min_oks` or more; `without_pose`, the share of the "
        "people left without a pose; or `frames`, the share of the labeled frames that the tool looked at.",
        examples=["oks", "without_pose"],
        json_schema_extra={"contract_probe": "oks"},
    )
    spread: dict[str, Annotated[float, Field(gt=0, allow_inf_nan=False)]] | None = Field(
        default=None,
        min_length=1,
        description="The points to compare, and for each how far it may be off, as a share of the root of the person's "
        "area. None: COCO's 17 points and constants, of which those that `reference` has are compared.",
        examples=[{"left_wrist": 0.062, "right_wrist": 0.062}],
    )
    min_oks: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description="The least likeness that `recall` counts. None: the packaged value.",
        examples=[0.75],
    )
    min_oks_to_match: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="The least likeness at which a pose can be a person's at all. A person with no such pose has none, "
        "though the tool gives poses of others. Lower counts more bad poses as the person's, and takes more poses of "
        "others for them. None: the packaged value.",
        examples=[0.1],
    )
    box_share: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description="The share of a person's box in `reference` to take as their area. MMPose's `xtcocotools` takes "
        "0.53 for poses without an outline. None: the column `area`.",
        examples=[0.53],
    )
    reference_box: str | None = Field(
        default=None,
        description="What the names of that box's columns start with, an empty text for `x`, `y`, `width`, and "
        "`height`. None: the only box the rows have.",
        examples=[""],
    )
    only: str | None = Field(
        default=None,
        description="A column of `reference`, such as `child`: only the people where it is above 0 count. The others "
        "still take the poses that are theirs. None: all of them.",
        examples=["child"],
    )
    tolerance_s: float | None = TOLERANCE_S
    skipped: Skipped = SKIPPED


@task(
    name="metrics.pose_similarity",
    version="1",
    kind="transform",
    constraints=(InputsAgree(ports=("reference", "hypothesis"), property="clock_id"),),
    data_sources=(SETTINGS_FILE, FRAMES_FILE, COUNTS_FILE),
    input_forms={
        "reference": "senselab.video.tasks.forms:pointed",
        "hypothesis": "senselab.video.tasks.forms:pointed",
    },
)
class PoseSimilarity:
    """Score the body points of a tool against labeled ones, person by person, by COCO's object keypoint similarity.

    Both sides are rows with the columns `<point>_x` and `<point>_y` for each point, such as `left_wrist_x`: a row for
    each person and frame, whose label is the tile. A point without a label, or that the tool leaves out, is missing
    (NaN). A frame that was looked at and has nobody is a row without any point. A frame without a row was not looked
    at. `skipped` says whether such a labeled frame is left out or its people are without a pose.

    A point that is `d` from its label is alike by `exp(-d**2 / (8 * spread**2 * area))`, `area` being the person's. A
    pose is alike by the mean over the points labeled in that person, where one that the tool leaves out is 0. The
    tool's scores of points are not read.

    In each frame every person gets one pose at most, so that all are the most alike together, and none that is alike by
    less than `min_oks_to_match`, which is taken as somebody else's. COCO gives them out by the score of the pose, so
    where people are close its pairs can differ. A pose too many is not counted. Somebody without a labeled point is not
    scored. Nor is one with a value above 0 in a column `ignore`, who still takes a pose.

    Each measure pools over recordings as sums over people. The result's record, under `senselab:validation`, counts
    the labeled frames (`labeled_frames`), those the tool did not look at (`labeled_frames_not_looked_at`) with the
    people to be scored in them (`people_in_them`), the tool's frames that have no label (`frames_without_a_label`),
    the labeled rows with an area and no point (`people_without_a_labeled_point`), and, for each labeled point that no
    pose of the tool has, the people to be scored with it (such as `people_with_absent_nose`).
    """

    inputs = {"reference": Intervals, "hypothesis": Intervals}
    outputs = {"metric": Metric}
    Params = PoseSimilarityParams


@backend(
    task="metrics.pose_similarity",
    name="numpy-pose-similarity",
    worker=WORKER_MODULE,
    data_sources=(SETTINGS_FILE, FRAMES_FILE, COUNTS_FILE),
    **_worker.HOST_BACKEND | {"requirements": ("numpy", "scipy")},
)
class NumpyPoseSimilarity:
    """The likeness of each two poses in numpy, and scipy's assignment of the poses to people."""


class Likeness(NamedTuple):
    """The people of one recording and their poses."""

    people: numpy.ndarray
    """How alike the pose of each person who counts is, in the frames the tool looked at; NaN without a pose."""
    seen: int
    """The labeled frames the tool looked at."""
    skipped: int
    """The labeled frames it did not look at."""
    in_skipped: int
    """The people who count in those."""
    unlabeled: int
    """The tool's frames without a label."""
    pointless: int
    """The labeled rows with an area and no point."""
    absent: dict[str, int]
    """The people with each labeled point that no pose has."""


def _spread(reference: Intervals, hypothesis: Intervals, given: Mapping[str, float] | None) -> dict[str, float]:
    """Return the points to compare, each with its constant.

    Raises:
        UnsupportedInput: the reference has none of them or not all that were `given`, the hypothesis has none, or
            they are not all of one unit.
    """
    units = [dict(zip(rows.value_names, rows.value_units, strict=True)) for rows in (reference, hypothesis)]
    spread = SETTINGS["spread"] if given is None else given
    ours, theirs = ([p for p in spread if {f"{p}_x", f"{p}_y"} <= set(side)] for side in units)
    if not ours or (given is not None and len(ours) < len(given)):
        absent = [p for p in spread if p not in ours]
        raise UnsupportedInput(f"the reference has no columns `<point>_x` and `<point>_y` for the points {absent}")
    if not set(ours) & set(theirs):
        raise UnsupportedInput(f"the hypothesis has none of the points {ours}: name them alike")
    of = [
        {side[f"{p}_{axis}"] for p in ours if p in held for axis in "xy"} for side, held in zip(units, (ours, theirs))
    ]
    if len(of[0] | of[1]) > 1:
        raise UnsupportedInput(
            f"the points of the reference are in {sorted(of[0])}, the hypothesis's in {sorted(of[1])}"
        )
    return {p: float(spread[p]) for p in ours}


def _places(rows: Intervals, points: Sequence[str]) -> numpy.ndarray:
    """Return where each of `points` is in each row, `(rows, points, 2)`, NaN in both where either is missing."""
    places = numpy.full((len(rows.start_ns), len(points), 2), numpy.nan)
    for i, point in enumerate(points):
        if {f"{point}_x", f"{point}_y"} <= set(rows.value_names):
            places[:, i] = numpy.stack([column(rows, f"{point}_{axis}", point) for axis in "xy"], axis=1)
    places[~numpy.isfinite(places).all(axis=2)] = numpy.nan
    return places


def given_points(reference: Intervals, hypothesis: Intervals, params: PoseSimilarityParams) -> dict[str, bool]:
    """Return for each labeled point whether any pose of the tool has it; nothing where the tool gives no pose.

    Raises:
        UnsupportedInput: as `_spread`.
    """
    points = list(_spread(reference, hypothesis, params.spread))
    labeled, given = (numpy.isfinite(_places(rows, points)[:, :, 0]).any(axis=0) for rows in (reference, hypothesis))
    return {point: bool(given[i]) for i, point in enumerate(points) if labeled[i] and given.any()}


def _areas(reference: Intervals, unit: str, params: PoseSimilarityParams) -> numpy.ndarray:
    """Return the area of the person of each row, NaN where there is none.

    Raises:
        UnsupportedInput: there is no column for it and no `box_share`, it is not in the square of `unit`, or as `read`.
    """
    if params.box_share is not None:
        boxes = read(reference, params.reference_box, "reference_box")
        if boxes.unit != unit:
            raise UnsupportedInput(f"the points are in {unit!r} and the box in {boxes.unit!r}: give both in one unit")
        return numpy.where(boxes.held, boxes.places[:, 2:].prod(axis=1) * params.box_share, numpy.nan)
    if AREA not in reference.value_names:
        raise UnsupportedInput(
            f"the reference has no column {AREA!r}, the area of each person, by which distances are judged: give it, "
            "or `box_share` to take a share of the person's box"
        )
    square, held = "1" if unit == "1" else f"{unit}^2", reference.value_units[reference.value_names.index(AREA)]
    if held != square:
        raise UnsupportedInput(f"the points are in {unit!r} and {AREA!r} is in {held!r}: give it in {square!r}")
    areas = column(reference, AREA, AREA)
    return numpy.where(numpy.isfinite(areas) & (areas > 0), areas, numpy.nan)


def alike(ours: numpy.ndarray, theirs: numpy.ndarray, areas: numpy.ndarray, spread: numpy.ndarray) -> numpy.ndarray:
    """Return how alike each labeled pose of `ours`, `(n, points, 2)`, is to each of `theirs`, `(n, m)`."""
    apart = ((ours[:, None] - theirs[None]) ** 2).sum(axis=3)
    likeness = numpy.nan_to_num(numpy.exp(-apart / (8 * spread**2 * areas[:, None, None])))
    mean: numpy.ndarray = likeness.sum(axis=2) / numpy.isfinite(ours[:, :, 0]).sum(axis=1)[:, None]
    return mean


def likenesses(inputs: Mapping[str, Any], params: PoseSimilarityParams) -> Likeness:
    """Return how alike the poses of the people in one recording are.

    Raises:
        ContentFault: no frame is labeled, or a person with a labeled point has no area.
        UnsupportedInput: the two sides cannot be compared, or a column that a param names is not there.
    """
    from scipy.optimize import linear_sum_assignment  # noqa: PLC0415 - loads slowly

    reference, hypothesis = inputs["reference"], inputs["hypothesis"]
    check_frames(reference, hypothesis)
    spread = _spread(reference, hypothesis, params.spread)
    constants = numpy.array(list(spread.values()))
    ours, theirs = _places(reference, list(spread)), _places(hypothesis, list(spread))
    person, posed = (numpy.isfinite(places[:, :, 0]).any(axis=1) for places in (ours, theirs))
    unit = reference.value_units[reference.value_names.index(f"{next(iter(spread))}_x")]
    areas = _areas(reference, unit, params)
    if (person & numpy.isnan(areas)).any():
        raise ContentFault(f"{int((person & numpy.isnan(areas)).sum())} people with a labeled point have no area")
    counts = person.copy()
    if IGNORE in reference.value_names:
        counts &= ~(column(reference, IGNORE, IGNORE) > 0)
    if params.only is not None:
        counts &= column(reference, params.only, "`only`") > 0
    both = frames(reference, hypothesis, params.tolerance_s)
    least = SETTINGS["min_oks_to_match"] if params.min_oks_to_match is None else params.min_oks_to_match
    of = numpy.full(len(person), numpy.nan)
    for some, given in both.paired:
        people, poses = some[person[some]], given[posed[given]]
        if len(people) and len(poses):
            likeness = alike(ours[people], theirs[poses], areas[people], constants)
            likeness[likeness < least] = numpy.nan
            who, which = linear_sum_assignment(numpy.nan_to_num(likeness), maximize=True)
            of[people[who]] = likeness[who, which]
    looked = [rows for rows, _ in both.paired]
    seen = numpy.concatenate(looked) if looked else numpy.zeros(0, dtype=numpy.int64)
    with_point = numpy.isfinite(ours[counts, :, 0]).sum(axis=0).tolist()
    given_of = given_points(reference, hypothesis, params)
    absent = {p: n for p, n in zip(spread, with_point, strict=True) if n and not given_of.get(p, True)}
    return Likeness(
        of[seen[counts[seen]]],
        len(both.paired),
        len(both.skipped),
        sum(int(counts[rows].sum()) for rows in both.skipped),
        both.unlabeled,
        int((~person & numpy.isfinite(areas)).sum()),
        absent,
    )


def metric(held: Likeness, params: PoseSimilarityParams) -> Metric:
    """Return `params.measure` of `held`.

    Raises:
        ContentFault: as `check_seen`.
    """
    name = f"{NAME}_{params.measure}"
    if params.measure == "frames":
        return ratio(name, held.seen, held.seen + held.skipped)
    missed = params.skipped == "missed"
    check_seen(held.seen + held.skipped * missed, held.skipped)
    without = numpy.isnan(held.people)
    people = len(held.people) + held.in_skipped * missed
    if params.measure == "without_pose":
        return ratio(name, int(without.sum()) + held.in_skipped * missed, people, 1 - EMPTY_VALUE)
    least = SETTINGS["min_oks"] if params.min_oks is None else params.min_oks
    given = held.people[~without]
    total = float(given.sum()) if params.measure == "oks" else int((given >= least).sum())
    return ratio(name, total, people, EMPTY_VALUE)


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `metric@2.0` wire form per item, with the note of the frames and people left out, or its fault."""
    made: list[Likeness] = []

    def notes(inputs: Mapping[str, Any], given: PoseSimilarityParams) -> list[dict[str, Any]]:
        held = likenesses(inputs, given)
        made[:] = [held]
        said = {
            "labeled_frames": held.seen + held.skipped,
            "labeled_frames_not_looked_at": held.skipped,
            "people_in_them": held.in_skipped,
            "frames_without_a_label": held.unlabeled,
            "people_without_a_labeled_point": held.pointless,
            **{f"people_with_absent_{point}": n for point, n in held.absent.items()},
        }
        return [validation("metrics.pose_similarity", said)]

    return _worker.serve(state, items, params, PoseSimilarityParams, lambda _, given: metric(made.pop(), given), notes)
