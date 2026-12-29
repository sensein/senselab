"""What the metrics of a video's frames share: reading the columns of a side, and pairing the frames of the two."""

from collections.abc import Callable, Mapping
from importlib import resources
from typing import Any, Literal, NamedTuple, Protocol, TypeVar

import numpy
from pydantic import Field
from senselab_core.kernel.declare import InputsAgree, TaskParams
from senselab_core.kernel.results import Intervals, Metric
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import ContentFault, UnsupportedInput
from senselab_worker.notes import validation
from senselab_worker.units import NS_PER_S

from senselab.metrics.tasks import _worker
from senselab.video.tile_rows import box_columns, shared_area, with_box

SETTINGS_FILE = "metrics/data/boxes.yaml"
SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(SETTINGS_FILE), "boxes.yaml")
Overlap = Literal["union", "smaller"]
Skipped = Literal["left_out", "missed"]
IGNORE = "ignore"
"""The column of the reference that marks what is neither to be found nor false."""
REFERENCE_BOX: Any = Field(
    default=None,
    description="What the names of the box's columns in `reference` start with: `face_` for `face_x`, `face_y`, "
    "`face_width`, and `face_height`, an empty text for `x`, `y`, `width`, and `height`. None: the only box the "
    "rows have.",
    examples=["face_"],
)
HYPOTHESIS_BOX: Any = Field(
    default=None,
    description="The same for the box in `hypothesis`. None: the only box they have.",
    examples=["face_"],
)
OVERLAP: Any = Field(
    default="union",
    description="How much two boxes overlap: the area they share over the area they cover together (`union`), or "
    "over that of the `smaller` one, for tools that box more or less of a person than the labels do.",
)
MIN_OVERLAP: Any = Field(
    default=None,
    gt=0,
    le=1,
    description="The least overlap of a box with a labeled one for the two to be one. None: the packaged value.",
    examples=[0.5],
)
TOLERANCE_S: Any = Field(
    default=None,
    ge=0,
    allow_inf_nan=False,
    description="The most seconds between the start of a labeled frame and that of the tool's for them to be one. "
    "None: the packaged value.",
    examples=[0.005],
)
SKIPPED: Any = Field(
    default="left_out",
    description="What a labeled frame is that the tool did not look at, one where it has no row: `left_out` of the "
    "count, or what is labeled in it `missed`.",
)


def column(rows: Intervals, name: str, needed_by: str) -> numpy.ndarray:
    """Return the values of the column `name` of `rows`.

    Raises:
        UnsupportedInput: they have no such column; `needed_by` says what asks for it.
    """
    if name not in rows.value_names or rows.values is None:
        raise UnsupportedInput(
            f"{needed_by} reads the column {name!r}, and the rows have only {list(rows.value_names)}"
        )
    values: numpy.ndarray = rows.values[:, rows.value_names.index(name)]
    return values


TWO_SIDES: dict[str, Any] = {
    "kind": "transform",
    "constraints": (InputsAgree(ports=("reference", "hypothesis"), property="clock_id"),),
}
"""The declaration fields that the metrics of frames share."""


class Counted(Protocol):
    """What a metric of frames counts in one recording, of which every one says these."""

    @property
    def seen(self) -> int:
        """The labeled frames the tool looked at."""

    @property
    def skipped(self) -> int:
        """The labeled frames it did not look at."""

    @property
    def unlabeled(self) -> int:
        """The tool's frames without a label."""


C = TypeVar("C", bound=Counted)
P = TypeVar("P", bound=TaskParams)


ROUNDING = 1e-9  # invariant: an overlap that is the least asked for may read this much less


class Boxes(NamedTuple):
    """The boxes of one side, a row each, as `Intervals` holds them."""

    rows: Intervals
    places: numpy.ndarray
    """`x, y, width, height` of each row, NaN where there is no box."""
    held: numpy.ndarray
    """Which rows have a box."""
    start: str
    """What the names of the box's columns start with."""
    unit: str

    def column(self, name: str, needed_by: str) -> numpy.ndarray:
        """Return the values of the column `name`.

        Raises:
            UnsupportedInput: there is none; the message names `needed_by`.
        """
        return column(self.rows, name, needed_by)


class Frames(NamedTuple):
    """The frames of the two sides, each a tile at a time."""

    paired: list[tuple[numpy.ndarray, numpy.ndarray]]
    """For each labeled frame that the tool looked at, the rows of the reference and those of the hypothesis."""
    skipped: list[numpy.ndarray]
    """For each labeled frame that it did not look at, the rows of the reference."""
    unlabeled: int
    """How many frames of the hypothesis have no label."""


def read(rows: Intervals, start: str | None, param: str) -> Boxes:
    """Return the boxes of `rows` whose columns start with `start`, which is of `param`.

    Raises:
        UnsupportedInput: as `box_columns`.
    """
    start, columns = box_columns(rows.value_names, rows.value_units, start, param)
    values = numpy.zeros((0, len(rows.value_names))) if rows.values is None else rows.values
    places = values[:, columns].astype(numpy.float64)
    return Boxes(rows, places, with_box(places), start, rows.value_units[columns[0]])


def check_frames(reference: Intervals, hypothesis: Intervals) -> None:
    """Check that the reference has labeled frames, and that the two sides have a tile in common.

    Raises:
        ContentFault: the reference has no row, so no frame is labeled.
        UnsupportedInput: the two have no tile in common.
    """
    if not len(reference.start_ns):
        raise ContentFault(
            "the reference has no row: a labeled frame without anybody is a row with missing (NaN) values"
        )
    some, others = (sorted({str(tile) for tile in rows.label.tolist()}) for rows in (reference, hypothesis))
    if others and not set(some) & set(others):
        raise UnsupportedInput(f"the labels of the rows are tiles, and none of {some} is in {others}: name them alike")


def read_both(
    reference: Intervals, hypothesis: Intervals, reference_box: str | None, hypothesis_box: str | None
) -> tuple[Boxes, Boxes]:
    """Return the boxes of both sides.

    Raises:
        ContentFault: as `check_frames`.
        UnsupportedInput: as `read` and `check_frames`; the two are of different units.
    """
    check_frames(reference, hypothesis)
    ours, theirs = read(reference, reference_box, "reference_box"), read(hypothesis, hypothesis_box, "hypothesis_box")
    if ours.unit != theirs.unit:
        raise UnsupportedInput(f"the reference's box is in {ours.unit!r}, the hypothesis's in {theirs.unit!r}")
    return ours, theirs


def _of_tile(rows: Intervals, tile: object) -> tuple[numpy.ndarray, list[numpy.ndarray]]:
    """Return the starts of the frames of `tile` in order, and the rows of each."""
    mine = numpy.flatnonzero(rows.label == tile)
    mine = mine[numpy.argsort(rows.start_ns[mine], kind="stable")]
    starts, first = numpy.unique(rows.start_ns[mine], return_index=True)
    return starts, numpy.split(mine, first[1:]) if len(starts) else []


def _nearest(some: numpy.ndarray, others: numpy.ndarray) -> numpy.ndarray:
    """Return for each of `some` the position of the nearest of the ascending `others`, of two as near the earlier."""
    after = numpy.searchsorted(others, some).clip(0, len(others) - 1)
    before = (after - 1).clip(0)
    near: numpy.ndarray = numpy.where(
        numpy.abs(others[before] - some) <= numpy.abs(others[after] - some), before, after
    )
    return near


def frames(reference: Intervals, hypothesis: Intervals, tolerance_s: float | None) -> Frames:
    """Pair the frames of each tile that are each other's nearest and at most `tolerance_s` apart, start to start."""
    apart = round((SETTINGS["tolerance_s"] if tolerance_s is None else tolerance_s) * NS_PER_S)
    paired, skipped, unlabeled = [], [], 0
    for tile in dict.fromkeys([*reference.label.tolist(), *hypothesis.label.tolist()]):
        labeled, ours = _of_tile(reference, tile)
        seen, theirs = _of_tile(hypothesis, tile)
        near = numpy.full(len(labeled), -1)
        if len(labeled) and len(seen):
            near = _nearest(labeled, seen)
            same = _nearest(seen, labeled)[near] == numpy.arange(len(labeled))
            near[~(same & (numpy.abs(seen[near] - labeled) <= apart))] = -1
        paired += [(ours[i], theirs[j]) for i, j in enumerate(near.tolist()) if j >= 0]
        skipped += [ours[i] for i, j in enumerate(near.tolist()) if j < 0]
        unlabeled += len(seen) - int((near >= 0).sum())
    return Frames(paired, skipped, unlabeled)


def overlaps(some: numpy.ndarray, others: numpy.ndarray, over: Overlap) -> numpy.ndarray:
    """Return the area each two boxes share, over the area of both together (`union`) or of the `smaller` one."""
    shared = shared_area(some, others)
    mine, theirs = some[:, 2:].prod(axis=1)[:, None], others[:, 2:].prod(axis=1)[None]
    whole: numpy.ndarray = mine + theirs - shared if over == "union" else numpy.minimum(mine, theirs)
    overlap: numpy.ndarray = shared / whole
    return overlap


def inside(boxes: numpy.ndarray, areas: numpy.ndarray, least: float) -> numpy.ndarray:
    """Return which of `boxes` have at least the share `least` of their own area in one of `areas`."""
    share = shared_area(boxes, areas) / boxes[:, 2:].prod(axis=1)[:, None]
    inside: numpy.ndarray = (share >= least).any(axis=1)
    return inside


def check_seen(frames: int, skipped: int) -> None:
    """Check that a frame counts.

    Raises:
        ContentFault: the tool looked at none of the labeled frames, and they are left out.
    """
    if not frames:
        raise ContentFault(
            f"the tool looked at none of the {skipped} labeled frames: compare the times of both, or give `tolerance_s`"
        )


def ratio(name: str, numerator: float, denominator: int, empty_value: float | None = None) -> Metric:
    """Return `numerator` over `denominator`; with a denominator of 0 the value is `empty_value`."""
    return Metric(
        name=name,
        value=numerator / denominator if denominator else empty_value,
        unit="ratio",
        items=denominator,
        numerator=float(numerator),
        denominator=float(denominator),
        empty_value=empty_value,
    )


def serve(  # noqa: PLR0913 - the call, and the three steps of a metric
    task: str,
    items: list[dict[str, Any]],
    params: dict[str, Any],
    model: type[P],
    count: Callable[[Mapping[str, Any], P], C],
    metric: Callable[[C, P], Metric],
    left_out: Callable[[C], dict[str, int]],
) -> list[dict[str, Any]]:
    """Return one `metric@2.0` wire form per item, with a note of the frames and of what is `left_out`, or its fault."""
    made: list[C] = []

    def notes(inputs: Mapping[str, Any], given: P) -> list[dict[str, Any]]:
        held = count(inputs, given)
        made[:] = [held]
        said = {
            "labeled_frames": held.seen + held.skipped,
            "labeled_frames_not_looked_at": held.skipped,
            "frames_without_a_label": held.unlabeled,
        }
        return [validation(task, said | left_out(held))]

    return _worker.serve(None, items, params, model, lambda _, given: metric(made.pop(), given), notes)


def least_overlap(given: float | None) -> float:
    """Return the least overlap at which two boxes are one, `given` or else the packaged one, less the rounding."""
    return float(SETTINGS["min_overlap"] if given is None else given) - ROUNDING
