"""What the metrics of boxes in a video share: reading the boxes of a side, and pairing the frames of the two."""

from importlib import resources
from typing import Any, Literal, NamedTuple

import numpy
from senselab_core.kernel.results import Intervals
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import ContentFault, UnsupportedInput
from senselab_worker.units import NS_PER_S

from senselab.video.tile_rows import box_columns, shared_area, with_box

SETTINGS_FILE = "metrics/data/boxes.yaml"
SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(SETTINGS_FILE), "boxes.yaml")
Overlap = Literal["union", "smaller"]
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
        if name not in self.rows.value_names or self.rows.values is None:
            raise UnsupportedInput(
                f"{needed_by} reads the column {name!r}, and the rows have only {list(self.rows.value_names)}"
            )
        values: numpy.ndarray = self.rows.values[:, self.rows.value_names.index(name)]
        return values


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


def read_both(
    reference: Intervals, hypothesis: Intervals, reference_box: str | None, hypothesis_box: str | None
) -> tuple[Boxes, Boxes]:
    """Return the boxes of both sides.

    Raises:
        ContentFault: the reference has no row, so no frame is labeled.
        UnsupportedInput: as `read`; the two are of different units, or of no tile in common.
    """
    if not len(reference.start_ns):
        raise ContentFault("the reference has no row: a labeled frame without a box is a row with a missing (NaN) box")
    ours, theirs = read(reference, reference_box, "reference_box"), read(hypothesis, hypothesis_box, "hypothesis_box")
    if ours.unit != theirs.unit:
        raise UnsupportedInput(f"the reference's box is in {ours.unit!r}, the hypothesis's in {theirs.unit!r}")
    some, others = (sorted({str(tile) for tile in rows.label.tolist()}) for rows in (reference, hypothesis))
    if others and not set(some) & set(others):
        raise UnsupportedInput(f"the labels of the rows are tiles, and none of {some} is in {others}: name them alike")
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


def least_overlap(given: float | None) -> float:
    """Return the least overlap at which two boxes are one, `given` or else the packaged one, less the rounding."""
    return float(SETTINGS["min_overlap"] if given is None else given) - ROUNDING
