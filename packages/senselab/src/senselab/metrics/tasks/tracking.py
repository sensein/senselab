"""`metrics.tracking`: whether a tracker keeps one number for one person, against labeled people."""

from collections import Counter
from collections.abc import Mapping
from typing import Any, Literal, NamedTuple

import numpy
from pydantic import Field
from senselab_core.kernel.declare import TaskParams, backend, task
from senselab_core.kernel.results import Intervals, Metric
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

from senselab.metrics.tasks import _worker
from senselab.metrics.tasks._boxes import (
    BOX_COUNTS,
    HYPOTHESIS_BOX,
    IGNORE,
    MIN_OVERLAP,
    OVERLAP,
    REFERENCE_BOX,
    SETTINGS_FILE,
    SKIPPED,
    TOLERANCE_S,
    TWO_SIDES,
    Skipped,
    check_seen,
    frames,
    inside,
    least_overlap,
    ratio,
    read_both,
    serve,
)
from senselab.metrics.tasks._detection import EMPTY_VALUE
from senselab.metrics.tasks._detection import SETTINGS_FILE as COUNTS_FILE
from senselab.video.tile_rows import Overlap, overlaps

WORKER_MODULE = "senselab.metrics.tasks.tracking"
load = _worker.load
NAME = "tracking"
PERSON, TRACK = "person", "track"
"""The column of the reference that says whose a box is, and that of the hypothesis that says of which track."""


class TrackingParams(TaskParams):
    """Params of `metrics.tracking`; `min_overlap` and `tolerance_s` have the packaged value when None."""

    measure: Literal["idf1", "swaps", "breaks", "without_track", "frames"] = Field(
        description="What to score: `idf1`, the share of the boxes that are right when each person has the one track "
        "that suits all best; `swaps`, how often a track goes over to another person, over the labeled boxes; "
        "`breaks`, how often a person gets a track that nobody had before, over the same; `without_track`, the share "
        "of the labeled boxes that got no track; or `frames`, the share of the labeled frames that the tracker saw.",
        examples=["idf1", "swaps"],
        json_schema_extra={"contract_probe": "idf1"},
    )
    reference_box: str | None = REFERENCE_BOX
    hypothesis_box: str | None = HYPOTHESIS_BOX
    overlap: Overlap = OVERLAP
    min_overlap: float | None = MIN_OVERLAP
    tolerance_s: float | None = TOLERANCE_S
    skipped: Skipped = SKIPPED


@task(
    name="metrics.tracking",
    version="1",
    data_sources=(SETTINGS_FILE, COUNTS_FILE),
    input_forms={
        "reference": "senselab.video.tasks.forms:numbered",
        "hypothesis": "senselab.video.tasks.forms:numbered",
    },
    other_counts=BOX_COUNTS,
    **TWO_SIDES,
)
class Tracking:
    """Score the tracks of a tool against labeled people: whether each keeps to one person, and a person to one track.

    Both sides are rows with the four columns of a box, a row for each box and frame, whose label is the tile. A
    labeled box has the number of its person in the column `person`. A box to score has that of its track in the
    column `track`, as `video.track` gives it, and a missing (NaN) one where the tracker gave none. The numbers of two
    tiles have nothing to do with each other. Frames are paired, and `skipped` is read, as in `metrics.box_detection`.

    In each frame each labeled box gets one box with a track at most, at `min_overlap` or more, so that they overlap
    the most in all. From these pairs, in the order of time: a swap is a track on another person than the last it was
    on. A break is a person on another track than their last, which was on nobody before. Two people who exchange their
    tracks are two swaps and no break. The switches of MOTChallenge are neither: they count each time a person's
    track is another than their last, new or not, and leave out a track that goes over to somebody who had none.

    `idf1` is that of MOTChallenge: each person has one track at most over the whole recording, so that the most boxes
    are right, which are those that overlap by `min_overlap` or more. It is twice those over the labeled boxes and the
    boxes with a track. When the tracker was given the labeled boxes themselves, set `min_overlap` near 1, or a track on
    somebody close by counts as right.

    A labeled box with a value above 0 in a column `ignore` is not counted, nor are boxes with a track that are of
    nobody else and have at least `min_overlap` of their own area in it.

    Each measure pools over recordings as counts. The result's record, under `senselab:validation`, counts the labeled
    frames (`labeled_frames`), those the tracker did not see (`labeled_frames_not_looked_at`) with the labeled boxes in
    them (`boxes_in_them`), its frames that have no label (`frames_without_a_label`), and its boxes that count nowhere
    (`boxes_ignored`).
    """

    inputs = {"reference": Intervals, "hypothesis": Intervals}
    outputs = {"metric": Metric}
    Params = TrackingParams


@backend(
    task="metrics.tracking",
    name="numpy-tracking",
    worker=WORKER_MODULE,
    data_sources=(SETTINGS_FILE, COUNTS_FILE),
    **_worker.HOST_BACKEND | {"requirements": ("numpy", "scipy")},
)
class NumpyTracking:
    """The overlaps in numpy, and scipy's assignment of boxes and tracks to people."""


class Counts(NamedTuple):
    """What was counted in one recording."""

    labeled: int
    """The labeled boxes in the frames the tracker saw."""
    tracked: int
    """The boxes with a track in those, without the ignored ones."""
    right: int
    """The boxes on their person when each has the one track that suits all best."""
    swaps: int
    breaks: int
    without: int
    """The labeled boxes in those frames that got no track."""
    seen: int
    """The labeled frames the tracker saw."""
    skipped: int
    """The labeled frames it did not see."""
    in_skipped: int
    """The labeled boxes in those."""
    unlabeled: int
    """The tracker's frames without a label."""
    ignored: int
    """The boxes with a track that count nowhere."""


def swaps_and_breaks(pairs: list[tuple[int, int]]) -> tuple[int, int]:
    """Return how often a track is on another person than its last, and how often a person gets a track that is new.

    `pairs` is a person and a track each, in the order of time.
    """
    last_person: dict[int, int] = {}
    last_track: dict[int, int] = {}
    swaps = breaks = 0
    for person, track in pairs:
        swaps += last_person.get(track, person) != person
        breaks += last_track.get(person, track) != track and track not in last_person
        last_person[track], last_track[person] = person, track
    return swaps, breaks


def _numbers(rows: Intervals, numbers: numpy.ndarray, use: numpy.ndarray, name: str) -> numpy.ndarray:
    """Return a number for each row of `use` that is the same where the tile and the number are, else -1.

    Raises:
        ContentFault: two of these rows of one frame have the same number.
    """
    _, tile = numpy.unique(rows.label, return_inverse=True)
    of = numpy.full(len(numbers), -1)
    _, of[use] = numpy.unique(numpy.column_stack([tile[use], numbers[use]]), axis=0, return_inverse=True)
    _, first, times = numpy.unique(
        numpy.column_stack([rows.start_ns[use], of[use]]), axis=0, return_index=True, return_counts=True
    )
    if (times > 1).any():
        row = numpy.flatnonzero(use)[first[times > 1][0]]
        raise ContentFault(
            f"{name} {numbers[row]:g} is on more than one box in the frame at {rows.start_ns[row] / NS_PER_S:g} s of "
            f"{str(rows.label[row])!r}, but nobody is in two places: give each its own number"
            + (f", and mark strangers without one with a value above 0 in {IGNORE!r}" if name == PERSON else "")
        )
    return of


def _most(shared: Counter[tuple[int, int]]) -> int:
    """Return the most boxes that are right with one track at most for each person, of those `shared` by each two."""
    from scipy.optimize import linear_sum_assignment  # noqa: PLC0415 - loads slowly

    if not shared:
        return 0
    pairs = numpy.array(list(shared))
    (_, person), (_, track) = (numpy.unique(side, return_inverse=True) for side in pairs.T)
    table = numpy.zeros((person.max() + 1, track.max() + 1), dtype=numpy.int64)
    table[person, track] = list(shared.values())
    return int(table[linear_sum_assignment(table, maximize=True)].sum())


def counts(inputs: Mapping[str, Any], params: TrackingParams) -> Counts:
    """Return what is right, exchanged, broken, and without a track in one recording.

    Raises:
        ContentFault: no frame is labeled, a labeled box has no person, or a person or track is twice in one frame.
        UnsupportedInput: the two sides cannot be compared, or have no person or no track.
    """
    from scipy.optimize import linear_sum_assignment  # noqa: PLC0415 - loads slowly

    ours, theirs = read_both(inputs["reference"], inputs["hypothesis"], params.reference_box, params.hypothesis_box)
    people, tracks = ours.column(PERSON, "the reference"), theirs.column(TRACK, "the hypothesis")
    ignore = numpy.zeros(len(ours.held), dtype=bool)
    if IGNORE in ours.rows.value_names:
        ignore = ours.held & (ours.column(IGNORE, IGNORE) > 0)
    real, given = ours.held & ~ignore, theirs.held & ~numpy.isnan(tracks)
    if numpy.isnan(people[real]).any():
        raise ContentFault(f"a labeled box has no value in {PERSON!r}, which says whose it is")
    whose, which = _numbers(ours.rows, people, real, PERSON), _numbers(theirs.rows, tracks, given, TRACK)
    both = frames(ours.rows, theirs.rows, params.tolerance_s)
    least = least_overlap(params.min_overlap)
    pairs: list[tuple[int, int]] = []
    shared: Counter[tuple[int, int]] = Counter()
    labeled = tracked = ignored = 0
    for some, others in both.paired:
        mine, found = some[real[some]], others[given[others]]
        overlap = overlaps(ours.places[mine], theirs.places[found], params.overlap)
        overlap[overlap < least] = 0
        person, track = linear_sum_assignment(overlap, maximize=True)
        same = overlap[person, track] > 0
        pairs += zip(whose[mine[person[same]]].tolist(), which[found[track[same]]].tolist(), strict=True)
        nobodys = numpy.ones(len(found), dtype=bool)
        nobodys[track[same]] = False
        nobodys &= inside(theirs.places[found], ours.places[some[ignore[some]]], least)
        near = numpy.argwhere((overlap > 0) & ~nobodys)
        shared.update(zip(whose[mine[near[:, 0]]].tolist(), which[found[near[:, 1]]].tolist(), strict=True))
        labeled, ignored = labeled + len(mine), ignored + int(nobodys.sum())
        tracked += len(found) - int(nobodys.sum())
    return Counts(
        labeled,
        tracked,
        _most(shared),
        *swaps_and_breaks(pairs),
        labeled - len(pairs),
        len(both.paired),
        len(both.skipped),
        sum(int(real[rows].sum()) for rows in both.skipped),
        both.unlabeled,
        ignored,
    )


def metric(held: Counts, params: TrackingParams) -> Metric:
    """Return `params.measure` of `held`.

    Raises:
        ContentFault: as `check_seen`.
    """
    name = f"{NAME}_{params.measure}"
    if params.measure == "frames":
        return ratio(name, held.seen, held.seen + held.skipped)
    missed = held.in_skipped * (params.skipped == "missed")
    check_seen(held.seen + held.skipped * (params.skipped == "missed"), held.skipped)
    labeled = held.labeled + missed
    if params.measure == "idf1":
        return ratio(name, 2 * held.right, labeled + held.tracked, EMPTY_VALUE)
    bad = {"swaps": held.swaps, "breaks": held.breaks, "without_track": held.without + missed}[params.measure]
    return ratio(name, bad, labeled, 1 - EMPTY_VALUE)


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:  # noqa: ARG001 - no model
    """Return one `metric@2.0` wire form per item, with its note, or its fault."""
    return serve(
        "metrics.tracking",
        items,
        params,
        TrackingParams,
        counts,
        metric,
        lambda held: {"boxes_in_them": held.in_skipped, "boxes_ignored": held.ignored},
    )
