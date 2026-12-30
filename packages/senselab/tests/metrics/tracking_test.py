"""`metrics.tracking`: known answers by hand, boxes without a track or a label, frames, tiles, and refusals."""

from typing import Any

import numpy
import pytest
from hypothesis import given
from hypothesis import strategies as st
from senselab.metrics.tasks import tracking
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals, Metric
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault, UnsupportedInput

NAN = float("nan")
FRAME = 40_000_000
Row = tuple[int, float, float]
"""The number of the frame, where the box is, and who or which track it is."""


def boxes(name: str, *rows: Row, tile: str = "frame", **extra: list[float]) -> Intervals:
    """Return a box of 10 by 10 for each of `rows`, with the last of each in the column `name`."""
    start = numpy.array([frame * FRAME for frame, _, _ in rows], dtype=numpy.int64)
    names = ("x", "y", "width", "height", name, *extra)
    values = [[x, 0, 10, 10, who, *(extra[k][i] for k in extra)] for i, (_, x, who) in enumerate(rows)]
    return Intervals(
        start_ns=start,
        end_ns=start + FRAME,
        label=numpy.array([tile] * len(rows), dtype=str),
        clock_id="recording",
        time_step_ns=1,
        value_names=names,
        value_units=("px",) * 4 + ("1",) * (1 + len(extra)),
        values=numpy.array(values, dtype=float).reshape(-1, len(names)),
    )


def people(*rows: Row, **extra: Any) -> Intervals:  # noqa: ANN401
    """Return the labeled boxes `rows`."""
    return boxes("person", *rows, **extra)


def tracks(*rows: Row, **extra: Any) -> Intervals:  # noqa: ANN401
    """Return the boxes `rows` of a tracker."""
    return boxes("track", *rows, **extra)


def run(reference: Intervals, hypothesis: Intervals, **params: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return the result of the one item."""
    items = [{"id": "a", "inputs": {"reference": reference, "hypothesis": hypothesis}}]
    [result] = tracking.handle(tracking.load({}), items, params)
    return result


def parts(reference: Intervals, hypothesis: Intervals, measure: str, **params: Any) -> tuple[Any, Any]:  # noqa: ANN401
    """Return the numerator and the denominator of `measure`."""
    result = run(reference, hypothesis, measure=measure, **params)
    assert "outputs" in result, result
    metric = from_wire_form(result["outputs"]["metric"])
    assert isinstance(metric, Metric)
    return metric.numerator, metric.denominator


PARAMS = tracking.TrackingParams(measure="swaps")
TWO = [(k, x, who) for k in range(4) for x, who in ((0.0, 1.0), (100.0, 2.0))]
"""Two people in four frames, who stay where they are."""


@pytest.mark.logic
def test_one_track_for_each_person_is_right() -> None:
    """No swap, no break, no box without a track, and every box right."""
    found = tracks(*((k, x, who + 6) for k, x, who in TWO))
    assert parts(people(*TWO), found, "idf1") == (16, 16)
    assert [parts(people(*TWO), found, m) for m in ("swaps", "breaks", "without_track")] == [(0, 8)] * 3


@pytest.mark.logic
def test_the_same_boxes_have_their_tracks_at_an_overlap_of_1() -> None:
    """The areas of equal boxes are equal but for rounding."""
    places = [(k, k / 3, 1.0) for k in range(60)]
    assert parts(people(*places), tracks(*places), "without_track", min_overlap=1.0) == (0, 60)


@pytest.mark.logic
def test_two_people_exchanged_are_two_swaps() -> None:
    """Each track goes over to the other person, neither person gets a new one, and half the boxes are right."""
    found = tracks(*((k, x, who if k < 2 else 3 - who) for k, x, who in TWO))
    assert parts(people(*TWO), found, "swaps") == (2, 8)
    assert parts(people(*TWO), found, "breaks") == (0, 8)
    assert parts(people(*TWO), found, "idf1") == (8, 16)


@pytest.mark.logic
def test_a_new_track_is_a_break() -> None:
    """The first person has another track from the third frame on, which nobody had; one never found again has none."""
    found = tracks(*((k, x, 9 if who == 1 and k > 1 else who) for k, x, who in TWO))
    assert parts(people(*TWO), found, "breaks") == (1, 8)
    assert parts(people(*TWO), found, "swaps") == (0, 8)
    assert parts(people(*TWO), found, "idf1") == (12, 16)


@pytest.mark.logic
def test_a_box_without_a_track_and_one_that_is_missing_have_none() -> None:
    """The tracker left one box without a number and did not give another."""
    found = tracks(*((k, x, NAN if (k, who) == (1, 1) else who) for k, x, who in TWO if (k, who) != (2, 2)))
    assert parts(people(*TWO), found, "without_track") == (2, 8)
    assert parts(people(*TWO), found, "idf1") == (12, 14)


@pytest.mark.logic
def test_a_track_far_off_or_beside_does_not_hide_a_person_without_one() -> None:
    """The tracker lost the one person, and follows somebody without a label: far away, or overlapping by too little."""
    for x in (3000.0, 6.0):
        found = tracks((0, x, 1.0))
        assert parts(people((0, 0.0, 1.0)), found, "without_track") == (1, 1)
        assert parts(people((0, 0.0, 1.0)), found, "idf1") == (0, 2)


@pytest.mark.logic
def test_a_track_of_nobody_counts_against_idf1_unless_it_is_to_be_ignored() -> None:
    """A box where the labels say nothing is wrong; one on a person to ignore counts nowhere."""
    found = tracks(*TWO, (0, 300.0, 8.0))
    assert parts(people(*TWO), found, "idf1") == (16, 17)
    marked = people(*TWO, (0, 300.0, 3.0), ignore=[0.0] * 8 + [1.0])
    assert parts(marked, found, "idf1") == (16, 16)
    assert parts(marked, found, "without_track") == (0, 8)


@pytest.mark.logic
def test_a_box_is_of_the_person_it_overlaps_most() -> None:
    """A track that goes over to a person close by is a swap, though it still overlaps the first by half."""
    close = people((0, 0, 1), (0, 3, 2), (1, 0, 1), (1, 3, 2))
    found = tracks((0, 0, 1), (0, 3, 2), (1, 3, 1), (1, 0, 2))
    assert parts(close, found, "swaps") == (2, 4)
    assert parts(close, found, "idf1") == (8, 8)
    assert parts(close, found, "idf1", min_overlap=0.9) == (4, 8)


@pytest.mark.logic
def test_the_numbers_of_two_tiles_are_apart() -> None:
    """The same number in another tile is another track, and another person."""
    left, right = ({"tile": tile} for tile in ("left", "right"))
    reference = _both(people((0, 0, 1), (1, 0, 1), **left), people((0, 0, 2), (1, 0, 2), **right))
    found = _both(tracks((0, 0, 1), (1, 0, 1), **left), tracks((0, 0, 1), (1, 0, 1), **right))
    assert parts(reference, found, "swaps") == (0, 4)
    assert parts(reference, found, "idf1") == (8, 8)


def _both(one: Intervals, other: Intervals) -> Intervals:
    held = {k: numpy.concatenate([getattr(one, k), getattr(other, k)]) for k in ("start_ns", "end_ns", "label")}
    assert one.values is not None and other.values is not None
    return one.model_copy(update=held | {"values": numpy.vstack([one.values, other.values])})


@pytest.mark.logic
def test_frames_the_tracker_did_not_look_at_are_left_out_or_missed() -> None:
    """By default they count nowhere, and the note says how many."""
    found = tracks(*(row for row in TWO if row[0] in (0, 2)), (9, 0, 1))
    assert parts(people(*TWO), found, "idf1") == (8, 8)
    assert parts(people(*TWO), found, "idf1", skipped="missed") == (8, 12)
    assert parts(people(*TWO), found, "without_track", skipped="missed") == (4, 8)
    assert parts(people(*TWO), found, "frames") == (2, 4)
    [note] = run(people(*TWO), found, measure="swaps")["notes"]
    assert note["counts"] == {
        "labeled_frames": 4,
        "labeled_frames_not_looked_at": 2,
        "boxes_in_them": 4,
        "frames_without_a_label": 1,
        "boxes_ignored": 0,
    }


@pytest.mark.logic
def test_labels_without_people_and_rows_without_tracks_are_refused() -> None:
    """The message names the column that is not there; a labeled box must say whose it is."""
    error = run(tracks(*TWO), tracks(*TWO), measure="swaps")["error"]
    assert isinstance(error, UnsupportedInput) and "'person'" in str(error)
    error = run(people(*TWO), people(*TWO), measure="swaps")["error"]
    assert isinstance(error, UnsupportedInput) and "'track'" in str(error)
    error = run(people((0, 0, NAN)), tracks(*TWO), measure="swaps")["error"]
    assert isinstance(error, ContentFault) and "person" in str(error)


@pytest.mark.logic
@given(st.lists(st.lists(st.integers(0, 3), min_size=3, max_size=3, unique=True), min_size=1, max_size=8))
def test_swaps_and_breaks_do_not_depend_on_the_order_of_the_boxes(given_tracks: list[list[int]]) -> None:
    """Three people, any track to each in every frame: the rows of a frame in either order give the same."""
    here = [(k, 100.0 * i, float(i)) for k in range(len(given_tracks)) for i in range(3)]
    found = [(k, 100.0 * i, float(t)) for k, frame in enumerate(given_tracks) for i, t in enumerate(frame)]
    for measure in ("swaps", "breaks", "idf1"):
        assert parts(people(*here), tracks(*found), measure) == parts(
            people(*here[::-1]), tracks(*found[::-1]), measure
        )


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(case, id=name)
        for name, case in contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab"))
        if name.startswith(("metrics.tracking::", "numpy-tracking::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and its backend satisfy the generated contract."""
    case()


@pytest.mark.logic
def test_a_number_twice_in_one_frame_is_refused() -> None:
    """One person or track cannot be in two places; strangers who share a number are to be ignored."""
    ours, theirs = people(*TWO), tracks(*TWO)
    with pytest.raises(ContentFault, match=r"person 0 .*0\.04 s.*ignore"):
        tracking.counts(
            {"reference": people((0, 0.0, 1.0), (1, 0.0, 0.0), (1, 100.0, 0.0)), "hypothesis": theirs}, PARAMS
        )
    with pytest.raises(ContentFault, match=r"track 7 .*0\.12 s"):
        tracking.counts({"reference": ours, "hypothesis": tracks((3, 0.0, 7.0), (3, 100.0, 7.0))}, PARAMS)
    strangers = people((0, 0.0, 1.0), (0, 100.0, 0.0), (0, 200.0, 0.0), ignore=[0.0, 1.0, 1.0])
    assert parts(strangers, tracks((0, 0.0, 7.0)), "swaps") == (0, 1)
