"""`video.match_boxes`: a row of measures gets the track of its person's box, and none where two fit alike."""

from typing import Any

import numpy
import pytest
from hypothesis import given
from hypothesis import strategies as st
from senselab.video.tasks import match_boxes
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import UnsupportedInput

NAN = float("nan")
MS = 1_000_000
Box = tuple[float, float, float, float]
FACE: Box = (100, 100, 40, 50)
BESIDE: Box = (300, 100, 40, 50)
NONE: Box = (NAN, NAN, NAN, NAN)


def _rows(*given: tuple[int, Box, float], name: str = "smile", start: str = "face_", **changed: Any) -> Intervals:  # noqa: ANN401
    """Return a row for each time in milliseconds, box, and value of the column `name`."""
    given_ns = numpy.array([ms * MS for ms, _, _ in given], dtype=numpy.int64)
    return Intervals(
        start_ns=given_ns,
        end_ns=given_ns + 40 * MS,
        label=changed.get("tiles", ["T0"] * len(given)),
        clock_id="recording",
        time_step_ns=1,
        value_names=(*(start + side for side in ("x", "y", "width", "height")), name),
        value_units=(*(changed.get("unit", "px"),) * 4, "1"),
        values=numpy.array([[*box, value] for _, box, value in given], dtype=float).reshape(-1, 5),
    )


def _followed(*given: tuple[int, Box, float], **changed: Any) -> Intervals:  # noqa: ANN401
    """Return boxes with their tracks."""
    return _rows(*given, name="track", start="", **changed)


def _run(rows: Intervals, boxes: Intervals, **params: Any) -> dict[str, Any]:  # noqa: ANN401
    items = [{"id": "a", "inputs": {"rows": wire_form(rows), "boxes": wire_form(boxes)}}]
    [result] = match_boxes.handle(None, items, params)
    return result


def _matched(rows: Intervals, boxes: Intervals, **params: Any) -> numpy.ndarray:  # noqa: ANN401
    """Return the three columns added."""
    result = _run(rows, boxes, **params)
    assert "outputs" in result, result
    found = from_wire_form(result["outputs"]["rows"])
    assert isinstance(found, Intervals) and found.values is not None and rows.values is not None
    assert found.value_names == (*rows.value_names, "track", "track_overlap", "track_next_overlap")
    numpy.testing.assert_array_equal(found.values[:, :-3], rows.values)
    numpy.testing.assert_array_equal(found.start_ns, rows.start_ns)
    added: numpy.ndarray = found.values[:, -3:]
    return added


def _tracks(rows: Intervals, boxes: Intervals, **params: Any) -> list[float | None]:  # noqa: ANN401
    """Return the track of each row, None where it is missing."""
    return [None if numpy.isnan(t) else float(t) for t in _matched(rows, boxes, **params)[:, 0]]


@pytest.mark.logic
def test_each_row_gets_the_track_of_its_box_at_its_time() -> None:
    """Two people, whose rows are in another order than the boxes, and who change places between two frames."""
    rows = _rows((0, BESIDE, 1), (0, FACE, 2), (200, FACE, 3), (200, BESIDE, 4))
    boxes = _followed((0, FACE, 7), (0, BESIDE, 8), (200, FACE, 8), (200, BESIDE, 7))
    assert _matched(rows, boxes).tolist() == [[8, 1, 0], [7, 1, 0], [8, 1, 0], [7, 1, 0]]


@pytest.mark.logic
def test_a_face_in_the_box_of_its_person_counts_in_full() -> None:
    """A box of the whole body has the face in it; the face alone would be a small part of both together."""
    body: Box = (70, 90, 130, 330)
    assert _matched(_rows((0, FACE, 0)), _followed((0, body, 3)), overlap="smaller").tolist() == [[3, 1, 0]]
    assert _tracks(_rows((0, FACE, 0)), _followed((0, body, 3))) == [None]


@pytest.mark.logic
def test_a_face_within_two_boxes_has_no_track() -> None:
    """A child on a lap: the child's face is within the box of either body, and nothing is chosen."""
    adult: Box = (50, 0, 200, 400)
    child: Box = (80, 90, 100, 250)
    result = _run(_rows((0, FACE, 0)), _followed((0, adult, 1), (0, child, 2)), overlap="smaller")
    assert result["notes"][0]["counts"]["rows_that_fit_two_alike"] == 1
    found = _matched(_rows((0, FACE, 0)), _followed((0, adult, 1), (0, child, 2)), overlap="smaller")
    assert found[0, 1:].tolist() == [1, 1]


@pytest.mark.logic
def test_by_the_union_a_small_face_within_a_large_one_gets_its_own_track() -> None:
    """Both sides are boxes of faces: the share of the smaller cannot tell them apart, and that of the union can."""
    near: Box = (90, 80, 120, 150)
    rows, boxes = _rows((0, near, 0), (0, FACE, 0)), _followed((0, FACE, 1), (0, near, 2))
    assert _tracks(rows, boxes, overlap="smaller") == [None, None]
    assert _tracks(rows, boxes) == [2, 1]


@pytest.mark.logic
def test_a_small_face_in_a_large_one_does_not_get_its_track_when_its_own_box_was_missed() -> None:
    """By default; by the smaller box it does, with an overlap of 1."""
    near: Box = (90, 80, 120, 150)
    rows, boxes = _rows((0, FACE, 0)), _followed((0, near, 2))
    assert _tracks(rows, boxes) == [None]
    assert _matched(rows, boxes, overlap="smaller").tolist() == [[2, 1, 0]]


@pytest.mark.logic
def test_the_least_overlap_is_that_of_the_overlap_that_is_asked_for() -> None:
    """A box of the same face from another tool shares 0.4 of the union: enough there, and 0.57 of the smaller."""
    other: Box = (100, 100 + 50 * 3 / 7, 40, 50)
    assert _tracks(_rows((0, FACE, 0)), _followed((0, other, 1)), overlap="smaller") == [1]
    assert _tracks(_rows((0, FACE, 0)), _followed((0, other, 1))) == [1]
    assert _tracks(_rows((0, FACE, 0)), _followed((0, other, 1)), min_overlap=0.5) == [None]


@pytest.mark.logic
def test_a_box_goes_to_one_row_at_most() -> None:
    """Two rows on one box are both without a track, unless one fits better by the margin."""
    aside: Box = (112, 100, 40, 50)
    boxes = _followed((0, FACE, 5))
    assert _tracks(_rows((0, FACE, 0), (0, FACE, 0)), boxes, margin=0) == [None, None]
    assert _tracks(_rows((0, FACE, 0), (0, aside, 0)), boxes) == [5, None]
    assert _tracks(_rows((0, FACE, 0), (0, aside, 0)), boxes, margin=0.5) == [None, None]


@pytest.mark.logic
def test_the_nearest_frame_is_taken_and_none_that_is_too_far() -> None:
    """A row at 100 ms, between the frames at 0 and at 180 ms, and one with no frame within 0.1 s."""
    boxes = _followed((0, FACE, 1), (180, FACE, 2))
    assert _tracks(_rows((100, FACE, 0), (80, FACE, 0), (300, FACE, 0)), boxes) == [2, 1, None]
    assert _tracks(_rows((300, FACE, 0)), boxes, tolerance_s=0.12) == [2]


@pytest.mark.logic
def test_the_nearest_frame_counts_though_nobody_was_found_in_it() -> None:
    """The person was missed there; the box of an earlier frame is not taken in its place."""
    boxes = _followed((0, FACE, 1), (60, NONE, NAN))
    assert _tracks(_rows((50, FACE, 0)), boxes) == [None]


@pytest.mark.logic
def test_the_boxes_of_another_tile_are_not_looked_at() -> None:
    """The same place in another person's tile of a call is another place."""
    boxes = _followed((0, FACE, 1), (0, FACE, 2), tiles=["T0", "T1"])
    assert _tracks(_rows((0, FACE, 0), (0, FACE, 0), tiles=["T1", "T0"]), boxes) == [2, 1]


@pytest.mark.logic
def test_the_note_counts_the_rows_without_a_track_by_reason() -> None:
    """A row without a box is not among them."""
    rows = _rows((0, FACE, 0), (0, BESIDE, 0), (0, NONE, 0), (900, FACE, 0), (40, FACE, 0))
    result = _run(rows, _followed((0, FACE, NAN), (40, FACE, 1), (40, FACE, 2)))
    assert result["notes"][0]["counts"] == {
        "rows_without_a_frame_near": 1,
        "rows_that_fit_no_box": 1,
        "rows_that_fit_two_alike": 1,
        "rows_of_a_box_without_a_track": 1,
    }


@pytest.mark.logic
@pytest.mark.parametrize(
    ("rows", "boxes", "said"),
    [
        (_followed((0, FACE, 1)), _followed((0, FACE, 1)), "already"),
        (_rows((0, FACE, 1)), _rows((0, FACE, 1)), "no column 'track'"),
        (_rows((0, FACE, 1), unit="m"), _followed((0, FACE, 1)), "'m'"),
        (_rows((0, FACE, 1), tiles=["T9"]), _followed((0, FACE, 1)), "T9"),
    ],
)
def test_what_cannot_be_matched_is_refused(rows: Intervals, boxes: Intervals, said: str) -> None:
    """The message names the column, the unit, or the tile."""
    error = _run(rows, boxes)["error"]
    assert isinstance(error, UnsupportedInput) and said in str(error)


@pytest.mark.logic
@given(
    st.lists(st.tuples(st.integers(0, 3), st.integers(0, 200), st.integers(0, 200)), max_size=8),
    st.lists(st.tuples(st.integers(0, 3), st.integers(0, 200), st.integers(0, 200)), max_size=8),
    st.sampled_from(["smaller", "union"]),
    st.floats(0, 1),
)
def test_no_two_rows_of_a_frame_have_one_track(
    some: list[tuple[int, int, int]], others: list[tuple[int, int, int]], overlap: str, margin: float
) -> None:
    """Whatever the boxes and the margin, and a row with a track fits it better than any other by the margin."""
    rows = _rows(*((k * 200, (x, y, 40, 50), 0.0) for k, x, y in some))
    boxes = _followed(*((k * 200, (x, y, 40, 50), float(i)) for i, (k, x, y) in enumerate(others)))
    added = _matched(rows, boxes, overlap=overlap, margin=margin)
    has = ~numpy.isnan(added[:, 0])
    assert len(set(added[has, 0].tolist())) == has.sum()
    assert (added[has, 1] - added[has, 2] >= margin - 1e-6).all()


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(case, id=name)
        for name, case in contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab"))
        if name.startswith("video.match_boxes")
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and its backend satisfy the generated contract."""
    case()
