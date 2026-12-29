"""`metrics.box_detection`: known answers by hand, frames, boxes to ignore, groups, pooling, and refusals."""

from typing import Any

import numpy
import pytest
from hypothesis import given
from hypothesis import strategies as st
from senselab.metrics.tasks import box_detection
from senselab.video.tile_rows import BOX
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals, Metric
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault, UnsupportedInput

NAN = float("nan")
NOBODY = (NAN,) * 4
FRAME = 40_000_000
A, B, FAR = (0, 0, 10, 10), (100, 0, 10, 10), (500, 500, 10, 10)
HALF = (0, 0, 10, 5)
"""Half of `A`: an overlap of 0.5."""
Row = tuple[float, tuple[float, ...]]


def boxes(*rows: Row, extra: dict[str, list[float]] | None = None, **changed: Any) -> Intervals:  # noqa: ANN401
    """Return a row for each frame number and box of `rows`, with the columns `extra`."""
    given = {"start": "", "unit": "px", "tile": "frame"} | changed
    extra = extra or {}
    start = numpy.array([round(frame * FRAME) for frame, _ in rows], dtype=numpy.int64)
    values = numpy.array([[*box, *(extra[name][i] for name in extra)] for i, (_, box) in enumerate(rows)], dtype=float)
    return Intervals(
        start_ns=start,
        end_ns=start + FRAME,
        label=numpy.array([given["tile"]] * len(rows), dtype=str),
        clock_id="recording",
        time_step_ns=1,
        value_names=(*(given["start"] + side for side in BOX), *extra),
        value_units=(*(given["unit"],) * 4, *("1",) * len(extra)),
        values=values.reshape(-1, 4 + len(extra)),
    )


def run(reference: Intervals, hypothesis: Intervals, **params: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return the result of the one item."""
    items = [{"id": "a", "inputs": {"reference": reference, "hypothesis": hypothesis}}]
    [result] = box_detection.handle(box_detection.load({}), items, params)
    return result


def parts(reference: Intervals, hypothesis: Intervals, measure: str, **params: Any) -> tuple[Any, Any]:  # noqa: ANN401
    """Return the numerator and the denominator of `measure`."""
    result = run(reference, hypothesis, measure=measure, **params)
    assert "outputs" in result, result
    metric = from_wire_form(result["outputs"]["metric"])
    assert isinstance(metric, Metric)
    return metric.numerator, metric.denominator


def counted(reference: Intervals, hypothesis: Intervals, **params: Any) -> tuple[Any, ...]:  # noqa: ANN401
    """Return the found, the labeled, and the false boxes, and the frames counted."""
    found, labeled = parts(reference, hypothesis, "recall", **params)
    false, frames = parts(reference, hypothesis, "false_per_frame", **params)
    return found, labeled, false, frames


def notes(reference: Intervals, hypothesis: Intervals, **params: Any) -> dict[str, int]:  # noqa: ANN401
    """Return the counts in the result's note."""
    [note] = run(reference, hypothesis, measure="recall", **params)["notes"]
    return note["counts"]  # type: ignore[no-any-return]


@pytest.mark.logic
def test_found_missed_and_false_boxes() -> None:
    """Of three labeled boxes in two frames two are found, and one of the three boxes given is false."""
    reference, hypothesis = boxes((0, A), (0, B), (1, A)), boxes((0, A), (0, FAR), (1, A))
    got = {m: parts(reference, hypothesis, m) for m in ("recall", "precision", "f1", "false_per_frame", "frames")}
    assert got == {
        "recall": (2, 3),
        "precision": (2, 3),
        "f1": (4, 6),
        "false_per_frame": (1, 2),
        "frames": (2, 2),
    }


@pytest.mark.logic
@pytest.mark.parametrize(
    ("overlap", "least", "found"), [("union", 0.5, 1), ("union", 0.51, 0), ("smaller", 1.0, 1), ("union", None, 1)]
)
def test_the_overlap_a_match_needs(overlap: str, least: float | None, found: int) -> None:
    """Half of a box overlaps it by 0.5 of what both cover, and by all of the smaller one."""
    assert counted(boxes((0, A)), boxes((0, HALF)), overlap=overlap, min_overlap=least)[0] == found


@pytest.mark.logic
def test_a_box_is_found_once_and_the_higher_score_takes_it() -> None:
    """The better box goes first: the other then finds the neighbor, or nobody, and is false."""
    near = boxes((0, (0, 0, 10, 10)), (0, (4, 0, 10, 10)))
    rows = ((0, (2, 0, 10, 10)), (0, (0, 0, 10, 10)))
    assert counted(near, boxes(*rows, extra={"score": [0.9, 0.2]}))[:3] == (1, 2, 1)
    assert counted(near, boxes(*rows, extra={"score": [0.2, 0.9]}))[:3] == (2, 2, 0)
    assert counted(boxes((0, A)), boxes((0, A), (0, A)))[:3] == (1, 1, 1)


@pytest.mark.logic
def test_min_score_leaves_out_the_boxes_under_it() -> None:
    """A box under `min_score` is as not given, and its frame still counts as looked at."""
    faces = boxes((0, A), (1, A), extra={"face_score": [0.9, 0.3]}, start="face_")
    assert counted(boxes((0, A), (1, A)), faces, min_score=0.5) == (1, 2, 0, 2)


@pytest.mark.logic
def test_frames_the_tool_did_not_look_at_are_left_out_or_missed() -> None:
    """By default they count nowhere, and the note says how many; `skipped="missed"` counts their boxes as missed."""
    reference, hypothesis = boxes((0, A), (1, A), (1, B), (2, NOBODY)), boxes((0, A), (3, A))
    assert counted(reference, hypothesis) == (1, 1, 0, 1)
    assert counted(reference, hypothesis, skipped="missed") == (1, 3, 0, 3)
    assert parts(reference, hypothesis, "frames") == (1, 3)
    assert notes(reference, hypothesis) == {
        "labeled_frames": 3,
        "labeled_frames_not_looked_at": 2,
        "boxes_in_them": 2,
        "frames_without_a_label": 1,
        "boxes_ignored": 0,
    }


@pytest.mark.logic
def test_a_frame_with_no_box_on_either_side_counts_as_looked_at() -> None:
    """A labeled frame without a person has false boxes, and one the tool found nothing in is a miss."""
    assert counted(boxes((0, NOBODY), (1, A)), boxes((0, FAR), (1, NOBODY))) == (0, 1, 1, 2)


@pytest.mark.logic
def test_frames_pair_by_the_nearest_time_within_the_tolerance_and_once() -> None:
    """A frame a millisecond off is the same one; of two within the tolerance, the nearer."""
    reference = boxes((0, A), (1, B))
    assert counted(reference, boxes((0.02, A), (1.02, B))) == (2, 2, 0, 2)
    assert counted(reference, boxes((0.5, A)), tolerance_s=0.001, skipped="missed")[0] == 0
    assert counted(reference, boxes((0.4, A)), tolerance_s=1.0) == (1, 1, 0, 1)


@pytest.mark.logic
def test_tiles_are_never_mixed() -> None:
    """Boxes of two tiles at one time are not compared, and no tile in common is refused."""
    result = run(boxes((0, A)), boxes((0, A), tile="left"), measure="recall")
    assert isinstance(result["error"], UnsupportedInput) and "left" in str(result["error"])


@pytest.mark.logic
def test_an_ignored_box_is_neither_missed_nor_are_the_boxes_in_it_false() -> None:
    """Any number of boxes at least `min_overlap` of which lie in it count nowhere; a counted box goes first."""
    crowd = (0, 0, 100, 100)
    reference = boxes((0, A), (0, crowd), extra={"ignore": [0, 1]})
    hypothesis = boxes((0, A), (0, (50, 50, 10, 10)), (0, (70, 70, 10, 10)), (0, FAR))
    assert counted(reference, hypothesis) == (1, 1, 1, 1)
    assert notes(reference, hypothesis)["boxes_ignored"] == 2


@pytest.mark.logic
def test_only_scores_the_boxes_a_column_marks() -> None:
    """The recall is of the children; the adult is neither missed nor a false box when found."""
    reference = boxes((0, A), (0, B), (1, A), extra={"child": [1, 0, 1]})
    assert counted(reference, boxes((0, A), (0, B), (1, FAR)), only="child") == (1, 2, 1, 2)
    result = run(reference, reference, measure="recall", only="age")
    assert isinstance(result["error"], UnsupportedInput) and "'age'" in str(result["error"])


@pytest.mark.logic
def test_heights_leave_out_boxes_on_both_sides() -> None:
    """As in COCO's sizes, a labeled box outside the range is ignored, and so is a box outside it that finds none."""
    small, large = (0, 0, 10, 10), (200, 0, 10, 100)
    reference = boxes((0, small), (0, large))
    hypothesis = boxes((0, small), (0, large), (0, (500, 0, 5, 5)), (0, (700, 0, 10, 80)))
    assert counted(reference, hypothesis, min_height=50) == (1, 1, 1, 1)
    assert counted(reference, hypothesis, max_height=50) == (1, 1, 1, 1)


@pytest.mark.logic
def test_nothing_to_count_adds_nothing() -> None:
    """Without a labeled box recall is 1 of no box, and pools as nothing."""
    result = run(boxes((0, NOBODY)), boxes((0, NOBODY)), measure="recall")
    metric = from_wire_form(result["outputs"]["metric"])
    assert isinstance(metric, Metric) and (metric.value, metric.denominator) == (1.0, 0.0)


@pytest.mark.logic
def test_a_reference_without_a_frame_and_a_tool_that_saw_none_of_them_are_refused() -> None:
    """Neither gives a number that reads as good; the share of frames is still given."""
    reference = boxes((0, A))
    for unseen in (boxes((9, A)), boxes()):
        error = run(reference, unseen, measure="recall")["error"]
        assert isinstance(error, ContentFault) and "none of the 1 labeled frames" in str(error)
        assert parts(reference, unseen, "frames") == (0, 1)
    assert isinstance(run(boxes(), reference, measure="recall")["error"], ContentFault)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("hypothesis", "params", "message"),
    [
        (boxes((0, A), unit="m"), {}, "px"),
        (boxes((0, A)), {"min_score": 0.5}, "score"),
        (boxes((0, A), extra={"score": [NAN]}), {}, "score"),
        (boxes((0, A), start="face_"), {"hypothesis_box": "body_"}, "hypothesis_box"),
    ],
)
def test_what_cannot_be_compared_is_refused(hypothesis: Intervals, params: dict[str, Any], message: str) -> None:
    """Two units, a score that is not there, one that is missing, and a box of another name."""
    error = run(boxes((0, A)), hypothesis, measure="recall", **params)["error"]
    assert isinstance(error, UnsupportedInput | ContentFault) and message in str(error)


@pytest.mark.logic
@given(
    st.lists(st.tuples(st.integers(0, 3), st.integers(0, 40), st.integers(0, 40)), min_size=1, max_size=12),
    st.lists(st.tuples(st.integers(0, 3), st.integers(0, 40), st.integers(0, 40)), min_size=1, max_size=12),
    st.randoms(use_true_random=False),
)
def test_counts_add_up_in_any_order_of_rows(some: list[Any], others: list[Any], random: Any) -> None:  # noqa: ANN401
    """Found and false make the boxes given, never more are found than labeled, and the order of frames is nothing."""
    every = [(frame, NOBODY) for frame in range(4)]
    reference = [*every, *((frame, (x, y, 12, 12)) for frame, x, y in some)]
    given = [*every, *((frame, (x, y, 12, 12)) for frame, x, y in others)]
    scores = {"score": [*[0.0] * 4, *(i / 100 for i in range(len(others)))]}
    found, labeled, false, frames = counted(boxes(*reference), boxes(*given, extra=scores))
    assert (labeled, found + false, frames) == (len(some), len(others), 4) and found <= labeled
    order = random.sample(range(len(given)), len(given))
    mixed = boxes(*(given[i] for i in order), extra={"score": [scores["score"][i] for i in order]})
    assert counted(boxes(*reference), mixed)[:3] == (found, labeled, false)


@pytest.mark.logic
@given(st.lists(st.tuples(*(st.floats(0.1, 2000),) * 4), min_size=1, max_size=5, unique=True))
def test_the_same_boxes_are_found_at_an_overlap_of_1(places: list[tuple[float, float, float, float]]) -> None:
    """The areas of equal boxes are equal but for rounding, by either overlap."""
    same = boxes(*enumerate(places))
    for overlap in ("union", "smaller"):
        assert parts(same, same, "recall", min_overlap=1.0, overlap=overlap) == (len(places), len(places))


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(case, id=name)
        for name, case in contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab"))
        if name.startswith(("metrics.box_detection::", "numpy-box-detection::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and its backend satisfy the generated contract."""
    case()
