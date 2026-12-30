"""`box_report`: average precision by hand, pooling, what counts nowhere, frames, notes, and refusals."""

import json
from typing import Any

import numpy
import pytest
from hypothesis import given
from hypothesis import strategies as st
from senselab.evaluation import box_report
from senselab_core.kernel.results import Intervals

import senselab as sl

pytestmark = pytest.mark.logic

NOBODY = (float("nan"),) * 4
A, B, FAR = (0, 0, 10, 10), (100, 0, 10, 10), (500, 500, 10, 10)
HALF = (0, 0, 10, 5)
"""Half of `A`: an overlap of 0.5."""
FRAME = 40_000_000
Row = tuple[int, tuple[float, ...], float]


def rows(*given: Row, column: str | None = "score") -> Intervals:
    """Return a row for each `(frame, box, value of column)`."""
    start = numpy.array([frame * FRAME for frame, _, _ in given], dtype=numpy.int64)
    values = numpy.array([[*box, value] for _, box, value in given], dtype=float).reshape(-1, 5)
    return Intervals(
        start_ns=start,
        end_ns=start + FRAME,
        label=numpy.array(["frame"] * len(given), dtype=str),
        clock_id="recording",
        time_step_ns=1,
        value_names=("x", "y", "width", "height", *([column] if column else [])),
        value_units=("px",) * 4 + (("1",) if column else ()),
        values=values if column else values[:, :4],
    )


def labels(*given: tuple[int, tuple[float, ...]], ignore: tuple[int, ...] = ()) -> Intervals:
    """Return labeled boxes, those at the places `ignore` to be ignored."""
    return rows(*((frame, box, float(i in ignore)) for i, (frame, box) in enumerate(given)), column="ignore")


def boxes(**params: Any) -> Any:  # noqa: ANN401
    """Return the metric with `params`."""
    return sl.metrics.BoxDetection(measure="f1", **params)


TRUTH = {"one": labels((0, A), (0, B)), "two": labels((0, A), (1, A))}
FOUND = {"one": rows((0, A, 0.9), (0, FAR, 0.8), (0, B, 0.7)), "two": rows((0, A, 0.6), (1, NOBODY, float("nan")))}


def test_the_boxes_of_all_recordings_are_ranked_together() -> None:
    """Right, false, right, right of four labeled: precision 1, then 3 in 4 up to a recall of 3 in 4."""
    report = box_report(FOUND, TRUTH, thresholds=[0.5])
    assert report.ap == pytest.approx((0.25 + 0.5 * 0.75,))
    assert (report.recordings, report.labeled_boxes, report.found, report.false) == (2, 4, 3, 1)
    assert (report.scores["recall"], report.scores["precision"]) == (0.75, 0.75)
    assert report.scores["false_per_frame"] == pytest.approx(1 / 3)
    apart = [box_report({k: FOUND[k]}, {k: TRUTH[k]}, thresholds=[0.5]).mean_ap for k in TRUTH]
    assert numpy.mean([one for one in apart if one is not None]) != pytest.approx(report.mean_ap)


def test_the_mean_is_over_the_overlaps() -> None:
    """A box with an overlap of 0.5 is right at 0.5 and false above."""
    report = box_report({"a": rows((0, HALF, 0.9))}, {"a": labels((0, A))}, thresholds=[0.5, 0.75])
    assert (report.ap, report.mean_ap, report.reached) == ((1.0, 0.0), 0.5, (1.0, 0.0))
    assert len(box_report(FOUND, TRUTH).ap or ()) == 10


def test_boxes_that_count_nowhere_are_not_ranked() -> None:
    """A box on one to be ignored is neither right nor false, whatever its score."""
    truth = {"a": labels((0, A), (0, B), ignore=(1,))}
    report = box_report({"a": rows((0, B, 0.9), (0, A, 0.5))}, truth, thresholds=[0.5])
    assert (report.ap, report.ignored, report.false) == ((1.0,), 1, 0)


def test_equal_scores_are_one_step() -> None:
    """Neither the order of the recordings nor that of the rows says which of two equal scores comes first."""
    truth = {"a": labels((0, A)), "b": labels((0, A))}
    found = {"a": rows((0, A, 0.5)), "b": rows((0, FAR, 0.5))}
    turned = {k: found[k] for k in reversed(found)}
    assert box_report(found, truth).ap == box_report(turned, dict(reversed(truth.items()))).ap
    assert box_report(found, truth, thresholds=[0.5]).ap == (0.25,)


def test_a_second_box_on_one_label_is_false() -> None:
    """Right, false, right of two labeled: precision 1 to a recall of 0.5, then 2 in 3."""
    found = {"a": rows((0, A, 0.9), (0, A, 0.8), (0, B, 0.7))}
    report = box_report(found, {"a": labels((0, A), (0, B))}, thresholds=[0.5])
    assert report.ap == pytest.approx((0.5 + 0.5 * 2 / 3,))
    assert (report.found, report.false) == (2, 1)


@pytest.mark.parametrize("column", ["score", None])
def test_a_tool_that_finds_nothing_has_an_average_precision_of_zero(column: str | None) -> None:
    """Its rows without a box say that it looked, with or without a column of scores."""
    report = box_report({"a": rows((0, NOBODY, float("nan")), column=column)}, {"a": labels((0, A))})
    assert (report.mean_ap, report.found, report.lowest_score) == (0.0, 0, None)


def test_without_a_labeled_box_every_box_is_false() -> None:
    """There is no average precision, and the report says why."""
    report = box_report({"a": rows((0, A, 0.9))}, {"a": labels((0, NOBODY))})
    assert (report.mean_ap, report.reached, report.false, report.reason) == (None, None, 1, "no labeled box")


def test_frames_not_looked_at_are_left_out_or_missed() -> None:
    """The setting of the metric says which, and the report counts them."""
    truth, found = {"a": labels((0, A), (5, A))}, {"a": rows((0, A, 0.9))}
    report = box_report(found, truth, thresholds=[0.5])
    assert (report.ap, report.labeled_frames, report.frames_not_looked_at) == ((1.0,), 2, 1)
    assert any("1 of 2 labeled frames" in note and 'skipped="missed"' in note for note in report.notes)
    missed = box_report(found, truth, metric=boxes(skipped="missed"), thresholds=[0.5])
    assert (missed.ap, missed.scores["recall"]) == ((0.5,), 0.5)


def test_without_scores_there_is_no_average_precision() -> None:
    """The counts stay, and the report says why there is none."""
    report = box_report({"a": rows((0, A, 0), column=None)}, {"a": labels((0, A))})
    assert (report.ap, report.mean_ap, report.scores["recall"]) == (None, None, 1.0)
    assert report.reason is not None
    assert "needs a column `score`" in report.reason
    assert report.reason in str(report)
    empty = box_report({"a": rows((0, NOBODY, 0))}, {"a": labels((0, NOBODY))})
    assert (empty.mean_ap, empty.scores["recall"]) == (None, None)


def test_the_lowest_score_is_said() -> None:
    """A tool that leaves out boxes of a low score ends its curve early."""
    report = box_report(FOUND, TRUTH)
    assert report.lowest_score == 0.6
    assert any("0.6" in note for note in report.notes)


def test_it_is_printed_and_given_as_plain_values() -> None:
    """The table, the plain values, and the data frame have the average precision of each overlap."""
    report = box_report(FOUND, TRUTH, thresholds=[0.5, 0.75])
    assert "0.625" in str(report)
    held = json.loads(json.dumps(report.to_dict()))
    assert held["ap"] == [0.625, 0.625]
    assert held["settings"]["thresholds"] == [0.5, 0.75]
    assert list(report.to_frame()["ap"]) == [0.625, 0.625]


def test_the_digest_is_of_the_values_and_settings() -> None:
    """The same call has the same one, another setting another."""
    first = box_report(FOUND, TRUTH)
    assert first.digest == box_report(FOUND, TRUTH, metric=boxes()).digest
    assert first.digest != box_report(FOUND, TRUTH, metric=boxes(min_score=0.65)).digest


@pytest.mark.parametrize(
    ("found", "truth", "extra", "said"),
    [
        ({}, {}, {}, "no recording"),
        ({"one": FOUND["one"]}, TRUTH, {}, "two"),
        ({"one": "a fault", "two": FOUND["two"]}, TRUTH, {}, "one"),
        (FOUND, TRUTH, {"thresholds": [0.75, 0.5]}, "threshold"),
        (FOUND, TRUTH, {"thresholds": [1.5]}, "less than or equal to 1"),
        (FOUND, TRUTH, {"metric": sl.metrics.Wer()}, "metrics.box_detection"),
        (FOUND | {"one": rows((0, A, 0), column=None)}, TRUTH, {}, "score"),
        (FOUND | {"one": rows((0, A, float("nan")))}, TRUTH, {}, "one"),
        (FOUND, TRUTH, {"thresholds": []}, "threshold"),
        ({"one": rows((9, A, 0.5))}, {"one": TRUTH["one"]}, {}, "none of the 1 labeled frame"),
    ],
)
def test_what_cannot_be_scored_is_refused(found: Any, truth: Any, extra: Any, said: str) -> None:  # noqa: ANN401
    """The message names the recording or the argument."""
    with pytest.raises((TypeError, ValueError), match=said):
        box_report(found, truth, **extra)


def test_a_recording_without_labels_is_left_out_and_counted() -> None:
    """Its boxes are neither right nor false."""
    report = box_report(FOUND | {"more": FOUND["one"]}, TRUTH)
    assert (report.recordings, report.without_labels, report.false) == (2, 1, 1)
    assert any("1 recording" in note for note in report.notes)


@given(st.lists(st.tuples(st.booleans(), st.integers(1, 5)), min_size=1, max_size=12))
def test_the_counts_are_those_of_the_metric(found: list[tuple[bool, int]]) -> None:
    """At the metric's own overlap, the report has the recall and the precision of `metrics.box_detection`."""
    truth = {"a": labels(*((k, A) for k in range(len(found))))}
    theirs = {"a": rows(*((k, A if right else FAR, score / 5) for k, (right, score) in enumerate(found)))}
    report, right = box_report(theirs, truth, thresholds=[0.5]), sum(one for one, _ in found)
    assert (report.found, report.false, report.reached) == (right, len(found) - right, (right / len(found),))
    assert report.mean_ap is not None
    assert 0 <= report.mean_ap <= right / len(found) + 1e-12
