"""`detection_report`: known answers, 1.x's numbers, order, undefined scores, refusals, and the outputs of tools."""

import cProfile
import inspect
import json
from pathlib import Path
from typing import Any

import numpy
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from senselab.evaluation import DetectionSettings, detection_report
from senselab.labels.tasks.membership import top_labels
from senselab.metrics.tasks.interval_detection import matches
from senselab.signal.tasks.merge_windows import merge
from senselab_core.kernel.results import Events, Intervals

pytestmark = pytest.mark.logic

ONE_X = json.loads((Path(__file__).parent / "data" / "detection_1x.json").read_text())
S = 1_000_000_000
"""Nanoseconds in a second."""


def intervals(*rows: tuple[Any, ...]) -> Intervals:
    """Return intervals from rows `(label, start_s, end_s)` or `(label, start_s, end_s, score)`."""
    scored = any(len(r) == 4 for r in rows)
    return Intervals(
        start_ns=numpy.array([round(r[1] * S) for r in rows], dtype=numpy.int64),
        end_ns=numpy.array([round(r[2] * S) for r in rows], dtype=numpy.int64),
        label=numpy.array([r[0] for r in rows], dtype=str),
        clock_id="clock",
        time_step_ns=S,
        value_names=("score",) if scored else (),
        value_units=("probability",) if scored else (),
        values=numpy.array([[r[3]] for r in rows], dtype=numpy.float64) if scored else None,
    )


def by_recording(rows: list[list[Any]]) -> dict[str, Intervals]:
    """Return the intervals of each recording from rows that start with its name."""
    return {
        name: intervals(*(tuple(r[1:]) for r in rows if r[0] == name)) for name in dict.fromkeys(r[0] for r in rows)
    }


TRUTH = {"a": intervals(("x", 10, 20), ("x", 40, 50)), "b": intervals(("y", 0, 5))}
LENGTHS = {"a": 60 * S, "b": 10 * S, "c": 10 * S}


def test_1x_scores_the_same() -> None:
    """Every number of 1.x on one dataset; where 1.x reads a ratio over nothing as 0, the report has None."""
    report = detection_report(
        by_recording(ONE_X["detections"]),
        by_recording(ONE_X["truth"]),
        durations=dict.fromkeys(ONE_X["recordings"], 60 * S),
        settings=DetectionSettings(iou=ONE_X["iou"], tolerance_ns=round(ONE_X["tolerance_s"] * S)),
    )
    for name, scores in (("metrics", report.metrics), ("any_label", report.any_label)):
        assert {n: s.value for n, s in scores.items()} == pytest.approx(ONE_X[name]), name
    assert {n: ap for n, ap in report.ap.items() if ap[0] is not None} == pytest.approx(
        {n: pytest.approx(tuple(ap)) for n, ap in ONE_X["ap"].items()}
    )
    for label, wanted in ONE_X["presence"].items():
        for name, value in wanted.items():
            got = getattr(report.presence[label], name)
            assert got == pytest.approx(value) if got is not None else report.presence[label].reason, (label, name)
    assert report.confusion == tuple(tuple(row) for row in ONE_X["confusion"])


def test_perfect_detections_score_one_and_a_recording_with_neither_counts_in_presence() -> None:
    """1.x's first example: all scores 1, and the prevalence is over the three recordings."""
    found = {"a": intervals(("x", 10, 20, 1.0), ("x", 40, 50, 1.0)), "b": intervals(("y", 0, 5, 1.0))}
    report = detection_report(found, TRUTH, durations=LENGTHS)
    assert {s.value for s in (*report.metrics.values(), *report.any_label.values())} == {1.0}
    assert report.presence["x"].prevalence == pytest.approx(1 / 3) and report.presence["x"].balanced_accuracy == 1.0


def test_detections_of_all_recordings_are_ranked_together() -> None:
    """A wrong detection of another recording above the right one halves the average precision."""
    truth = {"a": intervals(("x", 0, 10))}
    found = {"a": intervals(("x", 0, 10, 0.2)), "b": intervals(("x", 0, 10, 0.9))}
    assert detection_report(found, truth).metrics["map"].value == pytest.approx(0.5)


def test_an_overlap_of_a_half_matches_at_a_half() -> None:
    """The thresholds are inclusive."""
    report = detection_report({"a": intervals(("x", 10, 15, 1.0))}, {"a": intervals(("x", 10, 20))})
    assert (report.metrics["map@0.5"].value, report.metrics["map@0.6"].value) == (1.0, 0.0)


def test_equal_scores_are_one_step_whatever_the_recordings_are_called() -> None:
    """One right and one wrong detection of equal score: precision 1/2 at recall 1, by either name."""
    right, wrong = intervals(("x", 0, 10, 0.5)), intervals(("x", 20, 30, 0.5))
    truth = intervals(("x", 0, 10))
    for hit, miss in (("a", "b"), ("b", "a")):
        report = detection_report({hit: right, miss: wrong}, {hit: truth})
        assert report.metrics["map"].value == pytest.approx(0.5)


def test_a_label_without_a_true_event_is_left_out_of_map() -> None:
    """The mean is over the other labels, and a note says so."""
    report = detection_report(
        {"a": intervals(("x", 10, 20, 1.0), ("ghost", 30, 40, 0.5))}, {"a": intervals(("x", 10, 20))}
    )
    assert report.metrics["map"].value == 1.0 and report.ap["ghost"] == (None,) * 5
    assert any(note.startswith("No true events of 1 of 2 labels") for note in report.notes)
    assert report.presence["ghost"].recall is None and report.presence["ghost"].count_mae is None


def test_a_match_with_another_label_counts_in_any_label_and_in_confusion() -> None:
    """The columns are x, y and no detection; the rows x, y and no true event."""
    found = {"a": intervals(("y", 10, 20, 1.0)), "b": intervals(("x", 7, 9, 0.5))}
    report = detection_report(found, TRUTH)
    assert report.labels == ("x", "y")
    assert report.confusion == ((0, 1, 1), (0, 0, 1), (1, 0, 0))
    assert report.matches == {"interval": 0, "event": 0, "interval_any_label": 1, "event_any_label": 1}


def test_two_copies_of_a_detection_make_one_match() -> None:
    """A true event is taken once."""
    report = detection_report({"a": intervals(*[("x", 10, 20, 0.9)] * 2)}, {"a": intervals(("x", 10, 20))})
    assert report.matches["interval"] == 1 and report.metrics["interval_precision@0.5"].value == 0.5


def test_the_middles_of_a_match_are_within_the_tolerance() -> None:
    """Events without length match at 2 s apart with a tolerance of 2 s, and by default at one time step."""
    found = {"a": intervals(("n", 12, 12, 1.0))}
    for at, tolerance, matched in ((14, 2 * S, 1), (15, 2 * S, 0), (13, None, 1), (14, None, 0)):
        truth = {"a": intervals(("n", at, at))}
        report = detection_report(found, truth, settings=DetectionSettings(tolerance_ns=tolerance))
        assert report.matches["event"] == matched, (at, tolerance)


def test_whole_recordings_score_as_by_hand() -> None:
    """In `a` each `x` is 1/6 of the recording; the `y` of `b` is half of it and one of three detections of `y`."""
    report = detection_report({}, TRUTH, durations=LENGTHS)
    assert report.metrics["map@0.5"].whole_recording == pytest.approx((0 + 1 / 3) / 2)
    assert report.metrics["map@0.6"].whole_recording == 0.0
    assert report.metrics["interval_precision@0.5"].whole_recording == pytest.approx(1 / 6)


def test_shuffled_detections_are_drawn_anew_each_time_and_repeat_with_the_seed() -> None:
    """One event of 10 s in 60 s: ten equal draws would give a map@0.3 of 0 or 1."""
    truth, found = {"a": intervals(("x", 10, 20))}, {"a": intervals(("x", 10, 20, 0.9))}
    first, again, other = (
        detection_report(found, truth, durations={"a": 60 * S}, settings=DetectionSettings(seed=seed, shuffle_draws=50))
        for seed in (0, 0, 1)
    )
    chance = first.metrics["map@0.3"].chance
    assert chance is not None and 0.0 < chance < 1.0
    assert again == first and other.metrics["map@0.3"].chance != chance


def test_without_every_duration_there_is_nothing_beside_the_scores() -> None:
    """The scores stand, and a note names the argument."""
    report = detection_report(TRUTH, TRUTH, durations={"a": 60 * S})
    assert {(s.chance, s.whole_recording) for s in report.metrics.values()} == {(None, None)}
    assert any("durations=" in note for note in report.notes)


ROWS = st.lists(st.tuples(st.sampled_from("xyz"), st.integers(0, 20), st.integers(0, 8), st.integers(0, 3)), max_size=5)


@settings(max_examples=60, deadline=None)
@given(
    truth=st.dictionaries(st.sampled_from("abc"), ROWS, min_size=1),
    found=st.dictionaries(st.sampled_from("abc"), ROWS),
    timed=st.booleans(),
    scored=st.booleans(),
)
def test_no_order_matters_and_what_is_undefined_says_why(
    truth: dict[str, Any], found: dict[str, Any], timed: bool, scored: bool
) -> None:
    """Reversed rows give an equal report, a None has a reason and a value none, and the report is plain JSON."""
    assume(not found or set(found) & set(truth))

    def side(rows: dict[str, Any], step: int, scored: bool) -> dict[str, Intervals]:
        return {
            name: intervals(*((r, s, s + d, p / 3) if scored else (r, s, s + d) for r, s, d, p in held[::step]))
            for name, held in rows.items()
        }

    lengths = dict.fromkeys("abc", 30 * S) if timed else None
    once = DetectionSettings(shuffle_draws=1)
    report, turned = (
        detection_report(side(found, step, scored), side(truth, step, False), durations=lengths, settings=once)
        for step in (1, -1)
    )
    assert {**report.to_dict(), "digest": ""} == {**turned.to_dict(), "digest": ""}
    for score in (*report.metrics.values(), *report.any_label.values()):
        assert (score.value is None) == (score.reason is not None)
        assert score.value is None or 0.0 <= score.value <= 1.0
    for presence in report.presence.values():
        named = ("precision", "recall", "f1", "balanced_accuracy", "count_mae", "count_bias")
        assert (presence.reason is not None) == any(getattr(presence, name) is None for name in named)
    json.dumps(report.to_dict(), allow_nan=False)
    assert str(report)


@settings(max_examples=100, deadline=None)
@given(
    ref=st.lists(st.tuples(st.integers(0, 12), st.integers(0, 8)), max_size=6),
    hyp=st.lists(st.tuples(st.integers(0, 12), st.integers(0, 8)), max_size=6),
)
def test_each_detection_takes_the_free_event_it_overlaps_most(
    ref: list[tuple[int, int]], hyp: list[tuple[int, int]]
) -> None:
    """All thresholds at once are what a plain search gives at each."""
    thresholds = (0.3, 0.5, 1.0)
    starts, ends = (numpy.array(c, dtype=numpy.int64) for c in ([s for s, _ in ref], [s + d for s, d in ref]))
    first, last = (numpy.array(c, dtype=numpy.int64) for c in ([s for s, _ in hyp], [s + d for s, d in hyp]))
    for threshold, taken in zip(thresholds, matches(starts, ends, first, last, thresholds).tolist(), strict=True):
        free = dict(enumerate(ref))
        for (start, length), got in zip(hyp, taken, strict=True):
            shared = {i: min(start + length, s + d) - max(start, s) for i, (s, d) in free.items()}
            part = {i: n / (length + free[i][1] - n) for i, n in shared.items() if n > 0}
            best = max(part, key=lambda i: (part[i], -i), default=-1)
            assert got == (best if best >= 0 and part[best] >= threshold else -1)
            free.pop(got, None)


def test_the_output_of_a_tool_with_scores_goes_in_as_it_is() -> None:
    """`labels.membership` names its column `score`."""
    windows = Intervals(
        start_ns=numpy.array([0, 10]) * S,
        end_ns=numpy.array([10, 20]) * S,
        label=numpy.array(["", ""]),
        clock_id="recording",
        time_step_ns=S,
        value_names=("cough", "speech"),
        value_units=("probability",) * 2,
        values=numpy.array([[0.9, 0.1], [0.2, 0.8]]),
    )
    report = detection_report({"a": top_labels(windows, 1)}, {"a": intervals(("cough", 0, 10), ("speech", 10, 20))})
    assert report.metrics["map"].value == 1.0


def test_the_segments_of_localize_events_go_in_without_scores() -> None:
    """The pipelines give what `signal.merge_windows` joins: no score, so no map, and the other scores."""
    clips = [intervals(("x", 1, 5)), intervals(("x", 0, 4))]
    joined = merge(clips, intervals(("", 0, 10), ("", 10, 20)), S, 0)
    assert isinstance(joined, Intervals)
    report = detection_report({"a": joined}, {"a": intervals(("x", 1, 5), ("x", 10, 14))}, durations={"a": 20 * S})
    assert report.metrics["map"].value is None and report.metrics["map"].reason == "the detections have no 'score'"
    assert report.metrics["map"].chance is None
    assert report.metrics["interval_f1@0.5"].value == 1.0


@pytest.mark.parametrize(
    ("found", "truth", "more", "said"),
    [
        ({}, {}, {}, "at least one recording"),
        ({"a.wav": TRUTH["a"]}, TRUTH, {}, "'a.wav' in predictions= and 'a' in truth="),
        ([], TRUTH, {}, "predictions= is a list"),
        ({"a": None}, TRUTH, {}, "'a', a NoneType"),
        (
            {"a": Events(time_ns=numpy.array([0]), label=numpy.array(["x"]), value=None, clock_id="c", time_step_ns=1)},
            TRUTH,
            {},
            "'a', a Events",
        ),
        ({"a": intervals(("x", 1, 2, 0.5)), "b": intervals(("x", 1, 2))}, TRUTH, {}, "1 of 2 detections have no"),
        ({"a": intervals(("__any__", 1, 2))}, TRUTH, {}, "rename it"),
        ({}, TRUTH, {"durations": {"a": 60.0}}, "1 durations are not whole numbers"),
        ({}, TRUTH, {"durations": {"a": 60, "b": 10}}, "durations are in ns"),
        ({}, TRUTH, {"groups": {"a": "p"}}, "1 of 2 recordings have no group"),
    ],
)
def test_what_cannot_be_scored_is_refused(found: Any, truth: Any, more: dict[str, Any], said: str) -> None:  # noqa: ANN401
    """Each refusal says what is wrong."""
    with pytest.raises((TypeError, ValueError), match=said):
        detection_report(found, truth, **more)


@pytest.mark.parametrize("bad", [{"thresholds": ()}, {"thresholds": (0.5, 0.5)}, {"thresholds": (0.0,)}, {"iou": 1.5}])
def test_settings_outside_their_range_are_refused(bad: dict[str, Any]) -> None:
    """Thresholds increase and lie in (0, 1]."""
    with pytest.raises(ValueError):
        DetectionSettings(**bad)


def test_a_recording_that_only_one_side_has_is_counted_and_noted() -> None:
    """A recording left out of the detections counts as missed, and one without truth as wrong: the report says both."""
    truth = {name: intervals(("x", 0, 10)) for name in "abc"}
    report = detection_report({"a": truth["a"], "b": truth["b"], "z": truth["a"]}, truth)
    assert (report.only_in_truth, report.only_in_predictions) == (1, 1)
    assert report.metrics["interval_recall@0.5"].value == pytest.approx(2 / 3)
    assert any(note.startswith("1 recording is only in truth=") for note in report.notes)
    assert any(note.startswith("1 recording is only in predictions=") for note in report.notes)
    assert str(report).startswith(
        "4 recordings (1 only in truth=, 1 only in predictions=), 3 true events, 3 detections"
    )
    assert str(detection_report({"a": truth["a"]}, truth)).startswith("3 recordings (2 only in truth=), 3 true")
    both = detection_report(truth, truth)
    assert (both.only_in_truth, both.only_in_predictions) == (0, 0)
    assert not any("only in" in note for note in both.notes)


def test_events_without_duration_are_counted_and_noted() -> None:
    """They match by their middles and never by overlap."""
    truth = {"a": intervals(("x", 5, 5), ("x", 10, 20))}
    report = detection_report(truth, truth)
    assert (report.true_instants, report.detected_instants) == (1, 1)
    assert (report.matches["interval"], report.matches["event"]) == (1, 2)
    assert any("1 of 2 true events and 1 of 2 detections have no duration" in note for note in report.notes)
    assert not any("no duration" in note for note in detection_report(TRUTH, TRUTH).notes)


def test_the_tolerance_is_told_in_seconds() -> None:
    """One value, or the range over the recordings with true events, whose time steps can differ."""
    second = intervals(("x", 0, 10))
    fine = second.model_copy(update={"time_step_ns": S // 1000})
    for truth, tolerance, said in (
        ({"a": fine}, None, "at most 0.001 s apart"),
        ({"a": fine, "b": second}, None, "at most 0.001 to 1 s apart"),
        ({"a": fine, "b": second}, S // 2, "at most 0.5 s apart"),
    ):
        report = detection_report(truth, truth, settings=DetectionSettings(tolerance_ns=tolerance))
        assert any(said in note for note in report.notes), report.notes


def test_a_label_is_looked_for_only_in_the_recordings_that_have_it() -> None:
    """Twenty recordings with a label each: one match each for that label, for any label, and for the confusion."""
    truth = {f"r{i}": intervals((f"label{i}", 0, 10)) for i in range(20)}
    calls = cProfile.Profile()
    calls.runcall(detection_report, truth, truth)
    counted = [entry.callcount for entry in calls.getstats() if entry.code is matches.__code__]
    assert counted == [3 * len(truth)]


def test_groups_are_counted() -> None:
    """Two recordings of one person are not independent, which a note says."""
    report = detection_report(TRUTH, TRUTH, groups={"a": "p", "b": "p"})
    assert (report.groups, report.largest_group) == (1, 2)
    assert any("largest group has 2" in note for note in report.notes)


def test_tables() -> None:
    """Each table has its rows, and another name is refused."""
    pytest.importorskip("pandas")
    report = detection_report({"a": intervals(("y", 10, 20, 1.0))}, TRUTH)
    assert report.to_frame("metrics")["metric"].tolist() == list(report.metrics)
    assert report.to_frame("any_label")["value"].notna().all()
    assert report.to_frame("labels")["label"].tolist() == ["x", "y", "__any__"]
    assert report.to_frame("labels")["ap@0.5"].tolist()[:2] == [0.0, 0.0]
    assert report.to_frame("confusion")["events"].sum() == 3
    with pytest.raises(ValueError, match="the tables are"):
        report.to_frame("tools")


PRINTED = """\
2 recordings, 3 true events, 3 detections

metric                  value  shuffled  whole recording
map                     0.750     0.055            0.000
interval_f1@0.5         0.667     0.067            0.000
interval_precision@0.5  0.667     0.067            0.000
interval_recall@0.5     0.667     0.067            0.000
event_f1                0.667     0.000            0.286
event_precision         0.667     0.000            0.250
event_recall            0.667     0.000            0.333
map@0.3                 0.750     0.075            0.000
map@0.4                 0.750     0.075            0.000
map@0.5                 0.750     0.050            0.000
map@0.6                 0.750     0.050            0.000
map@0.7                 0.750     0.025            0.000

Each label, by recording: is it there, and how often
label       ap  prevalence  precision  recall  balanced_accuracy    mcc  count_mae  count_bias
clap     0.500       0.500      1.000   1.000              1.000  1.000      0.000       0.000
wave     1.000       0.500      1.000   1.000              1.000  1.000      0.000       0.000
__any__      -       1.000      1.000   1.000                  -  0.000      0.000       0.000

The same scores when a match may have another label
metric                  value  shuffled  whole recording
map                     0.667     0.073            0.000
interval_f1@0.5         0.667     0.067            0.000
interval_precision@0.5  0.667     0.067            0.000
interval_recall@0.5     0.667     0.067            0.000
event_f1                0.667     0.000            0.286
event_precision         0.667     0.000            0.250
event_recall            0.667     0.000            0.333
map@0.3                 0.667     0.100            0.000
map@0.4                 0.667     0.100            0.000
map@0.5                 0.667     0.067            0.000
map@0.6                 0.667     0.067            0.000
map@0.7                 0.667     0.033            0.000

Undefined
- __any__: every recording has it

Notes
- shuffled: what the same detections get at random places in their recordings, with random scores: what their number,
  labels, and lengths alone give. The mean of 10 draws (seed 0).
- whole recording: what marking everything gets: every label with a true event from start to end of every recording.
- The event scores match events whose middles are at most 1 s apart, the interval scores events with an overlap of at
  least 0.5.
- No confidence intervals: recordings of one person are not independent. groups= counts the people.
"""


def test_the_example_prints(capsys: pytest.CaptureFixture[str]) -> None:
    """The example of the docstring runs, and the report leads with map and the interval scores."""
    exec(inspect.getdoc(detection_report).split("```python")[1].split("```")[0], {})  # type: ignore[union-attr]  # noqa: S102
    assert capsys.readouterr().out == PRINTED
