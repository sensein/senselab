"""`signal.merge_windows`: per-window intervals rebased onto the parent clock, same-label spans chained within a gap."""

from typing import Any

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from senselab.labels.tasks.membership import top_labels
from senselab.signal.tasks import merge_windows as mw
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Events, Intervals
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

LOCK_RECORDS = packaged_lock_records("senselab")
PARENT = "parent-clock"
STEP = NS_PER_S // 10
SLOW = settings(max_examples=50)


def _windows(pairs: list[tuple[float, float]]) -> Intervals:
    return Intervals(
        start_ns=numpy.array([round(a * NS_PER_S) for a, _ in pairs], dtype=numpy.int64),
        end_ns=numpy.array([round(b * NS_PER_S) for _, b in pairs], dtype=numpy.int64),
        label=numpy.array(["window"] * len(pairs)),
        clock_id=PARENT,
        time_step_ns=STEP,
    )


def _segments(clock: str, rows: list[tuple[str, float, float]], step: int = STEP) -> Intervals:
    return Intervals(
        start_ns=numpy.array([round(a * NS_PER_S) for _, a, _ in rows], dtype=numpy.int64),
        end_ns=numpy.array([round(b * NS_PER_S) for _, _, b in rows], dtype=numpy.int64),
        label=numpy.array([lab for lab, _, _ in rows], dtype=str),
        clock_id=clock,
        time_step_ns=step,
    )


def _rows(found: Intervals) -> list[tuple[str, int, int]]:
    return list(zip(found.label.tolist(), found.start_ns.tolist(), found.end_ns.tolist(), strict=True))


def _merged(run: Run, segments: list[Any], windows: Intervals, **params: Any) -> Intervals:  # noqa: ANN401
    out = run(mw, {"gap_s": 1.0, **params}, elements=[wire_form(s) for s in segments], windows=windows)["merged"]
    assert isinstance(out, Intervals)
    return out


@pytest.mark.logic
def test_merged_times_on_parent_clock(run: Run) -> None:
    """Each element's times move by its window's start onto the windows' clock, at the elements' time step."""
    windows = _windows([(0, 30), (20, 50)])
    first = _segments("w0", [("a", 2, 4)])
    second = _segments("w1", [("b", 5, 6)])
    merged = _merged(run, [first, second], windows)
    assert merged.clock_id == PARENT and merged.time_step_ns == STEP
    assert _rows(merged) == [("a", 2 * NS_PER_S, 4 * NS_PER_S), ("b", 25 * NS_PER_S, 26 * NS_PER_S)]


@pytest.mark.logic
def test_merge_windows_chains_within_gap(run: Run) -> None:
    """Same-label spans that overlap or lie at most `gap_s` apart become one; other labels and wider gaps stay apart."""
    windows = _windows([(0, 30), (20, 50)])
    first = _segments("w0", [("a", 10, 25), ("b", 26, 27)])
    second = _segments("w1", [("a", 4, 8), ("a", 9.5, 10), ("b", 9, 9.5)])
    merged = _merged(run, [first, second], windows, gap_s=1.0)
    assert _rows(merged) == [
        ("a", 10 * NS_PER_S, 28 * NS_PER_S),
        ("b", 26 * NS_PER_S, 27 * NS_PER_S),
        ("b", 29 * NS_PER_S, 29_500_000_000),
        ("a", 29_500_000_000, 30 * NS_PER_S),
    ]
    tight = _merged(run, [first, second], windows, gap_s=0.0)
    assert ("a", 29_500_000_000, 30 * NS_PER_S) in _rows(tight) and ("a", 10 * NS_PER_S, 28 * NS_PER_S) in _rows(tight)


@pytest.mark.logic
def test_merge_windows_keeps_points_and_drops_short_spans(run: Run) -> None:
    """A zero-length span is kept at `min_duration_s` 0; a merged span shorter than `min_duration_s` is dropped."""
    windows = _windows([(0, 10)])
    found = _segments("w0", [("p", 3, 3), ("a", 5, 5.5), ("a", 7, 9)])
    assert _rows(_merged(run, [found], windows, gap_s=0.0)) == [
        ("p", 3 * NS_PER_S, 3 * NS_PER_S),
        ("a", 5 * NS_PER_S, 5_500_000_000),
        ("a", 7 * NS_PER_S, 9 * NS_PER_S),
    ]
    assert _rows(_merged(run, [found], windows, gap_s=0.0, min_duration_s=1.0)) == [("a", 7 * NS_PER_S, 9 * NS_PER_S)]


@pytest.mark.logic
def test_an_absent_window_adds_nothing_and_keeps_the_others_in_place(run: Run) -> None:
    """An element that is `Absent` (a window refused as too long) is skipped; the others keep their own window."""
    windows = _windows([(0, 30), (20, 50), (40, 70)])
    refused = Absent(cause_class="content", cause="too-long")
    third = _segments("w2", [("a", 1, 2)])
    merged = _merged(run, [_segments("w0", []), refused, third], windows)
    assert _rows(merged) == [("a", 41 * NS_PER_S, 42 * NS_PER_S)]


@pytest.mark.logic
def test_merge_windows_refuses_mixed_steps(refused: Refused) -> None:
    """Elements on two time steps are refused: a merge would invent a resolution."""
    windows = _windows([(0, 30), (20, 50)])
    found = [wire_form(_segments("w0", [("a", 1, 2)])), wire_form(_segments("w1", [("a", 1, 2)], step=STEP * 2))]
    err = refused(mw, {"gap_s": 1.0}, elements=found, windows=windows)
    assert isinstance(err, ContentFault) and "time step" in str(err)


@pytest.mark.logic
@pytest.mark.parametrize("count", [1, 3], ids=["fewer", "more"])
def test_merge_windows_refuses_what_it_cannot_place(refused: Refused, count: int) -> None:
    """One element per window: else a content fault."""
    windows = _windows([(0, 30), (20, 50)])
    err = refused(mw, {"gap_s": 1.0}, elements=[wire_form(_segments("w", [("a", 1, 2)]))] * count, windows=windows)
    assert isinstance(err, ContentFault)


@pytest.mark.logic
def test_every_window_absent_is_the_first_windows_absence(run: Run) -> None:
    """With no window present the result is absent, for the cause of the first window."""
    windows = _windows([(0, 30), (20, 50)])
    refused = Absent(cause_class="content", cause="too-long")
    found = run(mw, {"gap_s": 1.0}, elements=[wire_form(refused)] * 2, windows=windows)
    assert found["merged"] == refused
    assert _rows(found["absent"]) == [("content:too-long", a * NS_PER_S, b * NS_PER_S) for a, b in ((0, 30), (20, 50))]


@pytest.mark.logic
@pytest.mark.parametrize("kind", [Intervals, Events])
def test_an_absent_window_is_told_from_an_empty_one(run: Run, kind: type) -> None:
    """With nothing found in either case, `absent` holds the windows without a result and why, and only those."""
    windows = _windows([(0, 30), (20, 50), (40, 70)])
    empty = _segments("w0", []) if kind is Intervals else _events("w0", [])
    refused = Absent(cause_class="content", cause="too-long")
    asked = {"gap_s": 1.0}
    nothing = run(mw, asked, elements=[wire_form(empty)] * 3, windows=windows)
    unknown = run(mw, asked, elements=[wire_form(e) for e in (empty, refused, empty)], windows=windows)
    assert nothing["merged"] == unknown["merged"]
    assert isinstance(nothing["absent"], Intervals) and nothing["absent"].start_ns.size == 0
    assert _rows(unknown["absent"]) == [("content:too-long", 20 * NS_PER_S, 50 * NS_PER_S)]
    assert unknown["absent"].clock_id == PARENT


def _events(clock: str, rows: list[tuple[str, float]], step: int = STEP) -> Events:
    return Events(
        time_ns=numpy.array([round(t * NS_PER_S) for _, t in rows], dtype=numpy.int64),
        label=numpy.array([lab for lab, _ in rows], dtype=str),
        value=None,
        clock_id=clock,
        time_step_ns=step,
    )


@pytest.mark.logic
def test_a_point_seen_from_two_overlapping_windows_is_one_event(run: Run) -> None:
    """Points of one label within `gap_s` on the parent clock chain into one event, at the chain's first time."""
    windows = _windows([(0, 30), (20, 50)])
    first, second = _events("w0", [("p", 25.0), ("q", 3.0)]), _events("w1", [("p", 5.2), ("p", 20.0)])
    found = run(mw, {"gap_s": 1.0}, elements=[wire_form(first), wire_form(second)], windows=windows)["merged"]
    assert isinstance(found, Events) and found.clock_id == PARENT and found.value is None
    assert list(zip(found.label.tolist(), found.time_ns.tolist(), strict=True)) == [
        ("q", 3 * NS_PER_S),
        ("p", 25 * NS_PER_S),
        ("p", 40 * NS_PER_S),
    ]


@pytest.mark.logic
def test_a_refused_window_drops_only_its_own_points(run: Run) -> None:
    """An `Absent` window adds no point and leaves the other windows' points in place."""
    windows = _windows([(0, 30), (20, 50), (40, 70)])
    refused = Absent(cause_class="content", cause="too-long")
    elements = [wire_form(_events("w0", [("p", 1.0)])), wire_form(refused), wire_form(_events("w2", [("p", 2.0)]))]
    found = run(mw, {"gap_s": 1.0}, elements=elements, windows=windows)["merged"]
    assert isinstance(found, Events) and found.time_ns.tolist() == [NS_PER_S, 42 * NS_PER_S]


@pytest.mark.logic
def test_points_with_values_and_mixed_kinds_are_refused(refused: Refused) -> None:
    """A merge would invent values for points, and cannot join intervals with events."""
    windows = _windows([(0, 30), (20, 50)])
    valued = _events("w0", [("p", 1.0)]).model_copy(update={"value": numpy.array([0.5])})
    for elements, said in (
        ([valued, _events("w1", [("p", 1.0)])], "values"),
        ([_segments("w0", [("a", 1, 2)]), _events("w1", [("p", 1.0)])], "one kind"),
    ):
        err = refused(mw, {"gap_s": 1.0}, elements=[wire_form(e) for e in elements], windows=windows)
        assert isinstance(err, ContentFault) and said in str(err)


def _scored(clock: str, rows: list[tuple[str, float, float, float]], unit: str = "probability") -> Intervals:
    return _segments(clock, [r[:3] for r in rows]).model_copy(
        update={
            "value_names": ("score",),
            "value_units": (unit,),
            "values": numpy.array([r[3] for r in rows], dtype=numpy.float64).reshape(-1, 1),
        }
    )


def _shares(found: Intervals) -> list[tuple[str, float, float, float]]:
    assert found.values is not None and found.value_names == ("score",)
    return [
        (label, start / NS_PER_S, end / NS_PER_S, value)
        for (label, start, end), value in zip(_rows(found), found.values[:, 0].tolist(), strict=True)
    ]


@pytest.mark.logic
def test_agreement_is_1x_score_on_1x_test_inputs(run: Run) -> None:
    """The inputs and the numbers of 1.x's own test of the score (#636)."""
    both = _windows([(0, 30), (20, 50)])
    a, b = _segments("w0", [("x", 25, 30)]), _segments("w1", [("x", 5, 9), ("y", 20, 22)])
    assert _shares(_merged(run, [a, b], both, score="agreement")) == [("x", 25, 30, 1.0), ("y", 40, 42, 1.0)]
    one = _windows([(0, 30)])
    apart, near = _segments("w0", [("x", 1, 2), ("x", 4, 5)]), _segments("w0", [("x", 1, 2), ("x", 2.8, 5)])
    assert _shares(_merged(run, [apart], one, score="agreement")) == [("x", 1, 2, 1.0), ("x", 4, 5, 1.0)]
    assert _shares(_merged(run, [near], one, score="agreement")) == [("x", 1, 5, 1.0)]
    assert _shares(_merged(run, [_segments("w0", [])], one, score="agreement")) == []


@pytest.mark.logic
def test_agreement_is_the_windows_that_found_the_event_over_those_at_its_middle(run: Run) -> None:
    """A window counts once however many pieces it gave, from its first to its last instant."""
    windows = _windows([(0, 30), (10, 40), (20, 50)])
    first = _segments("w0", [("a", 21, 22), ("a", 23, 24), ("b", 5, 6), ("c", 29, 31), ("d", 9, 11)])
    second = _segments("w1", [("a", 12, 13)])
    found = _merged(run, [first, second, _segments("w2", [])], windows, score="agreement")
    assert _shares(found) == [
        ("b", 5, 6, 1.0),
        ("d", 9, 11, 1 / 2),
        ("a", 21, 24, 2 / 3),
        ("c", 29, 31, 1 / 3),
    ]
    assert found.value_units == ("ratio",)


@pytest.mark.logic
def test_agreement_is_at_most_1_where_the_pieces_lie_beside_the_middle(run: Run) -> None:
    """Pieces of more windows than cover the middle of their chain: every one of them found it."""
    found = _merged(
        run,
        [_segments("w0", [("a", 9, 10)]), _segments("w1", [("a", 0.5, 1)])],
        _windows([(0, 10), (10, 20)]),
        score="agreement",
    )
    assert _shares(found) == [("a", 9, 11, 1.0)]


@pytest.mark.logic
def test_a_long_event_can_score_1_although_windows_over_it_found_nothing(run: Run) -> None:
    """The windows that found it are counted along the whole event, those that cover it at its middle, as in 1.x."""
    windows = _windows([(0, 30), (15, 45), (30, 60), (45, 75), (60, 90)])
    elements = [_segments(f"w{i}", [("a", 0, 30)] if i % 2 == 0 else []) for i in range(5)]
    assert _shares(_merged(run, elements, windows, score="agreement")) == [("a", 0, 90, 1.0)]


@pytest.mark.logic
def test_a_window_without_a_result_has_no_say_in_the_agreement(run: Run) -> None:
    """An `Absent` element is not a window that found nothing."""
    windows, here = _windows([(0, 30), (20, 50)]), _segments("w0", [("a", 25, 26)])
    unread = Absent(cause_class="content", cause="too-long")
    assert _shares(_merged(run, [here, unread], windows, score="agreement"))[0][3] == 1.0
    assert _shares(_merged(run, [here, _segments("w1", [])], windows, score="agreement"))[0][3] == 1 / 2


@pytest.mark.logic
def test_the_agreement_on_an_event_is_its_value(run: Run) -> None:
    """Points take it as `value`, at the middle of their chain."""
    windows = _windows([(0, 30), (20, 50)])
    first, second = _events("w0", [("p", 25.0), ("q", 29.0)]), _events("w1", [("p", 5.2)])
    elements = [wire_form(first), wire_form(second)]
    found = run(mw, {"gap_s": 1.0, "score": "agreement"}, elements=elements, windows=windows)["merged"]
    assert isinstance(found, Events) and found.value is not None
    assert (found.label.tolist(), found.value.tolist()) == (["p", "q"], [1.0, 0.5])


@pytest.mark.logic
@pytest.mark.parametrize(
    ("score", "expected"), [("agreement", [1.0, 1.0]), ("max", [0.75, 0.5]), ("mean", [0.5, 0.5]), (None, None)]
)
def test_the_scores_of_the_pieces_are_joined_as_asked(
    run: Run, score: str | None, expected: list[float] | None
) -> None:
    """The largest or the mean over the pieces, in their unit; a chain that is dropped takes its score along."""
    windows = _windows([(0, 30), (20, 50)])
    first = _scored("w0", [("a", 25, 30, 0.75), ("b", 1, 1.5, 0.9), ("b", 3, 5, 0.5)])
    second = _scored("w1", [("a", 5, 9, 0.25)])
    found = _merged(run, [first, second], windows, min_duration_s=1.0, score=score)
    assert _rows(found) == [("b", 3 * NS_PER_S, 5 * NS_PER_S), ("a", 25 * NS_PER_S, 30 * NS_PER_S)]
    if expected is None:
        assert (found.values, found.value_names) == (None, ())
        return
    assert found.values is not None and found.values[:, 0].tolist() == expected[::-1]
    assert found.value_units == ("ratio" if score == "agreement" else "probability",)


@pytest.mark.logic
def test_an_event_with_a_piece_without_score_has_none(run: Run) -> None:
    """A NaN is a missing value: no score is made up from the other pieces."""
    pieces = _scored("w0", [("a", 1, 2, 0.5), ("a", 2, 3, float("nan")), ("b", 1, 2, 0.25)])
    for score in ("max", "mean"):
        found = _merged(run, [pieces], _windows([(0, 30)]), score=score)
        assert found.values is not None
        numpy.testing.assert_array_equal(found.values[:, 0], [0.25, numpy.nan])


@pytest.mark.logic
def test_the_labels_of_membership_are_joined_with_their_scores(run: Run) -> None:
    """The output of `labels.membership` on each window goes in as it is."""
    frames = [
        _segments(f"w{i}", [("", 0, 1), ("", 1, 2)]).model_copy(
            update={"value_names": ("cough", "speech"), "value_units": ("probability",) * 2, "values": values}
        )
        for i, values in enumerate((numpy.array([[0.75, 0.25], [0.5, 0.25]]), numpy.array([[0.25, 0.5], [0.0, 1.0]])))
    ]
    elements = [top_labels(f, 1) for f in frames]
    found = _merged(run, elements, _windows([(0, 2), (2, 4)]), gap_s=0.0, score="max")
    assert _shares(found) == [("cough", 0, 2, 0.75), ("speech", 2, 4, 1.0)]


@pytest.mark.logic
@pytest.mark.parametrize("score", ["max", "mean"])
@pytest.mark.parametrize("kind", ["segments", "points"])
def test_pieces_without_a_score_have_none_to_join(refused: Refused, score: str, kind: str) -> None:
    """`max` and `mean` name the column they need; `Events` have none."""
    piece = _segments("w0", [("a", 1, 2)]) if kind == "segments" else _events("w0", [("a", 1)])
    err = refused(mw, {"gap_s": 1.0, "score": score}, elements=[wire_form(piece)], windows=_windows([(0, 30)]))
    assert isinstance(err, ContentFault) and "no value column 'score'" in str(err)


@pytest.mark.logic
@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"gap_s": -1.0},
        {"gap_s": float("nan")},
        {"gap_s": 1.0, "min_duration_s": -1},
        {"gap_s": 1.0, "score": "min"},
    ],
)
def test_params_are_checked(bad: dict[str, Any]) -> None:
    """`gap_s` is required and not negative; `min_duration_s` is not negative; `score` is one of three."""
    with pytest.raises(ValueError):
        mw.MergeWindowsParams.model_validate(bad)


@pytest.mark.logic
@SLOW
@given(
    st.lists(st.tuples(st.sampled_from("ab"), st.integers(0, 300), st.integers(0, 50)), min_size=0, max_size=12),
    st.integers(0, 30),
)
def test_merge_covers_exactly_the_union_closed_by_the_gap(rows: list[tuple[str, int, int]], gap: int) -> None:
    """Property: per label, the merge covers what the rows cover, its spans are ordered and none lies within the gap."""
    rows = [(lab, start, start + length) for lab, start, length in rows]
    found = mw.merge(
        [_segments("w0", [(lab, a / 10, b / 10) for lab, a, b in rows])], _windows([(0, 40)]), gap * STEP, 0
    )
    assert isinstance(found, Intervals)
    for label in "ab":
        mine = sorted((a, b) for lab, a, b in _rows(found) if lab == label)
        assert all(b0 + gap * STEP < a1 for (_, b0), (a1, _) in zip(mine, mine[1:], strict=False))
        for _, a, b in (r for r in rows if r[0] == label):
            assert any(s <= a * STEP and b * STEP <= e for s, e in mine)


@pytest.mark.logic
@SLOW
@given(
    st.lists(
        st.tuples(
            st.integers(0, 40),
            st.integers(1, 30),
            st.lists(st.tuples(st.sampled_from("ab"), st.integers(0, 30), st.integers(0, 9)), max_size=4),
        ),
        min_size=1,
        max_size=5,
    ),
    st.integers(0, 5),
)
def test_agreement_is_a_plain_count_of_the_windows(
    given: list[tuple[int, int, list[tuple[str, int, int]]]], gap: int
) -> None:
    """Property: the score is the count of the finding windows over the count of the covering ones, at most 1."""
    windows = _windows([(a, a + n) for a, n, _ in given])
    elements = [_segments(f"w{i}", [(lab, a, a + n) for lab, a, n in rows]) for i, (*_, rows) in enumerate(given)]
    merged = mw.merge(elements, windows, gap * NS_PER_S, 0, "agreement")
    assert isinstance(merged, Intervals)
    for label, start, end, share in _shares(merged):
        found = sum(
            any(lab == label and start <= at + a and at + a + n <= end for lab, a, n in rows) for at, _, rows in given
        )
        over = sum(at <= (start + end) / 2 <= at + n for at, n, _ in given)
        assert share == found / max(found, over)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.merge_windows::", "signal.merge_windows/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
