"""`signal.spans`: union, intersection, difference, gap merging and duration filtering of intervals, in integer ns."""

import json
from pathlib import Path
from typing import Any

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab.signal.tasks import spans as algebra
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.audio_io import READER
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_worker.faults import ContentFault

LOCK_RECORDS = packaged_lock_records("senselab")
HERE = Path(__file__).resolve().parent
MEMBERS = HERE.parent / "consolidation" / "members.yaml"
GOLDEN = json.loads((HERE / "data" / "signal_qc_1x.json").read_text())
MS = 1_000_000
CLOCK = "clock:a"
SLOW = settings(max_examples=60, deadline=None)


def _ms(*pairs: tuple[int, int], clock: str = CLOCK, step: int = MS, labels: list[int] | None = None) -> Intervals:
    return Intervals(
        start_ns=numpy.array([a * MS for a, _ in pairs], dtype=numpy.int64),
        end_ns=numpy.array([b * MS for _, b in pairs], dtype=numpy.int64),
        label=numpy.arange(len(pairs), dtype=numpy.int64) if labels is None else numpy.array(labels, dtype=numpy.int64),
        clock_id=clock,
        time_step_ns=step,
    )


def _pairs(out: Intervals) -> list[tuple[int, int]]:
    return [(s // MS, e // MS) for s, e in zip(out.start_ns.tolist(), out.end_ns.tolist(), strict=True)]


def _direct(inputs: list[Intervals], **params: Any) -> Intervals:  # noqa: ANN401
    """Return the result of one call, without the `run` fixture, which hypothesis cannot take."""
    wired = [wire_form(i, READER) for i in inputs]
    [result] = algebra.handle(None, [{"id": "a", "inputs": {"spans": wired}}], {**params, "backend_params": {}})
    assert "error" not in result, result.get("error")
    out = from_wire_form(result["outputs"]["spans"])
    assert isinstance(out, Intervals)
    return out


def _call(run: Run, inputs: list[Intervals], **params: Any) -> Intervals:  # noqa: ANN401
    return run(algebra, params, spans=inputs)["spans"]  # type: ignore[no-any-return]


def _cells(pairs: list[tuple[int, int]]) -> set[int]:
    return {c for a, b in pairs for c in range(a, b)}


def _normal(pairs: list[tuple[int, int]]) -> bool:
    """Return whether `pairs` rise, are non-empty and neither overlap nor touch."""
    return all(a < b for a, b in pairs) and all(p[1] < q[0] for p, q in zip(pairs, pairs[1:], strict=False))


intervals = st.lists(st.tuples(st.integers(0, 40), st.integers(0, 12)).map(lambda t: (t[0], t[0] + t[1])), max_size=8)


@pytest.mark.logic
@SLOW
@given(a=intervals, b=intervals, c=intervals)
def test_span_algebra_properties(a: list[tuple[int, int]], b: list[tuple[int, int]], c: list[tuple[int, int]]) -> None:
    """Union, intersection and difference are the set operations on the cells the intervals cover, in normal form.

    Each result rises and never overlaps or touches; the operations are commutative where sets are; an interval held
    twice is held once; and with a third input `intersect` is the cells of all three and `subtract` removes both.
    """
    ia, ib, ic = (_ms(*p) for p in (a, b, c))
    union = _pairs(_direct([ia, ib], op="union"))
    meet = _pairs(_direct([ia, ib], op="intersect"))
    less = _pairs(_direct([ia, ib], op="subtract"))
    assert all(_normal(x) for x in (union, meet, less))
    assert _cells(union) == _cells(a) | _cells(b) and _cells(meet) == _cells(a) & _cells(b)
    assert _cells(less) == _cells(a) - _cells(b)
    assert union == _pairs(_direct([ib, ia], op="union")) and meet == _pairs(_direct([ib, ia], op="intersect"))
    assert union == _pairs(_direct([ia, ia, ib], op="union"))
    assert _cells(_pairs(_direct([ia, ib, ic], op="intersect"))) == _cells(a) & _cells(b) & _cells(c)
    assert _cells(_pairs(_direct([ia, ib, ic], op="subtract"))) == _cells(a) - _cells(b) - _cells(c)
    assert len(_cells(union)) + len(_cells(meet)) == len(_cells(a)) + len(_cells(b))


@pytest.mark.logic
@SLOW
@given(a=intervals, gap=st.integers(0, 8))
def test_merge_gaps_joins_intervals_apart_by_at_most_the_gap_and_keeps_the_rest_apart(
    a: list[tuple[int, int]], gap: int
) -> None:
    """After `merge_gaps` consecutive spans are more than `gap_s` apart, and every input is inside one result."""
    out = _pairs(_direct([_ms(*a)], op="merge_gaps", gap_s=gap / 1000.0))
    assert all(q[0] - p[1] > gap for p, q in zip(out, out[1:], strict=False))
    assert all(any(s <= x and y <= e for s, e in out) for x, y in a)


@pytest.mark.logic
@SLOW
@given(a=intervals, minimum=st.integers(0, 10))
def test_min_duration_keeps_exactly_the_intervals_that_last_that_long_with_their_labels_and_values(
    a: list[tuple[int, int]], minimum: int
) -> None:
    """The filter keeps the rows lasting at least `duration_s`, whole, in order, with their labels and value columns."""
    values = numpy.arange(len(a), dtype=numpy.float64).reshape(-1, 1) if a else numpy.empty((0, 1))
    source = _ms(*a, labels=list(range(10, 10 + len(a))))
    valued = Intervals(
        start_ns=source.start_ns,
        end_ns=source.end_ns,
        label=source.label,
        clock_id=CLOCK,
        time_step_ns=MS,
        value_names=("v",),
        value_units=("dB",),
        values=values,
    )
    out = _direct([valued], op="min_duration", duration_s=minimum / 1000.0)
    keep = [i for i, (x, y) in enumerate(a) if y - x >= minimum]
    assert _pairs(out) == [a[i] for i in keep] and out.label.tolist() == [10 + i for i in keep]
    assert out.values is not None and out.values[:, 0].tolist() == [float(i) for i in keep]
    assert out.value_names == ("v",) and out.value_units == ("dB",)


@pytest.mark.logic
def test_known_answers_of_each_operation(run: Run) -> None:
    """Hand-worked cases: touching intervals are one, nothing in is nothing out, labels follow the first row."""
    a = _ms((0, 10), (20, 30), (30, 35), labels=[7, 8, 9])
    b = _ms((5, 25), (33, 40))
    assert _pairs(_call(run, [a, b], op="union")) == [(0, 40)]
    assert _pairs(_call(run, [a, b], op="intersect")) == [(5, 10), (20, 25), (33, 35)]
    less = _call(run, [a, b], op="subtract")
    assert _pairs(less) == [(0, 5), (25, 33)] and less.label.tolist() == [7, 8]
    assert _pairs(_call(run, [a, _ms()], op="intersect")) == []
    assert _pairs(_call(run, [a], op="merge_gaps", gap_s=0.0)) == [(0, 10), (20, 35)]
    assert _pairs(_call(run, [a], op="merge_gaps", gap_s=0.01)) == [(0, 35)]
    assert _call(run, [a], op="merge_gaps", gap_s=0.01).label.tolist() == [7]


@pytest.mark.logic
def test_text_labels_follow_their_rows_through_every_operation(run: Run) -> None:
    """Labels are carried, not computed: speaker names survive a union, an intersection, a difference and a merge."""
    a = _ms((0, 10), (20, 30), (30, 35))
    a = a.model_copy(update={"label": numpy.array(["ada", "bo", "cy"])})
    b = _ms((5, 25))
    assert _call(run, [a, b], op="union").label.tolist() == ["ada"]
    assert _call(run, [a, b], op="intersect").label.tolist() == ["ada", "bo"]
    assert _call(run, [a, b], op="subtract").label.tolist() == ["ada", "bo"]
    assert _call(run, [a], op="merge_gaps", gap_s=0.0).label.tolist() == ["ada", "bo"]


@pytest.mark.logic
def test_the_result_is_on_the_clock_of_the_inputs_at_their_coarsest_step(run: Run) -> None:
    """Both inputs name one clock; the result keeps it and the larger `time_step_ns`."""
    out = _call(run, [_ms((0, 5), step=MS), _ms((3, 9), step=4 * MS)], op="union")
    assert out.clock_id == CLOCK and out.time_step_ns == 4 * MS and _pairs(out) == [(0, 9)]


@pytest.mark.logic
def test_inputs_on_other_clocks_or_in_the_wrong_number_are_refused(refused: Refused) -> None:
    """Spans on two clocks cannot be combined; a gap or duration needs exactly one input; none at all is refused."""
    a, b = _ms((0, 5)), _ms((0, 5), clock="clock:b")
    error = refused(algebra, {"op": "union"}, spans=[a, b])
    assert isinstance(error, ContentFault) and "clock" in str(error)
    for op, extra in (("merge_gaps", {"gap_s": 0.0}), ("min_duration", {"duration_s": 0.0})):
        error = refused(algebra, {"op": op, **extra}, spans=[a, a])
        assert isinstance(error, ContentFault) and "one" in str(error)
    assert isinstance(refused(algebra, {"op": "subtract"}, spans=[]), ContentFault)


@pytest.mark.logic
def test_a_label_param_names_every_row_of_the_operations_that_keep_the_first_label(run: Run) -> None:
    """`label` replaces the carried labels of union, intersect, subtract and merge_gaps, whatever the inputs' own."""
    a = _ms((0, 10), (20, 30), (30, 35))
    a = a.model_copy(update={"label": numpy.array(["ada", "bo", "cy"])})
    b = _ms((5, 25))
    assert _call(run, [a, b], op="union", label="voice").label.tolist() == ["voice"]
    assert _call(run, [a, b], op="intersect", label="voice").label.tolist() == ["voice", "voice"]
    assert _call(run, [a, b], op="subtract", label="voice").label.tolist() == ["voice", "voice"]
    assert _call(run, [a], op="merge_gaps", gap_s=0.0, label="voice").label.tolist() == ["voice", "voice"]
    assert _call(run, [_ms((0, 4), (8, 9))], op="union", label="v").label.tolist() == ["v", "v"]
    assert _call(run, [a, b], op="union").label.tolist() == ["ada"]


@pytest.mark.logic
def test_min_duration_keeps_its_rows_labels_and_refuses_a_label() -> None:
    """`min_duration` keeps whole rows with their labels, so a `label` is refused; so is an empty one."""
    for bad in (
        {"op": "min_duration", "duration_s": 0.1, "label": "voice"},
        {"op": "union", "label": ""},
    ):
        with pytest.raises(ValidationError):
            algebra.SpansParams.model_validate(bad)
    algebra.SpansParams.model_validate({"op": "union", "label": "voice"})


@pytest.mark.logic
def test_params_name_what_each_operation_needs() -> None:
    """`merge_gaps` needs `gap_s`, `min_duration` needs `duration_s`, and the set operations take neither."""
    for bad in (
        {"op": "merge_gaps"},
        {"op": "min_duration"},
        {"op": "union", "gap_s": 1.0},
        {"op": "union", "duration_s": 1.0},
        {"op": "merge_gaps", "gap_s": -1.0},
        {"op": "merge_gaps", "gap_s": 1.0, "duration_s": 1.0},
        {"op": "intersection"},
    ):
        with pytest.raises(ValidationError):
            algebra.SpansParams.model_validate(bad)
    algebra.SpansParams.model_validate({"op": "merge_gaps", "gap_s": 0.0})


@pytest.mark.logic
def test_zero_length_intervals_are_no_cells_in_the_set_operations_and_points_in_merge_gaps(run: Run) -> None:
    """An empty interval adds nothing to a union and is itself a point that `merge_gaps` can join."""
    a = _ms((5, 5), (10, 12))
    assert _pairs(_call(run, [a], op="union")) == [(10, 12)]
    assert _pairs(_call(run, [a], op="merge_gaps", gap_s=0.0)) == [(5, 5), (10, 12)]
    assert _pairs(_call(run, [a], op="merge_gaps", gap_s=0.005)) == [(5, 12)]


def _member(name: str) -> Any:  # noqa: ANN401
    (member,) = [m for g in load_inventory(MEMBERS).groups for m in g.members if m.name == name]
    return member


@pytest.mark.logic
def test_member_group_extents_into_runs_parity(run: Run) -> None:
    """1.x `group_extents_into_runs` is `merge_gaps` with no gap: the same runs, each labelled by its first member."""
    member = _member("group_extents_into_runs")
    assert (member.task, member.status) == ("signal.spans", "ported")
    extents = GOLDEN["group_extents_into_runs"]["extents"]
    source = Intervals(
        start_ns=numpy.array([round(a * 1e9) for a, _ in extents], dtype=numpy.int64),
        end_ns=numpy.array([round(b * 1e9) for _, b in extents], dtype=numpy.int64),
        label=numpy.arange(len(extents), dtype=numpy.int64),
        clock_id=CLOCK,
        time_step_ns=MS,
    )
    out = _call(run, [source], **{k: v for k, v in member.params.items() if v is not None})
    runs = GOLDEN["group_extents_into_runs"]["runs"]
    assert [(s / 1e9, e / 1e9) for s, e in zip(out.start_ns.tolist(), out.end_ns.tolist(), strict=True)] == [
        (a, b) for a, b, _ in runs
    ]
    assert out.label.tolist() == [m[0] for _, _, m in runs]


@pytest.mark.logic
def test_defaults_declared_per_member() -> None:
    """Each ported member's params are values of the task's params; the carried 1.x gap is none."""
    for name in ("group_extents_into_runs",):
        member = _member(name)
        algebra.SpansParams.model_validate({k: v for k, v in member.params.items() if v is not None})
        assert member.former_defaults == {}
    assert _member("plan_redactions").owner == "29a"
    for name in ("speaker_share_merge", "speaker_share_subtract"):
        assert (_member(name).status, _member(name).owner) == ("not migrated", "not migrated")


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.spans::", "signal.spans/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
