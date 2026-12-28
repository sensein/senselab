"""`labels.check_rules`: written rules over measures, answered yes or no with one evidence row per rule."""

from collections.abc import Sequence
from typing import Any

import numpy
import pytest
from pydantic import ValidationError
from senselab.labels.tasks import check_rules
from senselab_core.kernel._base import Frozen
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.pipeline import Pipeline
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.audio_io import READER
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault

import senselab as sl

LOCK_RECORDS = packaged_lock_records("senselab")
NS = 1_000_000_000


def _intervals(
    starts: list[int],
    ends: list[int],
    values: list[list[float]] | None = None,
    names: tuple[str, ...] = (),
    units: tuple[str, ...] = (),
) -> Intervals:
    """Return spans in whole seconds, with one value column per entry of `names` when `values` is given."""
    return Intervals(
        start_ns=numpy.array(starts, dtype=numpy.int64) * NS,
        end_ns=numpy.array(ends, dtype=numpy.int64) * NS,
        label=numpy.arange(len(starts), dtype=numpy.int64),
        clock_id="clock:a",
        time_step_ns=NS // 10,
        value_names=names,
        value_units=units,
        values=None if values is None else numpy.array(values, dtype=numpy.float64),
    )


def _single(value: float, name: str = "wer", unit: str = "ratio") -> Intervals:
    """Return one number as one empty row on the `untimed` clock, as `metrics.asr_agreement` writes a recording."""
    return Intervals(
        start_ns=numpy.array([0], dtype=numpy.int64),
        end_ns=numpy.array([0], dtype=numpy.int64),
        label=numpy.array(["recording"]),
        clock_id="untimed",
        time_step_ns=1,
        value_names=(name,),
        value_units=(unit,),
        values=numpy.array([[value]], dtype=numpy.float64),
    )


def _run(measures: Sequence[Intervals | Absent], **params: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return the decoded outputs of one worker call, or raise its error."""
    wired = [wire_form(m, READER) if isinstance(m, Frozen) else m for m in measures]
    [result] = check_rules.handle(None, [{"id": "a", "inputs": {"measures": wired}}], {**params, "backend_params": {}})
    if "error" in result:
        raise result["error"]
    return {
        port: (from_wire_form(form) if isinstance(form, dict) else form) for port, form in result["outputs"].items()
    }


def _refused(measures: Sequence[Intervals | Absent], **params: Any) -> BaseException:  # noqa: ANN401
    """Return the error of one worker call that gives no outputs."""
    wired = [wire_form(m, READER) if isinstance(m, Frozen) else m for m in measures]
    [result] = check_rules.handle(None, [{"id": "a", "inputs": {"measures": wired}}], {**params, "backend_params": {}})
    assert "outputs" not in result, result
    error = result["error"]
    assert isinstance(error, BaseException)
    return error


def _evidence(out: dict[str, Any]) -> dict[str, list[float]]:
    """Return the evidence columns of a run, by name."""
    evidence = out["evidence"]
    assert isinstance(evidence, Intervals) and evidence.values is not None
    return {name: evidence.values[:, i].tolist() for i, name in enumerate(evidence.value_names)}


def _rule(**overrides: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return one rule, the `mean` of column `level` of `frames` over 0.5, with overrides applied."""
    rule: dict[str, Any] = {
        "measure": "frames",
        "column": "level",
        "statistic": "mean",
        "op": ">",
        "value": 0.5,
        "if_missing": False,
        "reason": "loud",
    }
    return {**rule, **overrides}


@pytest.mark.logic
def test_column_statistics_and_comparisons_with_evidence_for_each_rule() -> None:
    """Mean, max, min and count of a column are read, compared exactly, and reported row by row in rule order."""
    frames = _intervals([0, 1, 2], [1, 2, 3], [[0.2], [0.8], [0.4]], ("level",), ("ratio",))
    out = _run(
        [frames],
        names=["frames"],
        rules=[
            _rule(),
            _rule(statistic="max", op=">=", value=0.8, reason="peak"),
            _rule(statistic="min", op="<", value=0.2, reason="low"),
            _rule(statistic="count", op="==", value=3.0, reason="three"),
        ],
    )
    assert out["answer"] is True
    evidence = out["evidence"]
    assert isinstance(evidence, Intervals)
    assert evidence.label.tolist() == ["loud", "peak", "low", "three"]
    assert evidence.start_ns.tolist() == [0, 0, 0, 0] and evidence.end_ns.tolist() == [0, 0, 0, 0]
    assert evidence.clock_id == "untimed" and evidence.time_step_ns == 1
    assert evidence.value_names == ("value", "threshold", "fired", "missing", "missing_count")
    got = _evidence(out)
    assert got["value"] == [pytest.approx(0.4666666667), 0.8, 0.2, 3.0]
    assert got["threshold"] == [0.5, 0.8, 0.2, 3.0]
    assert got["fired"] == [0.0, 1.0, 0.0, 1.0] and got["missing"] == [0.0] * 4
    assert got["missing_count"] == [0.0] * 4


@pytest.mark.logic
def test_span_statistics_read_count_and_durations_in_seconds() -> None:
    """With no column the statistics are of the spans themselves: their count and their durations in seconds."""
    turns = _intervals([0, 3, 10], [2, 10, 12])
    out = _run(
        [turns],
        names=["turns"],
        rules=[
            _rule(measure="turns", column=None, statistic="count", op=">=", value=3.0, reason="three-turns"),
            _rule(measure="turns", column=None, statistic="max", op=">", value=6.0, reason="long-turn"),
            _rule(measure="turns", column=None, statistic="mean", op="<", value=4.0, reason="short-on-average"),
        ],
    )
    assert out["answer"] is True
    got = _evidence(out)
    assert got["value"] == [3.0, 7.0, pytest.approx(11 / 3)] and got["fired"] == [1.0, 1.0, 1.0]
    assert got["missing"] == [0.0] * 3 and got["missing_count"] == [0.0] * 3


@pytest.mark.logic
def test_a_single_number_is_one_empty_row_on_the_untimed_clock() -> None:
    """A transcript error rate, one `Intervals` row with no time, is read like any other column."""
    out = _run(
        [_single(0.42)],
        names=["transcript"],
        rules=[_rule(measure="transcript", column="wer", statistic="mean", op=">", value=0.2, reason="high-error")],
    )
    assert out["answer"] is True
    assert _evidence(out)["value"] == [0.42]


@pytest.mark.logic
def test_an_absent_measure_is_not_measured_and_fires_only_when_if_missing_says_so() -> None:
    """An `Absent` element keeps its place in `names`; its rules read no value, and `if_missing` decides them."""
    absent = Absent(cause_class="content", cause="not-requested")
    out = _run(
        [absent],
        names=["frames"],
        rules=[
            _rule(if_missing=False, reason="loud"),
            _rule(if_missing=True, reason="no-frames"),
        ],
    )
    assert out["answer"] is True
    got = _evidence(out)
    assert all(numpy.isnan(v) for v in got["value"])
    assert got["fired"] == [0.0, 1.0] and got["missing"] == [1.0, 1.0] and got["missing_count"] == [0.0, 0.0]
    assert _run([absent], names=["frames"], rules=[_rule()])["answer"] is False


@pytest.mark.logic
def test_nan_readings_are_not_measured_and_are_counted_in_the_evidence() -> None:
    """NaN values leave every statistic and `count`, and `missing_count` says how many there were."""
    frames = _intervals([0, 1, 2, 3], [1, 2, 3, 4], [[1.0], [float("nan")], [3.0], [float("nan")]], ("level",), ("1",))
    out = _run(
        [frames],
        names=["frames"],
        rules=[
            _rule(statistic="mean", reason="mean-of-two"),
            _rule(statistic="count", op="==", value=2.0, reason="two-measured"),
            _rule(statistic="max", op=">", value=3.0, reason="peak"),
        ],
    )
    assert out["answer"] is True
    got = _evidence(out)
    assert got["value"] == [2.0, 2.0, 3.0] and got["fired"] == [1.0, 1.0, 0.0]
    assert got["missing"] == [0.0] * 3 and got["missing_count"] == [2.0, 2.0, 2.0]


@pytest.mark.logic
def test_a_column_with_only_nan_is_not_measured_but_its_count_is_zero() -> None:
    """No measured reading gives no value for `mean`; `count` still counts the readings there are, which is none."""
    frames = _intervals([0, 1], [1, 2], [[float("nan")], [float("nan")]], ("level",), ("1",))
    out = _run(
        [frames],
        names=["frames"],
        rules=[
            _rule(if_missing=True, reason="mean-missing"),
            _rule(statistic="count", op="==", value=0.0, reason="none-measured"),
        ],
    )
    assert out["answer"] is True
    got = _evidence(out)
    assert numpy.isnan(got["value"][0]) and got["missing"] == [1.0, 0.0] and got["fired"] == [1.0, 1.0]
    assert got["missing_count"] == [2.0, 2.0]


@pytest.mark.logic
def test_a_column_missing_in_present_data_is_an_error_naming_the_rule() -> None:
    """A column the data does not carry is refused, not treated as not measured; so are values without columns."""
    frames = _intervals([0], [1], [[0.1]], ("level",), ("1",))
    bare = _intervals([0], [1])
    for measures in ([frames], [bare]):
        error = _refused(measures, names=["frames"], rules=[_rule(column="hum", reason="hum-rule")])
        assert isinstance(error, ContentFault) and "hum-rule" in str(error) and "hum" in str(error)


@pytest.mark.logic
def test_params_refuse_an_unknown_measure_a_repeated_reason_and_a_non_finite_value_naming_the_rule() -> None:
    """At setup, a rule naming no measure, a reason used twice, or a value that is not finite is refused by name."""
    with pytest.raises(ValidationError, match="no-such-rule"):
        check_rules.CheckRulesParams.model_validate(
            {"names": ["frames"], "rules": [_rule(measure="other", reason="no-such-rule")]}
        )
    with pytest.raises(ValidationError, match="loud"):
        check_rules.CheckRulesParams.model_validate(
            {"names": ["frames"], "rules": [_rule(reason="loud"), _rule(statistic="count", reason="loud")]}
        )
    for bad_value in (float("inf"), float("nan")):
        with pytest.raises(ValidationError, match="loud"):
            check_rules.CheckRulesParams.model_validate(
                {"names": ["frames"], "rules": [_rule(value=bad_value, reason="loud")]}
            )


@pytest.mark.logic
def test_params_refuse_empty_or_repeated_names_empty_rules_and_unknown_statistics() -> None:
    """Names are at least one, each once and non-empty; rules are at least one.

    `covered_fraction` is not a statistic.
    """
    for bad in (
        {"names": [], "rules": [_rule()]},
        {"names": ["frames", "frames"], "rules": [_rule()]},
        {"names": [""], "rules": [_rule()]},
        {"names": ["frames"], "rules": []},
        {"names": ["frames"], "rules": [_rule(statistic="covered_fraction")]},
        {"names": ["frames"], "rules": [_rule(op="!=")]},
    ):
        with pytest.raises(ValidationError):
            check_rules.CheckRulesParams.model_validate(bad)
    check_rules.CheckRulesParams.model_validate({"names": ["frames"], "rules": [_rule()]})


@pytest.mark.logic
def test_names_must_be_one_for_each_measure_given() -> None:
    """At run time, `names` and `measures` are the same length, in order, or the call is refused."""
    error = _refused([_single(0.1)], names=["one", "two"], rules=[_rule(measure="one", column="wer")])
    assert isinstance(error, ContentFault) and "names" in str(error)


@pytest.mark.logic
def test_rule_order_changes_only_the_evidence_order_not_the_answer() -> None:
    """The same input gives the same answer whatever the order of the rules, and each run repeats exactly."""
    frames = _intervals([0, 1], [1, 2], [[0.9], [0.1]], ("level",), ("1",))
    first = _run(
        [frames],
        names=["frames"],
        rules=[_rule(op=">", value=0.5, reason="high"), _rule(statistic="count", op="==", value=2.0, reason="two")],
    )
    second = _run(
        [frames],
        names=["frames"],
        rules=[_rule(statistic="count", op="==", value=2.0, reason="two"), _rule(op=">", value=0.5, reason="high")],
    )
    assert first["answer"] is second["answer"] is True
    assert first["evidence"].label.tolist() == ["high", "two"] and second["evidence"].label.tolist() == ["two", "high"]
    again = _run(
        [frames],
        names=["frames"],
        rules=[_rule(op=">", value=0.5, reason="high"), _rule(statistic="count", op="==", value=2.0, reason="two")],
    )
    assert again["answer"] == first["answer"] and again["evidence"].values.tolist() == first["evidence"].values.tolist()


@pytest.mark.logic
def test_the_answer_gates_a_route_in_a_pipeline() -> None:
    """`answer` is a `bool` output, so a `route` takes it as its gate, beside the `evidence` it carries along."""

    def branch(name: str) -> Pipeline:
        inner = Pipeline(name)
        spans = inner.add(sl.signal.Spans(op="union"), spans=inner.input("measures", "list[Intervals]"))
        inner.output(spans=spans.out.spans)
        return inner

    pipeline = Pipeline("review")
    measures = pipeline.input("measures", "list[Intervals]")
    checked = pipeline.add(
        sl.labels.CheckRules(names=("frames",), rules=(check_rules.Rule.model_validate(_rule()),)),
        measures=measures,
    )
    routed = pipeline.route(checked.out.answer, branch("then"), otherwise=branch("otherwise"), measures=measures)
    pipeline.output(spans=routed.out.spans, evidence=checked.out.evidence)
    listing = pipeline.listing()
    assert "case then when check_rules.answer" in listing and "otherwise" in listing
    assert pipeline.graph().inputs == {"measures": "list[Intervals]"}


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("labels.check_rules::", "labels.check_rules/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
