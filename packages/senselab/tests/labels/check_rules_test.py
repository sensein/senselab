"""`labels.check_rules`: written rules over measures, answered yes or no with one evidence row per rule."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy
import pytest
from pydantic import ValidationError
from senselab.labels.tasks import check_rules
from senselab.signal.tasks.floor import FLOOR_DBFS
from senselab.signal.tasks.summarize import Stat
from senselab_core.kernel._base import Frozen
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.pipeline import Pipeline
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.audio_io import READER
from senselab_core.runtime.execution.results import Output
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.pools import served
from senselab_worker.faults import ContentFault

import senselab as sl

LOCK_RECORDS = packaged_lock_records("senselab")
NS = 1_000_000_000


def _intervals(
    starts: list[int],
    ends: list[int],
    values: list[list[float]] | numpy.ndarray | None = None,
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
    """Return one rule, the `mean` of column `level` of `frames` over 0.5 of unit `1`, with overrides applied."""
    rule: dict[str, Any] = {
        "measure": "frames",
        "column": "level",
        "statistic": "mean",
        "op": ">",
        "value": 0.5,
        "unit": None if overrides.get("statistic") == "count" else "1",
        "if_missing": False,
        "reason": "loud",
    }
    return {**rule, **overrides}


@pytest.mark.logic
def test_column_statistics_and_comparisons_with_evidence_for_each_rule() -> None:
    """Mean, max, min and count of a column are read, compared exactly, and reported row by row in rule order."""
    frames = _intervals([0, 1, 2], [1, 2, 3], [[0.2], [0.8], [0.4]], ("level",), ("1",))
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
    assert [label.split(":")[0] for label in evidence.label] == ["loud", "peak", "low", "three"]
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
            _rule(measure="turns", column=None, statistic="max", op=">", value=6.0, unit="s", reason="long-turn"),
            _rule(
                measure="turns", column=None, statistic="mean", op="<", value=4.0, unit="s", reason="short-on-average"
            ),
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
        rules=[
            _rule(
                measure="transcript",
                column="wer",
                statistic="mean",
                op=">",
                value=0.2,
                unit="ratio",
                reason="high-error",
            )
        ],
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

    `covered_fraction` is not a statistic, and a rule without `column` does not read the spans unasked.
    """
    for bad in (
        {"names": [], "rules": [_rule()]},
        {"names": ["frames", "frames"], "rules": [_rule()]},
        {"names": [""], "rules": [_rule()]},
        {"names": ["frames"], "rules": []},
        {"names": ["frames"], "rules": [_rule(statistic="covered_fraction")]},
        {"names": ["frames"], "rules": [_rule(op="!=")]},
        {"names": ["frames"], "rules": [{k: v for k, v in _rule().items() if k != "column"}]},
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
    """The same input gives the same answer whatever the order of the rules."""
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
    assert first["evidence"].label.tolist() == second["evidence"].label.tolist()[::-1]


@pytest.mark.logic
def test_each_evidence_row_is_labelled_by_its_whole_rule() -> None:
    """The evidence is read without the call: a label says the reason, the statistic, its source, and what with."""
    frames = _intervals([0], [1], [[0.2]], ("level",), ("dB",))
    turns = {"measure": "turns", "column": None}
    out = _run(
        [frames, Absent(cause_class="content", cause="no-speech")],
        names=["frames", "turns"],
        rules=[
            _rule(unit="dB"),
            _rule(**turns, statistic="count", op="<", value=2, reason="few-turns"),
            _rule(**turns, statistic="max", op=">=", value=30.0, unit="s", reason="long-turn"),
        ],
    )
    assert out["evidence"].label.tolist() == [
        "loud: mean of frames.level > 0.5 [dB]",
        "few-turns: count of turns < 2.0",
        "long-turn: max duration of turns >= 30.0 [s]",
    ]
    assert out["evidence"].value_units == ("as read", "as read", "1", "1", "1")


@pytest.mark.logic
@pytest.mark.parametrize("statistic", [s for s in Stat if s is not Stat.COUNT])
@pytest.mark.parametrize(
    ("readings", "unit"),
    [([], "1"), ([], "dB"), ([float("nan")] * 2, "1"), ([float("nan")] * 2, "dB"), ([FLOOR_DBFS] * 2, "dB")],
    ids=["empty", "empty-level", "nan", "nan-level", "floor"],
)
def test_if_missing_decides_when_nothing_was_measured(readings: list[float], statistic: Stat, unit: str) -> None:
    """In a column of any unit, for every statistic but `count`."""
    at = list(range(len(readings)))
    column = numpy.array(readings).reshape(-1, 1)
    frames = _intervals(at, [i + 1 for i in at], column, ("level",), (unit,))
    rules = [
        _rule(statistic=statistic, op="<", value=7.0, unit=unit, if_missing=said, reason=str(said))
        for said in (False, True)
    ]
    got = _evidence(_run([frames], names=["frames"], rules=rules))
    assert numpy.isnan(got["value"]).all() and got["missing"] == [1.0, 1.0] and got["fired"] == [0.0, 1.0]
    assert got["missing_count"] == [float(len(readings))] * 2


@pytest.mark.logic
def test_a_floor_held_in_float32_is_no_quiet_reading() -> None:
    """The float32 nearest to the floor is not the same number, and reads as the floor all the same."""
    frames = _intervals([0, 1], [1, 2], [[float(numpy.float32(FLOOR_DBFS))]] * 2, ("level",), ("dB",))
    got = _evidence(_run([frames], names=["frames"], rules=[_rule(op="<", value=-60.0, unit="dB")]))
    assert numpy.isnan(got["value"]).all() and (got["fired"], got["missing"]) == ([0.0], [1.0])


@pytest.mark.logic
def test_a_reading_at_the_floor_is_left_out_and_counted() -> None:
    """`min` is that of the readings with power, and `missing_count` says that there were others."""
    frames = _intervals([0, 1], [1, 2], [[-20.0], [FLOOR_DBFS]], ("level",), ("dB",))
    rule = _rule(statistic="min", op="<", value=-30.0, unit="dB")
    got = _evidence(_run([frames], names=["frames"], rules=[rule]))
    assert (got["value"], got["fired"], got["missing"], got["missing_count"]) == ([-20.0], [0.0], [0.0], [1.0])


@pytest.mark.logic
def test_a_rule_in_another_unit_than_its_column_is_refused_with_the_columns_unit() -> None:
    """A threshold in ms is not compared with seconds."""
    frames = _intervals([0], [1], [[0.2]], ("level",), ("s",))
    error = _refused([frames], names=["frames"], rules=[_rule(unit="ms")])
    assert isinstance(error, ContentFault) and "'loud'" in str(error)
    assert "in 'ms'" in str(error) and "in 's'" in str(error)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("wrong", "said"),
    [
        ({"unit": None}, "'loud'.*needs the unit"),
        ({"statistic": "count", "unit": "1"}, "'loud'.*no unit"),
        ({"column": None, "unit": "ms"}, "'loud'.*'s'"),
    ],
    ids=["none", "of-a-count", "of-durations"],
)
def test_a_rule_says_its_unit_unless_it_counts(wrong: dict[str, Any], said: str) -> None:
    """The refusal comes when the rule is written, and names it."""
    with pytest.raises(ValidationError, match=said):
        check_rules.Rule.model_validate(_rule(**wrong))


@pytest.mark.logic
@pytest.mark.parametrize("statistic", ["count", "mean"])
def test_the_spans_of_a_measure_without_times_are_not_read(statistic: str) -> None:
    """A single number on the `untimed` clock has no spans to count or to time."""
    rule = _rule(column=None, statistic=statistic, unit=None if statistic == "count" else "s")
    error = _refused([_single(0.4)], names=["frames"], rules=[rule])
    assert isinstance(error, ContentFault) and "'loud'" in str(error) and "'wer'" in str(error)


@pytest.mark.logic
def test_an_empty_measure_counts_zero_and_has_no_other_value() -> None:
    """No rows: `count` is a measured 0, and any other statistic is not measured."""
    empty = _intervals([], [], numpy.empty((0, 1)), ("level",), ("1",))
    out = _run(
        [empty],
        names=["frames"],
        rules=[
            _rule(column=column, statistic=statistic, unit=unit, op="==", value=0.0, reason=f"{column}-{statistic}")
            for column, of in (("level", "1"), (None, "s"))
            for statistic, unit in (("count", None), ("mean", of))
        ],
    )
    got = _evidence(out)
    assert got["missing"] == [0.0, 1.0, 0.0, 1.0] and got["fired"] == [1.0, 0.0, 1.0, 0.0]


def _resampled(name: str, rate: int) -> Pipeline:
    """Return a pipeline `name` that gives its audio at `rate`, so a result says which branch made it."""
    inner = Pipeline(name)
    series = inner.add(sl.signal.Resample(target_rate=rate), series=inner.input("audio", "Audio"))
    inner.output(series=series.out.series)
    return inner


@pytest.mark.contract
def test_the_answer_sends_each_recording_of_a_run_down_its_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run checks each recording's measure, and does the steps of `then` or of `otherwise` by its answer."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    pipeline = Pipeline("review")
    audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
    frames = pipeline.add(sl.signal.Qc(valid_range=(-0.5, 0.5)), series=audio)
    rule = check_rules.Rule.model_validate(_rule(column="ch0.out_of_range_fraction"))
    checked = pipeline.add(sl.labels.CheckRules(names=("frames",), rules=(rule,)), measures=[frames.out.measures])
    routed = pipeline.route(checked.out.answer, _resampled("t", 4000), otherwise=_resampled("o", 16000), audio=audio)
    after = pipeline.add(sl.signal.Channels(op="mean"), series=routed.out.series)
    pipeline.output(series=after.out.channels, answer=checked.out.answer, evidence=checked.out.evidence)
    levels = {"loud": 0.9, "quiet": 0.1}
    given = {n: {"audio": Audio.from_array(numpy.full((1, 8000), v, numpy.float32), 8000)} for n, v in levels.items()}
    with served(tmp_path / "pool") as (session, _), sl.use(pool=session, execution=session.profile):
        results = sl.run(pipeline, sl.Dataset.from_mapping(given))
    assert not results.failures, results.failures
    found = {record.id: output.outputs for record, output in results if isinstance(output, Output)}
    assert {name: held["answer"] for name, held in found.items()} == {"loud": True, "quiet": False}
    made = {name: from_wire_form(cast(dict[str, Any], held["series"])) for name, held in found.items()}
    assert {n: a.sampling_rate for n, a in made.items() if isinstance(a, Audio)} == {"loud": 4000, "quiet": 16000}
    assert len(results.table("evidence")) == 2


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
