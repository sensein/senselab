"""`labels.check_rules`: written rules over measures, answered yes or no with one evidence row per rule.

The backend `numpy` and its worker (`load`, `handle`) are this module.
"""

import math
from collections.abc import Mapping
from typing import Any, Literal

import numpy
from pydantic import Field, field_validator, model_validator
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import DeclaredParams, TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

from senselab.signal.tasks import series
from senselab.untimed import UNTIMED

WORKER_MODULE = "senselab.labels.tasks.check_rules"
Statistic = Literal["count", "max", "min", "mean"]
Op = Literal[">", ">=", "<", "<=", "=="]


class Rule(DeclaredParams):
    """One rule: a statistic of `column` of `measure`, or of the spans themselves when `column` is None.

    `if_missing` is what the rule says when its measure is absent or has no measured value. `reason` names the
    rule, and is the label of its evidence row.
    """

    measure: str = Field(min_length=1, description="The name of the measure, one of `names`.", examples=["frames"])
    column: str | None = Field(
        default=None,
        min_length=1,
        description="The value column read, or None for the spans themselves.",
        examples=["level"],
    )
    statistic: Statistic = Field(
        description="Of a column: `count` of measured readings, `max`, `min` or `mean`. Of the spans themselves: "
        "`count` of spans, or `max`, `min` or `mean` of their durations in seconds.",
        examples=["mean"],
    )
    op: Op = Field(
        description="The comparison of the statistic with `value`, exact, with no tolerance.", examples=[">"]
    )
    value: float = Field(description="The finite number the statistic is compared with.", examples=[0.5])
    if_missing: bool = Field(
        description="What the rule says when its measure is absent or has no measured value.",
        examples=[False],
    )
    reason: str = Field(min_length=1, description="A short name for the rule, each rule once.", examples=["loud"])

    @model_validator(mode="after")
    def _value_is_finite(self) -> "Rule":
        if not math.isfinite(self.value):
            raise ValueError(f"rule {self.reason!r}: value {self.value!r} is not finite")
        return self


class CheckRulesParams(TaskParams):
    """Params of `labels.check_rules`: `names`, one for each measure in order, and the `rules` to apply."""

    names: tuple[str, ...] = Field(
        min_length=1,
        description="One name for each measure in `measures`, in order.",
        examples=[["frames", "turns"]],
        json_schema_extra={"contract_probe": ["first", "second"]},
    )
    rules: tuple[Rule, ...] = Field(
        min_length=1,
        description="The rules to apply; `answer` is true when any one fires.",
        examples=[
            [
                {
                    "measure": "frames",
                    "column": "level",
                    "statistic": "mean",
                    "op": ">",
                    "value": 0.5,
                    "if_missing": False,
                    "reason": "loud",
                }
            ]
        ],
        json_schema_extra={
            "contract_probe": [
                {
                    "measure": "first",
                    "column": "probe",
                    "statistic": "mean",
                    "op": ">=",
                    "value": 0.0,
                    "if_missing": False,
                    "reason": "probe",
                }
            ]
        },
    )

    @field_validator("names")
    @classmethod
    def _names_each_once(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not name for name in value):
            raise ValueError(f"names are non-empty, got {list(value)}")
        if len(set(value)) != len(value):
            raise ValueError(f"names are named once each, got {list(value)}")
        return value

    @model_validator(mode="after")
    def _rules_name_known_measures_once(self) -> "CheckRulesParams":
        seen: set[str] = set()
        for rule in self.rules:
            if rule.measure not in self.names:
                raise ValueError(f"rule {rule.reason!r}: measure {rule.measure!r} is not in names {list(self.names)}")
            if rule.reason in seen:
                raise ValueError(f"rule {rule.reason!r}: the reason is repeated")
            seen.add(rule.reason)
        return self


@task(
    name="labels.check_rules",
    version="1",
    kind="transform",
    absent={"measures": "accept"},
    by_position=("measures",),
)
class CheckRules:
    """Apply written rules to measures and answer yes or no, with the evidence for each rule.

    `measures` are `Intervals`, one per entry of `names`; an `Absent` element keeps its place and is not measured,
    so a rule on it fires exactly when its `if_missing` says so. A single number is one empty row on the `untimed`
    clock, as `metrics.asr_agreement` writes a recording. With a column, `count` counts the readings that are not
    NaN, and `max`, `min` and `mean` read only those; a NaN is not measured. With no column, `count` counts spans
    and the others read their durations in seconds. A column a present measure does not carry is refused, not
    treated as not measured. `answer` is true when any rule fires; comparisons are exact. `evidence` has one row
    per rule, in rule order, on the `untimed` clock: its label is the rule's `reason`, and its columns are `value`
    (NaN when not measured), `threshold`, `fired`, `missing` and `missing_count`, the number of NaN readings left
    out. `value` and `threshold` are in the unit of the column read, or seconds for span durations, and unitless
    for `count`; `evidence` carries `1` as the unit of every column, since `Intervals` holds one unit per column,
    not per row.
    """

    inputs = {"measures": list[Intervals]}
    outputs = {"answer": bool, "evidence": Intervals}
    Params = CheckRulesParams


@series.host_backend("labels.check_rules", WORKER_MODULE, requirements=("numpy",))
class Numpy:
    """The rules in numpy."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _compare(value: float, op: str, threshold: float) -> bool:
    """Return whether `value` stands to `threshold` as `op` says, exactly."""
    if op == ">":
        return value > threshold
    if op == ">=":
        return value >= threshold
    if op == "<":
        return value < threshold
    if op == "<=":
        return value <= threshold
    return value == threshold


def _column_values(rule: Rule, measure: Intervals) -> tuple[numpy.ndarray, int]:
    """Return the measured readings of `rule.column` in `measure`, and how many readings were NaN.

    Raises:
        ContentFault: if `measure` has no such column.
    """
    if measure.values is None or rule.column not in measure.value_names:
        raise ContentFault(
            f"rule {rule.reason!r}: measure {rule.measure!r} has no column {rule.column!r}; "
            f"its columns are {list(measure.value_names)}"
        )
    raw: numpy.ndarray = measure.values[:, measure.value_names.index(rule.column)]
    missing = int(numpy.isnan(raw).sum())
    return raw[~numpy.isnan(raw)], missing


def _read(rule: Rule, measure: Intervals | Absent) -> tuple[float | None, int]:
    """Return the statistic `rule` reads from `measure`, and the number of NaN readings left out.

    The statistic is None when the measure is absent or has no measured value. `count` of a present measure is
    always a value, including 0.
    """
    if isinstance(measure, Absent):
        return None, 0
    if rule.column is None:
        values = (measure.end_ns - measure.start_ns).astype(numpy.float64) / NS_PER_S
        missing = 0
    else:
        values, missing = _column_values(rule, measure)
    if rule.statistic == "count":
        return float(values.size), missing
    if not values.size:
        return None, missing
    return {"max": float(numpy.max(values)), "min": float(numpy.min(values)), "mean": float(numpy.mean(values))}[
        rule.statistic
    ], missing


def _evaluate(params: CheckRulesParams, measures: list[Intervals | Absent]) -> tuple[bool, Intervals]:
    """Return `answer` and `evidence` for `measures` under `params`, in rule order.

    Raises:
        ContentFault: if `names` and `measures` differ in length, or a present measure lacks a rule's column.
    """
    if len(params.names) != len(measures):
        raise ContentFault(f"{len(params.names)} names for {len(measures)} measures; one name for each, in order")
    by_name = dict(zip(params.names, measures, strict=True))
    values, fired, missing, missing_count = [], [], [], []
    for rule in params.rules:
        value, skipped = _read(rule, by_name[rule.measure])
        values.append(float("nan") if value is None else value)
        fired.append(rule.if_missing if value is None else _compare(value, rule.op, rule.value))
        missing.append(value is None)
        missing_count.append(skipped)
    evidence = Intervals(
        start_ns=numpy.zeros(len(params.rules), dtype=numpy.int64),
        end_ns=numpy.zeros(len(params.rules), dtype=numpy.int64),
        label=numpy.array([rule.reason for rule in params.rules], dtype=str),
        clock_id=UNTIMED,
        time_step_ns=1,
        value_names=("value", "threshold", "fired", "missing", "missing_count"),
        value_units=("1",) * 5,
        values=numpy.array(
            [
                [v, rule.value, float(f), float(m), float(c)]
                for v, f, m, c, rule in zip(values, fired, missing, missing_count, params.rules, strict=True)
            ],
            dtype=numpy.float64,
        ).reshape(len(params.rules), 5),
    )
    return any(fired), evidence


def _work(inputs: Mapping[str, Any], params: CheckRulesParams) -> dict[str, Any]:
    measures = [series.series_of(m) for m in inputs["measures"]]
    answer, evidence = _evaluate(params, measures)
    return {"answer": answer, "evidence": evidence}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"answer": ..., "evidence": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, CheckRulesParams, _work)
