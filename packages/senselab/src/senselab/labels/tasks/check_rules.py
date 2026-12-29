"""`labels.check_rules`: written rules over measures, answered yes or no with one evidence row per rule.

The backend `numpy` and its worker (`load`, `handle`) are this module.
"""

import math
import operator
from collections.abc import Callable, Mapping
from typing import Any, Literal

import numpy
from pydantic import Field, field_validator, model_validator
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import DeclaredParams, TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

from senselab.signal.tasks import series
from senselab.signal.tasks.summarize import LEVEL_UNITS, Stat, statistic
from senselab.untimed import UNTIMED

WORKER_MODULE = "senselab.labels.tasks.check_rules"
Op = Literal[">", ">=", "<", "<=", "=="]
COMPARISONS: Mapping[Op, Callable[[float, float], bool]] = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
}
AS_READ = "as read"
"""The unit of the evidence columns whose rows are in different units, each named in the row's label."""
SECONDS = "s"
"""The unit of the duration of a span."""
EVIDENCE = {"value": AS_READ, "threshold": AS_READ, "fired": "1", "missing": "1", "missing_count": "1"}
"""The unit of each evidence column."""


class Rule(DeclaredParams):
    """One rule: a statistic of `column` of `measure`, or of the spans themselves when `column` is None.

    `if_missing` is what the rule says when its measure is absent or has no measured value. `reason` names the rule.
    """

    measure: str = Field(min_length=1, description="The name of the measure, one of `names`.", examples=["frames"])
    column: str | None = Field(
        min_length=1,
        description="The value column read, or None for the spans themselves.",
        examples=["level"],
    )
    statistic: Stat = Field(
        description="A statistic of `signal.summarize`: of the column's readings, or of the spans' durations in "
        "seconds. `count` is of the measured readings, or of the spans.",
        examples=["mean"],
    )
    op: Op = Field(
        description="The comparison of the statistic with `value`, exact, with no tolerance.", examples=[">"]
    )
    value: float = Field(description="The finite number the statistic is compared with.", examples=[0.5])
    unit: str | None = Field(
        default=None,
        min_length=1,
        description="The unit of `value`, required but for a `count`, which has none. It must be the column's own "
        "unit, or `s` for the spans' durations.",
        examples=["dB"],
    )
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

    @model_validator(mode="after")
    def _unit_is_said_but_of_a_count(self) -> "Rule":
        if self.statistic is Stat.COUNT:
            if self.unit is not None:
                raise ValueError(f"rule {self.reason!r}: a count has no unit, got {self.unit!r}")
        elif self.unit is None:
            raise ValueError(f"rule {self.reason!r}: value {self.value!r} needs the unit of what it is compared with")
        elif self.column is None and self.unit != SECONDS:
            raise ValueError(f"rule {self.reason!r}: durations are in {SECONDS!r}, got the unit {self.unit!r}")
        return self

    def __str__(self) -> str:
        """Return the rule in one line: its reason, its statistic, what that is of, the comparison and the unit."""
        of = self.measure if self.column is None else f"{self.measure}.{self.column}"
        durations = " duration" if self.column is None and self.statistic is not Stat.COUNT else ""
        unit = "" if self.unit is None else f" [{self.unit}]"
        return f"{self.reason}: {self.statistic}{durations} of {of} {self.op} {self.value}{unit}"


class CheckRulesParams(TaskParams):
    """Params of `labels.check_rules`: `names`, one for each measure in order, and the `rules` to apply."""

    names: tuple[str, ...] = Field(
        min_length=1,
        description="One name for each measure in `measures`, in order.",
        examples=[["turns"]],
        json_schema_extra={"contract_probe": ["first", "second"]},
    )
    rules: tuple[Rule, ...] = Field(
        min_length=1,
        description="The rules to apply; `answer` is true when any one fires.",
        examples=[
            [
                {
                    "measure": "turns",
                    "column": None,
                    "statistic": "count",
                    "op": "==",
                    "value": 0,
                    "if_missing": True,
                    "reason": "no-speech",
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
                    "unit": "1",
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

    `measures` are `Intervals`, one per entry of `names`, in order. `answer` is true when any rule fires. A rule reads
    one statistic of a column, over the readings that `signal.summarize` reads: a missing one (NaN) is left out, and so
    is one of a `dB` or `dBFS` column at the floor, which had no power. With no `column` it reads the spans: their
    `count`, or their durations in seconds. When its measure is `Absent`, or no reading is left, a rule fires as its
    `if_missing` says; a `count` over a measure that is there is always a value, then 0. A column that a measure does
    not carry is refused, and so are a rule in another unit than its column and the spans of a measure on the `untimed`
    clock, which has none.

    `evidence` has one row per rule, in rule order, on the `untimed` clock, labeled with the whole rule, such as
    `loud: mean of frames.level > 0.5 [dB]`. Its columns are `value` (NaN when not measured) and `threshold`, both in
    the unit the label gives, whether the rule `fired`, whether its value was `missing`, and `missing_count`, how many
    readings were left out.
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


def _read(rule: Rule, measure: Intervals | Absent) -> tuple[float, int]:
    """Return the statistic `rule` reads from `measure`, NaN when it has none, and how many readings it left out.

    Raises:
        ContentFault: if `measure` has no column `rule.column`, or it is in another unit, or `measure` has no spans.
    """
    if isinstance(measure, Absent):
        return math.nan, 0
    if rule.column is None:
        if measure.clock_id == UNTIMED:
            raise ContentFault(
                f"rule {rule.reason!r}: measure {rule.measure!r} has no spans, only values; "
                f"name one of its columns {list(measure.value_names)}"
            )
        return statistic((measure.end_ns - measure.start_ns) / NS_PER_S, rule.statistic, level=False), 0
    if measure.values is None or rule.column not in measure.value_names:
        raise ContentFault(
            f"rule {rule.reason!r}: measure {rule.measure!r} has no column {rule.column!r}; "
            f"its columns are {list(measure.value_names)}"
        )
    at = measure.value_names.index(rule.column)
    readings, unit = measure.values[:, at], measure.value_units[at]
    if rule.unit not in (None, unit):
        raise ContentFault(
            f"rule {rule.reason!r}: its value is in {rule.unit!r}, but {rule.measure}.{rule.column} is in {unit!r}"
        )
    level = unit in LEVEL_UNITS
    measured = int(statistic(readings, Stat.COUNT, level))
    has_value = measured > 0 or rule.statistic is Stat.COUNT
    return statistic(readings, rule.statistic, level) if has_value else math.nan, readings.size - measured


def _work(inputs: Mapping[str, Any], params: CheckRulesParams) -> dict[str, Any]:
    """Return `answer` and `evidence` for the item's measures.

    Raises:
        ContentFault: if `names` and `measures` differ in length, or a measure does not carry what a rule reads.
    """
    measures = [series.series_of(m) for m in inputs["measures"]]
    if len(params.names) != len(measures):
        raise ContentFault(f"{len(params.names)} names for {len(measures)} measures; one name for each, in order")
    by_name = dict(zip(params.names, measures, strict=True))
    rows = []
    for rule in params.rules:
        value, left_out = _read(rule, by_name[rule.measure])
        missing = math.isnan(value)
        fired = rule.if_missing if missing else COMPARISONS[rule.op](value, rule.value)
        rows.append((value, rule.value, fired, missing, left_out))
    evidence = Intervals(
        start_ns=numpy.zeros(len(rows), dtype=numpy.int64),
        end_ns=numpy.zeros(len(rows), dtype=numpy.int64),
        label=numpy.array([str(rule) for rule in params.rules]),
        clock_id=UNTIMED,
        time_step_ns=1,
        value_names=tuple(EVIDENCE),
        value_units=tuple(EVIDENCE.values()),
        values=numpy.array(rows, dtype=numpy.float64),
    )
    return {"answer": any(fired for _, _, fired, _, _ in rows), "evidence": evidence}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"answer": ..., "evidence": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, CheckRulesParams, _work)
