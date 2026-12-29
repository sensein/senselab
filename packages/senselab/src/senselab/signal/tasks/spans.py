"""`signal.spans`: the algebra of intervals on one clock: union, intersection, difference, gap merging, duration filter.

The backend `numpy` and its worker (`load`, `handle`) are this module; `merged`, `meet` and `minus` are the operations
on normal form (sorted, non-empty, neither overlapping nor touching) in integer ns.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy
from pydantic import Field, model_validator
from senselab_core.kernel.declare import InputsAgree, TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_worker.faults import ContentFault

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.signal.tasks.spans"
Op = Literal["union", "intersect", "subtract", "merge_gaps", "min_duration"]
Normal = tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
"""The start, end and label of each interval, as int64 arrays."""


class SpansParams(TaskParams):
    """Params of `signal.spans`: the `op`, and for `merge_gaps` the `gap_s`, for `min_duration` the `duration_s`."""

    op: Op = Field(
        description="`union`, `intersect` and `subtract` (the first input less the others) combine the inputs as sets; "
        "`merge_gaps` joins intervals apart by at most `gap_s`; `min_duration` keeps those lasting at least "
        "`duration_s`.",
        examples=["union"],
        json_schema_extra={"contract_probe": "union"},
    )
    gap_s: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="The widest gap `merge_gaps` closes, in seconds; 0 joins intervals that touch or overlap.",
        examples=[0.25],
    )
    duration_s: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="The shortest interval `min_duration` keeps, in seconds.",
        examples=[0.15],
    )

    label: str | None = Field(
        default=None,
        min_length=1,
        description="The label of every result row of `union`, `intersect`, `subtract` and `merge_gaps`; with none, "
        "the label of the first interval that contributed. `min_duration` keeps its rows' labels and refuses it.",
        examples=["voice"],
    )

    @model_validator(mode="after")
    def _the_op_has_its_parameter(self) -> "SpansParams":
        if self.label is not None and self.op == "min_duration":
            raise ValueError("label is given with the operations that write labels, not with min_duration")
        needs = {"merge_gaps": "gap_s", "min_duration": "duration_s"}
        for name in ("gap_s", "duration_s"):
            if (getattr(self, name) is not None) != (needs.get(self.op) == name):
                raise ValueError(
                    f"{name} is given with {'merge_gaps' if name == 'gap_s' else 'min_duration'} and only then"
                )
        return self


@task(
    name="signal.spans",
    version="2",
    kind="transform",
    constraints=(InputsAgree(ports=("spans", "spans"), property="clock_id"),),
)
class Spans:
    """Combine, join or filter intervals on one clock, in integer nanoseconds.

    `union`, `intersect` and `subtract` treat each input as the set of times it covers: an empty interval covers
    nothing, and the result is in normal form, its intervals sorted and neither overlapping nor touching. `subtract`
    removes every input after the first from the first. `merge_gaps` joins intervals apart by at most `gap_s` and keeps
    empty ones as points. Each result interval carries the label of the first interval of the first input that
    contributed to it, or `label` when given, and no value columns; `min_duration` keeps whole rows with their labels
    and values. A gap and a duration are compared exactly. The result is on the inputs' clock at their coarsest
    `time_step_ns`, and `merge_gaps` and `min_duration` take one input.

    Spans of one recording are on one clock, whether found on it or on a track derived from it. Spans of two recordings,
    or of a clip and the recording it was cut from, are refused; `signal.place` moves a clip's spans to its recording.
    Two clips of the same samples whose start is not known count as one clip, and their spans are combined.
    """

    inputs = {"spans": list[Intervals]}
    outputs = {"spans": Intervals}
    Params = SpansParams


@series.host_backend("signal.spans", WORKER_MODULE, requirements=("numpy",))
class Numpy:
    """The interval algebra in numpy."""


def merged(starts: numpy.ndarray, ends: numpy.ndarray, labels: numpy.ndarray, gap_ns: int) -> Normal:
    """Return the intervals joined where the next starts at most `gap_ns` past the reach so far, first label kept."""
    s, e, first = series.merge_runs(starts, ends, gap_ns)
    return s, e, labels[first]


def _normal(starts: numpy.ndarray, ends: numpy.ndarray, labels: numpy.ndarray) -> Normal:
    full = ends > starts
    return merged(starts[full], ends[full], labels[full], 0)


def meet(a: Normal, b: Normal) -> Normal:
    """Return the intersection of two normal forms, each piece with the label of its interval in `a`."""
    (a_s, a_e), (b_s, b_e) = ([x.tolist() for x in form[:2]] for form in (a, b))
    out_s, out_e, source = [], [], []
    i = j = 0
    while i < len(a_s) and j < len(b_s):
        low, high = max(a_s[i], b_s[j]), min(a_e[i], b_e[j])
        if low < high:
            out_s.append(low)
            out_e.append(high)
            source.append(i)
        if a_e[i] < b_e[j]:
            i += 1
        else:
            j += 1
    return (
        numpy.array(out_s, dtype=numpy.int64),
        numpy.array(out_e, dtype=numpy.int64),
        a[2][numpy.array(source, dtype=numpy.int64)],
    )


def minus(a: Normal, b: Normal) -> Normal:
    """Return the times of `a` that `b` does not cover, each piece with the label of its interval in `a`."""
    if not a[0].size:
        return a
    starts = numpy.concatenate(([a[0][0]], b[1]))
    ends = numpy.concatenate((b[0], [a[1][-1]]))
    return meet(a, _normal(starts, ends, numpy.zeros(starts.size, dtype=numpy.int8)))


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _stacked(inputs: Sequence[Intervals]) -> Normal:
    return (
        numpy.concatenate([i.start_ns for i in inputs]),
        numpy.concatenate([i.end_ns for i in inputs]),
        numpy.concatenate([i.label for i in inputs]),
    )


def _result(clock: str, step: int, form: Normal, label: str | None = None) -> Intervals:
    labels = form[2] if label is None else numpy.full(form[0].size, label)
    return Intervals(start_ns=form[0], end_ns=form[1], label=labels, clock_id=clock, time_step_ns=step)


def _work(inputs: Mapping[str, Any], params: SpansParams) -> dict[str, Any]:
    given = [series.series_of(i) for i in inputs["spans"]]
    if not given:
        raise ContentFault("signal.spans takes at least one Intervals, got none")
    if params.op in ("merge_gaps", "min_duration") and len(given) != 1:
        raise ContentFault(f"{params.op} takes one Intervals, got {len(given)}")
    clocks = sorted({i.clock_id for i in given})
    if len(clocks) != 1:
        raise ContentFault(
            f"intervals are on more than one clock, {clocks}; signal.place or a TimeMap moves them to one"
        )
    clock, step = clocks[0], max(i.time_step_ns for i in given)
    if params.op == "min_duration":
        [only] = given
        keep = only.end_ns - only.start_ns >= series.seconds_ns(params.duration_s or 0.0)
        return {
            "spans": Intervals(
                start_ns=only.start_ns[keep],
                end_ns=only.end_ns[keep],
                label=only.label[keep],
                clock_id=clock,
                time_step_ns=step,
                value_names=only.value_names,
                value_units=only.value_units,
                values=None if only.values is None else only.values[keep],
            )
        }
    if params.op == "merge_gaps":
        return {
            "spans": _result(
                clock, step, merged(*_stacked(given), series.seconds_ns(params.gap_s or 0.0)), params.label
            )
        }
    if params.op == "union":
        return {"spans": _result(clock, step, _normal(*_stacked(given)), params.label)}
    first, rest = _normal(*_stacked(given[:1])), given[1:]
    others = _normal(*_stacked(rest)) if rest else None
    if params.op == "subtract":
        return {"spans": _result(clock, step, first if others is None else minus(first, others), params.label)}
    for later in rest:
        first = meet(first, _normal(*_stacked([later])))
    return {"spans": _result(clock, step, first, params.label)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"spans": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, SpansParams, _work)
