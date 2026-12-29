"""`metrics.interval_detection`: precision, recall, F1 and average precision of hypothesis intervals.

A hypothesis interval is a true positive when it overlaps a not yet matched reference interval at a temporal IoU
of `tiou` or more. Hypothesis intervals are visited by descending `score` (file order without one) and each takes
the unmatched reference of highest tIoU. `label` scores one label; without it labels are pooled and a match need
not agree in label. `ap` is the average precision of this one recording: the area under the all-point interpolated
precision-recall curve of its hypothesis intervals ranked by their `score` value column, averaged over the packaged
thresholds when no `tiou` is given. It is not a ratio of sums, so it does not pool over recordings.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy
from pydantic import Field
from senselab_core.kernel.declare import InputsAgree, TaskParams, backend, task
from senselab_core.kernel.results import Intervals, Metric
from senselab_worker.faults import ContentFault

from senselab.metrics.tasks import _worker
from senselab.metrics.tasks._detection import SETTINGS, SETTINGS_FILE, prf_metric

WORKER_MODULE = "senselab.metrics.tasks.interval_detection"
load = _worker.load
SCORE = "score"
NAME = "interval_detection"


class IntervalDetectionParams(TaskParams):
    """Params of `metrics.interval_detection`: the `measure`, one `tiou` in (0, 1] and one `label`."""

    measure: Literal["precision", "recall", "f1", "ap"] = Field(
        description="What to score; `ap` is this recording's average precision and needs a `score` value column.",
        examples=["f1", "ap"],
        json_schema_extra={"contract_probe": "f1"},
    )
    tiou: float | None = Field(
        default=None,
        gt=0.0,
        le=1.0,
        description="The temporal IoU a match needs; none is the packaged default, and for `ap` all packaged ones.",
    )
    label: str | None = Field(default=None, description="The one label to score; none pools every label.")


@task(
    name="metrics.interval_detection",
    version="1",
    kind="transform",
    constraints=(InputsAgree(ports=("reference", "hypothesis"), property="clock_id"),),
    data_sources=(SETTINGS_FILE,),
)
class IntervalDetection:
    """Score hypothesis intervals against reference intervals by temporal IoU."""

    inputs = {"reference": Intervals, "hypothesis": Intervals}
    outputs = {"metric": Metric}
    Params = IntervalDetectionParams


@backend(
    task="metrics.interval_detection",
    name="numpy-interval-detection",
    worker=WORKER_MODULE,
    data_sources=(SETTINGS_FILE,),
    **_worker.HOST_BACKEND,
)
class NumpyIntervalDetection:
    """Greedy one-to-one matching by temporal IoU, in numpy."""


def _tiou(start: numpy.ndarray, end: numpy.ndarray, first: int, last: int) -> numpy.ndarray:
    """Return the temporal IoU of `[first, last)` with each `[start, end)`."""
    inter = numpy.minimum(end, last) - numpy.maximum(start, first)
    union = (end - start) + (last - first) - inter
    overlap = inter > 0
    out = numpy.zeros(len(start))
    out[overlap] = inter[overlap] / union[overlap]
    return out


def matches(
    ref_start: numpy.ndarray,
    ref_end: numpy.ndarray,
    start: numpy.ndarray,
    end: numpy.ndarray,
    thresholds: Sequence[float],
) -> numpy.ndarray:
    """Return, for each of `thresholds` and each hypothesis, the index of the reference it takes, -1 for none.

    Hypotheses are visited in the order given and each takes the unmatched reference of highest tIoU, the first of
    equal ones. Memory grows with the references plus the hypotheses, not with their product.
    """
    taken = numpy.full((len(thresholds), len(start)), -1, dtype=numpy.int64)
    used = numpy.zeros((len(thresholds), len(ref_start)), dtype=bool)
    lowest = min(thresholds)
    for i, (first, last) in enumerate(zip(start.tolist(), end.tolist(), strict=True)):
        overlap = _tiou(ref_start, ref_end, first, last)
        near = numpy.flatnonzero(overlap >= lowest)
        near = near[numpy.argsort(-overlap[near], kind="stable")] if len(near) > 1 else near
        for t, threshold in enumerate(thresholds):
            best = next((j for j in near.tolist() if overlap[j] >= threshold and not used[t, j]), None)
            if best is not None:
                taken[t, i] = best
                used[t, best] = True
    return taken


def average_precision(hit: numpy.ndarray, n_reference: int, score: numpy.ndarray | None = None) -> float:
    """Return the area under the all-point interpolated precision-recall curve of ranked `hit` flags.

    With the ranked `score` of the hypotheses, those of equal score are one step of the curve, so their order among
    themselves changes nothing.
    """
    if not len(hit):
        return 0.0
    true, rank = numpy.cumsum(hit), numpy.arange(1, len(hit) + 1)
    if score is not None:
        last = numpy.append(score[1:] != score[:-1], True)
        true, rank = true[last], rank[last]
    recall = numpy.concatenate([[0.0], true / n_reference, [1.0]])
    precision = numpy.concatenate([[0.0], true / rank, [0.0]])
    envelope = numpy.maximum.accumulate(precision[::-1])[::-1]
    return float(numpy.sum(numpy.diff(recall) * envelope[1:]))


def _of_label(intervals: Intervals, label: str | None) -> Intervals:
    """Return `intervals` with only the rows of `label`, or all of them when `label` is None."""
    if label is None:
        return intervals
    keep = intervals.label == label
    return Intervals(
        start_ns=intervals.start_ns[keep],
        end_ns=intervals.end_ns[keep],
        label=intervals.label[keep],
        clock_id=intervals.clock_id,
        time_step_ns=intervals.time_step_ns,
        value_names=intervals.value_names,
        value_units=intervals.value_units,
        values=None if intervals.values is None else intervals.values[keep],
    )


def _ranking(hyp: Intervals, needs_score: bool) -> numpy.ndarray:
    """Return the hypothesis indices by descending score, ties in file order.

    Raises:
        ContentFault: a score is missing, or `needs_score` and the hypothesis has rows but no `score` column.
    """
    if SCORE not in hyp.value_names:
        if needs_score and len(hyp.start_ns):
            raise ContentFault(f"the hypothesis has no {SCORE!r} value column to rank by; ap needs one")
        return numpy.arange(len(hyp.start_ns))
    if hyp.values is None:
        raise ContentFault("the hypothesis names a score column without values")
    scores = hyp.values[:, hyp.value_names.index(SCORE)]
    if numpy.isnan(scores).any():
        raise ContentFault("a hypothesis interval has no score to rank by")
    return numpy.argsort(-scores, kind="stable")


def score(inputs: Mapping[str, Any], params: IntervalDetectionParams) -> Metric:
    """Return `params.measure` of `inputs["hypothesis"]` against `inputs["reference"]`.

    Raises:
        ContentFault: a score is missing or `ap` has none to rank by, or `ap` has no reference.
    """
    ref, hyp = (_of_label(inputs[port], params.label) for port in ("reference", "hypothesis"))
    order = _ranking(hyp, needs_score=params.measure == "ap")
    if params.measure == "ap" and not len(ref.start_ns):
        raise ContentFault("the reference has no interval to find: ap is undefined")
    default = SETTINGS["tiou_thresholds"] if params.measure == "ap" else [SETTINGS["default_tiou"]]
    thresholds = default if params.tiou is None else [params.tiou]
    hits = matches(ref.start_ns, ref.end_ns, hyp.start_ns[order], hyp.end_ns[order], thresholds) >= 0
    if params.measure != "ap":
        return prf_metric(NAME, params.measure, int(hits.sum()), len(ref.start_ns), len(hyp.start_ns))
    value = float(numpy.mean([average_precision(hit, len(ref.start_ns)) for hit in hits]))
    return Metric(name=f"{NAME}_ap", value=value, unit="ratio", items=max(1, len(ref.start_ns) + len(hyp.start_ns)))


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `metric@2.0` wire form per item, or its fault."""
    return _worker.serve(state, items, params, IntervalDetectionParams, score)
