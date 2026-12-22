"""`metrics.interval_detection`: precision, recall, F1 and average precision of hypothesis intervals.

A hypothesis interval is a true positive when it overlaps a not yet matched reference interval at a temporal IoU
of `tiou` or more. Hypothesis intervals are visited by descending `score` (file order without one) and each takes
the unmatched reference of highest tIoU. `label` scores one label; without it labels are pooled and a match need
not agree in label. `ap` is the average precision of this one recording: the area under the all-point interpolated
precision-recall curve of its hypothesis intervals ranked by their `score` value column, averaged over the packaged
thresholds when no `tiou` is given. It is not a ratio of sums, so it does not pool over recordings.
"""

from collections.abc import Mapping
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


def _hits(ref: Intervals, hyp: Intervals, order: numpy.ndarray, tiou: float) -> numpy.ndarray:
    """Return, for each hypothesis in `order`, whether it takes an unmatched reference at `tiou` or more."""
    used = numpy.zeros(len(ref.start_ns), dtype=bool)
    hit = numpy.zeros(len(order), dtype=bool)
    for rank, i in enumerate(order):
        overlap = _tiou(ref.start_ns, ref.end_ns, int(hyp.start_ns[i]), int(hyp.end_ns[i]))
        overlap[used] = 0.0
        best = int(overlap.argmax()) if len(overlap) else -1
        if best >= 0 and overlap[best] >= tiou:
            used[best] = hit[rank] = True
    return hit


def _average_precision(hit: numpy.ndarray, n_reference: int) -> float:
    """Return the area under the all-point interpolated precision-recall curve of ranked `hit` flags."""
    if not len(hit):
        return 0.0
    true = numpy.cumsum(hit)
    recall = numpy.concatenate([[0.0], true / n_reference, [1.0]])
    precision = numpy.concatenate([[0.0], true / numpy.arange(1, len(hit) + 1), [0.0]])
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
        ContentFault: the clocks differ, a score is missing or `ap` has none to rank by, or `ap` has no reference.
    """
    _worker.require_same("clock", inputs["reference"].clock_id, inputs["hypothesis"].clock_id)
    ref, hyp = (_of_label(inputs[port], params.label) for port in ("reference", "hypothesis"))
    order = _ranking(hyp, needs_score=params.measure == "ap")
    if params.measure != "ap":
        hit = _hits(ref, hyp, order, params.tiou or SETTINGS["default_tiou"])
        return prf_metric(NAME, params.measure, int(hit.sum()), len(ref.start_ns), len(hyp.start_ns))
    if not len(ref.start_ns):
        raise ContentFault("the reference has no interval to find: ap is undefined")
    thresholds = SETTINGS["tiou_thresholds"] if params.tiou is None else [params.tiou]
    value = float(numpy.mean([_average_precision(_hits(ref, hyp, order, t), len(ref.start_ns)) for t in thresholds]))
    return Metric(name=f"{NAME}_ap", value=value, unit="ratio", items=max(1, len(ref.start_ns) + len(hyp.start_ns)))


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `metric@2.0` wire form per item, or its fault."""
    return _worker.serve(state, items, params, IntervalDetectionParams, score)
