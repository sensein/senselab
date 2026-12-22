"""`metrics.event_detection`: precision, recall and F1 of hypothesis events against reference events.

A hypothesis event matches a reference event within `tolerance_frames` steps of the reference's `time_step_ns`,
inclusive. Events pair one to one, the closest pair first. `label` scores one label; without it labels are pooled and
a pair need not agree in label.
"""

from collections.abc import Mapping
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.declare import InputsAgree, TaskParams, backend, task
from senselab_core.kernel.results import Events, Metric

from senselab.metrics.tasks import _worker
from senselab.metrics.tasks._detection import SETTINGS, SETTINGS_FILE, Measure, prf_metric

WORKER_MODULE = "senselab.metrics.tasks.event_detection"
load = _worker.load
NAME = "event_detection"


class EventDetectionParams(TaskParams):
    """Params of `metrics.event_detection`: the `measure`, the `tolerance_frames` and one `label`."""

    measure: Measure = Field(description="What to score.", examples=["f1"], json_schema_extra={"contract_probe": "f1"})
    tolerance_frames: int = Field(
        default=SETTINGS["event_tolerance_frames"],
        ge=0,
        strict=True,
        description="How many frames of the reference's time step apart two events may be and still match.",
    )
    label: str | None = Field(default=None, description="The one label to score; none pools every label.")


@task(
    name="metrics.event_detection",
    version="1",
    kind="transform",
    constraints=(InputsAgree(ports=("reference", "hypothesis"), property="clock_id"),),
    data_sources=(SETTINGS_FILE,),
)
class EventDetection:
    """Score hypothesis events against reference events by time, within a tolerance of frames."""

    inputs = {"reference": Events, "hypothesis": Events}
    outputs = {"metric": Metric}
    Params = EventDetectionParams


@backend(
    task="metrics.event_detection",
    name="numpy-event-detection",
    worker=WORKER_MODULE,
    data_sources=(SETTINGS_FILE,),
    **_worker.HOST_BACKEND,
)
class NumpyEventDetection:
    """Closest-first one-to-one pairing within a tolerance, in numpy."""


def _candidates(ref: numpy.ndarray, hyp: numpy.ndarray, tolerance: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return the `(hypothesis, reference)` indices of every pair within `tolerance`, closest first, ties by index."""
    by_time = numpy.argsort(ref, kind="stable")
    low = numpy.searchsorted(ref[by_time], hyp - tolerance, side="left")
    count = numpy.searchsorted(ref[by_time], hyp + tolerance, side="right") - low
    first = numpy.repeat(numpy.arange(len(hyp)), count)
    within = numpy.arange(count.sum()) - numpy.repeat(numpy.cumsum(count) - count, count)
    second = by_time[numpy.repeat(low, count) + within]
    nearest = numpy.lexsort((second, first, numpy.abs(hyp[first] - ref[second])))
    return first[nearest], second[nearest]


def matched_pairs(ref: numpy.ndarray, hyp: numpy.ndarray, tolerance: int) -> int:
    """Return how many events of `hyp` pair one to one with events of `ref` within `tolerance`, closest first."""
    taken_ref = numpy.zeros(len(ref), dtype=bool)
    taken_hyp = numpy.zeros(len(hyp), dtype=bool)
    for i, j in zip(*_candidates(ref, hyp, tolerance), strict=True):
        if not (taken_hyp[i] or taken_ref[j]):
            taken_hyp[i] = taken_ref[j] = True
    return int(taken_hyp.sum())


def _times(events: Events, label: str | None) -> numpy.ndarray:
    return events.time_ns if label is None else events.time_ns[events.label == label]


def score(inputs: Mapping[str, Any], params: EventDetectionParams) -> Metric:
    """Return `params.measure` of `inputs["hypothesis"]` against `inputs["reference"]`.

    Raises:
        ContentFault: the clocks differ.
    """
    ref, hyp = inputs["reference"], inputs["hypothesis"]
    _worker.require_same("clock", ref.clock_id, hyp.clock_id)
    ref_times, hyp_times = _times(ref, params.label), _times(hyp, params.label)
    matched = matched_pairs(ref_times, hyp_times, params.tolerance_frames * ref.time_step_ns)
    return prf_metric(NAME, params.measure, matched, len(ref_times), len(hyp_times))


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `metric@2.0` wire form per item, or its fault."""
    return _worker.serve(state, items, params, EventDetectionParams, score)
