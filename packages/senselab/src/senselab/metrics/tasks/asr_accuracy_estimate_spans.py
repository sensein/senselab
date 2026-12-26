"""`metrics.asr_accuracy_estimate_spans`: `metrics.asr_accuracy_estimate` over the words of each span."""

from collections.abc import Mapping
from typing import Any

from senselab_core.kernel.declare import InputsAgree, backend, task
from senselab_core.kernel.results import Annotation, Intervals, Transcript

from senselab.metrics.tasks import _worker, asr_accuracy
from senselab.metrics.tasks.asr_accuracy import AsrAccuracyParams
from senselab.signal.tasks import series

WORKER_MODULE = "senselab.metrics.tasks.asr_accuracy_estimate_spans"
load = _worker.load


@task(
    name="metrics.asr_accuracy_estimate_spans",
    version="1",
    kind="transform",
    constraints=(
        InputsAgree(ports=("primary", "secondary"), property="clock_id"),
        InputsAgree(ports=("primary", "spans"), property="clock_id"),
    ),
    data_sources=(asr_accuracy.CALIBRATION_FILE,),
)
class AsrAccuracyEstimateSpans:
    """Estimate the word error rate of the `primary` transcript within each of `spans`, such as speaker turns.

    `estimate` has a row per span, in order and with its label, of the measures and prediction of
    `metrics.asr_accuracy_estimate` over the words whose midpoint the half-open span holds; `basis` is that task's too.
    Both transcripts need word times: align one without them first. The words are not split by speaker, so for speech
    that overlaps give one speaker's words and spans at a time.
    """

    inputs = {"primary": Transcript, "secondary": Transcript, "spans": Intervals}
    outputs = {"estimate": Intervals, "basis": Annotation}
    Params = AsrAccuracyParams


@backend(
    task="metrics.asr_accuracy_estimate_spans",
    name="numpy-asr-accuracy-estimate-spans",
    worker=WORKER_MODULE,
    **asr_accuracy.HOST_BACKEND,
)
class NumpyAsrAccuracyEstimateSpans:
    """The words of each span by bisection, then the word edit distance and the calibration's linear map."""


def _work(inputs: Mapping[str, Any], params: AsrAccuracyParams) -> dict[str, Any]:
    primary, secondary, spans = (series.series_of(inputs[port]) for port in ("primary", "secondary", "spans"))
    return asr_accuracy.by_span(primary, secondary, spans, params)


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"estimate": ..., "basis": ...}}` of wire forms per item, or its error."""
    return series.run_items(items, params, AsrAccuracyParams, _work)
