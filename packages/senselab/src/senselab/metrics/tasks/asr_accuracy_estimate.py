"""`metrics.asr_accuracy_estimate`: a transcript's estimated word error rate, from a second recogniser's transcript."""

from collections.abc import Mapping
from typing import Any

from senselab_core.kernel.declare import backend, task
from senselab_core.kernel.results import Annotation, Intervals, Transcript

from senselab.metrics.tasks import _worker, asr_accuracy
from senselab.metrics.tasks.asr_accuracy import AsrAccuracyParams
from senselab.signal.tasks import series

WORKER_MODULE = "senselab.metrics.tasks.asr_accuracy_estimate"
load = _worker.load


@task(
    name="metrics.asr_accuracy_estimate",
    version="1",
    kind="transform",
    data_sources=(asr_accuracy.CALIBRATION_FILE,),
)
class AsrAccuracyEstimate:
    """Estimate the word error rate of the `primary` transcript, without a reference, from a `secondary` one.

    `secondary` is another recogniser's transcript of the same audio. `estimate` is one row over the primary's extent
    (an empty span on the clock `untimed` when it has none): the word counts, the primary scored against the secondary
    (`inter_system_wer`), the word edits over the longer count (`inter_system_disagreement`), the primary's word
    confidences, and `estimated_wer` with its interval, which the calibration predicts from the disagreement and the
    mean confidence. That is a prediction, not a measured error rate: `metrics.wer` measures one against a reference.
    An undefined value is NaN.

    `basis` says what the prediction rests on: its `producer` is the calibration, its `value` the interval's nominal
    coverage, and its `label` whether the declared recognisers are the pair the calibration was fitted on. With other
    recognisers, recordings or segment lengths than the fit's, read the estimate as a ranking.
    """

    inputs = {"primary": Transcript, "secondary": Transcript}
    outputs = {"estimate": Intervals, "basis": Annotation}
    Params = AsrAccuracyParams


@backend(
    task="metrics.asr_accuracy_estimate",
    name="numpy-asr-accuracy-estimate",
    worker=WORKER_MODULE,
    **asr_accuracy.HOST_BACKEND,
)
class NumpyAsrAccuracyEstimate:
    """The word edit distance and the calibration's linear map."""


def _work(inputs: Mapping[str, Any], params: AsrAccuracyParams) -> dict[str, Any]:
    return asr_accuracy.whole(series.series_of(inputs["primary"]), series.series_of(inputs["secondary"]), params)


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"estimate": ..., "basis": ...}}` of wire forms per item, or its error."""
    return series.run_items(items, params, AsrAccuracyParams, _work)
