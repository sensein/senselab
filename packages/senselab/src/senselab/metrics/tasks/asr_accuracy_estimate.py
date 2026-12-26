"""`metrics.asr_accuracy_estimate`: a transcript's estimated word error rate, from a second recogniser's transcript."""

from collections.abc import Mapping
from typing import Any

from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import InputsAgree, backend, task
from senselab_core.kernel.results import AccuracyEstimate, Intervals, Transcript
from senselab_worker.faults import ContentFault

from senselab.item_faults import NOT_REQUESTED
from senselab.metrics.tasks import _worker, asr_accuracy
from senselab.metrics.tasks.asr_accuracy import AsrAccuracyParams
from senselab.signal.tasks import series

WORKER_MODULE = "senselab.metrics.tasks.asr_accuracy_estimate"
load = _worker.load


@task(
    name="metrics.asr_accuracy_estimate",
    version="1",
    kind="transform",
    constraints=(
        InputsAgree(ports=("primary", "secondary"), property="clock_id"),
        InputsAgree(ports=("primary", "spans"), property="clock_id"),
    ),
    absent={"spans": "accept"},
    data_sources=(asr_accuracy.CALIBRATION_FILE,),
)
class AsrAccuracyEstimate:
    """Estimate the word error rate of the `primary` transcript, without a reference, from a `secondary` one.

    `secondary` is another recogniser's transcript of the same audio. `resolution` `recording` fills the output
    `recording`, one row over the primary's extent (an empty span on the clock `untimed` when it has none), and reads
    no `spans`: give an `Absent` of cause `not-requested`. `spans` fills `by_span`, a row for each of `spans`, such as
    speaker turns, in order and with its label, over the words whose midpoint the half-open span holds; both
    transcripts then need word times. The other output is `Absent` (`not-requested`). Spans that are `Absent` leave
    `by_span` that `Absent`, except `not-requested` ones, which are refused. The words are not split by speaker, so for
    overlapping speech give one speaker's at a time.

    Each output holds the `measures` (the word counts; the primary scored against the secondary, `inter_system_wer`;
    the word edits over the longer count, `inter_system_disagreement`; the primary's word confidences), the `estimate`
    (`estimated_wer` and its interval, which the calibration predicts from the disagreement and the mean confidence)
    and the `basis` (the calibration, the interval's nominal coverage, and whether the declared recognisers are the
    ones it was fitted on). An undefined value is NaN. The estimate is a prediction, not a measured error rate:
    `metrics.wer` measures one against a reference. With recognisers that are undeclared, or not the fitted ones, it is
    `Absent` (`unfitted`), and the measures only rank recordings.

    No backend of senselab 2.x runs as the packaged calibration's recognisers did, so with their transcripts the
    estimate needs a `calibration` fitted on them. A transcript does not record its recogniser, so a declaration is
    taken as given and not checked.

    Limits: both transcripts are held whole, so memory grows about linearly with their words: 84 MB at the peak for
    10,000 words in each.
    """

    inputs = {"primary": Transcript, "secondary": Transcript, "spans": Intervals}
    outputs = {"recording": AccuracyEstimate, "by_span": AccuracyEstimate}
    Params = AsrAccuracyParams


@backend(
    task="metrics.asr_accuracy_estimate",
    name="numpy-asr-accuracy-estimate",
    worker=WORKER_MODULE,
    **{
        **_worker.HOST_BACKEND,
        "requirements": ("numpy", "pyyaml"),
        "data_sources": (asr_accuracy.CALIBRATION_FILE,),
    },
)
class NumpyAsrAccuracyEstimate:
    """The words of each span by bisection, the word edit distance and the calibration's linear map."""


def _work(inputs: Mapping[str, Any], params: AsrAccuracyParams) -> dict[str, Any]:
    primary, secondary = (series.series_of(inputs[port]) for port in ("primary", "secondary"))
    outputs: dict[str, Any] = dict.fromkeys(("recording", "by_span"), Absent.model_validate(NOT_REQUESTED))
    if params.resolution == "recording":
        return outputs | {"recording": asr_accuracy.whole(primary, secondary, params)}
    spans = series.series_of(inputs["spans"])
    if not isinstance(spans, Absent):
        return outputs | {"by_span": asr_accuracy.by_span(primary, secondary, spans, params)}
    if spans.cause == NOT_REQUESTED["cause"]:
        raise ContentFault("resolution=spans has no spans to estimate over: give spans or use resolution=recording")
    return outputs | {"by_span": spans}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"recording": ..., "by_span": ...}}` of wire forms per item, or its error."""
    return series.run_items(items, params, AsrAccuracyParams, _work)
