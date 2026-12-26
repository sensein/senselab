"""`metrics.asr_agreement`: how far two recognisers' transcripts of one recording agree, without a reference."""

from collections.abc import Mapping
from typing import Any

from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import InputsAgree, backend, task
from senselab_core.kernel.results import Intervals, RecognizerAgreement, Transcript
from senselab_worker.faults import ContentFault

from senselab.item_faults import NOT_REQUESTED
from senselab.metrics.tasks import _agreement, _worker
from senselab.metrics.tasks._agreement import AsrAgreementParams
from senselab.signal.tasks import series

WORKER_MODULE = "senselab.metrics.tasks.asr_agreement"
load = _worker.load


@task(
    name="metrics.asr_agreement",
    version="1",
    kind="transform",
    constraints=(
        InputsAgree(ports=("primary", "secondary"), property="clock_id"),
        InputsAgree(ports=("primary", "spans"), property="clock_id"),
    ),
    absent={"spans": "accept"},
    data_sources=(_agreement.DEFAULTS_FILE,),
)
class AsrAgreement:
    """Measure how far a `secondary` recogniser's transcript agrees with the `primary` one, without a reference.

    `resolution` `recording` fills the output `recording`, one row over the primary's extent (an empty span on the clock
    `untimed` when it has none), and reads no `spans`: give an `Absent` of cause `not-requested`. `spans` fills
    `by_span`, a row for each of `spans`, such as speaker turns, in order and with its label, over the words whose
    midpoint the half-open span holds; both transcripts then need word times. The other output is `Absent`
    (`not-requested`). Spans that are `Absent` leave `by_span` that `Absent`, except `not-requested` ones, which are
    refused. The words are not split by speaker, so for overlapping speech give one speaker's at a time.

    Each output's `measures` are the word counts; the primary scored against the secondary, `inter_system_wer`; the word
    edits over the longer count, `inter_system_disagreement`; and the primary's word confidences. An undefined value is
    NaN. None of them is an error rate of the primary: `metrics.wer` measures that against a reference.

    No error rate is predicted from them: `estimate` is always `Absent` (`no-verified-producer`), because such a
    prediction holds only for the recognisers it was fitted on, and the task cannot read which call produced a
    transcript. Restoring it needs #850, #849 and #832.

    Limits: both transcripts are held whole, so memory grows about linearly with their words: 84 MB at the peak for
    10,000 words in each.
    """

    inputs = {"primary": Transcript, "secondary": Transcript, "spans": Intervals}
    outputs = {"recording": RecognizerAgreement, "by_span": RecognizerAgreement}
    Params = AsrAgreementParams


@backend(
    task="metrics.asr_agreement",
    name="numpy-asr-agreement",
    worker=WORKER_MODULE,
    **{
        **_worker.HOST_BACKEND,
        "requirements": ("numpy", "pyyaml"),
        "data_sources": (_agreement.DEFAULTS_FILE,),
    },
)
class NumpyAsrAgreement:
    """The words of each span by bisection and the word edit distance."""


def _work(inputs: Mapping[str, Any], params: AsrAgreementParams) -> dict[str, Any]:
    primary, secondary = (series.series_of(inputs[port]) for port in ("primary", "secondary"))
    outputs: dict[str, Any] = dict.fromkeys(("recording", "by_span"), Absent.model_validate(NOT_REQUESTED))
    if params.resolution == "recording":
        return outputs | {"recording": _agreement.whole(primary, secondary, params)}
    spans = series.series_of(inputs["spans"])
    if not isinstance(spans, Absent):
        return outputs | {"by_span": _agreement.by_span(primary, secondary, spans, params)}
    if spans.cause == NOT_REQUESTED["cause"]:
        raise ContentFault("resolution=spans has no spans to measure over: give spans or use resolution=recording")
    return outputs | {"by_span": spans}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"recording": ..., "by_span": ...}}` of wire forms per item, or its error."""
    return series.run_items(items, params, AsrAgreementParams, _work)
