"""`metrics.wer`: word error rate of a hypothesis `Transcript` against a reference, as the Open ASR Leaderboard has it.

Each side is its segment texts joined by a space, normalised by the leaderboard's English normaliser (or left
as written), split on whitespace, and aligned by word edit distance in which a run of words that concatenates to one
word of the other side (`white paper`, `whitepaper`) costs nothing. The value is errors over reference words.
"""

from collections.abc import Mapping
from typing import Any

from senselab_core.kernel.declare import backend, task
from senselab_core.kernel.results import Metric, Transcript

from senselab.metrics.open_asr.normalizer import TABLES_FILE
from senselab.metrics.tasks import _worker
from senselab.metrics.tasks._error_rates import ErrorRateParams, cost_table, notes_for, words_scored

WORKER_MODULE = "senselab.metrics.tasks.wer"
load = _worker.load


class WerParams(ErrorRateParams):
    """Params of `metrics.wer`.

    With `open_asr` a reference in another language is refused. One that names no language is read as English, which the
    run says unless the hypothesis is in English.
    """


@task(name="metrics.wer", version="1", kind="transform", replaces=("wer",), data_sources=(TABLES_FILE,))
class Wer:
    """Score a hypothesis transcript against a reference: the word error rate, over the reference's words."""

    inputs = {"reference": Transcript, "hypothesis": Transcript}
    outputs = {"metric": Metric}
    Params = WerParams


@backend(
    task="metrics.wer", name="numpy-wer", worker=WORKER_MODULE, data_sources=(TABLES_FILE,), **_worker.HOST_BACKEND
)
class NumpyWer:
    """Word edit distance with free compound merging, in pure Python."""


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    """Return the fewest insertions, deletions and substitutions turning `ref` into `hyp`, compounds merged free."""
    return cost_table(ref, hyp)[0][len(ref)][len(hyp)]


def score(inputs: Mapping[str, Any], params: WerParams) -> Metric:
    """Return the `metrics.wer` of `inputs["hypothesis"]` against `inputs["reference"]`.

    Raises:
        ContentFault: if the reference has no words.
    """
    ref, hyp = words_scored(inputs, params.normalise)
    errors = edit_distance(ref, hyp)
    return Metric(
        name="wer", value=errors / len(ref), unit="ratio", items=len(ref), numerator=errors, denominator=len(ref)
    )


def _notes(inputs: Mapping[str, Any], params: WerParams) -> list[dict[str, Any]]:
    """Return the notes on the normalizer: the reference says which language is scored, the hypothesis may be wrong."""
    return notes_for(inputs, params.normalise, "metrics.wer")


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `metric@2.0` wire form per item, or its fault."""
    return _worker.serve(state, items, params, WerParams, score, _notes)
