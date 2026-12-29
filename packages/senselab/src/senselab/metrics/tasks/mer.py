"""`metrics.mer`: match error rate of a hypothesis `Transcript` against a reference.

Each side is prepared and aligned as for `metrics.wer`. The value is the number of word errors (substitutions,
deletions and insertions) over the reference's words plus the inserted words, so it lies between 0 and 1.
"""

from collections.abc import Mapping
from typing import Any

from senselab_core.kernel.declare import backend, task
from senselab_core.kernel.results import Metric, Transcript

from senselab.metrics.open_asr.normalizer import TABLES_FILE
from senselab.metrics.tasks import _worker
from senselab.metrics.tasks._error_rates import ErrorRateParams, align, notes_for, words_scored

WORKER_MODULE = "senselab.metrics.tasks.mer"
load = _worker.load


class MerParams(ErrorRateParams):
    """Params of `metrics.mer`."""


@task(name="metrics.mer", version="1", kind="transform", replaces=("mer",), data_sources=(TABLES_FILE,))
class Mer:
    """Score a hypothesis transcript against a reference: the match error rate."""

    inputs = {"reference": Transcript, "hypothesis": Transcript}
    outputs = {"metric": Metric}
    Params = MerParams


@backend(
    task="metrics.mer", name="numpy-mer", worker=WORKER_MODULE, data_sources=(TABLES_FILE,), **_worker.HOST_BACKEND
)
class NumpyMer:
    """Word edit distance with free compound merging, in pure Python."""


def score(inputs: Mapping[str, Any], params: MerParams) -> Metric:
    """Return the `metrics.mer` of `inputs["hypothesis"]` against `inputs["reference"]`.

    Raises:
        ContentFault: if the reference has no words.
    """
    ref, hyp = words_scored(inputs, params.normalise)
    found = align(ref, hyp)
    denominator = len(ref) + found.insertions
    return Metric(
        name="mer",
        value=found.errors / denominator,
        unit="ratio",
        items=len(ref),
        numerator=found.errors,
        denominator=denominator,
    )


def _notes(inputs: Mapping[str, Any], params: MerParams) -> list[dict[str, Any]]:
    """Return the notes on the normalizer: the reference says which language is scored, the hypothesis may be wrong."""
    return notes_for(inputs, params.normalise, "metrics.mer")


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `metric@2.0` wire form per item, or its fault."""
    return _worker.serve(state, items, params, MerParams, score, _notes)
