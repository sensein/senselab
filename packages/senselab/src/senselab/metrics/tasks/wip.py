"""`metrics.wip`: word information preserved by a hypothesis `Transcript` against a reference.

Each side is prepared and aligned as for `metrics.wer`. The value is the share of the reference's words that were
read correctly, times the share of the hypothesis's words that are correct: 1 is perfect, 0 is nothing preserved.
"""

from collections.abc import Mapping
from typing import Any

from senselab_core.kernel.declare import backend, task
from senselab_core.kernel.results import Metric, Transcript

from senselab.metrics.open_asr.normalizer import TABLES_FILE
from senselab.metrics.tasks import _worker
from senselab.metrics.tasks._error_rates import ErrorRateParams, information_preserved, notes_for, words_scored

WORKER_MODULE = "senselab.metrics.tasks.wip"
load = _worker.load


class WipParams(ErrorRateParams):
    """Params of `metrics.wip`."""


@task(name="metrics.wip", version="1", kind="transform", replaces=("wip",), data_sources=(TABLES_FILE,))
class Wip:
    """Score a hypothesis transcript against a reference: the word information preserved, from 0 to 1."""

    inputs = {"reference": Transcript, "hypothesis": Transcript}
    outputs = {"metric": Metric}
    Params = WipParams


@backend(
    task="metrics.wip", name="numpy-wip", worker=WORKER_MODULE, data_sources=(TABLES_FILE,), **_worker.HOST_BACKEND
)
class NumpyWip:
    """Word alignment with free compound merging, in pure Python."""


def score(inputs: Mapping[str, Any], params: WipParams) -> Metric:
    """Return the `metrics.wip` of `inputs["hypothesis"]` against `inputs["reference"]`.

    Raises:
        ContentFault: if the reference has no words.
    """
    ref, hyp = words_scored(inputs, params.normalise)
    return Metric(
        name="wip",
        value=information_preserved(ref, hyp),
        unit="ratio",
        items=len(ref),
    )


def _notes(inputs: Mapping[str, Any], params: WipParams) -> list[dict[str, Any]]:
    """Return the notes on the normalizer: the reference says which language is scored, the hypothesis may be wrong."""
    return notes_for(inputs, params.normalise, "metrics.wip")


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `metric@2.0` wire form per item, or its fault."""
    return _worker.serve(state, items, params, WipParams, score, _notes)
