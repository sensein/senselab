"""`metrics.wil`: word information lost by a hypothesis `Transcript` against a reference.

Each side is prepared and aligned as for `metrics.wer`. The value is one minus `metrics.wip` on the same texts:
the share of the word information that is not preserved, from 0 to 1.
"""

from collections.abc import Mapping
from typing import Any

from senselab_core.kernel.declare import backend, task
from senselab_core.kernel.results import Metric, Transcript

from senselab.metrics.open_asr.normalizer import TABLES_FILE
from senselab.metrics.tasks import _worker
from senselab.metrics.tasks._error_rates import (
    ErrorRateParams,
    information_preserved,
    notes_for,
    words_scored,
)

WORKER_MODULE = "senselab.metrics.tasks.wil"
load = _worker.load


class WilParams(ErrorRateParams):
    """Params of `metrics.wil`."""


@task(name="metrics.wil", version="1", kind="transform", replaces=("wil",), data_sources=(TABLES_FILE,))
class Wil:
    """Score a hypothesis transcript against a reference: the word information lost, from 0 to 1."""

    inputs = {"reference": Transcript, "hypothesis": Transcript}
    outputs = {"metric": Metric}
    Params = WilParams


@backend(
    task="metrics.wil", name="numpy-wil", worker=WORKER_MODULE, data_sources=(TABLES_FILE,), **_worker.HOST_BACKEND
)
class NumpyWil:
    """Word alignment with free compound merging, in pure Python."""


def score(inputs: Mapping[str, Any], params: WilParams) -> Metric:
    """Return the `metrics.wil` of `inputs["hypothesis"]` against `inputs["reference"]`.

    Raises:
        ContentFault: if the reference has no words.
    """
    ref, hyp = words_scored(inputs, params.normalise)
    return Metric(
        name="wil",
        value=1.0 - information_preserved(ref, hyp),
        unit="ratio",
        items=len(ref),
    )


def _notes(inputs: Mapping[str, Any], params: WilParams) -> list[dict[str, Any]]:
    """Return the notes on the normalizer: the reference says which language is scored, the hypothesis may be wrong."""
    return notes_for(inputs, params.normalise, "metrics.wil")


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `metric@2.0` wire form per item, or its fault."""
    return _worker.serve(state, items, params, WilParams, score, _notes)
