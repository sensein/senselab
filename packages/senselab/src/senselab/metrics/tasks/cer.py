"""`metrics.cer`: character error rate of a hypothesis `Transcript` against a reference.

Each side is prepared and split into words as for `metrics.wer`. The characters of the words, with one space between
two words unless `count_spaces` is off, are compared by edit distance. The value is character errors over the
reference's characters, and can exceed 1.
"""

from collections.abc import Mapping
from typing import Any

from pydantic import Field
from senselab_core.kernel.declare import backend, task
from senselab_core.kernel.results import Metric, Transcript

from senselab.metrics.open_asr.normalizer import TABLES_FILE
from senselab.metrics.tasks import _worker
from senselab.metrics.tasks._edits import edit_distance
from senselab.metrics.tasks._error_rates import ErrorRateParams, notes_for, words_scored

WORKER_MODULE = "senselab.metrics.tasks.cer"
load = _worker.load


class CerParams(ErrorRateParams):
    """Params of `metrics.cer`."""

    count_spaces: bool = Field(
        default=True,
        description="Whether the space between two words is a character. Turn it off for a language written without "
        "spaces, where a space only says where one segment ends and the next begins.",
    )


@task(name="metrics.cer", version="1", kind="transform", replaces=("cer",), data_sources=(TABLES_FILE,))
class Cer:
    """Score a hypothesis transcript against a reference: the character error rate."""

    inputs = {"reference": Transcript, "hypothesis": Transcript}
    outputs = {"metric": Metric}
    Params = CerParams


@backend(
    task="metrics.cer", name="numpy-cer", worker=WORKER_MODULE, data_sources=(TABLES_FILE,), **_worker.HOST_BACKEND
)
class NumpyCer:
    """Character edit distance, in pure Python."""


def score(inputs: Mapping[str, Any], params: CerParams) -> Metric:
    """Return the `metrics.cer` of `inputs["hypothesis"]` against `inputs["reference"]`.

    Raises:
        ContentFault: if the reference has no words.
    """
    between = " " if params.count_spaces else ""
    ref, hyp = (between.join(words) for words in words_scored(inputs, params.normalise))
    errors = edit_distance(ref, hyp)
    return Metric(
        name="cer",
        value=errors / len(ref),
        unit="ratio",
        items=len(ref),
        numerator=errors,
        denominator=len(ref),
    )


def _notes(inputs: Mapping[str, Any], params: CerParams) -> list[dict[str, Any]]:
    """Return the notes on the normalizer: the reference says which language is scored, the hypothesis may be wrong."""
    return notes_for(inputs, params.normalise, "metrics.cer")


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `metric@2.0` wire form per item, or its fault."""
    return _worker.serve(state, items, params, CerParams, score, _notes)
