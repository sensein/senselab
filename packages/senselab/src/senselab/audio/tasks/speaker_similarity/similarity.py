"""`audio.speaker_similarity`: the cosine of two embeddings.

The backend `numpy` and its worker (`load`, `handle`) are this module. It reads embeddings other tasks computed and
runs no model.
"""

from collections.abc import Mapping
from typing import Any

import numpy
from senselab_core.kernel.declare import TaskParams
from senselab_core.kernel.results import Annotation, Embedding
from senselab_core.kernel.time import Span
from senselab_worker.faults import ContentFault

from senselab.audio.tasks.embedding_checks import one_space
from senselab.signal.tasks import series
from senselab.text.tasks.pii_spans.profile import SLICE_SOURCE

WORKER_MODULE = "senselab.audio.tasks.speaker_similarity.similarity"
PRODUCER = "audio.speaker_similarity"
MEASURE = "cosine"
UNTIMED = "untimed"
"""The clock of the result's span, empty at 0: a similarity of two embeddings is about no time."""


@series.host_backend("audio.speaker_similarity", WORKER_MODULE, requirements=("numpy",), data_sources=(SLICE_SOURCE,))
class Numpy:
    """The similarity in numpy, in float64."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _direction(vector: Embedding, name: str) -> numpy.ndarray:
    values = numpy.asarray(vector.vector, dtype=numpy.float64)
    norm = float(numpy.linalg.norm(values))
    if not norm > 0.0:
        raise ContentFault(f"the {name} embedding has no direction")
    unit: numpy.ndarray = values / norm
    return unit


def similarity(left: Embedding, right: Embedding) -> Annotation:
    """Return the cosine of `left` and `right` as an `Annotation` labelled `MEASURE` and scored by it.

    Raises:
        ContentFault: the embeddings differ in space or size, or one is zero.
    """
    one_space([left, right], "embeddings to compare")
    return Annotation(
        span=Span(start_ns=0, end_ns=0, clock_id=UNTIMED),
        label=MEASURE,
        value=None,
        score=float(numpy.clip(_direction(left, "left") @ _direction(right, "right"), -1.0, 1.0)),
        producer=PRODUCER,
    )


def _work(inputs: Mapping[str, Any], params: TaskParams) -> dict[str, Any]:
    return {"similarity": similarity(series.series_of(inputs["left"]), series.series_of(inputs["right"]))}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"similarity": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, TaskParams, _work)
