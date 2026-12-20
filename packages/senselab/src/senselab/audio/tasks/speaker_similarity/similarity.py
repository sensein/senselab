"""`audio.speaker_similarity`: the cosine of two embeddings, optionally after subtracting a centre.

The backend `numpy` and its worker (`load`, `handle`) are this module. It reads embeddings other tasks computed and
runs no model.
"""

from collections.abc import Mapping
from typing import Any

import numpy
from senselab_core.kernel.results import Annotation, Embedding
from senselab_core.kernel.time import Span
from senselab_worker.faults import ContentFault

from senselab._api.declarations import SpeakerSimilarityParams
from senselab.signal.tasks import series
from senselab.text.tasks.pii_spans.profile import SLICE_SOURCE

WORKER_MODULE = "senselab.audio.tasks.speaker_similarity.similarity"
PRODUCER = "audio.speaker_similarity"
ROUNDING = float(numpy.finfo(numpy.float32).eps)
"""The relative error of an embedding's components, which are float32: a vector within this of the centre is it."""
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


def _direction(vector: numpy.ndarray, name: str, centre: numpy.ndarray | None) -> numpy.ndarray:
    moved = vector if centre is None else vector - centre
    norm = float(numpy.linalg.norm(moved))
    scale = float(max(numpy.linalg.norm(vector), 0.0 if centre is None else numpy.linalg.norm(centre)))
    if norm <= ROUNDING * scale:
        raise ContentFault(f"the {name} embedding has no direction" + ("" if centre is None else " from the centre"))
    return moved / norm


def similarity(left: Embedding, right: Embedding, params: SpeakerSimilarityParams) -> Annotation:
    """Return the cosine of `left` and `right`, or of each less `params.centre`, as an `Annotation` scored by it.

    Raises:
        ContentFault: the embeddings differ in space or size, the centre's size is not theirs, or an embedding has no
            direction (it is zero, or equals the centre).
    """
    if left.space != right.space:
        raise ContentFault(f"the embeddings are in different spaces, {left.space} and {right.space}")
    if left.vector.shape != right.vector.shape:
        raise ContentFault(f"the embeddings differ in size, {len(left.vector)} and {len(right.vector)}")
    centre = None if params.centre is None else numpy.asarray(params.centre, dtype=numpy.float64)
    if centre is not None and centre.shape != left.vector.shape:
        raise ContentFault(f"the centre has size {len(centre)}, not the embeddings' {len(left.vector)}")
    a = _direction(numpy.asarray(left.vector, dtype=numpy.float64), "left", centre)
    b = _direction(numpy.asarray(right.vector, dtype=numpy.float64), "right", centre)
    return Annotation(
        span=Span(start_ns=0, end_ns=0, clock_id=UNTIMED),
        label=params.measure,
        value=None,
        score=float(numpy.clip(a @ b, -1.0, 1.0)),
        producer=PRODUCER,
    )


def _work(inputs: Mapping[str, Any], params: SpeakerSimilarityParams) -> dict[str, Any]:
    return {"similarity": similarity(series.series_of(inputs["left"]), series.series_of(inputs["right"]), params)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"similarity": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, SpeakerSimilarityParams, _work)
