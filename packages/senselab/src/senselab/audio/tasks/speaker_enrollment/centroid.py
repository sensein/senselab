"""`audio.speaker_enrollment`: the enrolment direction of a speaker's embeddings.

The backend `numpy` and its worker (`load`, `handle`) are this module. It pools embeddings other tasks computed and
runs no model, so changing `aggregate` never reruns the embedding model.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy
from senselab_core.kernel.results import Embedding
from senselab_worker.faults import ContentFault

from senselab._api.declarations import SpeakerEnrollmentParams
from senselab.signal.tasks import series
from senselab.text.tasks.pii_spans.profile import SLICE_SOURCE

WORKER_MODULE = "senselab.audio.tasks.speaker_enrollment.centroid"
ROUNDING = float(numpy.finfo(numpy.float32).eps)
"""The relative error of an embedding's components, which are float32: a sum of unit directions no longer than this
many times their count is rounding noise, not a direction."""
MIN_RECORDINGS = 2
"""The fewest embeddings with a direction an enrolment pools; one recording is not a distribution of the speaker."""


@series.host_backend("audio.speaker_enrollment", WORKER_MODULE, requirements=("numpy",), data_sources=(SLICE_SOURCE,))
class Numpy:
    """The pooling in numpy, in float64."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _mean_direction(units: numpy.ndarray) -> numpy.ndarray:
    total = units.sum(axis=0)
    norm = float(numpy.linalg.norm(total))
    if norm <= ROUNDING * len(units):
        raise ContentFault("the recordings sum to zero, so they have no mean direction")
    return total / norm


def _cosine_to_the_rest(units: numpy.ndarray) -> numpy.ndarray:
    """Return each row's cosine to the mean direction of the other rows, from the sum of all and the row."""
    rest = units.sum(axis=0)[None, :] - units
    norm = numpy.linalg.norm(rest, axis=1)
    cosine = numpy.zeros(len(units))
    found = norm > 0
    cosine[found] = numpy.einsum("ij,ij->i", units, rest)[found] / norm[found]
    return cosine


def _trimmed_mean_direction(units: numpy.ndarray, fraction: float) -> numpy.ndarray:
    dropped = int(numpy.floor(fraction * len(units)))
    if dropped < 1 or len(units) - dropped < MIN_RECORDINGS:
        return _mean_direction(units)
    return _mean_direction(units[numpy.argsort(_cosine_to_the_rest(units), kind="stable")[dropped:]])


def _medoid(units: numpy.ndarray) -> numpy.ndarray:
    angle = numpy.arccos(numpy.clip(units @ units.T, -1.0, 1.0))
    numpy.fill_diagonal(angle, 0.0)
    return numpy.array(units[int(numpy.argmin(angle.sum(axis=1)))], dtype=numpy.float64)


def enrol(embeddings: Sequence[Embedding], params: SpeakerEnrollmentParams) -> Embedding:
    """Return the enrolment `Embedding` of `embeddings`, in their space, a unit vector.

    Raises:
        ContentFault: there is no embedding, they differ in space or size, fewer than `MIN_RECORDINGS` have a
            direction, or the directions cancel.
    """
    if not embeddings:
        raise ContentFault("no recording to enrol")
    spaces = sorted({e.space for e in embeddings})
    if len(spaces) > 1:
        raise ContentFault(f"the recordings are in {len(spaces)} spaces {spaces}; enrol the embeddings of one space")
    sizes = sorted({len(e.vector) for e in embeddings})
    if len(sizes) > 1:
        raise ContentFault(f"the recordings have sizes {sizes}; enrol embeddings of one size")
    raw = numpy.stack([numpy.asarray(e.vector, dtype=numpy.float64) for e in embeddings])
    norm = numpy.linalg.norm(raw, axis=1)
    units = raw[norm > 0] / norm[norm > 0, None]
    if len(units) < MIN_RECORDINGS:
        raise ContentFault(
            f"an enrolment pools at least {MIN_RECORDINGS} recordings with a direction, got {len(units)}"
        )
    if params.aggregate == "medoid":
        vector = _medoid(units)
    elif params.aggregate == "trimmed_mean":
        vector = _trimmed_mean_direction(units, params.trim_fraction)
    else:
        vector = _mean_direction(units)
    return Embedding(vector=vector, space=spaces[0])


def _work(inputs: Mapping[str, Any], params: SpeakerEnrollmentParams) -> dict[str, Any]:
    return {"embedding": enrol([series.series_of(e) for e in inputs["embeddings"]], params)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"embedding": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, SpeakerEnrollmentParams, _work)
