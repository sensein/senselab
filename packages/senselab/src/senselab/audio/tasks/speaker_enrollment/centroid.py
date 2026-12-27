"""`audio.speaker_enrollment`: the enrolment direction of a speaker's embeddings.

The backend `numpy` and its worker (`load`, `handle`) are this module. It pools embeddings other tasks computed and
runs no model, so changing `aggregate` never reruns the embedding model.
"""

from collections.abc import Mapping, Sequence
from importlib import resources
from typing import Any

import numpy
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from senselab_core.kernel.results import Embedding
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import ContentFault

from senselab._api.declarations import SpeakerEnrollmentParams
from senselab.signal.tasks import series
from senselab.signal.tasks.embedding_checks import MIN_EMBEDDINGS, ROUNDING, one_space
from senselab.text.tasks.pii_spans.profile import SLICE_SOURCE

WORKER_MODULE = "senselab.audio.tasks.speaker_enrollment.centroid"
GAP_FILE = "data/embedding_gap_significance.yaml"
GAP_FORMAT = "embedding-gap-significance@1"


@series.host_backend(
    "audio.speaker_enrollment", WORKER_MODULE, requirements=("numpy", "scipy"), data_sources=(SLICE_SOURCE, GAP_FILE)
)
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
    if dropped < 1 or len(units) - dropped < MIN_EMBEDDINGS:
        return _mean_direction(units)
    return _mean_direction(units[numpy.argsort(_cosine_to_the_rest(units), kind="stable")[dropped:]])


def _medoid(units: numpy.ndarray) -> numpy.ndarray:
    angle = numpy.arccos(numpy.clip(units @ units.T, -1.0, 1.0))
    numpy.fill_diagonal(angle, 0.0)
    return numpy.array(units[int(numpy.argmin(angle.sum(axis=1)))], dtype=numpy.float64)


def gap_margin() -> float:
    """Return the packaged margin the top merge-height gap must beat the runner-up gap by to split a pool.

    Raises:
        ValueError: the file is not of format `GAP_FORMAT` or the margin is not positive.
    """
    raw = load_yaml(resources.files("senselab").joinpath(GAP_FILE), GAP_FILE)
    if raw.get("format") != GAP_FORMAT or not float(raw["margin"]) > 0:
        raise ValueError(f"{GAP_FILE} is not of format {GAP_FORMAT} with a positive margin")
    return float(raw["margin"])


def _dominant(units: numpy.ndarray) -> numpy.ndarray:
    """Return the rows of the largest group of `units` under average-linkage clustering on angular distance.

    The cut is at the largest gap between merge heights when it is `gap_margin()` times the runner-up gap, else the
    pool is one group. The largest group of equal size with the lowest label wins.
    """
    angle = numpy.arccos(numpy.clip(units @ units.T, -1.0, 1.0))
    numpy.fill_diagonal(angle, 0.0)
    tree = linkage(squareform((angle + angle.T) / 2.0, checks=False), method="average")
    heights = tree[:, 2]
    gaps = numpy.diff(heights)
    cut = float(heights.max()) if len(heights) else 0.0
    if len(gaps) > 1:
        low, high = numpy.argsort(gaps)[-2:]
        if gaps[high] > gap_margin() * gaps[low]:
            cut = float((heights[high] + heights[high + 1]) / 2.0)
    labels = fcluster(tree, t=cut, criterion="distance")
    dominant: numpy.ndarray = units[labels == numpy.argmax(numpy.bincount(labels))]
    return dominant


def enrol(embeddings: Sequence[Embedding], params: SpeakerEnrollmentParams) -> Embedding:
    """Return the enrolment `Embedding` of `embeddings`, in their space, a unit vector.

    Raises:
        ContentFault: there is no embedding, they differ in space or size, fewer than `MIN_EMBEDDINGS` have a
            direction, or the directions cancel.
    """
    space = one_space(embeddings, "recordings to enrol")
    raw = numpy.stack([numpy.asarray(e.vector, dtype=numpy.float64) for e in embeddings])
    norm = numpy.linalg.norm(raw, axis=1)
    units = raw[norm > 0] / norm[norm > 0, None]
    if len(units) < MIN_EMBEDDINGS:
        raise ContentFault(
            f"an enrolment pools at least {MIN_EMBEDDINGS} recordings with a direction, got {len(units)}"
        )
    if params.reject_contamination:
        units = _dominant(units)
        if len(units) < MIN_EMBEDDINGS:
            raise ContentFault(f"the dominant group of the recordings holds {len(units)}, fewer than {MIN_EMBEDDINGS}")
    if params.aggregate == "medoid":
        vector = _medoid(units)
    elif params.aggregate == "trimmed_mean":
        vector = _trimmed_mean_direction(units, params.trim_fraction)
    else:
        vector = _mean_direction(units)
    return Embedding(vector=vector, space=space)


def _work(inputs: Mapping[str, Any], params: SpeakerEnrollmentParams) -> dict[str, Any]:
    return {"embedding": enrol([series.series_of(e) for e in inputs["embeddings"]], params)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"embedding": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, SpeakerEnrollmentParams, _work)
