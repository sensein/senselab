"""`audio.embedding_centre`: an embedding less a centre of its space.

The backend `numpy` and its worker (`load`, `handle`) are this module.
"""

from collections.abc import Mapping
from typing import Any

import numpy
from senselab_core.kernel.declare import TaskParams
from senselab_core.kernel.embedding_space import centred_space
from senselab_core.kernel.results import Embedding
from senselab_worker.digest import npy_digest
from senselab_worker.faults import ContentFault

from senselab.signal.tasks import series
from senselab.signal.tasks.embedding_checks import ROUNDING, one_space
from senselab.text.tasks.pii_spans.profile import SLICE_SOURCE

DIGEST_TAG = "npy@1"
"""The tag of the digest of a centre's values that names the centred space."""
WORKER_MODULE = "senselab.audio.tasks.embedding_centring.centre"


@series.host_backend("audio.embedding_centre", WORKER_MODULE, requirements=("numpy",), data_sources=(SLICE_SOURCE,))
class Numpy:
    """The subtraction in numpy, in float64."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def centred(embedding: Embedding, centre: Embedding) -> Embedding:
    """Return `embedding` less `centre`, in the space of both with the digest of the centre in its name.

    A centred embedding is in no space but its centre's, so it is not mixed with a raw one or with one centred on
    another centre.

    Raises:
        ContentFault: they differ in space or size, or the embedding is the centre to rounding.
    """
    space = one_space([embedding, centre], "embedding and its centre")
    values = numpy.asarray(embedding.vector, dtype=numpy.float64)
    centre_values = numpy.asarray(centre.vector, dtype=numpy.float64)
    moved = values - centre_values
    scale = max(numpy.linalg.norm(values), numpy.linalg.norm(centre.vector))
    if numpy.linalg.norm(moved) <= ROUNDING * scale:
        raise ContentFault("the embedding is the centre, so it has no direction from the centre")
    return Embedding(vector=moved, space=centred_space(space, npy_digest(DIGEST_TAG, centre_values)))


def _work(inputs: Mapping[str, Any], params: TaskParams) -> dict[str, Any]:
    return {"centred": centred(series.series_of(inputs["embedding"]), series.series_of(inputs["centre"]))}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"centred": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, TaskParams, _work)
