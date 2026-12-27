"""`audio.embedding_mean`: the arithmetic mean of a list of embeddings of one space.

The backend `numpy` and its worker (`load`, `handle`) are this module.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy
from senselab_core.kernel.declare import TaskParams
from senselab_core.kernel.results import Embedding
from senselab_worker.faults import ContentFault

from senselab.signal.tasks import series
from senselab.signal.tasks.embedding_checks import MIN_EMBEDDINGS, one_space
from senselab.text.tasks.pii_spans.profile import SLICE_SOURCE

WORKER_MODULE = "senselab.audio.tasks.embedding_centring.mean"


@series.host_backend("audio.embedding_mean", WORKER_MODULE, requirements=("numpy",), data_sources=(SLICE_SOURCE,))
class Numpy:
    """The mean in numpy, in float64."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def mean_of(embeddings: Sequence[Embedding]) -> Embedding:
    """Return the mean of `embeddings` as given, not normalised, in their space.

    Raises:
        ContentFault: there are fewer than `MIN_EMBEDDINGS`, or they differ in space or size.
    """
    space = one_space(embeddings, "embeddings to average")
    if len(embeddings) < MIN_EMBEDDINGS:
        raise ContentFault(f"a mean is of at least {MIN_EMBEDDINGS} embeddings, got {len(embeddings)}")
    return Embedding(
        vector=numpy.mean([numpy.asarray(e.vector, dtype=numpy.float64) for e in embeddings], axis=0), space=space
    )


def _work(inputs: Mapping[str, Any], params: TaskParams) -> dict[str, Any]:
    return {"mean": mean_of([series.series_of(e) for e in inputs["embeddings"]])}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"mean": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, TaskParams, _work)
