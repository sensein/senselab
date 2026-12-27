"""A host backend that embeds each half second of a recording by its loudness, as rows; a silent one has none.

A recording that starts at `UNREADABLE` is absent by its content, and one at `UNAVAILABLE` by the environment.
"""

from typing import Any

import numpy
from level_embedding_fixture import load
from senselab.signal.tasks import series
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.results import EmbeddingRows
from senselab_core.kernel.wire import wire_form

__all__ = ["UNAVAILABLE", "UNREADABLE", "handle", "load"]

UNREADABLE = -1.0
UNAVAILABLE = -2.0
ABSENT = {
    UNREADABLE: Absent(cause_class="content", cause="unreadable"),
    UNAVAILABLE: Absent(cause_class="environment", cause="resource-unavailable"),
}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:  # noqa: ARG001 - a worker handle
    """Return, per item, the direction of the first sample of each half second."""
    made: list[Absent | EmbeddingRows] = []
    for item in items:
        samples = numpy.ravel(series.samples_of(series.series_of(item["inputs"]["audio"])))[::8000]
        if samples[0] in ABSENT:
            made.append(ABSENT[float(samples[0])])
            continue
        vectors = numpy.column_stack([numpy.cos(samples), numpy.sin(samples)]).astype(numpy.float32)
        vectors[samples == 0] = numpy.nan
        missing = tuple("no-speech" if x == 0 else None for x in samples)
        made.append(EmbeddingRows(vectors=vectors, missing=missing, space="level"))
    return [{"outputs": {"embeddings": wire_form(value)}} for value in made]
