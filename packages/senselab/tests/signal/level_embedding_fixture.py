"""A host backend that embeds a recording by its loudness: level x is the direction of the angle x, in radians."""

from typing import Any

import numpy
from senselab.signal.tasks import series
from senselab_core.kernel.results import Embedding
from senselab_core.kernel.wire import wire_form


def load(init: dict[str, Any]) -> None:  # noqa: ARG001 - a worker load
    """Load nothing."""


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:  # noqa: ARG001 - a worker handle
    """Return, per item, the direction of its first sample."""
    levels = [float(numpy.ravel(series.samples_of(series.series_of(item["inputs"]["audio"])))[0]) for item in items]
    made = [Embedding(vector=numpy.array([numpy.cos(x), numpy.sin(x)], numpy.float32), space="level") for x in levels]
    return [{"outputs": {"embedding": wire_form(e)}} for e in made]
