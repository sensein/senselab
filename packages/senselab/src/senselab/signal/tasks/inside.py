"""Which times lie inside some spans."""

import numpy
from senselab_core.kernel.results import Intervals


def inside(times: numpy.ndarray, spans: Intervals) -> numpy.ndarray:
    """Return which of the ascending `times` are in one of `spans`."""
    edges = numpy.zeros(times.size + 1, dtype=numpy.int64)
    numpy.add.at(edges, numpy.searchsorted(times, spans.start_ns), 1)
    numpy.add.at(edges, numpy.searchsorted(times, spans.end_ns), -1)
    return numpy.asarray(numpy.cumsum(edges[:-1]) > 0)
