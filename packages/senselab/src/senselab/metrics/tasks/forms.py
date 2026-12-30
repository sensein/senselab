"""The forms the metrics tasks' contract inputs take, each made of any value of the port's type (`input_forms`)."""

from collections.abc import Sequence
from typing import Any

import numpy
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.results import Embedded, EmbeddingRows


def scored_rows(elements: Sequence[Embedded]) -> list[Any]:
    """Return ten rows of rank two and an absence: enough items for drawn vectors of eight dimensions."""
    first = float(elements[0].vectors[0, 0])
    vectors = numpy.array([[first + k, (1.0, 2.0, 1.0, 3.0, 4.0)[k % 5]] for k in range(10)], dtype=float)
    rows = EmbeddingRows(vectors=vectors, missing=(None,) * len(vectors), space=elements[0].space)
    return [rows, Absent(cause_class="content", cause="not-measured")]
