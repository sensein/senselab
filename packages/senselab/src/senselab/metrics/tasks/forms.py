"""The forms the metrics tasks' contract inputs take, each made of any value of the port's type (`input_forms`)."""

import numpy
from senselab_core.kernel.results import EmbeddingRows


def scored_rows(rows: EmbeddingRows) -> EmbeddingRows:
    """Return `rows` as ten rows of rank two: enough items for drawn vectors of eight dimensions."""
    first = float(rows.vectors[0, 0])
    vectors = numpy.array([[first + k, (1.0, 2.0, 1.0, 3.0, 4.0)[k % 5]] for k in range(10)], dtype=float)
    return EmbeddingRows(vectors=vectors, missing=(None,) * len(vectors), space=rows.space)
