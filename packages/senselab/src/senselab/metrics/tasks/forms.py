"""The forms the metrics tasks' contract inputs take, each made of any value of the port's type (`input_forms`)."""

import numpy
from senselab_core.kernel.results import EmbeddingRows


def scored_rows(rows: EmbeddingRows) -> EmbeddingRows:
    """Return `rows` as five rows of rank two, below the four centered dimensions."""
    first = float(rows.vectors[0, 0])
    vectors = numpy.array(
        [
            [first, 1.0],
            [first + 1.0, 2.0],
            [first + 2.0, 1.0],
            [first + 3.0, 3.0],
            [first + 1.0, 4.0],
        ],
        dtype=float,
    )
    return EmbeddingRows(vectors=vectors, missing=(None,) * len(vectors), space=rows.space)
