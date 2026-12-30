"""The number of directions float32 vectors vary in, on made sets where it is known."""

import numpy
import pytest
from senselab.signal.tasks.embedding_checks import rank_of

RNG = numpy.random.default_rng(0)


def _real(count: int, dimensions: int, smallest: float) -> numpy.ndarray:
    """Return independent columns, the spread falling evenly from 1 to `smallest`."""
    return (RNG.standard_normal((count, dimensions)) * numpy.geomspace(1.0, smallest, dimensions)).astype(numpy.float32)


def _with_sums(count: int, dimensions: int, sums: int, offset: float) -> numpy.ndarray:
    """Return independent columns around `offset`, and `sums` weighted sums of them, each rounded to float32."""
    real = (_real(count, dimensions, 1.0) + offset).astype(numpy.float32)
    weights = RNG.standard_normal((dimensions, sums)).astype(numpy.float32)
    return numpy.concatenate([real, (real @ weights).astype(numpy.float32)], axis=1)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("vectors", "directions"),
    [
        pytest.param(_real(100_000, 20, 5e-3), 20, id="many-items"),
        pytest.param(_real(2_000, 200, 1e-4), 200, id="small-directions"),
        pytest.param(_with_sums(6, 3, 3, 0.0), 3, id="sums"),
        pytest.param(_with_sums(500, 20, 5, 1000.0), 20, id="sums-far-from-zero"),
        pytest.param(_with_sums(100_000, 20, 5, 0.0), 20, id="sums-of-many-items"),
    ],
)
def test_real_directions_count_and_sums_do_not(vectors: numpy.ndarray, directions: int) -> None:
    """Directions down to 1e-4 of the largest count, whatever the number of items; a sum of columns never does."""
    wide = vectors.astype(numpy.float64)
    centre = wide.mean(axis=0)
    centred = wide - centre
    singular = numpy.sqrt(numpy.maximum(numpy.linalg.eigvalsh(centred.T @ centred), 0.0))
    assert rank_of(singular, centre, len(wide)) == directions
