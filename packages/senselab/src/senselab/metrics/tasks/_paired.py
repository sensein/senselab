"""The two `EmbeddingRows` sets shared by `metrics.cca` and `metrics.cka`.

`EmbeddingRows` carries no key or time for a row, only its vectors, whether it is missing, and its space, so the
sets are paired by position, in the order given, and a different number of rows is refused. A row missing or with
a NaN in either set is left out, with the rows that remain. A dimension that is constant over the kept rows is
dropped.
"""

import numpy
from senselab_core.kernel.results import EmbeddingRows
from senselab_worker.faults import ContentFault


def paired(first: EmbeddingRows, second: EmbeddingRows) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return the two sets in float64, paired by row, with missing rows and constant dimensions left out.

    Raises:
        ContentFault: the sets have different numbers of rows, no row is present in both, or a set has no varying
            dimension.
    """
    if len(first.vectors) != len(second.vectors):
        raise ContentFault(
            f"the two sets have {len(first.vectors)} and {len(second.vectors)} rows: give two sets with the same "
            "number of rows, one for each item, in the same order"
        )
    keep = numpy.array(
        [
            first.missing[i] is None
            and second.missing[i] is None
            and not numpy.isnan(first.vectors[i]).any()
            and not numpy.isnan(second.vectors[i]).any()
            for i in range(len(first.vectors))
        ]
    )
    if not keep.any():
        raise ContentFault(
            f"no row is present in both sets: {len(first.vectors)} rows in the first and {len(second.vectors)} in "
            "the second, every one missing in at least one; give a row in both for at least one item"
        )
    left = numpy.asarray(first.vectors[keep], dtype=numpy.float64)
    right = numpy.asarray(second.vectors[keep], dtype=numpy.float64)
    return _varying(left, "first"), _varying(right, "second")


def _varying(values: numpy.ndarray, which: str) -> numpy.ndarray:
    """Return `values` without a dimension that is constant over its rows.

    Raises:
        ContentFault: every dimension of the `which` set is constant.
    """
    keep = numpy.std(values, axis=0) > 0.0
    if not keep.any():
        raise ContentFault(f"the {which} set has no varying dimension: give a set whose dimensions vary")
    return values[:, keep]


def centered(values: numpy.ndarray, standardize: bool) -> numpy.ndarray:
    """Return `values` with each dimension centered, scaled to unit variance where `standardize`."""
    mean = values.mean(axis=0)
    if not standardize:
        return values - mean
    return (values - mean) / numpy.std(values, axis=0)
