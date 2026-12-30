"""The two sets of embeddings shared by `metrics.cca` and `metrics.cka`.

A set is a list of `Embedding` or `EmbeddingRows`, read as its rows in order, an `Absent` being one row. Neither
type carries a key or a time, so the two sets are paired by position, and a different number of rows is refused. A
pair with an absent or missing member is left out. A dimension that is constant over the kept rows, up
to float32 rounding (`varying_columns`), is dropped.
"""

from collections.abc import Sequence
from typing import Any

import numpy
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.results import Embedded
from senselab_worker.faults import ContentFault

from senselab.signal.tasks.embedding_checks import stacked, varying_columns

DECLARED: dict[str, Any] = {
    "absent": {"first": "accept", "second": "accept"},
    "by_position": ("first", "second"),
    "input_forms": dict.fromkeys(("first", "second"), "senselab.metrics.tasks.forms:scored_rows"),
}
"""How the two tasks take their sets."""


def paired(
    first: Sequence[Embedded | Absent], second: Sequence[Embedded | Absent]
) -> tuple[numpy.ndarray, numpy.ndarray, int]:
    """Return the two sets in float64, paired by row, and how many pairs were left out.

    Constant dimensions are left out too.

    Raises:
        ContentFault: as `stacked`, the sets have different numbers of rows, no pair has both members, or a set has
            no varying dimension.
    """
    left, left_causes, _, _ = stacked(first, "embeddings of the first set")
    right, right_causes, _, _ = stacked(second, "embeddings of the second set")
    if len(left) != len(right):
        raise ContentFault(
            f"the two sets have {len(left)} and {len(right)} rows: give two sets with the same number of rows, one "
            "for each item, in the same order"
        )
    keep = numpy.array([a is None and b is None for a, b in zip(left_causes, right_causes, strict=True)])
    if not keep.any():
        raise ContentFault(
            f"none of the {len(left)} pairs has both members: each is absent or missing in a set; give both for at "
            "least three items"
        )
    kept_left = _varying(numpy.asarray(left[keep], dtype=numpy.float64), "first")
    kept_right = _varying(numpy.asarray(right[keep], dtype=numpy.float64), "second")
    return kept_left, kept_right, len(left) - int(keep.sum())


def _varying(values: numpy.ndarray, which: str) -> numpy.ndarray:
    """Return `values` without a dimension that is constant over its rows.

    Raises:
        ContentFault: every dimension of the `which` set is constant.
    """
    keep = varying_columns(values)
    if not keep.any():
        raise ContentFault(f"the {which} set has no varying dimension: give a set whose dimensions vary")
    return values[:, keep]


def centered(values: numpy.ndarray, standardize: bool) -> numpy.ndarray:
    """Return `values` with each dimension centered, scaled to unit variance where `standardize`."""
    mean = values.mean(axis=0)
    if not standardize:
        return values - mean
    return (values - mean) / numpy.std(values, axis=0)
