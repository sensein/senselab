"""`metrics.cca`: the mean of the squared canonical correlations of two sets of embeddings.

The two sets hold the same items, one row for each, in the same order; their spaces and numbers of dimensions may
differ. Each dimension is centered, and scaled to unit variance where `standardize` is on. The canonical correlations
are the singular values of the product of the two centered sets' orthonormal bases, and the value is their mean
square over the smaller of the two ranks after centering, the number of canonical correlations. Centered data of
`n` items span at most `n - 1` dimensions: if either rank reaches `n - 1`, every canonical correlation is 1 and the
value is refused. If the ranks sum to more than `n - 1`, at least the excess over `n - 1` correlations are 1, and
the result carries a note counting them.
"""

from collections.abc import Mapping
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import TaskParams, backend, task
from senselab_core.kernel.results import Embedded, Metric
from senselab_worker.faults import ContentFault
from senselab_worker.notes import validation

from senselab.absences import absence_of_all
from senselab.metrics.tasks import _paired, _worker
from senselab.signal.tasks.embedding_checks import rank_of

WORKER_MODULE = "senselab.metrics.tasks.cca"
load = _worker.load


class CcaParams(TaskParams):
    """Params of `metrics.cca`."""

    standardize: bool = Field(
        default=True,
        description="Center each dimension and scale it to unit variance first. Turn it off to center only: the value "
        "is unchanged, up to rounding.",
    )


@task(
    name="metrics.cca",
    version="1",
    kind="transform",
    **_paired.DECLARED,
    other_counts={
        "correlations_that_are_1_by_construction": "canonical correlations that are 1 by construction, because the "
        "two ranks sum to more than one less than the number of items",
        "pairs_left_out": "pairs left out because a member is absent or missing",
    },
)
class Cca:
    """Score two sets of embeddings of the same items: the mean of their squared canonical correlations, 0 to 1.

    When the two ranks after centering sum to more than one less than the number of items, at least that many
    correlations are 1 by construction. The result carries a note counting them,
    `correlations_that_are_1_by_construction`; there is no note when none is forced.
    """

    inputs = {"first": list[Embedded], "second": list[Embedded]}
    outputs = {"metric": Metric}
    Params = CcaParams


@backend(task="metrics.cca", name="numpy-cca", worker=WORKER_MODULE, **_worker.HOST_BACKEND)
class NumpyCca:
    """Canonical correlations from the singular values of centered sets, in numpy."""


def _basis(values: numpy.ndarray, standardize: bool) -> numpy.ndarray:
    """Return the orthonormal basis of the centered `values`, one column per direction they vary in."""
    left, singular, _ = numpy.linalg.svd(_paired.centered(values, standardize), full_matrices=False)
    centre = values.mean(axis=0) / (numpy.std(values, axis=0) if standardize else 1.0)
    return left[:, : rank_of(singular, centre, len(values))]


def _bases(first: numpy.ndarray, second: numpy.ndarray, standardize: bool) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return the orthonormal bases of the centered `first` and `second`, each column one direction it varies in."""
    return _basis(first, standardize), _basis(second, standardize)


def _forced(items: int, first_rank: int, second_rank: int) -> int:
    """Return how many correlations are 1 by construction, refusing when every correlation is.

    Raises:
        ContentFault: a set does not vary, or either rank reaches one less than `items`.
    """
    if first_rank == 0 or second_rank == 0:
        raise ContentFault(f"a set does not vary between its {items} items: give a set whose dimensions vary")
    if max(first_rank, second_rank) >= items - 1:
        raise ContentFault(
            f"the first set varies in {first_rank} and the second in {second_rank} centered dimensions, of at most "
            f"{items - 1} for {items} items: every canonical correlation is 1 by construction; "
            f"give at least {max(first_rank, second_rank) + 2} items"
        )
    return max(0, first_rank + second_rank - (items - 1))


def canonical_correlations(first: numpy.ndarray, second: numpy.ndarray, standardize: bool) -> float:
    """Return the mean of the squared canonical correlations of `first` and `second`, each `(items, dimensions)`.

    The mean is over the smaller of the two ranks after centering, the number of canonical correlations.

    Raises:
        ContentFault: a set does not vary, or either rank reaches one less than the number of items.
    """
    left, right = _bases(first, second, standardize)
    _forced(len(first), left.shape[1], right.shape[1])
    singular = numpy.linalg.svd(left.T @ right, compute_uv=False)
    return float(numpy.mean(numpy.clip(singular, 0.0, 1.0) ** 2))


def _notes(inputs: Mapping[str, Any], params: CcaParams) -> list[dict[str, Any]]:
    """Return the note counting the pairs left out and the correlations that are 1 by construction, when any."""
    if _absence(inputs):
        return []
    first, second, left_out = _paired.paired(inputs["first"], inputs["second"])
    left, right = _bases(first, second, params.standardize)
    forced = _forced(len(first), left.shape[1], right.shape[1])
    counts = {"pairs_left_out": left_out, "correlations_that_are_1_by_construction": forced}
    said = {name: n for name, n in counts.items() if n}
    return [validation("metrics.cca", said)] if said else []


def _absence(inputs: Mapping[str, Any]) -> Absent | None:
    return absence_of_all(inputs["first"]) or absence_of_all(inputs["second"])


def score(inputs: Mapping[str, Any], params: CcaParams) -> Metric | Absent:
    """Return the `metrics.cca` of `inputs["second"]` against `inputs["first"]`, or why a set has none.

    Raises:
        ContentFault: as `_paired.paired` and `canonical_correlations`.
    """
    if absent := _absence(inputs):
        return absent
    first, second, _ = _paired.paired(inputs["first"], inputs["second"])
    return Metric(
        name="cca",
        value=canonical_correlations(first, second, params.standardize),
        unit="ratio",
        items=len(first),
    )


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `metric@2.0` wire form per item, with its note, or its fault."""
    return _worker.serve(state, items, params, CcaParams, score, _notes)
