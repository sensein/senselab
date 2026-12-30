"""`metrics.cka`: centered kernel alignment of two sets of embeddings.

The two sets hold the same items, one row for each, in the same order; their spaces and numbers of dimensions may
differ. Each set is turned into a Gram matrix: a dot product for `kernel="linear"`, or a Gaussian kernel whose
squared width is `rbf_width` squared times the median squared distance for `kernel="rbf"`. Each Gram matrix is
centered, and the value is the cosine of the two centered Gram matrices, from 0 to 1. Where `standardize` is on,
each dimension is centered and scaled to unit variance first. The value is not 1 by construction when there are fewer
items than dimensions. It is the plain, biased estimator, not the debiased one, and takes three or more items.
"""

from collections.abc import Mapping
from typing import Any, Literal

import numpy
from pydantic import Field
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import TaskParams, backend, task
from senselab_core.kernel.results import Embedded, Metric
from senselab_worker.faults import ContentFault
from senselab_worker.notes import validation

from senselab.absences import absence_of_all
from senselab.metrics.tasks import _paired, _worker

WORKER_MODULE = "senselab.metrics.tasks.cka"
MIN_ITEMS = 3  # invariant: two centered Gram matrices of two items are proportional
"""The fewest items: with two, the alignment is always 1."""
load = _worker.load


class CkaParams(TaskParams):
    """Params of `metrics.cka`."""

    kernel: Literal["linear", "rbf"] = Field(
        default="linear",
        description="`linear`, a dot product between the rows, or `rbf`, a Gaussian kernel. With `standardize` off, "
        "a rotation of a set leaves either value unchanged.",
        examples=["linear", "rbf"],
    )
    rbf_width: float = Field(
        default=1.0,
        gt=0,
        allow_inf_nan=False,
        description="The RBF kernel's width as a multiple of the median distance between the rows of a set: its "
        "squared width is `rbf_width` squared times their median squared distance. Ignored for `linear`.",
    )
    standardize: bool = Field(
        default=False,
        description="Center each dimension and scale it to unit variance first. Turn it on to weight every dimension "
        "alike; a rotation of a set then changes the value.",
    )


@task(
    name="metrics.cka",
    version="1",
    kind="transform",
    **_paired.DECLARED,
    other_counts={"pairs_left_out": "pairs left out because a member is absent or missing"},
)
class Cka:
    """Score two sets of embeddings of the same items: their centered kernel alignment, 0 to 1."""

    inputs = {"first": list[Embedded], "second": list[Embedded]}
    outputs = {"metric": Metric}
    Params = CkaParams


@backend(task="metrics.cka", name="numpy-cka", worker=WORKER_MODULE, **_worker.HOST_BACKEND)
class NumpyCka:
    """Gram matrices and their centering, in numpy."""


def _gram(values: numpy.ndarray, rbf_width: float) -> numpy.ndarray:
    """Return the RBF Gram matrix of `values`, about the median squared distance between rows."""
    dot: numpy.ndarray = values @ values.T
    norms: numpy.ndarray = numpy.diag(dot)
    distances: numpy.ndarray = -2.0 * dot + norms[:, None] + norms[None, :]
    gram: numpy.ndarray = numpy.exp(-distances / (2.0 * rbf_width**2 * max(float(numpy.median(distances)), 1e-10)))
    return gram


def _centered_gram(values: numpy.ndarray, kernel: str, rbf_width: float) -> numpy.ndarray:
    """Return the Gram matrix of `values`, a dot product or RBF, symmetrized and centered."""
    gram: numpy.ndarray = values @ values.T if kernel == "linear" else _gram(values, rbf_width)
    gram = (gram + gram.T) / 2.0
    centering: numpy.ndarray = numpy.eye(len(values)) - numpy.ones((len(values), len(values))) / len(values)
    centered: numpy.ndarray = centering @ gram @ centering
    return centered


def _linear_alignment(first: numpy.ndarray, second: numpy.ndarray, standardize: bool) -> float:
    """Return the linear alignment from dimension-by-dimension products, with no items-by-items array.

    Raises:
        ContentFault: a set does not vary between items.
    """
    left, right = (_paired.centered(values, standardize) for values in (first, second))
    cross: numpy.ndarray = left.T @ right
    denominator = float(numpy.linalg.norm(left.T @ left) * numpy.linalg.norm(right.T @ right))
    if denominator == 0.0:
        raise ContentFault(
            "a set does not vary between items, so its centered Gram matrix is all zeros: give a set whose rows differ"
        )
    return float(numpy.clip(float(numpy.sum(cross * cross)) / denominator, 0.0, 1.0))


def alignment(first: numpy.ndarray, second: numpy.ndarray, params: CkaParams) -> float:
    """Return the centered kernel alignment of `first` and `second`, each `(items, dimensions)`.

    Raises:
        ContentFault: there are fewer than `MIN_ITEMS` items, or a centered Gram matrix is all zeros, so a set does
            not vary between items.
    """
    if len(first) < MIN_ITEMS:
        raise ContentFault(f"{len(first)} items give 1 whatever they hold: give at least {MIN_ITEMS} items")
    if params.kernel == "linear" and first.shape[1] < len(first) and second.shape[1] < len(second):
        return _linear_alignment(first, second, params.standardize)
    grams = [
        _centered_gram(
            _paired.centered(values, True) if params.standardize else values, params.kernel, params.rbf_width
        )
        for values in (first, second)
    ]
    denominator = float(numpy.linalg.norm(grams[0]) * numpy.linalg.norm(grams[1]))
    if denominator == 0.0:
        raise ContentFault(
            "a set does not vary between items, so its centered Gram matrix is all zeros: give a set whose rows differ"
        )
    return float(numpy.clip(float(numpy.sum(grams[0] * grams[1])) / denominator, 0.0, 1.0))


def _absence(inputs: Mapping[str, Any]) -> Absent | None:
    return absence_of_all(inputs["first"]) or absence_of_all(inputs["second"])


def _notes(inputs: Mapping[str, Any], params: CkaParams) -> list[dict[str, Any]]:
    """Return the note counting the pairs left out, when any."""
    if _absence(inputs):
        return []
    *_, left_out = _paired.paired(inputs["first"], inputs["second"])
    return [validation("metrics.cka", {"pairs_left_out": left_out})] if left_out else []


def score(inputs: Mapping[str, Any], params: CkaParams) -> Metric | Absent:
    """Return the `metrics.cka` of `inputs["second"]` against `inputs["first"]`, or why a set has none.

    Raises:
        ContentFault: as `_paired.paired` and `alignment`.
    """
    if absent := _absence(inputs):
        return absent
    first, second, _ = _paired.paired(inputs["first"], inputs["second"])
    return Metric(
        name="cka",
        value=alignment(first, second, params),
        unit="ratio",
        items=len(first),
    )


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `metric@2.0` wire form per item, with its note, or its fault."""
    return _worker.serve(state, items, params, CkaParams, score, _notes)
