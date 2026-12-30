"""`signal.reduce`: the embeddings of one group in fewer dimensions, by principal components.

The backend `numpy` and its worker (`load`, `handle`) are this module; `reduce_embeddings` is the operation.
Only PCA is here.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy
from pydantic import Field
from senselab_core.kernel._base import value_digest
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import PROBE_KEY, TaskParams, task
from senselab_core.kernel.embedding_space import reduced_space
from senselab_core.kernel.reduced_embeddings import ReducedEmbeddings
from senselab_core.kernel.results import Embedded
from senselab_worker.faults import ContentFault

from senselab.absences import absence_of_all
from senselab.signal.tasks import series
from senselab.signal.tasks.embedding_checks import rank_of, rows_of, varying_columns

WORKER_MODULE = "senselab.signal.tasks.reduce"

BLOCK = 4096
"""The most rows held at a time when fitting and scoring, so a large group needs no full centred matrix."""
FIT_DECIMALS = 9
"""The decimals a fit is held to when naming its space, below the precision of float32 values."""


class ReduceParams(TaskParams):
    """Params of `signal.reduce`: the `method`, how many `n_components` to keep, and whether to scale."""

    method: Literal["pca"] = Field(
        default="pca",
        description="The dimensionality reduction method. Only `pca` is here.",
        examples=["pca"],
    )
    n_components: int = Field(
        default=2,
        ge=1,
        description="How many components to keep, at most as many as the directions the vectors vary in: no more "
        "than one less than the number of vectors, or than the number of dimensions.",
        examples=[2],
        json_schema_extra={PROBE_KEY: 4},
    )
    scale: bool = Field(
        default=False,
        description="Scale each dimension to equal variance before reducing. Off by default.",
        examples=[True],
    )


@task(
    name="signal.reduce",
    version="1",
    kind="transform",
    absent={"embeddings": "accept"},
    input_forms={"embeddings": "senselab.signal.tasks.forms:five_rows"},
    by_position=("embeddings",),
)
class Reduce:
    """Reduce `embeddings` of one space together to fewer dimensions, by principal components.

    Each value is one `Embedding` or many as `EmbeddingRows`; `source` and `row` of the result say which value
    and which of its rows each row was, in the order given, and a row without an embedding stays as a NaN row
    with its cause in `missing`. An `Absent` value is named in `absent_source` with its cause, and the others are
    reduced; with every value absent the result is the first's absence. The vectors that were reduced are centred
    on their mean, and scaled to equal variance only when `scale` is set. The sign of each component is fixed so
    its first largest loading is positive. `space` names the fit, so vectors reduced apart have another space.
    """

    inputs = {"embeddings": list[Embedded]}
    outputs = {"reduced": ReducedEmbeddings}
    Params = ReduceParams


@series.host_backend("signal.reduce", WORKER_MODULE, requirements=("numpy",))
class Numpy:
    """Principal components in numpy, in float64."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _centred(
    vectors: numpy.ndarray,
    rows: slice,
    mean: numpy.ndarray,
    spread: numpy.ndarray | None,
    scale: bool,
) -> numpy.ndarray:
    """Return `vectors[rows]` less `mean`, divided by `spread` when `scale` is set."""
    block = vectors[rows].astype(numpy.float64, copy=True)
    block -= mean
    if scale:
        assert spread is not None
        block /= spread
    return block


def _canonical_sign(components: numpy.ndarray) -> numpy.ndarray:
    """Return `components` with the sign of each row fixed by its first loading of largest size."""
    fixed = components.copy()
    for j, row in enumerate(fixed):
        peak = numpy.abs(row).max()
        first = numpy.flatnonzero(numpy.abs(row) >= peak - 1e-12)[0]
        if row[first] < 0:
            fixed[j] *= -1
    return fixed


def _fit_pca(
    vectors: numpy.ndarray, n_components: int, scale: bool
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray | None]:
    """Return the scores, variance shares, components, mean and spread of `vectors` (rows), centred, by PCA.

    The shares are of the total variance of all dimensions. The spread is None unless `scale` is set.

    Raises:
        ContentFault: `n_components` is over the rank of the centred vectors, a dimension is constant and `scale`
            is set, or the vectors have no variance.
    """
    count, dimensions = vectors.shape
    varies = varying_columns(vectors)
    if not varies.any():
        raise ContentFault(
            f"all {count} vectors of {dimensions} dimensions are the same, so there is no variance to explain; "
            "give vectors that differ"
        )
    mean = vectors.mean(axis=0, dtype=numpy.float64)
    spread = vectors.std(axis=0, dtype=numpy.float64) if scale else None
    if scale and len(constant := numpy.flatnonzero(~varies)):
        raise ContentFault(
            f"dimension {int(constant[0])} is constant, so it cannot be scaled to equal variance; "
            "set `scale` to False or leave it out"
        )
    covariance = numpy.zeros((dimensions, dimensions))
    for start in range(0, count, BLOCK):
        block = _centred(vectors, slice(start, min(start + BLOCK, count)), mean, spread, scale)
        covariance += block.T @ block
    values, vectors_of = numpy.linalg.eigh(covariance)
    values = numpy.maximum(values, 0.0)
    total = float(values.sum())
    rank = min(count - 1, rank_of(numpy.sqrt(values), mean / spread if spread is not None else mean, count))
    if n_components > rank:
        raise ContentFault(
            f"n_components is {n_components}, but these {count} vectors of {dimensions} dimensions vary in {rank} "
            f"direction{'s' * (rank != 1)}: give at most {rank}"
        )
    kept = numpy.arange(dimensions - 1, dimensions - n_components - 1, -1)
    components = _canonical_sign(vectors_of[:, kept].T)
    shares = values[kept] / total
    scores = numpy.empty((count, n_components))
    for start in range(0, count, BLOCK):
        block = _centred(vectors, slice(start, min(start + BLOCK, count)), mean, spread, scale)
        scores[start : start + BLOCK] = block @ components.T
    return scores, shares, components, mean, spread


def _fit_space(
    space: str,
    method: str,
    scale: bool,
    fit: tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray | None],
) -> str:
    """Return the space of the vectors reduced from `space` by the fit `(components, mean, spread)`."""

    def rounded(a: numpy.ndarray) -> numpy.ndarray:
        return numpy.round(a.astype(numpy.float64), FIT_DECIMALS)

    components, mean, spread = fit
    digest = value_digest(
        "signal.reduce.fit",
        {
            "method": method,
            "scale": scale,
            "mean": rounded(mean),
            "spread": rounded(spread) if spread is not None else None,
            "components": rounded(components),
        },
    )
    return reduced_space(space, digest)


def reduce_embeddings(embeddings: Sequence[Embedded | Absent], params: ReduceParams) -> ReducedEmbeddings:
    """Return `embeddings` reduced together to `params.n_components` dimensions, by PCA.

    Raises:
        ContentFault: as `rows_of`, or as `_fit_pca`.
    """
    vectors, _, _ = rows_of(embeddings, "embeddings to reduce")
    space = next(e.space for e in embeddings if not isinstance(e, Absent))
    scores, shares, components, mean, spread = _fit_pca(vectors, params.n_components, params.scale)
    out_vectors: list[numpy.ndarray] = []
    missing: list[str | None] = []
    out_source: list[int] = []
    out_row: list[int] = []
    taken = 0
    for i, e in enumerate(embeddings):
        if isinstance(e, Absent):
            continue
        for j, cause in enumerate(e.missing):
            if cause is None:
                out_vectors.append(scores[taken])
                taken += 1
            else:
                out_vectors.append(numpy.full(scores.shape[1], numpy.nan))
            missing.append(cause)
            out_source.append(i)
            out_row.append(j)
    absent = [(i, e.cause) for i, e in enumerate(embeddings) if isinstance(e, Absent)]
    return ReducedEmbeddings(
        space=_fit_space(space, params.method, params.scale, (components, mean, spread)),
        method=params.method,
        vectors=numpy.array(out_vectors, dtype=numpy.float64),
        missing=tuple(missing),
        source=numpy.array(out_source, dtype=int),
        row=numpy.array(out_row, dtype=int),
        explained_variance_ratio=shares,
        absent_source=numpy.array([i for i, _ in absent], dtype=int),
        absent_cause=tuple(cause for _, cause in absent),
    )


def _work(inputs: Mapping[str, Any], params: ReduceParams) -> dict[str, Any]:
    embeddings = [series.series_of(e) for e in inputs["embeddings"]]
    return {"reduced": absence_of_all(embeddings) or reduce_embeddings(embeddings, params)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"reduced": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, ReduceParams, _work)
