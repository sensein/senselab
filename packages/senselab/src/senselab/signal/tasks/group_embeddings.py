"""`signal.group_embeddings`: embeddings of one space sorted into groups of like ones, such as one per person.

The backend `numpy` and its worker (`load`, `handle`) are this module; `group` is the operation, and
`data/embedding_bands.yaml` the bands known per space.
"""

import heapq
from collections.abc import Mapping, Sequence
from importlib import resources
from itertools import combinations
from typing import Annotated, Any, NamedTuple

import numpy
from pydantic import Field, field_validator
from scipy.cluster.hierarchy import fcluster, linkage
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.embedding_groups import EmbeddingGroups, GroupPair, group_label
from senselab_core.kernel.results import Embedding
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import ContentFault

from senselab.signal.tasks import series
from senselab.signal.tasks.embedding_checks import one_space

WORKER_MODULE = "senselab.signal.tasks.group_embeddings"
BANDS_FILE = "signal/data/embedding_bands.yaml"
BANDS: Mapping[str, tuple[float, float]] = load_yaml(
    resources.files("senselab").joinpath(BANDS_FILE), "embedding_bands.yaml"
)["bands"]
"""The `band` of each space for which one was measured."""

LEFT_OUT = frozenset({"small-group", "no-group-near"})
"""The reasons of a `left_out` embedding; with any other it is `unsure`."""
Cosine = Annotated[float, Field(ge=-1, le=1)]


class GroupEmbeddingsParams(TaskParams):
    """Params of `signal.group_embeddings`: the `band`, the smallest group and the most embeddings clustered."""

    band: tuple[Cosine, Cosine] | None = Field(
        default=None,
        description="Two cosine similarities, lower first: two embeddings under the first are different, and from the "
        "second on the same, such as the same person; between them it is not sure. They depend on the model: see how "
        "similar the embeddings of a few known people are, within and between them. Default: the packaged band of the "
        "embeddings' space, if it has one.",
        examples=[[0.4, 0.6]],
        json_schema_extra={"contract_probe": [0.4, 0.6]},
    )
    min_group_fraction: float = Field(
        default=0.05,
        ge=0,
        le=1,
        description="Smallest group kept, as a fraction of all embeddings; the embeddings of a smaller one are left "
        "out. It drops a person who appears briefly: set 0 to keep every group.",
        examples=[0.0],
    )
    max_clustered: int = Field(
        default=2000,
        ge=2,
        description="Most embeddings clustered with one another; of more, a sample is clustered and the others join "
        "the group they are most similar to. Memory grows with its square.",
        examples=[500],
    )

    @field_validator("band")
    @classmethod
    def _check_band(cls, band: tuple[float, float] | None) -> tuple[float, float] | None:
        if band is not None and band[0] > band[1]:
            raise ValueError(f"the lower similarity of `band` comes first, got {list(band)}")
        return band


@task(name="signal.group_embeddings", version="1", kind="transform", data_sources=(BANDS_FILE,))
class GroupEmbeddings:
    """Sort `embeddings` of one space into `groups` of like ones, such as one per person.

    They are clustered by average linkage on cosine distance, cut at the upper similarity of `band`. An embedding that
    fits no group clearly is `unsure`, and one of a group that is too small is `left_out`; neither has a label. The
    order of the embeddings changes only which group is `P0`. The similarity to a group is to all that were clustered
    in it, the unsure ones included.

    Reasons to be unsure are `not-close-enough` (less like its closest group than the upper similarity),
    `nearer-another-group` (than the one it was clustered in), `fits-two-groups`, and `no-sure-group` (no embedding of
    its group is clearly in it). Reasons to be left out are `small-group`, and `no-group-near` for one that was not
    clustered itself and is less like every group than the lower similarity.
    """

    inputs = {"embeddings": list[Embedding]}
    outputs = {"groups": EmbeddingGroups}
    Params = GroupEmbeddingsParams


@series.host_backend(
    "signal.group_embeddings", WORKER_MODULE, requirements=("numpy", "scipy"), data_sources=(BANDS_FILE,)
)
class Numpy:
    """Average linkage in scipy, similarities in numpy, in float64."""


def band_of(
    space: str, params: GroupEmbeddingsParams, bands: Mapping[str, tuple[float, float]] = BANDS
) -> tuple[float, float]:
    """Return the `band` of `params`, else the one of `space` in `bands`.

    Raises:
        ContentFault: neither has one.
    """
    if params.band is not None:
        return params.band
    if space not in bands:
        raise ContentFault(f"no similarities are packaged for the space {space!r}; set the param `band`")
    lower, upper = bands[space]
    return lower, upper


def _units(embeddings: Sequence[Embedding]) -> numpy.ndarray:
    raw = numpy.stack([numpy.asarray(e.vector, dtype=numpy.float64) for e in embeddings])
    norm = numpy.linalg.norm(raw, axis=1, keepdims=True)
    if not norm.all():
        raise ContentFault(f"embedding {int(norm.argmin())}, counting from 0, is all zeros, so it has no direction")
    units: numpy.ndarray = raw / norm
    return units


def clusters(units: numpy.ndarray, same_from: float, max_clustered: int) -> numpy.ndarray:
    """Return the cluster, from 0, of each unit vector in the rows of `units`, or -1 for one that joins none.

    Rows are in an order made from their values, so that neither a tie nor the sample depends on the order given.
    """
    count = len(units)
    sample = numpy.unique(numpy.linspace(0, count - 1, min(count, max_clustered)).round().astype(int))
    found = numpy.full(count, -1)
    found[sample] = 0
    if len(sample) > 1:
        tree = linkage(units[sample], method="average", metric="cosine")
        found[sample] = fcluster(tree, 1.0 - same_from, "distance") - 1
    copies = numpy.all(units[1:] == units[:-1], axis=1)
    run = numpy.concatenate([[0], numpy.cumsum(~copies)])
    of_run = numpy.full(run[-1] + 1, -1)
    of_run[run[sample]] = found[sample]
    joined: numpy.ndarray = of_run[run]
    rest = numpy.flatnonzero(joined < 0)
    mean = numpy.stack([units[joined == g].mean(axis=0) for g in range(joined.max() + 1)])
    for start in range(0, len(rest), max_clustered):
        block = rest[start : start + max_clustered]
        similarity = units[block] @ mean.T
        best = similarity.argmax(axis=1)
        joined[block] = numpy.where(similarity[numpy.arange(len(block)), best] >= same_from, best, -1)
    return joined


def _similarities(units: numpy.ndarray, group: numpy.ndarray) -> numpy.ndarray:
    """Return each row's mean cosine to the members of each group, itself left out; -inf where none is left."""
    size = numpy.bincount(group[group >= 0])
    total = numpy.stack([units[group == g].sum(axis=0) for g in range(len(size))]) if len(size) else units[:0]
    mean: numpy.ndarray = units @ total.T
    [inside] = numpy.nonzero(group >= 0)
    own = group[inside]
    left_out = mean[inside, own] - numpy.einsum("ij,ij->i", units[inside], units[inside])
    mean /= size
    others = size[own] - 1
    mean[inside, own] = numpy.where(others > 0, left_out / numpy.maximum(others, 1), 0.0)
    numpy.clip(mean, -1.0, 1.0, out=mean)
    mean[inside[others == 0], own[others == 0]] = -numpy.inf
    return mean


class _Row(NamedTuple):
    """One embedding: the group it was clustered in or -1, why it has no label, and its closest two groups."""

    own: int
    reason: str | None
    closest: tuple[int, int]
    similarity: tuple[float, float]


def _reason(similarity: numpy.ndarray, own: int, lower: float, upper: float) -> str | None:
    """Return why the embedding `similarity` is of, one value per group, is surely in no group, or None if it is."""
    best = similarity.max(initial=-numpy.inf)
    if own < 0:
        return "no-group-near" if best < lower else "not-close-enough"
    if similarity[own] == -numpy.inf:
        return None
    if best > similarity[own]:
        return "nearer-another-group"
    if best < upper:
        return "not-close-enough"
    return "fits-two-groups" if numpy.count_nonzero(similarity >= upper) > 1 else None


def _row(similarity: numpy.ndarray, own: int, reason: str | None) -> _Row:
    """Return the row of an embedding; one alone in its group has no closest group, and the other closest second."""
    ranked = heapq.nsmallest(2, range(len(similarity)), key=lambda g: (-similarity[g], g != own))
    values = {g: float(similarity[g]) for g in ranked if similarity[g] > -numpy.inf}
    alone = own >= 0 and similarity[own] == -numpy.inf
    first, second = [*([-1] if alone else []), *values, -1, -1][:2]
    return _Row(own, reason, (first, second), (values.get(first, numpy.nan), values.get(second, numpy.nan)))


def _keep(group: numpy.ndarray, kept: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return `group` with the `kept` groups numbered from 0 and the others -1, and which rows were in the others."""
    found = numpy.append(numpy.where(kept, numpy.cumsum(kept) - 1, -1), -1)[group]
    return found, (group >= 0) & (found < 0)


def _rows(units: numpy.ndarray, found: numpy.ndarray, band: tuple[float, float], smallest: float) -> list[_Row]:
    """Return a row per unit vector, once the groups under `smallest` and those no vector is surely in are taken out."""
    found, small = _keep(found, numpy.bincount(found[found >= 0]) >= smallest)
    similarity = _similarities(units, found)
    sure = [own for own, row in zip(found.tolist(), similarity, strict=True) if _reason(row, own, *band) is None]
    clear = numpy.isin(numpy.arange(similarity.shape[1]), sure)
    found, unclear = _keep(found, clear)
    rows = []
    for row, own, is_small, is_unclear in zip(similarity[:, clear], found.tolist(), small, unclear, strict=True):
        reason = "small-group" if is_small else "no-sure-group" if is_unclear else _reason(row, own, *band)
        rows.append(_row(row, own, reason))
    return rows


def _pairs(units: numpy.ndarray, own: numpy.ndarray, names: Mapping[int, str], lower: float) -> tuple[GroupPair, ...]:
    """Return the pairs of groups whose members are at least `lower` alike on average, in the order of `names`."""
    mean = {g: units[own == g].mean(axis=0) for g in names}
    found = [(a, b, float(numpy.clip(mean[a] @ mean[b], -1.0, 1.0))) for a, b in combinations(names, 2)]
    return tuple(GroupPair(first=names[a], second=names[b], similarity=s) for a, b, s in found if s >= lower)


def group(embeddings: Sequence[Embedding], params: GroupEmbeddingsParams) -> EmbeddingGroups:
    """Return the groups of `embeddings`.

    Raises:
        ContentFault: there is no embedding, one differs from the first in space or size or has no direction, or there
            is no band for their space.
    """
    space = one_space(embeddings, "embeddings to group")
    lower, upper = band_of(space, params)
    units = _units(embeddings)
    order = numpy.lexsort(units.T)
    units = units[order]
    found = clusters(units, upper, params.max_clustered)
    ordered = _rows(units, found, (lower, upper), params.min_group_fraction * len(units))
    rows = [ordered[i] for i in numpy.argsort(order)]
    seen = dict.fromkeys(row.own for row in rows if row.reason is None)
    names = {g: group_label(i) for i, g in enumerate(seen)}
    return EmbeddingGroups(
        space=space,
        same_from=upper,
        different_below=lower,
        label=tuple(names[row.own] if row.reason is None else None for row in rows),
        status=tuple(
            "grouped" if row.reason is None else "left_out" if row.reason in LEFT_OUT else "unsure" for row in rows
        ),
        reason=tuple(row.reason for row in rows),
        nearest=tuple(names.get(row.closest[0]) for row in rows),
        similarity=numpy.array([row.similarity[0] for row in rows]),
        second_nearest=tuple(names.get(row.closest[1]) for row in rows),
        second_similarity=numpy.array([row.similarity[1] for row in rows]),
        may_be_one=_pairs(units, numpy.array([row.own for row in ordered]), names, lower),
    )


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: GroupEmbeddingsParams) -> dict[str, Any]:
    return {"groups": group([series.series_of(e) for e in inputs["embeddings"]], params)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"groups": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, GroupEmbeddingsParams, _work)
