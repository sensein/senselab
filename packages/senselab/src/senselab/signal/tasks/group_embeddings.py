"""`signal.group_embeddings`: embeddings of one space sorted into groups of like ones, such as one per person.

The backend `numpy` and its worker (`load`, `handle`) are this module; `group` is the operation, and
`data/embedding_bands.yaml` the bands known per space.
"""

import heapq
from collections import Counter
from collections.abc import Mapping, Sequence
from functools import partial
from importlib import resources
from typing import Annotated, Any, NamedTuple

import numpy
from pydantic import ConfigDict, Field, field_validator
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csr_array
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.embedding_groups import EmbeddingGroups, GroupPair, group_label
from senselab_core.kernel.results import Embedded
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import ContentFault

from senselab.signal.tasks import series
from senselab.signal.tasks.embedding_checks import rows_of

WORKER_MODULE = "senselab.signal.tasks.group_embeddings"
BANDS_FILE = "signal/data/embedding_bands.yaml"
BANDS: Mapping[str, tuple[float, float]] = load_yaml(
    resources.files("senselab").joinpath(BANDS_FILE), "embedding_bands.yaml"
)["bands"]
"""The `band` of each space for which one was measured. The first one makes `band` optional for every space, so one
without a value is then refused only in the worker, after its embeddings were computed."""

NO_BAND = (
    "set the param `band`, two cosine similarities with the smaller first, such as band=(0.4, 0.6): the page of "
    "`signal.group_embeddings` says how to choose them for your model"
)
LEFT_OUT = frozenset({"small-group", "no-group-near"})
"""The reasons of a `left_out` embedding; with any other it is `unsure`."""
DECIMALS = 9
"""The decimals a cosine is held to: below the precision of float32 components, above the rounding of float64 sums, so
that equal embeddings have equal similarities and one at a value of `band` is not under it."""
BLOCK = 1024  # invariant: the rows multiplied at a time; the result is the same whatever it is
Cosine = Annotated[float, Field(ge=-1, le=1)]


def _require_band(bands: Mapping[str, tuple[float, float]], schema: dict[str, Any]) -> None:
    """State `band` as required in `schema` while `bands` is empty; the params refuse a call without it."""
    if not bands:
        band = schema["properties"]["band"]
        del band["default"]
        band.update(band.pop("anyOf")[0])
        schema["required"] = ["band"]


class GroupEmbeddingsParams(TaskParams):
    """Params of `signal.group_embeddings`: the `band`, the smallest group, and how much is clustered and listed."""

    model_config = ConfigDict(json_schema_extra=partial(_require_band, BANDS))

    band: tuple[Cosine, Cosine] | None = Field(
        default=None,
        validate_default=True,
        description="Must be given, as no model has a packaged value yet: two cosine similarities, the smaller first, "
        "such as `(0.4, 0.6)`. From the second on, an embedding is taken as like a group, by its mean similarity to "
        "the members; under the first, as unlike it; between them it is not sure. The task's page says how to choose "
        "them for your model.",
        examples=[[0.4, 0.6]],
        json_schema_extra={"contract_probe": [0.4, 0.6]},
    )
    min_group_fraction: float = Field(
        default=0.05,
        ge=0,
        le=1,
        description="Smallest group kept, as a fraction of all embeddings; the embeddings of a smaller one are left "
        "out. Small groups are often short or noisy samples, but also people who appear briefly. With 0 every group "
        "is kept, and each such sample counts as a group.",
        examples=[0.0],
    )
    max_clustered: int = Field(
        default=2000,
        ge=2,
        description="Most embeddings clustered with one another; of more, a sample is clustered and the others join "
        "the group they are most similar to. Memory grows with its square.",
        examples=[500],
    )
    max_pairs: int = Field(
        default=100,
        ge=0,
        description="Most pairs of groups listed in `may_be_one`, the most alike first; `may_be_one_count` counts "
        "them all.",
        examples=[10],
    )

    @field_validator("band")
    @classmethod
    def _check_band(cls, band: tuple[float, float] | None) -> tuple[float, float] | None:
        if band is None and not BANDS:
            raise ValueError(NO_BAND)
        if band is not None and band[0] > band[1]:
            raise ValueError(f"the smaller similarity of `band` comes first, got {list(band)}")
        return band


@task(
    name="signal.group_embeddings",
    version="2",
    kind="transform",
    data_sources=(BANDS_FILE,),
    absent={"embeddings": "accept"},
    input_forms={"embeddings": "senselab.signal.tasks.forms:last_absent"},
    by_position=("embeddings",),
)
class GroupEmbeddings:
    """Group `embeddings` by the `band` you give: cosines under its first number are unlike, from its second on alike.

    Each value is one `Embedding` or many as `EmbeddingRows`, all of one space; `source` and `row` of the result say
    which value and which of its rows each embedding was. An `Absent` value, such as that of a recording that cannot be
    read, is named in `absent_source` with its cause, and the others are grouped; with every value absent the result is
    the first's absence, and with one whose cause is the environment's it is that absence. The embeddings are clustered
    by average linkage on cosine distance, cut at the upper similarity of `band`. An embedding that fits no group
    clearly is `unsure`, and one of a group that is too small is `left_out`; neither has a label. The order of the
    embeddings changes only which group is `P0`. The similarity to a group is to all that were clustered in it or joined
    it, the unsure ones included.

    Reasons to be unsure are `not-close-enough` (less like its closest group than the upper similarity),
    `nearer-another-group` (than its own), `fits-two-groups`, and `no-sure-group` (no embedding of its group is clearly
    in it). A group that is left out has no name, and makes an embedding of another unsure only when it is nearer.
    Reasons to be left out are `small-group`, and `no-group-near` for one that was not clustered itself and is less like
    every group than the lower similarity.
    """

    inputs = {"embeddings": list[Embedded]}
    outputs = {"groups": EmbeddingGroups}
    Params = GroupEmbeddingsParams


@series.host_backend(
    "signal.group_embeddings",
    WORKER_MODULE,
    version="2",
    requirements=("numpy", "scipy"),
    data_sources=(BANDS_FILE,),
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
        raise ContentFault(f"no `band` is packaged for the space {space!r}; {NO_BAND}")
    lower, upper = bands[space]
    return lower, upper


def unit_vectors(embeddings: Sequence[Embedded]) -> numpy.ndarray:
    """Return the direction of each embedding as a row of length 1.

    Raises:
        ContentFault: as `rows_of`, or one is all zeros.
    """
    return _units(*rows_of(embeddings, "embeddings"))


def _units(vectors: numpy.ndarray, source: numpy.ndarray, row: numpy.ndarray) -> numpy.ndarray:
    raw = vectors.astype(numpy.float64)
    norm = numpy.linalg.norm(raw, axis=1, keepdims=True)
    if not norm.all():
        i = int(norm.argmin())
        raise ContentFault(f"embedding {source[i]}, row {row[i]}, counting from 0, is all zeros, so has no direction")
    units: numpy.ndarray = raw / norm
    return units


def group_sums(units: numpy.ndarray, group: numpy.ndarray, count: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return the sum and the number of the unit vectors in each of `count` groups; a row of group -1 is in none."""
    [held] = numpy.nonzero(group >= 0)
    member = csr_array((numpy.ones(len(held)), (group[held], held)), shape=(count, len(units)))
    return member @ units, numpy.bincount(group[held], minlength=count)


def cosines(mean: numpy.ndarray) -> numpy.ndarray:
    """Return cosines, or means of them, as they are held: to `DECIMALS` decimals, within -1 and 1."""
    found: numpy.ndarray = numpy.round(mean, DECIMALS).clip(-1.0, 1.0)
    return found


def _sample(count: int, most: int) -> numpy.ndarray:
    """Return the rows clustered with one another: all, or `most` of them, evenly spaced from first to last."""
    rows: numpy.ndarray = numpy.linspace(0, count - 1, min(count, most)).round().astype(int)
    return rows


def _join(units: numpy.ndarray, group: numpy.ndarray, count: int, same_from: float) -> numpy.ndarray:
    """Return `group` with each row of -1 in the group it is most like, from `same_from` on, until none is that like."""
    group = group.copy()
    while len(rest := numpy.flatnonzero(group < 0)):
        total, size = group_sums(units, group, count)
        for start in range(0, len(rest), BLOCK):
            rows = rest[start : start + BLOCK]
            similarity = cosines(units[rows] @ total.T / size)
            best = similarity.argmax(axis=1)
            group[rows] = numpy.where(similarity.max(axis=1) >= same_from, best, -1)
        if (group[rest] < 0).all():
            break
    return group


def merges(units: numpy.ndarray) -> numpy.ndarray:
    """Return the merges of the rows of `units`, at least two, as scipy's `linkage` gives them, by falling likeness."""
    tree: numpy.ndarray = linkage(units, method="average", metric="cosine")
    return tree


def clusters(units: numpy.ndarray, same_from: float, max_clustered: int) -> numpy.ndarray:
    """Return the cluster, from 0, of each unit vector in the rows of `units`, or -1 for one that is like none.

    Rows are in an order made from their values, so that neither a tie nor the sample depends on the order given.
    """
    sample = _sample(len(units), max_clustered)
    found = numpy.zeros(len(sample), dtype=int)
    if len(sample) > 1:
        found = fcluster(merges(units[sample]), 1.0 - same_from + 0.5 * 10.0**-DECIMALS, "distance") - 1
    copies = numpy.all(units[1:] == units[:-1], axis=1)
    run = numpy.concatenate([[0], numpy.cumsum(~copies)])
    of_run = numpy.full(run[-1] + 1, -1)
    of_run[run[sample]] = found
    return _join(units, of_run[run], int(found.max()) + 1, same_from)


def _similarities(units: numpy.ndarray, group: numpy.ndarray) -> numpy.ndarray:
    """Return each row's mean cosine to the members of each group, itself left out; -inf where none is left."""
    total, size = group_sums(units, group, int(group.max()) + 1)
    mean: numpy.ndarray = units @ total.T
    [inside] = numpy.nonzero(group >= 0)
    own = group[inside]
    left_out = mean[inside, own] - numpy.einsum("ij,ij->i", units[inside], units[inside])
    mean /= size
    others = size[own] - 1
    mean[inside, own] = numpy.where(others > 0, left_out / numpy.maximum(others, 1), 0.0)
    mean = cosines(mean)
    mean[inside[others == 0], own[others == 0]] = -numpy.inf
    return mean


def _reason(similarity: numpy.ndarray, own: int, kept: numpy.ndarray, lower: float, upper: float) -> str | None:
    """Return why the embedding `similarity` is of, one value per group, is surely in no group, or None if it is.

    A group that is not in the mask `kept` counts only where it is nearer than the embedding's own.
    """
    best = similarity.max()
    if own < 0:
        return "no-group-near" if best < lower else "not-close-enough"
    if similarity[own] == -numpy.inf:
        return "nearer-another-group" if best >= upper else None
    if best > similarity[own]:
        return "nearer-another-group"
    if best < upper:
        return "not-close-enough"
    return "fits-two-groups" if numpy.count_nonzero(similarity[kept] >= upper) > 1 else None


class _Row(NamedTuple):
    """One embedding: the group it is in or -1, why it has no label, and its closest two groups with a name."""

    own: int
    reason: str | None
    closest: tuple[int, int]
    similarity: tuple[float, float]


def _rows(units: numpy.ndarray, found: numpy.ndarray, band: tuple[float, float], smallest: float) -> list[_Row]:
    """Return a row per unit vector; a group has a name when it is not under `smallest` and a vector is surely in it."""
    similarity = _similarities(units, found)
    kept = numpy.bincount(found[found >= 0]) / len(units) >= smallest
    reasons = [_reason(row, own, kept, *band) for row, own in zip(similarity, found.tolist(), strict=True)]
    sure = Counter(own for own, reason in zip(found.tolist(), reasons, strict=True) if reason is None and kept[own])
    named = sorted(sure)
    rows = []
    for row, own, found_reason in zip(similarity, found.tolist(), reasons, strict=True):
        unnamed = own >= 0 and own not in sure
        reason = ("no-sure-group" if kept[own] else "small-group") if unnamed else found_reason
        alone = reason is None and sure[own] == 1
        others = [g for g in named if not (alone and g == own)]
        ranked = heapq.nsmallest(2, others, key=lambda g: (-row[g], g != own))
        values = [(g, float(row[g])) for g in ranked]
        none = (-1, float("nan"))
        first, second = ([none] * alone + values + [none, none])[:2]
        rows.append(_Row(own, reason, (first[0], second[0]), (first[1], second[1])))
    return rows


def _lowest(units: numpy.ndarray) -> float:
    """Return the lowest cosine between two of the rows of `units`, NaN for one row."""
    if len(units) == 1:
        return numpy.nan
    blocks = (units[start : start + BLOCK] @ units.T for start in range(0, len(units), BLOCK))
    return float(cosines(numpy.array(min(float(block.min()) for block in blocks))))


def _pairs(
    units: numpy.ndarray, own: numpy.ndarray, names: Mapping[int, str], lower: float, most: int
) -> tuple[tuple[GroupPair, ...], int]:
    """Return the `most` closest pairs of the groups in `names` at least `lower` alike on average, and how many are."""
    if not names:
        return (), 0
    total, size = group_sums(units, own, int(own.max()) + 1)
    groups, labels = list(names), list(names.values())
    mean = total[groups] / size[groups, None]
    first, second = numpy.triu_indices(len(groups), 1)
    similarity = cosines(mean @ mean.T)[first, second]
    [near] = numpy.nonzero(similarity >= lower)
    closest = near[numpy.argsort(-similarity[near], kind="stable")][:most]
    pairs = (GroupPair(first=labels[first[i]], second=labels[second[i]], similarity=similarity[i]) for i in closest)
    return tuple(pairs), len(near)


def group(embeddings: Sequence[Embedded | Absent], params: GroupEmbeddingsParams) -> EmbeddingGroups:
    """Return the groups of `embeddings`, the absent ones named.

    Raises:
        ContentFault: there is no embedding, one differs from the first in space or size or has no direction, or there
            is no band for their space.
    """
    vectors, source, row_of_source = rows_of(embeddings, "embeddings to group")
    space = next(e.space for e in embeddings if not isinstance(e, Absent))
    absent = [(i, e.cause) for i, e in enumerate(embeddings) if isinstance(e, Absent)]
    lower, upper = cosines(numpy.array(band_of(space, params))).tolist()
    units = _units(vectors, source, row_of_source)
    order = numpy.lexsort(units.T)
    units = units[order]
    ordered = _rows(units, clusters(units, upper, params.max_clustered), (lower, upper), params.min_group_fraction)
    rows = [ordered[i] for i in numpy.argsort(order)]
    names = {g: group_label(i) for i, g in enumerate(dict.fromkeys(row.own for row in rows if row.reason is None))}
    own = numpy.array([row.own for row in ordered])
    sure = numpy.array([row.reason is None for row in ordered])
    pairs, near = _pairs(units, own, names, lower, params.max_pairs)
    return EmbeddingGroups(
        space=space,
        same_from=upper,
        different_below=lower,
        source=source,
        row=row_of_source,
        label=tuple(names[row.own] if row.reason is None else None for row in rows),
        status=tuple(
            "grouped" if row.reason is None else "left_out" if row.reason in LEFT_OUT else "unsure" for row in rows
        ),
        reason=tuple(row.reason for row in rows),
        nearest=tuple(names.get(row.closest[0]) for row in rows),
        similarity=numpy.array([row.similarity[0] for row in rows]),
        second_nearest=tuple(names.get(row.closest[1]) for row in rows),
        second_similarity=numpy.array([row.similarity[1] for row in rows]),
        clustered=len(_sample(len(units), params.max_clustered)),
        lowest_similarity=numpy.array([_lowest(units[sure & (own == g)]) for g in names]),
        may_be_one=pairs,
        may_be_one_count=near,
        absent_source=numpy.array([i for i, _ in absent], dtype=int),
        absent_cause=tuple(cause for _, cause in absent),
    )


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: GroupEmbeddingsParams) -> dict[str, Any]:
    embeddings = [series.series_of(e) for e in inputs["embeddings"]]
    absent = [e for e in embeddings if isinstance(e, Absent)]
    passing = [e for e in absent if e.cause_class == "environment"]
    if passing or (absent and len(absent) == len(embeddings)):
        return {"groups": (passing or absent)[0]}
    return {"groups": group(embeddings, params)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"groups": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, GroupEmbeddingsParams, _work)
