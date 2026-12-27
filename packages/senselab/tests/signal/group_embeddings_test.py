"""`signal.group_embeddings`: groups of like embeddings, what is unsure or left out, and 1.x's groups."""

import itertools
import json
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab.signal.tasks import group_embeddings as ge
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.embedding_groups import EmbeddingGroups
from senselab_core.kernel.results import Embedding
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault

import senselab as sl

LOCK_RECORDS = packaged_lock_records("senselab")
GOLDEN = json.loads((Path(__file__).parent / "data" / "embedding_groups_1x.json").read_text())
CASES = pytest.mark.parametrize(
    "case", GOLDEN["cases"], ids=lambda c: f"seed {c['seed']}, smallest {c['min_group_fraction']}"
)
BAND = [0.4, 0.6]


def _vectors(seed: int, sizes: list[int], spread: float) -> numpy.ndarray:
    """The made-up vectors of the golden, as its `input` says."""
    r = numpy.random.default_rng(seed)
    centers = r.normal(size=(len(sizes), 16))
    of = r.permutation(numpy.repeat(numpy.arange(len(sizes)), sizes))
    made: numpy.ndarray = (centers[of] + spread * r.normal(size=(len(of), 16))).astype(numpy.float32)
    return made


def _embeddings(vectors: Any, space: str = "s") -> list[Embedding]:  # noqa: ANN401 - rows of numbers
    return [Embedding(vector=numpy.asarray(v, dtype=numpy.float32), space=space) for v in vectors]


def _at(*degrees: float) -> list[Embedding]:
    """Embeddings on a circle, whose cosines are those of the angles between them."""
    a = numpy.radians(degrees)
    return _embeddings(numpy.column_stack([numpy.cos(a), numpy.sin(a)]))


def _group(embeddings: list[Embedding], **params: object) -> EmbeddingGroups:
    given = {"band": BAND, "min_group_fraction": 0.0, **params}
    return ge.group(embeddings, ge.GroupEmbeddingsParams.model_validate(given))


def _partition(found: numpy.ndarray) -> list[int]:
    """The clusters numbered by first appearance, -1 kept."""
    seen: dict[int, int] = {}
    return [-1 if g < 0 else seen.setdefault(g, len(seen)) for g in found.tolist()]


@pytest.mark.logic
@CASES
def test_the_clusters_are_those_of_1x(case: dict[str, Any]) -> None:
    """Before an embedding is marked unsure, the groups are the ones 1.x's `cluster_identities` found."""
    raw = _vectors(case["seed"], case["sizes"], case["spread"]).astype(numpy.float64)
    units = raw / numpy.linalg.norm(raw, axis=1, keepdims=True)
    found = ge.clusters(units, case["same_from"], len(units) + 1)
    sizes = numpy.bincount(found)
    kept = numpy.where(sizes[found] >= case["min_group_fraction"] * len(units), found, -1)
    assert _partition(kept) == case["labels"]


@pytest.mark.logic
@CASES
def test_a_label_names_the_group_1x_put_the_embedding_in(case: dict[str, Any]) -> None:
    """With one value as both similarities, only what 1.x labeled without being sure of it has no label."""
    embeddings = _embeddings(_vectors(case["seed"], case["sizes"], case["spread"]))
    same = case["same_from"]
    held = _group(embeddings, band=[same, same], min_group_fraction=case["min_group_fraction"])
    rows = list(zip(case["labels"], held.label, held.status, strict=True))
    pairs = {(old, new) for old, new, status in rows if status == "grouped"}
    assert len(pairs) == len({old for old, _ in pairs}) == len({new for _, new in pairs}) == len(held.sizes)
    assert {old for old, _ in pairs} == set(case["labels"]) - {-1}
    assert all((old < 0) == (status == "left_out") for old, _, status in rows)


@pytest.mark.logic
def test_like_embeddings_are_grouped_and_labeled_by_first_appearance() -> None:
    """Two bundles of directions are two groups; similarities leave the embedding itself out."""
    held = _group(_at(90, 0, 10, 100))
    assert held.label == ("P0", "P1", "P1", "P0")
    assert held.nearest == held.label and held.second_nearest == ("P1", "P0", "P0", "P1")
    assert held.similarity[0] == pytest.approx(numpy.cos(numpy.radians(10)))
    assert held.second_similarity[0] == pytest.approx((0 + numpy.cos(numpy.radians(80))) / 2, abs=1e-7)
    assert (held.space, held.different_below, held.same_from, held.may_be_one) == ("s", 0.4, 0.6, ())


@pytest.mark.logic
@pytest.mark.parametrize(
    ("degrees", "band", "at", "reason", "closest"),
    [
        ((45, 80, 110, 150), (0.4, 0.6), 2, "nearer-another-group", ("P1", "P0")),
        ((50, 95, 115), (0.4, 0.6), 1, "fits-two-groups", ("P1", "P0")),
        ((130, 150, 170, 180), (0.6, 0.8), 0, "not-close-enough", ("P0", None)),
        ((30, 75, 100, 140), (0.4, 0.6), 1, "no-sure-group", ("P0", "P1")),
    ],
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_an_embedding_in_no_group_clearly_is_unsure(
    degrees: tuple[int, ...], band: tuple[float, float], at: int, reason: str, closest: tuple[str, str | None]
) -> None:
    """Average linkage puts each in a group by the mean of its members; the row says which groups it lies between."""
    held = _group(_at(*degrees), band=band)
    assert (held.status[at], held.reason[at], held.label[at]) == ("unsure", reason, None)
    assert (held.nearest[at], held.second_nearest[at]) == closest
    others = [i for i in range(len(degrees)) if i != at and held.reason[i] != reason]
    assert all(held.status[i] == "grouped" for i in others)


@pytest.mark.logic
def test_one_embedding_or_one_group_is_not_unsure() -> None:
    """There is no second group to compare with, so there are no second values."""
    one = _group(_at(30))
    assert one.label == ("P0",) and one.nearest == (None,) and numpy.isnan(one.similarity[0])
    several = _group(_at(30, 31, 32))
    assert several.label == ("P0",) * 3 and several.second_nearest == (None,) * 3
    assert numpy.isnan(several.second_similarity).all()


@pytest.mark.logic
def test_a_group_under_the_smallest_fraction_is_left_out_and_never_named() -> None:
    """Its embeddings have the reason and the closest kept group; without the setting it is a group."""
    given = _at(*range(20), 90)
    held = _group(given, min_group_fraction=0.05)
    assert (held.status[-1], held.reason[-1], held.nearest[-1]) == ("left_out", "small-group", "P0")
    assert set(held.nearest) | set(held.second_nearest) == {"P0", None}
    assert _group(given).label[-1] == "P1"


@pytest.mark.logic
def test_groups_between_the_two_similarities_may_be_one() -> None:
    """A pair at least as alike as the lower similarity is listed with the mean similarity of its members."""
    held = _group(_at(0, 1, 60, 61), band=[0.4, 0.6])
    [pair] = held.may_be_one
    assert (pair.first, pair.second) == ("P0", "P1") and pair.similarity == pytest.approx(0.5, abs=0.01)
    assert "P0 and P1 may be one group" in str(held)


@pytest.mark.logic
@pytest.mark.parametrize("most", [2000, 12], ids=["all clustered", "a sample clustered"])
def test_another_order_gives_the_same_groups(most: int) -> None:
    """Every row's status, reason and similarities go with the embedding, copies and ties included."""
    vectors = _vectors(5, [10, 10, 10, 10], 1.2)
    vectors = numpy.concatenate([vectors, vectors[:6], numpy.eye(16, dtype=numpy.float32)])
    first = _group(_embeddings(vectors), band=[0.3, 0.363], max_clustered=most)
    order = numpy.random.default_rng(0).permutation(len(vectors))
    second = _group(_embeddings(vectors[order]), band=[0.3, 0.363], max_clustered=most)
    assert [first.status[i] for i in order] == list(second.status)
    assert [first.reason[i] for i in order] == list(second.reason)
    numpy.testing.assert_array_equal(first.similarity[order], second.similarity)
    assert {"grouped", "unsure"} < set(first.status) | {"left_out"}
    names = {(first.label[i], b) for i, b in zip(order, second.label, strict=True)}
    assert len(names) == len({a for a, _ in names}) == len({b for _, b in names})


@pytest.mark.logic
def test_an_embedding_outside_the_sample_joins_the_group_it_is_like() -> None:
    """Of more embeddings than are clustered, the rest join by the band, or are unsure or left out by it."""
    held = _group(_at(0, 1, 2, 3, 4, 40, 90), band=[0.7, 0.8], max_clustered=2)
    assert held.status.count("grouped") >= 5
    assert {"not-close-enough", "no-group-near"} >= set(filter(None, held.reason))


@pytest.mark.logic
def test_what_does_not_fit_is_refused_with_its_position() -> None:
    """Another size, another space and a vector without a direction are named by their place in the list."""
    good = _at(0, 1)
    for bad in (_embeddings([[1, 0, 0]]), _embeddings([[1, 0]], "t"), _embeddings([[0, 0]])):
        with pytest.raises(ContentFault, match="embedding 2"):
            _group([*good, *bad])


@pytest.mark.logic
def test_a_space_without_a_band_is_refused_by_the_name_of_the_setting() -> None:
    """The caller's band wins over the packaged one of the space; without either the param is named."""
    unset = ge.GroupEmbeddingsParams()
    with pytest.raises(ContentFault, match="`band`"):
        ge.group(_at(0, 1), unset)
    assert ge.band_of("s", unset, {"s": (0.1, 0.2)}) == (0.1, 0.2)
    assert ge.band_of("s", ge.GroupEmbeddingsParams(band=(0.4, 0.6)), {"s": (0.1, 0.2)}) == (0.4, 0.6)
    with pytest.raises(ValueError, match="lower"):
        ge.GroupEmbeddingsParams(band=(0.6, 0.4))


def _same_pairs(reference: list[str], groups: EmbeddingGroups) -> float:
    """The share of pairs that are of one person in `reference` exactly when they have one label."""
    pairs = list(itertools.combinations(range(len(reference)), 2))
    label = groups.label
    right = [(label[i] is not None and label[i] == label[j]) == (reference[i] == reference[j]) for i, j in pairs]
    return sum(right) / len(right)


@pytest.mark.contract
def test_two_bands_are_compared_as_two_tools(tmp_path: Path) -> None:
    """`compare` runs the task with each band and scores its groups against the known people."""
    recordings = sl.Dataset.from_mapping({"a": {"embeddings": _at(0, 40, 90, 130)}, "b": {"embeddings": _at(0, 5)}})
    tools = {
        name: sl.signal.GroupEmbeddings(band=band, min_group_fraction=0.0)
        for name, band in {"wide": (0.4, 0.7), "narrow": (0.9, 0.95)}.items()
    }
    known = {"a": ["x", "x", "y", "y"], "b": ["x", "x"]}
    with sl.use(execution=ExecutionProfile.load("laptop", {"devices": ["cpu"]}), store=tmp_path):
        result = sl.evaluation.compare(tools, recordings, metric=_same_pairs, references=known)
    assert {s.tool: (s.own.value, s.failed) for s in result.scores} == {
        "wide": (1.0, 0),
        "narrow": (pytest.approx((4 / 6 + 1) / 2), 0),
    }


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.group_embeddings::", "signal.group_embeddings/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
