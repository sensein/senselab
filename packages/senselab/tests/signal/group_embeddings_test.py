"""`signal.group_embeddings`: groups of like embeddings, what is unsure or left out, and 1.x's groups."""

import itertools
import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab._api.call import ApiError
from senselab._api.describe import describe
from senselab.signal.tasks import group_embeddings as ge
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.embedding_groups import EmbeddingGroups
from senselab_core.kernel.results import Embedded, Embedding, EmbeddingRows
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.contracts import contract_cases, contract_items
from senselab_worker.faults import ContentFault

import senselab as sl

LOCK_RECORDS = packaged_lock_records("senselab")
GOLDEN = json.loads((Path(__file__).parent / "data" / "embedding_groups_1x.json").read_text())
CASES = pytest.mark.parametrize(
    "case", GOLDEN["cases"], ids=lambda c: f"seed {c['seed']}, smallest {c['min_group_fraction']}"
)
BAND = [0.4, 0.6]
ABSENT = Absent(cause_class="content", cause="unreadable")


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


def _group(embeddings: Sequence[Embedded | Absent], **params: object) -> EmbeddingGroups:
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
def test_the_sample_is_evenly_spaced_by_value_and_the_rest_joins_by_the_band() -> None:
    """Of the sorted embeddings the ends are clustered; each other one joins, is unsure or left out by the band."""
    held = _group(_at(140, 0, 1, 2, 3, 4, 40, 90), band=[0.7, 0.8], max_clustered=2)
    assert held.label == (None, *["P0"] * 5, None, "P1")
    assert (held.reason[0], held.reason[6]) == ("no-group-near", "not-close-enough")
    assert held.similarity[6] == pytest.approx(numpy.cos(numpy.radians([36, 37, 38, 39, 40])).mean(), abs=1e-6)
    assert held.clustered == 2 and "2 of the 8 were clustered" in str(held)
    middle = _group(_at(0, 1, 2, 3, 45, 88, 89, 90), band=[0.7, 0.8], max_clustered=3)
    assert middle.sizes == {"P0": 4, "P1": 1, "P2": 3}


@pytest.mark.logic
@pytest.mark.parametrize("fraction", [0.0, 0.05])
def test_the_reasons_of_a_sample_agree_with_the_similarities_given(fraction: float) -> None:
    """After the others have joined, no row is said to be further from its closest group than its similarity is."""
    vectors = _vectors(1, [60] * 6, 1.1)
    held = _group(_embeddings(vectors), band=[0.3, 0.45], max_clustered=60, min_group_fraction=fraction)
    rows = list(zip(held.reason, held.similarity, held.second_similarity, strict=True))
    assert {"not-close-enough", "fits-two-groups"} <= {reason for reason, _, _ in rows}
    assert all(best < 0.45 for reason, best, _ in rows if reason == "not-close-enough")
    assert all(best < 0.3 for reason, best, _ in rows if reason == "no-group-near")
    assert all(second >= 0.45 for reason, _, second in rows if reason == "fits-two-groups") or fraction


X, Y, BETWEEN = (1, 0, 0), (0, 1, 0), (4, 3, 0)
"""Two directions a right angle apart, and one with the cosines 0.8 and 0.6 to them."""


@pytest.mark.logic
@pytest.mark.parametrize(
    ("vectors", "at", "under", "on_value", "over_value"),
    [
        ([X, X, Y, Y, BETWEEN], {"band": (0.4, 0.6)}, {"band": (0.4, 0.61)}, "fits-two-groups", None),
        ([X, BETWEEN, Y], {"band": (0.5, 0.8)}, {"band": (0.5, 0.81)}, None, "not-close-enough"),
        ([X, BETWEEN, Y], {"band": (0.8, 0.9)}, {"band": (0.81, 0.9)}, "not-close-enough", "no-group-near"),
    ],
    ids=["as like a second group", "joining a group", "near a group"],
)
def test_a_similarity_at_a_value_of_the_band_is_not_under_it(
    vectors: list[Any], at: dict[str, Any], under: dict[str, Any], on_value: str | None, over_value: str | None
) -> None:
    """At the value one reason holds, just under it the other; `BETWEEN` is not in the sample where there is one."""
    row = vectors.index(BETWEEN)
    most = 2 if len(vectors) == 3 else 2000
    assert _group(_embeddings(vectors), **at, max_clustered=most).reason[row] == on_value
    assert _group(_embeddings(vectors), **under, max_clustered=most).reason[row] == over_value


@pytest.mark.logic
def test_groups_as_alike_as_a_value_of_the_band_are_one_or_may_be_one() -> None:
    """Two embeddings at the upper similarity are one group; two groups at the lower one are listed."""
    two = _embeddings([(1, 0), (3, 4)])
    assert _group(two, band=[0.4, 0.6]).label == ("P0", "P0")
    assert _group(two, band=[0.4, 0.61]).label == ("P0", "P1")
    assert [p.similarity for p in _group(two, band=[0.6, 0.9]).may_be_one] == [0.6]
    assert _group(two, band=[0.61, 0.9]).may_be_one == ()


@pytest.mark.logic
@pytest.mark.parametrize(
    ("vectors", "value"),
    [([(1, -1, 0), (4, 0, 4)], 0.5), ([(-1, 0, -3), (1, 0, -3)], 0.8), ([(1, 0, 0), (1, 2, 2)], 1 / 3)],
    ids=["the mean rounds under it", "the distance rounds over it", "the band has more digits"],
)
def test_the_last_digit_of_a_similarity_decides_nothing(vectors: list[Any], value: float) -> None:
    """The cosine of each pair is `value`, but float64 sums of float32 numbers miss it."""
    assert _group(_embeddings(vectors), band=[value, value]).label == ("P0", "P0")


@pytest.mark.logic
def test_a_copy_of_a_clustered_embedding_is_in_its_cluster() -> None:
    """One of the two at 165 is in the sample; the other goes with it before any other embedding joins a group."""
    held = _group(_at(75, 115, 140, 165, 165), max_clustered=3)
    assert held.label == ("P0", None, None, "P1", "P1")
    assert held.reason[1:3] == ("fits-two-groups", "fits-two-groups")


@pytest.mark.logic
def test_the_only_one_of_a_group_is_unsure_when_it_is_as_like_another() -> None:
    """At 165 one is alone in its group and like the other by the upper similarity, so nobody is surely in its group."""
    held = _group(_at(110, 135, 165, 135), max_clustered=2)
    assert (held.label, held.reason[2]) == (("P0", None, None, None), "no-sure-group")
    similarity, kept = numpy.array([-numpy.inf, 0.6]), numpy.array([True, True])
    assert ge._reason(similarity, 0, kept, 0.4, 0.6) == "nearer-another-group"
    assert ge._reason(similarity, 0, kept, 0.4, 0.61) is None


@pytest.mark.logic
def test_only_the_closest_pairs_are_listed_and_all_are_counted() -> None:
    """Of the three pairs at least as alike as the lower similarity, the two most alike are kept."""
    held = _group(_at(0, 30, 50, 90), band=[0.6, 0.99], max_pairs=2)
    assert [(p.first, p.second) for p in held.may_be_one] == [("P1", "P2"), ("P0", "P1")]
    assert held.may_be_one_count == 4 and "2 more pairs may be one" in str(held)


@pytest.mark.logic
def test_ties_and_copies_do_not_depend_on_the_order() -> None:
    """One direction as near to a second as to a third goes with the same one in any order, and so do its copies."""
    tied = [(1, 0), (3, 4), (-7, 24), (3, 4)]  # the cosine of each to the next is 0.6
    together = set()
    for order in itertools.permutations(range(4)):
        label = _group(_embeddings([tied[i] for i in order]), band=[0.5, 0.55]).label
        of = {i: label[at] for at, i in enumerate(order)}
        together.add(tuple(of[i] == of[1] for i in range(4)))
    assert len(together) == 1 and together.pop()[3]


@pytest.mark.logic
def test_a_group_shows_its_two_least_alike_members() -> None:
    """A chain of like embeddings is one group whose ends are less alike than the lower similarity; the text says so."""
    held = _group(_at(20, 40, 45, 70, 70, 70, 75, 105))
    assert held.label == ("P0",) * 8
    assert held.lowest_similarity[0] == pytest.approx(numpy.cos(numpy.radians(85)), abs=1e-6)
    assert "two members are less alike (0.09) than the first number of `band`" in str(held)
    many = ge.unit_vectors(_at(*[10] * ge.BLOCK, 0, 50))
    assert ge._lowest(many) == pytest.approx(numpy.cos(numpy.radians(50)), abs=1e-6)


@pytest.mark.logic
def test_one_nearer_to_a_group_that_is_left_out_is_not_in_its_own() -> None:
    """At 45, one is 45 from twelve and 21 from twelve of its group, and 32 from the one at 77, too few to be named."""
    given = _at(*[0] * 12, *[24] * 12, 45, 77)
    every, kept = _group(given), _group(given, min_group_fraction=0.05)
    assert (every.reason[12], kept.reason[12]) == ("fits-two-groups", None)
    assert (kept.reason[24], kept.nearest[24], every.nearest[24]) == ("nearer-another-group", "P0", "P1")
    assert kept.reason[-1] == "small-group"


@pytest.mark.logic
def test_a_group_that_is_left_out_does_not_count_where_it_is_less_near() -> None:
    """At 30, one is 30 from its group and 40 from the one at 70: like both by the band, and nearer to its own."""
    given = _at(*[0] * 24, 30, 70)
    every, kept = _group(given, band=[0.4, 0.75]), _group(given, band=[0.4, 0.75], min_group_fraction=0.05)
    assert (every.reason[24], kept.reason[24], kept.label[24]) == ("fits-two-groups", None, "P0")
    assert kept.reason[25] == "small-group"


@pytest.mark.logic
def test_one_as_near_to_a_group_that_is_left_out_as_to_its_own_has_a_label() -> None:
    """A tie with a group that is left out is no doubt; with one that is kept it is."""
    tie = numpy.array([0.8, 0.8])
    assert ge._reason(tie, 0, numpy.array([True, False]), 0.4, 0.6) is None
    assert ge._reason(tie, 0, numpy.array([True, True]), 0.4, 0.6) == "fits-two-groups"


@pytest.mark.logic
def test_noisy_embeddings_do_not_leave_the_others_without_a_label() -> None:
    """Three people, three in ten of their embeddings noisy: each other one has the label of its person."""
    r = numpy.random.default_rng(0)
    centers = numpy.linalg.cholesky(numpy.full((3, 3), 0.4) + 0.6 * numpy.eye(3)) @ numpy.eye(3, 192)
    who = numpy.repeat(range(3), [90, 50, 39])
    noisy = r.random(len(who)) < 0.3
    noise = numpy.where(noisy, 1.2, 0.5)[:, None] * r.normal(size=(len(who), 192)) / 192**0.5
    held = _group(_embeddings(centers[who] + noise), min_group_fraction=0.05)
    assert held.reasons("left_out")["small-group"] > 1
    clear = {(person, label) for person, label, rough in zip(who, held.label, noisy, strict=True) if not rough}
    assert clear == {(0, "P0"), (1, "P1"), (2, "P2")}


@pytest.mark.logic
def test_what_does_not_fit_is_refused_with_its_position() -> None:
    """Another size, another space and a vector without a direction are named by their place in the list."""
    good = _at(0, 1)
    for bad in (_embeddings([[1, 0, 0]]), _embeddings([[1, 0]], "t"), _embeddings([[0, 0]])):
        with pytest.raises(ContentFault, match="embedding 2"):
            _group([*good, *bad])


def _matrix(*rows: Embedding | str) -> EmbeddingRows:
    """The rows as one value: an embedding, or the cause for which there is none."""
    gone = numpy.full(2, numpy.nan, dtype=numpy.float32)
    return EmbeddingRows(
        vectors=numpy.array([gone if isinstance(r, str) else r.vector for r in rows]),
        missing=tuple(r if isinstance(r, str) else None for r in rows),
        space="s",
    )


@pytest.mark.logic
def test_each_row_says_which_value_and_which_row_of_it_the_embedding_was() -> None:
    """Rows without an embedding, and a value without any, are passed over and move no other."""
    a, b, c, d, e = _at(90, 0, 10, 100, 1)
    held = _group([_matrix("no-face", a, "too-small", b), _matrix("no-face"), c, _matrix(d, "too-small", e)])
    assert held.source.tolist() == [0, 0, 2, 3, 3] and held.row.tolist() == [1, 3, 0, 0, 2]
    assert held.label == ("P0", "P1", "P1", "P0", "P1")


@pytest.mark.logic
def test_embeddings_are_grouped_alike_one_by_one_and_as_rows() -> None:
    """The type they come in changes only where each one is said to be."""
    given = _embeddings(_vectors(0, [9, 6, 4], 0.6))
    one_by_one = _group(given)
    assert one_by_one.source.tolist() == list(range(19)) and one_by_one.row.tolist() == [0] * 19
    rows = EmbeddingRows(vectors=numpy.array([e.vector for e in given]), missing=(None,) * 19, space="s")
    together = _group([rows])
    assert together.source.tolist() == [0] * 19 and together.row.tolist() == list(range(19))
    place = {"source": one_by_one.source, "row": one_by_one.row}
    assert together.model_copy(update=place) == one_by_one


@pytest.mark.logic
def test_values_without_any_embedding_are_refused_with_their_causes() -> None:
    """The message counts the rows of each cause, or says that there are none."""
    with pytest.raises(ContentFault, match=r"list of 2: every row is missing \(no-face 2, too-small 1\)"):
        _group([_matrix("no-face", "too-small"), _matrix("no-face")])
    with pytest.raises(ContentFault, match="list of 1: there are no rows"):
        _group([EmbeddingRows(vectors=numpy.zeros((0, 2)), missing=(), space="s")])


@pytest.mark.logic
def test_a_row_that_does_not_fit_is_refused_with_its_value_and_row() -> None:
    """A vector without a direction is named by both, and a value of another space by its place in the list."""
    with pytest.raises(ContentFault, match="embedding 1, row 0"):
        _group([_matrix("no-face", *_at(1)), *_embeddings([[0, 0]])])
    with pytest.raises(ContentFault, match="embedding 1 of .* space 't'"):
        _group([_matrix(*_at(0, 1, 2)), *_embeddings([[1, 0]], "t")])


@pytest.mark.logic
@pytest.mark.parametrize(("absent", "left"), [((0,), [1, 2, 3]), ((1, 2), [0, 3]), ((3,), [0, 1, 2])])
@pytest.mark.parametrize("matrix", [False, True])
def test_an_absent_value_keeps_its_place_and_moves_no_other(
    absent: tuple[int, ...], left: list[int], matrix: bool
) -> None:
    """The first, the middle or the last: the others are grouped as without it, at their true place in the list."""
    values: list[Embedded] = [_matrix(e) for e in _at(0, 90, 1, 91)] if matrix else list(_at(0, 90, 1, 91))
    given = [ABSENT if i in absent else value for i, value in enumerate(values)]
    held = _group(given)
    assert held.source.tolist() == left and held.absent_source.tolist() == list(absent)
    assert held.absent_cause == ("unreadable",) * len(absent)
    place = {"source": held.source, "absent_source": held.absent_source, "absent_cause": held.absent_cause}
    assert _group([values[i] for i in left]).model_copy(update=place) == held


@pytest.mark.logic
def test_an_absent_value_is_not_taken_for_rows_without_an_embedding() -> None:
    """Only the value that is absent as a whole is in `absent_source` and in the text's count of absent values."""
    held = _group([_matrix("no-face", "too-small"), ABSENT, _matrix("no-face", *_at(0))])
    assert (held.source.tolist(), held.row.tolist()) == ([2], [1])
    assert (held.absent_source.tolist(), held.absent_cause) == ([1], ("unreadable",))
    assert "1 of the values given was absent (unreadable 1): place 1, counting from 0" in str(held)
    assert "no-face" not in str(held)


@pytest.mark.logic
def test_a_misfit_after_an_absent_value_is_refused_at_its_true_place() -> None:
    """The messages count the absent values in."""
    with pytest.raises(ContentFault, match="embedding 2 of .* space 't'"):
        _group([ABSENT, *_at(0), *_embeddings([[1, 0]], "t")])
    with pytest.raises(ContentFault, match="embedding 2, row 0"):
        _group([ABSENT, *_at(0), *_embeddings([[0, 0]])])


@pytest.mark.logic
def test_without_a_present_value_or_with_one_the_run_could_not_make_the_result_is_that_absence() -> None:
    """An absence of the environment is not left out, so that its group is made again once the value is there."""
    environment = Absent(cause_class="environment", cause="resource-unavailable")
    for given, wanted in (([ABSENT, ABSENT], ABSENT), ([*_at(0), ABSENT, environment], environment)):
        item = {"id": "0", "inputs": {"embeddings": [wire_form(value) for value in given]}}
        [answer] = ge.handle(None, [item], {"band": [0.4, 0.6]})
        assert from_wire_form(answer["outputs"]["groups"]) == wanted


@pytest.mark.logic
def test_an_empty_list_is_refused() -> None:
    """There is nothing to group."""
    with pytest.raises(ContentFault, match="no embeddings to group"):
        _group([])


@pytest.mark.logic
def test_the_band_must_be_given_when_the_task_is_configured() -> None:
    """The refusal names the param, its shape and the page, before any embedding is made."""
    with pytest.raises(ApiError, match=r"set the param `band`, two .* band=\(0.4, 0.6\): the page") as info:
        sl.signal.GroupEmbeddings()
    assert "signal.group_embeddings" in str(info.value)
    with pytest.raises(ValueError, match="smaller"):
        ge.GroupEmbeddingsParams(band=(0.6, 0.4))


@pytest.mark.logic
def test_the_schema_requires_the_band_while_none_is_packaged() -> None:
    """`describe` lists it as required and its example gives it; with a packaged one it may be left out."""
    described = describe("signal.group_embeddings")
    assert described["params"]["required"] == ["band"] and "default" not in described["params"]["properties"]["band"]
    assert described["call"]["example"]["params"] == {"band": [0.4, 0.6]}
    assert "['band'] must be given" in described["call"]["keys"]["params"]
    plain: dict[str, Any] = {"properties": {"band": {"default": None, "anyOf": [{"type": "array"}, {"type": "null"}]}}}
    ge._require_band({"s": (0.1, 0.2)}, plain)
    assert "required" not in plain and "default" in plain["properties"]["band"]
    ge._require_band({}, plain)
    assert plain == {"properties": {"band": {"type": "array"}}, "required": ["band"]}


@pytest.mark.logic
def test_the_callers_band_wins_over_the_packaged_one_of_the_space() -> None:
    """A space without a packaged band is refused by the name of the param."""
    unset = ge.GroupEmbeddingsParams.model_construct(band=None)
    assert ge.band_of("s", unset, {"s": (0.1, 0.2)}) == (0.1, 0.2)
    assert ge.band_of("s", ge.GroupEmbeddingsParams(band=(0.4, 0.6)), {"s": (0.1, 0.2)}) == (0.4, 0.6)
    with pytest.raises(ContentFault, match="for the space 't'; set the param `band`"):
        ge.band_of("t", unset, {"s": (0.1, 0.2)})


def _same_pairs(reference: list[str], groups: EmbeddingGroups) -> float:
    """The share of pairs that are of one person in `reference` exactly when they have one label."""
    pairs = list(itertools.combinations(range(len(reference)), 2))
    label = groups.label
    right = [(label[i] is not None and label[i] == label[j]) == (reference[i] == reference[j]) for i, j in pairs]
    return sum(right) / len(right)


@pytest.fixture
def laptop(tmp_path: Path) -> Iterator[None]:
    """Run on the CPU of this host, with a results root of its own."""
    with sl.use(execution=ExecutionProfile.load("laptop", {"devices": ["cpu"]}), store=tmp_path):
        yield


MIXED = [*_at(0), *_embeddings([[1, 0]], "t")]
"""Embeddings of two spaces, which the task refuses."""


@pytest.mark.contract
def test_two_bands_are_compared_as_two_tools(laptop: None) -> None:
    """`compare` scores each band against the known people; a recording the task refuses fails alone."""
    recordings = sl.Dataset.from_mapping(
        {"a": {"embeddings": _at(0, 40, 90, 130)}, "b": {"embeddings": _at(0, 5)}, "mixed": {"embeddings": MIXED}}
    )
    tools = {
        name: sl.signal.GroupEmbeddings(band=band, min_group_fraction=0.0)
        for name, band in {"wide": (0.4, 0.7), "narrow": (0.9, 0.95)}.items()
    }
    known = {"a": ["x", "x", "y", "y"], "b": ["x", "x"], "mixed": ["x", "x"]}
    result = sl.evaluation.compare(tools, recordings, metric=_same_pairs, references=known)
    assert {s.tool: s.own.value for s in result.scores} == {"wide": 1.0, "narrow": pytest.approx((4 / 6 + 1) / 2)}
    assert {i.tool for i in result.items if i.outcome == "refused"} == set(tools)


@pytest.mark.contract
def test_the_robustness_check_runs_the_task_and_tells_its_refusal(laptop: None) -> None:
    """Two runs agree, and embeddings of two spaces are refused, not broken on."""
    recordings = sl.Dataset.from_mapping({"two": {"embeddings": _at(0, 90)}, "mixed": {"embeddings": MIXED}})
    checked = sl.evaluation.check_robustness({"groups": sl.signal.GroupEmbeddings(band=(0.4, 0.6))}, recordings)
    rows = {i.recording: (i.status, i.repeat) for i in checked.items}
    assert rows == {"two": ("ran", "same"), "mixed": ("refused", "same")}


@pytest.mark.contract
def test_the_contract_inputs_hold_one_matrix_and_one_absent_value() -> None:
    """The generated cases read rows with one missing, and a value that is absent."""
    [item] = contract_items(REGISTRY.spec("signal.group_embeddings"), ids=("a",))
    rows, gone = map(from_wire_form, item["inputs"]["embeddings"])
    assert isinstance(rows, EmbeddingRows) and isinstance(gone, Absent)
    assert (rows.missing, gone.cause) == ((None, None, "too-short"), "not-measured")


@pytest.mark.contract
def test_values_without_any_usable_row_are_refused_with_the_absent_ones_counted() -> None:
    """The message names each cause of a missing row, and how many values were absent as a whole."""
    none = EmbeddingRows(vectors=[[numpy.nan, numpy.nan]], missing=("too-small",), space="s")
    with pytest.raises(ContentFault, match=r"every row is missing \(too-small 1\); absent as a whole: unreadable 1"):
        ge.group([none, ABSENT], ge.GroupEmbeddingsParams(band=(0.4, 0.6)))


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
