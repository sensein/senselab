"""`signal.reduce`: PCA of a group of embeddings, made data with known directions."""

import platform
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab._api.describe import describe
from senselab._api.information.types import CODE_EXAMPLES
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.speaker_similarity import similarity
from senselab.evaluation.outputs import columns
from senselab.signal.tasks import reduce as red
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY, BackendSpec
from senselab_core.kernel.reduced_embeddings import ReducedEmbeddings
from senselab_core.kernel.results import Embedded, Embedding, EmbeddingRows
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.absence import UnknownCause, check_rows
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.contracts import contract_cases, contract_items, probe_params
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.pools import served
from senselab_core.testing.workers import mit_lock_records
from senselab_worker.faults import ContentFault

import senselab as sl

LOCK_RECORDS = packaged_lock_records("senselab")
ABSENT = Absent(cause_class="content", cause="unreadable")
AXIS = [[3, 0, 0], [1, 0, 0], [-1, 0, 0], [-3, 0, 0], [0, 2, 0], [0, -2, 0]]
"""Six vectors on two axes, mean zero: variance 20 along x, 8 along y, none along z."""


def _embeddings(vectors: Sequence[Sequence[float]] | numpy.ndarray, space: str = "s") -> list[Embedding]:
    return [Embedding(vector=numpy.asarray(v, dtype=numpy.float32), space=space) for v in vectors]


def _reduce(embeddings: Sequence[Embedded | Absent], **params: object) -> ReducedEmbeddings:
    return red.reduce_embeddings(embeddings, red.ReduceParams.model_validate(params))


@pytest.mark.logic
def test_the_components_are_the_axes_and_the_shares_the_variances() -> None:
    """With variance 20, 8 and 0, two components keep the x and y axes, in that order, with shares 5/7 and 2/7."""
    held = _reduce(_embeddings(AXIS), n_components=2)
    assert held.method == "pca"
    assert held.space.startswith("s-reduced@") and len(held.space) == len("s-reduced@") + 64
    assert held.missing == (None,) * 6
    assert held.explained_variance_ratio == pytest.approx([5 / 7, 2 / 7])
    assert held.vectors == pytest.approx(numpy.array(AXIS, dtype=float)[:, :2])
    assert (held.source.tolist(), held.row.tolist()) == (list(range(6)), [0] * 6)
    assert (held.absent_source.tolist(), held.absent_cause) == ([], ())


@pytest.mark.logic
def test_the_shares_are_of_all_dimensions_not_only_the_kept_ones() -> None:
    """Keeping one component keeps its share of the total 28, 5/7, not a share of the kept variance alone."""
    held = _reduce(_embeddings(AXIS), n_components=1)
    assert held.explained_variance_ratio == pytest.approx([5 / 7])
    assert float(held.explained_variance_ratio.sum()) < 1.0
    assert held.vectors == pytest.approx(numpy.array(AXIS, dtype=float)[:, :1])


@pytest.mark.logic
def test_a_vector_at_the_mean_is_a_zero_row() -> None:
    """A vector at the mean is centred to zero: its reduced row is zero, and it is still a row."""
    held = _reduce(_embeddings([*AXIS, [0, 0, 0]]), n_components=2)
    assert held.vectors.shape == (7, 2)
    assert held.vectors[-1] == pytest.approx([0.0, 0.0])
    assert held.missing[-1] is None


@pytest.mark.logic
def test_a_shift_of_every_vector_changes_no_score() -> None:
    """The vectors are centred on their mean, so adding one constant to all of them leaves the result as it was."""
    shifted = [[x + 10, y - 5, z + 7] for x, y, z in AXIS]
    assert _reduce(_embeddings(shifted), n_components=2).vectors == pytest.approx(
        _reduce(_embeddings(AXIS), n_components=2).vectors
    )


@pytest.mark.logic
def test_another_order_gives_the_same_score_for_each_vector() -> None:
    """The components are of the group as a whole: a vector's reduced values go with it, not with its place."""
    order = [4, 0, 5, 2, 1, 3]
    first = _reduce(_embeddings(AXIS), n_components=2)
    again = _reduce(_embeddings([AXIS[i] for i in order]), n_components=2)
    assert again.explained_variance_ratio == pytest.approx(first.explained_variance_ratio)
    for place, original in enumerate(order):
        assert again.vectors[place] == pytest.approx(first.vectors[original])
        assert (again.source[place], again.row[place]) == (place, 0)


@pytest.mark.logic
def test_all_components_rebuild_the_vectors() -> None:
    """With as many components as the vectors vary in, scores and components put the centred vectors back."""
    vectors = numpy.array(AXIS, dtype=float)
    scores, ratios, components, mean, spread = red._fit_pca(vectors, 2, False)
    assert ratios == pytest.approx([5 / 7, 2 / 7])
    assert scores @ components + mean == pytest.approx(vectors)
    assert spread is None
    fewer, _, _, _, _ = red._fit_pca(vectors, 1, False)
    assert fewer == pytest.approx(scores[:, :1])


@pytest.mark.logic
def test_the_largest_loading_of_each_component_is_positive() -> None:
    """The sign rule makes the same input give the same signs on every computer, and a call repeats itself."""
    vectors = numpy.array([[10, 1], [10, -1], [-10, 1], [-10, -1]], dtype=float)
    for scale in (False, True):
        first, second = red._fit_pca(vectors, 2, scale), red._fit_pca(vectors, 2, scale)
        assert all(numpy.array_equal(a, b) for a, b in zip(first[:4], second[:4], strict=True))
        assert (first[4] is None) == (second[4] is None)
        if first[4] is not None:
            assert second[4] is not None
            assert numpy.array_equal(first[4], second[4])
        for component in first[2]:
            assert component[numpy.argmax(numpy.abs(component))] > 0


@pytest.mark.logic
def test_a_tied_largest_loading_gives_the_same_scores_after_reordering() -> None:
    """Each component has two loadings of the same size; the first of them is positive, in either row order."""
    root = 1 / numpy.sqrt(2)
    first, second = numpy.array([root, root, 0.0]), numpy.array([root, -root, 0.0])
    vectors = numpy.array([3 * first, first, -3 * first, -first, 2 * second, -2 * second, 0.5 * second, -0.5 * second])
    order = [5, 2, 7, 0, 6, 1, 4, 3]
    scores, _, components, _, _ = red._fit_pca(vectors, 2, False)
    again, _, again_components, _, _ = red._fit_pca(vectors[order], 2, False)
    assert all(component[0] > 0 for component in components)
    assert all(component[0] > 0 for component in again_components)
    for place, original in enumerate(order):
        assert again[place] == pytest.approx(scores[original])


@pytest.mark.logic
def test_equal_shares_pick_no_direction_between_the_two_components() -> None:
    """With equal variance along both axes, the shares are half each and the two kept axes span the plane."""
    vectors = numpy.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=float)
    scores, shares, components, mean, _ = red._fit_pca(vectors, 2, False)
    assert shares == pytest.approx([0.5, 0.5])
    assert scores @ components + mean == pytest.approx(vectors)
    assert components @ components.T == pytest.approx(numpy.eye(2))


@pytest.mark.logic
def test_the_fit_holds_for_100000_rows_of_192_dimensions() -> None:
    """The fit of 100,000 rows of 192 dimensions completes, with shares in decreasing order from 0 to 1."""
    vectors = numpy.random.default_rng(0).normal(size=(100_000, 192)).astype(numpy.float32)
    scores, shares, _, _, _ = red._fit_pca(vectors, 2, False)
    assert scores.shape == (100_000, 2)
    assert shares == pytest.approx(sorted(shares, reverse=True))
    assert numpy.all((shares >= 0) & (shares <= 1)) and float(shares.sum()) <= 1.0


@pytest.mark.logic
def test_scaling_to_equal_variance_is_a_setting_and_off_by_default() -> None:
    """Unscaled, the wide axis takes nearly all the variance; scaled, the two axes take half each."""
    vectors = [[10, 1], [10, -1], [-10, 1], [-10, -1]]
    assert _reduce(_embeddings(vectors), n_components=2).explained_variance_ratio == pytest.approx([400 / 404, 4 / 404])
    assert _reduce(_embeddings(vectors), n_components=2, scale=True).explained_variance_ratio == pytest.approx(
        [0.5, 0.5]
    )


@pytest.mark.logic
def test_more_components_than_the_vectors_vary_in_is_refused_with_the_number() -> None:
    """Six vectors on two axes of three dimensions vary in two directions."""
    with pytest.raises(ContentFault, match=r"6 vectors of 3 dimensions vary in 2 directions: give at most 2"):
        _reduce(_embeddings(AXIS), n_components=3)


@pytest.mark.logic
def test_two_vectors_hold_one_component() -> None:
    """Two vectors differ in one direction, so a second component would be arbitrary."""
    with pytest.raises(ContentFault, match=r"vary in 1 direction: give at most 1"):
        _reduce(_embeddings([[1, 2, 3], [2, 5, 4]]), n_components=2)


@pytest.mark.logic
def test_a_sum_dimension_of_float32_vectors_adds_no_component() -> None:
    """A third column that is the float32 sum of two others is no third direction."""
    two = numpy.random.default_rng(3).standard_normal((20, 2)).astype(numpy.float32)
    vectors = numpy.column_stack([two, two[:, 0] + two[:, 1]])
    with pytest.raises(ContentFault, match="give at most 2"):
        _reduce(_embeddings(vectors), n_components=3)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("vectors", "n_components"),
    [([[1, 2, 3], [2, 5, 4]], 1), ([[1, 2, 3], [2, 5, 4], [7, 1, 1]], 2)],
    ids=["two", "three"],
)
def test_the_space_is_the_same_whichever_solver_finds_the_components(
    monkeypatch: pytest.MonkeyPatch, vectors: list[list[int]], n_components: int
) -> None:
    """At the most components allowed, eigenvectors by another routine or of the other sign name one space."""
    own = numpy.linalg.eigh

    def by_svd(matrix: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
        left, values, _ = numpy.linalg.svd(matrix)
        return values[::-1], left[:, ::-1]

    def of_the_other_sign(matrix: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
        values, found = own(matrix)
        return values, -found

    spaces = set()
    for solver in (own, by_svd, of_the_other_sign):
        monkeypatch.setattr(numpy.linalg, "eigh", solver)
        spaces.add(_reduce(_embeddings(vectors), n_components=n_components).space)
    assert len(spaces) == 1


@pytest.mark.logic
def test_a_dimension_constant_up_to_rounding_is_constant() -> None:
    """A column of 0.1 with every third value one step away cannot be scaled, and alone holds no variance."""
    near = numpy.full(9, 0.1, dtype=numpy.float32)
    near[::3] = numpy.nextafter(near[::3], numpy.float32(1))
    ramp = numpy.arange(9, dtype=numpy.float32)
    with pytest.raises(ContentFault, match="dimension 1 is constant"):
        _reduce(_embeddings(numpy.column_stack([ramp, near])), n_components=1, scale=True)
    with pytest.raises(ContentFault, match="no variance"):
        _reduce(_embeddings(numpy.column_stack([near, near])), n_components=1)


@pytest.mark.logic
def test_an_invented_cause_is_refused_in_reduced_vectors() -> None:
    """A missing row and an absent value have causes of the vocabulary."""
    held = _reduce([ABSENT, *_embeddings(AXIS)])
    check_rows(held)
    invented = held.model_copy(update={"absent_cause": ("made-up",)})
    with pytest.raises(UnknownCause, match="made-up"):
        check_rows(invented)
    rows = EmbeddingRows(
        vectors=numpy.array([[1, 0], [numpy.nan, numpy.nan], [0, 1]], dtype=numpy.float32),
        missing=(None, "made-up", None),
        space="s",
    )
    with pytest.raises(UnknownCause, match="made-up"):
        check_rows(_reduce([rows], n_components=1))


@pytest.mark.logic
def test_the_nan_of_a_row_without_a_vector_is_a_missing_value_to_a_comparison() -> None:
    """A comparison of tools reads it as missing, not as a number that is wrong."""
    [vectors] = [c for c in columns(_reduce(_embeddings(AXIS))) if c.name == "vectors"]
    assert vectors.may_miss


@pytest.mark.logic
def test_principal_components_always_give_their_shares() -> None:
    """The field may be None for a method that has no shares, which PCA is not."""
    held = _reduce(_embeddings(AXIS))
    assert "null" in str(ReducedEmbeddings.model_json_schema()["properties"]["explained_variance_ratio"])
    with pytest.raises(ValueError, match="pca gives explained_variance_ratio"):
        ReducedEmbeddings.model_validate(dict(held) | {"explained_variance_ratio": None})


@pytest.mark.logic
def test_vectors_of_another_model_or_of_another_length_are_refused() -> None:
    """All the vectors are one space and one size, as `one_space` says."""
    with pytest.raises(ContentFault, match="space 't'"):
        _reduce([*_embeddings(AXIS[:2]), *_embeddings([[1, 0]], "t")])
    with pytest.raises(ContentFault, match=r"has size 2, the first 3"):
        _reduce([*_embeddings(AXIS[:2]), *_embeddings([[1, 0]])])


@pytest.mark.logic
def test_a_constant_dimension_is_kept_unscaled_and_refused_when_scaled() -> None:
    """It holds no variance, so unscaled it adds no direction; scaled, its standard deviation is zero."""
    vectors = [[1, 5, 0], [2, 5, 0], [-1, 5, 0], [-2, 5, 0]]
    assert _reduce(_embeddings(vectors), n_components=1).explained_variance_ratio == pytest.approx([1.0])
    with pytest.raises(ContentFault, match="dimension 1 is constant"):
        _reduce(_embeddings(vectors), n_components=2, scale=True)


@pytest.mark.logic
def test_vectors_without_variance_are_refused() -> None:
    """All the same vector has no direction to keep."""
    with pytest.raises(ContentFault, match="no variance"):
        _reduce(_embeddings([[1, 2]] * 3), n_components=1)


@pytest.mark.logic
def test_rows_without_an_embedding_stay_in_place_as_rows_without_a_value() -> None:
    """A row of NaN has no vector, so it is not reduced; it stays as a NaN row, and the others keep their place."""
    rows = EmbeddingRows(
        vectors=numpy.array([[1, 0], [numpy.nan, numpy.nan], [0, 1]], dtype=numpy.float32),
        missing=(None, "too-small", None),
        space="s",
    )
    held = _reduce([rows, *_embeddings([[1, 1]])], n_components=2)
    assert (held.source.tolist(), held.row.tolist()) == ([0, 0, 0, 1], [0, 1, 2, 0])
    assert held.missing == (None, "too-small", None, None)
    assert held.vectors.shape == (4, 2)
    assert numpy.isnan(held.vectors[1]).all()
    present = _reduce(
        [
            EmbeddingRows(
                vectors=numpy.array([[1, 0], [0, 1], [1, 1]], dtype=numpy.float32),
                missing=(None, None, None),
                space="s",
            )
        ],
        n_components=2,
    )
    assert held.vectors[[0, 2, 3]] == pytest.approx(present.vectors)
    assert "1 without a vector (too-small 1)" in str(held)


@pytest.mark.logic
def test_the_space_names_the_fit_so_two_fits_are_not_compared() -> None:
    """The reduced space names the fit: the same fit repeats it, another fit gives another, and neither is the input."""
    first = _reduce(_embeddings(AXIS), n_components=2)
    again = _reduce(_embeddings(AXIS), n_components=2)
    shifted = _reduce(_embeddings([[x + 10, y - 5, z + 7] for x, y, z in AXIS]), n_components=2)
    assert first.space == again.space
    assert first.space not in {"s", shifted.space}
    original = Embedding(vector=numpy.array(AXIS[0], dtype=numpy.float32), space="s")
    reduced = Embedding(vector=first.vectors[0], space=first.space)
    with pytest.raises(ContentFault, match="space"):
        similarity.similarity(original, reduced)
    other = _reduce(_embeddings(AXIS[1:]), n_components=2)
    with pytest.raises(ContentFault, match="space"):
        similarity.similarity(
            Embedding(vector=first.vectors[0], space=first.space),
            Embedding(vector=other.vectors[0], space=other.space),
        )


@pytest.mark.logic
def test_an_absent_value_keeps_its_place_and_moves_no_other() -> None:
    """The absent value is named, and the others are reduced as without it, at their true place."""
    held = _reduce([ABSENT, *_embeddings(AXIS)])
    assert (held.absent_source.tolist(), held.absent_cause) == ([0], ("unreadable",))
    assert held.source.tolist() == list(range(1, 7))
    assert held.vectors == pytest.approx(_reduce(_embeddings(AXIS)).vectors)


@pytest.mark.logic
def test_without_a_present_value_the_run_is_that_absence() -> None:
    """Every value absent gives the first absence back, as `group_embeddings` does."""
    item = {"id": "0", "inputs": {"embeddings": [wire_form(ABSENT), wire_form(ABSENT)]}}
    [answer] = red.handle(None, [item], {})
    assert from_wire_form(answer["outputs"]["reduced"]) == ABSENT


@pytest.mark.logic
def test_an_empty_list_is_refused() -> None:
    """There is nothing to reduce."""
    with pytest.raises(ContentFault, match="no embeddings to reduce"):
        _reduce([])


@pytest.mark.logic
def test_the_params_are_pca_only_with_two_components_by_default() -> None:
    """t-SNE and UMAP are not here yet, and `n_components` is at least 1."""
    assert describe("signal.reduce")["params"]["properties"]["n_components"]["default"] == 2
    with pytest.raises(ValueError, match="n_components"):
        red.ReduceParams(n_components=0)
    with pytest.raises(ValueError, match="pca"):
        red.ReduceParams(method="tsne")


@pytest.mark.contract
def test_the_contract_inputs_hold_one_matrix_and_one_absent_value() -> None:
    """The generated cases read five rows and one missing, and a value that is absent, and ask for four."""
    [item] = contract_items(REGISTRY.spec("signal.reduce"), ids=("a",))
    rows, gone = map(from_wire_form, item["inputs"]["embeddings"])
    assert isinstance(rows, EmbeddingRows) and isinstance(gone, Absent)
    assert (rows.missing, gone.cause) == ((None,) * 5 + ("too-short",), "not-measured")
    assert probe_params(REGISTRY.spec("signal.reduce")).model_dump()["n_components"] == 4


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.reduce::", "signal.reduce/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()


def _this_interpreter(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001
    return EnvHandle(
        python=source_tree_python(),
        python_version=platform.python_version(),
        lock_sha="1" * 64,
        wheel_set="2" * 64,
        torch_index=None,
    )


@pytest.mark.contract
def test_the_example_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The page example reduces made-up embeddings and gives the shares of the two kept axes."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    previous = use_packaged(Packaged(CATALOGUE, _this_interpreter, REGISTRY, mit_lock_records))
    try:
        names: dict[str, Any] = {}
        with served(tmp_path / "pool") as (session, _), sl.use(pool=session, execution=session.profile):
            exec(CODE_EXAMPLES["signal.reduce"], names)  # noqa: S102 - the text of our own page
    finally:
        use_packaged(previous)
    reduced = names["reduced"]
    assert isinstance(reduced, ReducedEmbeddings)
    assert reduced.vectors.shape == (6, 2)
    assert reduced.explained_variance_ratio == pytest.approx([5 / 7, 2 / 7])
