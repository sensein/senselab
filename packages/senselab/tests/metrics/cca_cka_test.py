"""`metrics.cca` and `metrics.cka`: hand-computed values, invariance, and refusals."""

from typing import Any

import numpy
import pytest
from senselab.metrics.tasks import cca, cka
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Embedding, EmbeddingRows, Metric
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault

LOCK_RECORDS = packaged_lock_records("senselab")
NAN = float("nan")


def rows(vectors: Any, space: str = "first") -> EmbeddingRows:  # noqa: ANN401 - rows or a missing row marker
    """Return `vectors` as `EmbeddingRows`, a row of `None` standing for a missing row."""
    kept = [numpy.full(len(vectors[0]), NAN) if row is None else row for row in vectors]
    return EmbeddingRows(
        vectors=numpy.array(kept, dtype=float),
        missing=tuple(None if row is not None else "too-short" for row in vectors),
        space=space,
    )


def listed(given: Any) -> list[Any]:  # noqa: ANN401 - one value or a list of them
    """Return `given` as the list a port takes."""
    return given if isinstance(given, list) else [given]


def run(
    module: Any,  # noqa: ANN401 - a worker module
    first: Any,  # noqa: ANN401 - `EmbeddingRows`, or a list of embeddings
    second: Any,  # noqa: ANN401
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the raw result of `module.handle` on `first` and `second`."""
    inputs = {"first": listed(first), "second": listed(second)}
    [result] = module.handle(module.load({}), [{"id": "a", "inputs": inputs}], params or {})
    return result  # type: ignore[no-any-return]


def score(module: Any, first: Any, second: Any, params: dict[str, Any] | None = None) -> Metric:  # noqa: ANN401
    """Return the `Metric` of `module.handle` on `first` and `second`."""
    result = run(module, first, second, params)
    assert "outputs" in result, result
    metric = from_wire_form(result["outputs"]["metric"])
    assert isinstance(metric, Metric)
    return metric


def fault(module: Any, first: Any, second: Any) -> Exception:  # noqa: ANN401
    """Return the error of `module.handle` on `first` and `second`."""
    return run(module, first, second)["error"]  # type: ignore[no-any-return]


@pytest.mark.logic
def test_cca_and_cka_of_the_same_data_are_one() -> None:
    """Two copies of one set have the same subspaces and Gram matrices."""
    rng = numpy.random.default_rng(0)
    first = rows(rng.standard_normal((20, 4)))
    assert score(cca, first, first).value == pytest.approx(1.0, abs=1e-9)
    assert score(cka, first, first).value == pytest.approx(1.0, abs=1e-9)
    assert score(cka, first, first, {"kernel": "rbf"}).value == pytest.approx(1.0, abs=1e-9)


@pytest.mark.logic
def test_linear_cka_of_a_rotated_set_is_one() -> None:
    """A rotation leaves a linear Gram matrix, and so linear CKA, unchanged."""
    rng = numpy.random.default_rng(1)
    first = rows(rng.standard_normal((20, 4)))
    rotation, _ = numpy.linalg.qr(rng.standard_normal((4, 4)))
    second = rows(first.vectors @ rotation, "second")
    assert score(cka, first, second).value == pytest.approx(1.0, abs=1e-9)


@pytest.mark.logic
def test_rbf_cka_of_a_rotated_set_is_one() -> None:
    """A rotation preserves the distances the RBF kernel reads, so RBF CKA is unchanged too."""
    rng = numpy.random.default_rng(1)
    first = rows(rng.standard_normal((20, 4)))
    rotation, _ = numpy.linalg.qr(rng.standard_normal((4, 4)))
    second = rows(first.vectors @ rotation, "second")
    assert score(cka, first, second, {"kernel": "rbf"}).value == pytest.approx(1.0, abs=1e-9)


@pytest.mark.logic
def test_cca_and_linear_cka_of_independent_data_are_low() -> None:
    """With enough items, sets drawn independently share almost no structure."""
    rng = numpy.random.default_rng(2)
    first, second = rows(rng.standard_normal((200, 8))), rows(rng.standard_normal((200, 8)), "second")
    assert score(cca, first, second).value < 0.2
    assert score(cka, first, second).value < 0.1


@pytest.mark.logic
def test_hand_computed_one_dimension_is_the_squared_correlation() -> None:
    """For one dimension each, both measures are the squared Pearson correlation, here (4/5)**2."""
    first = rows([[1.0], [2.0], [3.0], [4.0]])
    second = rows([[1.0], [3.0], [2.0], [4.0]], "second")
    assert score(cca, first, second).value == pytest.approx(0.64, abs=1e-12)
    assert score(cka, first, second).value == pytest.approx(0.64, abs=1e-9)


@pytest.mark.logic
def test_a_constant_dimension_carries_no_correlation() -> None:
    """An extra constant column is dropped, so the hand-computed value is unchanged."""
    first = rows([[1.0, 7.0], [2.0, 7.0], [3.0, 7.0], [4.0, 7.0]])
    second = rows([[1.0], [3.0], [2.0], [4.0]], "second")
    assert score(cca, first, second).value == pytest.approx(0.64, abs=1e-12)


@pytest.mark.logic
def test_fewer_items_than_dimensions_is_refused_for_cca() -> None:
    """With three items and four varying dimensions, centered data span the whole space and CCA is 1 by construction."""
    rng = numpy.random.default_rng(3)
    first, second = rows(rng.standard_normal((3, 4))), rows(rng.standard_normal((3, 5)), "second")
    assert isinstance(fault(cca, first, second), ContentFault)


@pytest.mark.logic
def test_a_second_set_spanning_all_centered_dimensions_is_refused() -> None:
    """Six items span at most five centered dimensions, so a second set of six varying dimensions gives all 1s."""
    rng = numpy.random.default_rng(5)
    first, second = rows(rng.standard_normal((6, 2))), rows(rng.standard_normal((6, 6)), "second")
    error = fault(cca, first, second)
    assert isinstance(error, ContentFault)
    assert "for 6 items" in str(error) and "5" in str(error) and "give at least 7 items" in str(error)


@pytest.mark.logic
def test_a_first_set_spanning_all_centered_dimensions_is_refused() -> None:
    """The same refusal holds when it is the first set that spans all five centered dimensions."""
    rng = numpy.random.default_rng(6)
    first, second = rows(rng.standard_normal((6, 6))), rows(rng.standard_normal((6, 2)), "second")
    error = fault(cca, first, second)
    assert isinstance(error, ContentFault)
    assert "for 6 items" in str(error) and "give at least 7 items" in str(error)


@pytest.mark.logic
def test_dimensions_that_are_sums_do_not_count_towards_the_rank() -> None:
    """Five items, five dimensions a side, but rank 3 a side: the two extra dimensions are sums of the first three.

    The ranks sum to 6, two more than the 4 centered dimensions, so two correlations are 1 by construction and the
    value is at least 2/3; the dimension counts alone would refuse it.
    """
    rng = numpy.random.default_rng(7)

    def widened(base: numpy.ndarray) -> numpy.ndarray:
        return numpy.column_stack([base, base[:, 0] + base[:, 1], base[:, 1] + base[:, 2]])

    first, second = rows(widened(rng.standard_normal((5, 3)))), rows(widened(rng.standard_normal((5, 3))), "second")
    result = run(cca, first, second)
    assert "outputs" in result, result
    metric = from_wire_form(result["outputs"]["metric"])
    assert isinstance(metric, Metric)
    assert metric.value >= 2 / 3
    [note] = result.get("notes", [])
    assert note["counts"]["correlations_that_are_1_by_construction"] == 2


@pytest.mark.logic
def test_forced_correlations_are_counted_in_the_note() -> None:
    """Ranks of 3 and 3 with six items leave 5 centered dimensions: one correlation is 1 by construction."""
    rng = numpy.random.default_rng(8)
    first, second = rows(rng.standard_normal((6, 3))), rows(rng.standard_normal((6, 3)), "second")
    result = run(cca, first, second)
    assert "outputs" in result, result
    [note] = result.get("notes", [])
    assert note["backend"] == "metrics.cca"
    assert note["counts"]["correlations_that_are_1_by_construction"] == 1


@pytest.mark.logic
def test_no_forced_correlations_gives_no_note() -> None:
    """Ranks of 2 and 2 with twenty items leave 19 centered dimensions: nothing is forced."""
    rng = numpy.random.default_rng(9)
    first, second = rows(rng.standard_normal((20, 2))), rows(rng.standard_normal((20, 2)), "second")
    assert "notes" not in run(cca, first, second)


@pytest.mark.logic
def test_the_mean_is_over_the_smaller_rank() -> None:
    """A duplicated dimension adds no correlation: the mean is over the one rank, the squared Pearson correlation."""
    rng = numpy.random.default_rng(10)
    left, right = rng.standard_normal(12), rng.standard_normal(12)
    first, second = rows(numpy.column_stack([left, left])), rows(right.reshape(-1, 1), "second")
    expected = float(numpy.corrcoef(left, right)[0, 1] ** 2)
    assert score(cca, first, second).value == pytest.approx(expected, abs=1e-12)


@pytest.mark.logic
def test_cca_is_unchanged_by_scaling_a_dimension() -> None:
    """Canonical correlations do not depend on a dimension's spread, so `standardize` changes nothing but rounding."""
    rng = numpy.random.default_rng(11)
    first, second = rows(rng.standard_normal((30, 3))), rows(rng.standard_normal((30, 2)), "second")
    assert score(cca, first, second, {"standardize": True}).value == pytest.approx(
        score(cca, first, second, {"standardize": False}).value, abs=1e-10
    )


@pytest.mark.logic
def test_different_row_counts_are_refused() -> None:
    """The two sets must hold the same items, in the same order, so a different count is refused."""
    first = rows([[1.0], [2.0], [3.0], [4.0]])
    second = rows([[1.0], [3.0], [2.0]], "second")
    assert isinstance(fault(cca, first, second), ContentFault)
    assert isinstance(fault(cka, first, second), ContentFault)


@pytest.mark.logic
def test_a_row_missing_in_either_set_is_left_out() -> None:
    """The second row of `first` is missing, so the score is over the other four rows: 81/87.5."""
    first = rows([[1.0], None, [3.0], [4.0], [5.0]])
    second = rows([[1.0], [3.0], [2.0], [4.0], [5.0]], "second")
    metric = score(cca, first, second)
    assert metric.items == 4
    assert metric.value == pytest.approx(81 / 87.5, abs=1e-12)


@pytest.mark.logic
def test_rbf_cka_of_a_near_copy_is_high() -> None:
    """A set with a small amount of noise keeps most of its RBF structure."""
    rng = numpy.random.default_rng(4)
    first = rows(rng.standard_normal((30, 4)))
    second = rows(first.vectors + 0.1 * rng.standard_normal((30, 4)), "second")
    assert score(cka, first, second, {"kernel": "rbf"}).value > 0.8


def independent_cka(items: int, seeds: int) -> numpy.ndarray:
    """Return linear CKA of `seeds` pairs of independent normal sets of `items` rows and 32 dimensions."""
    params = cka.CkaParams()
    draws = (numpy.random.default_rng(seed).standard_normal((2, items, 32)) for seed in range(seeds))
    return numpy.array([cka.alignment(first, second, params) for first, second in draws])


@pytest.mark.logic
def test_cka_of_independent_sets_is_high_with_few_items_and_falls_with_more() -> None:
    """The biased estimate: independent sets of 32 dimensions give about 0.77 at 10 items and 0.14 at 200."""
    few, many = independent_cka(10, 200), independent_cka(200, 20)
    assert numpy.median(few) == pytest.approx(0.77, abs=0.03)
    assert numpy.quantile(few, [0.05, 0.95]) == pytest.approx([0.69, 0.84], abs=0.03)
    assert numpy.median(many) == pytest.approx(0.14, abs=0.02)


@pytest.mark.logic
def test_cca_of_unrelated_sets_is_about_the_larger_rank_over_items_less_one() -> None:
    """The chance level: 400 items of 192 dimensions a side give about 192 / 399."""
    rng = numpy.random.default_rng(20)
    first, second = rows(rng.standard_normal((400, 192))), rows(rng.standard_normal((400, 192)), "second")
    assert score(cca, first, second).value == pytest.approx(192 / 399, abs=0.02)


def single_precision(vectors: numpy.ndarray, space: str = "first") -> EmbeddingRows:
    """Return `vectors` as float32 `EmbeddingRows`."""
    values = numpy.asarray(vectors, dtype=numpy.float32)
    return EmbeddingRows(vectors=values, missing=(None,) * len(values), space=space)


@pytest.mark.logic
def test_sum_dimensions_of_float32_vectors_add_no_rank() -> None:
    """Two float32 sets of one 3-dimensional structure, each with three sum columns, have value 1."""
    rng = numpy.random.default_rng(21)
    base = rng.standard_normal((40, 3)).astype(numpy.float32)
    turn = rng.standard_normal((3, 3)).astype(numpy.float32)

    def widened(three: numpy.ndarray) -> numpy.ndarray:
        a, b, c = three.T
        return numpy.column_stack([a, b, c, a + b, b + c, a + c])

    first, second = single_precision(widened(base)), single_precision(widened(base @ turn), "second")
    assert first.vectors.dtype == numpy.float32
    assert score(cca, first, second).value == pytest.approx(1.0, abs=1e-5)


@pytest.mark.logic
@pytest.mark.parametrize("dtype", [numpy.float32, numpy.float64])
@pytest.mark.parametrize("standardize", [True, False])
def test_a_column_constant_up_to_rounding_is_dropped(dtype: type, standardize: bool) -> None:
    """A column of 0.1, with every third value one step away, is constant and changes no value."""
    rng = numpy.random.default_rng(22)
    base: numpy.ndarray = rng.standard_normal((2, 30, 3)).astype(dtype)
    near: numpy.ndarray = numpy.full(30, 0.1, dtype=dtype)
    near[::3] = numpy.nextafter(near[::3], dtype(1))
    sets = [numpy.column_stack([values, near]) for values in base]
    for module in (cca, cka):
        given = [EmbeddingRows(vectors=v, missing=(None,) * 30, space=str(n)) for n, v in enumerate(sets)]
        plain = [EmbeddingRows(vectors=v, missing=(None,) * 30, space=str(n)) for n, v in enumerate(base)]
        params = {"standardize": standardize}
        assert score(module, given[0], given[1], params).value == pytest.approx(
            score(module, plain[0], plain[1], params).value, abs=1e-6
        )


@pytest.mark.logic
@pytest.mark.parametrize("params", [{}, {"kernel": "rbf"}])
def test_cka_of_two_items_is_refused(params: dict[str, Any]) -> None:
    """Two items give 1 whatever they hold, so CKA takes three or more."""
    first, second = rows([[1.0, 2.0], [3.0, 7.0]]), rows([[5.0], [2.0]], "second")
    error = run(cka, first, second, params)["error"]
    assert isinstance(error, ContentFault) and "at least 3" in str(error)


def vector(values: list[float], space: str = "first") -> Embedding:
    """Return `values` as one `Embedding`."""
    return Embedding(vector=numpy.array(values), space=space)


ABSENT = Absent(cause_class="content", cause="too-short")


@pytest.mark.logic
@pytest.mark.parametrize("module", [cca, cka])
def test_lists_of_embeddings_pair_in_order_and_leave_out_the_absent_and_missing(module: Any) -> None:  # noqa: ANN401
    """Six pairs, one with an absent first and one with a missing second, score as the other four."""
    first = [vector([1.0]), vector([9.0]), vector([2.0]), ABSENT, vector([3.0]), vector([4.0])]
    second = [rows([[1.0], None, [3.0], [8.0], [2.0], [4.0]], "second")]
    result = run(module, first, second)
    assert "outputs" in result, result
    metric = from_wire_form(result["outputs"]["metric"])
    assert isinstance(metric, Metric)
    assert metric.items == 4
    assert metric.value == pytest.approx(0.64, abs=1e-9)
    [note] = result["notes"]
    assert note["counts"]["pairs_left_out"] == 2


@pytest.mark.logic
@pytest.mark.parametrize("module", [cca, cka])
def test_two_spaces_inside_one_set_are_refused(module: Any) -> None:  # noqa: ANN401
    """The embeddings of one set share a space."""
    first = [vector([1.0]), vector([2.0], "other"), vector([3.0])]
    second = [vector([1.0]), vector([2.0]), vector([3.0])]
    error = fault(module, first, second)
    assert isinstance(error, ContentFault) and "other" in str(error)


@pytest.mark.logic
@pytest.mark.parametrize("module", [cca, cka])
def test_a_set_that_is_wholly_absent_gives_an_absent_metric(module: Any) -> None:  # noqa: ANN401
    """With no embedding in a set there is no metric."""
    result = run(module, [ABSENT, ABSENT], [vector([1.0]), vector([2.0])])
    assert "outputs" in result, result
    assert from_wire_form(result["outputs"]["metric"]) == ABSENT


@pytest.mark.logic
def test_cka_is_not_refused_when_dimensions_exceed_items() -> None:
    """With six items and twenty dimensions the value is defined, not 1 by construction."""
    rng = numpy.random.default_rng(13)
    first, second = rows(rng.standard_normal((6, 20))), rows(rng.standard_normal((6, 20)), "second")
    value = score(cka, first, second).value
    assert 0.0 <= value <= 1.0 and value < 1.0


@pytest.mark.logic
def test_linear_cka_with_few_dimensions_matches_the_gram_value() -> None:
    """With dimensions fewer than items, the value is the cosine of the centered Gram matrices, by hand here."""
    rng = numpy.random.default_rng(14)
    first_values, second_values = rng.standard_normal((30, 4)), rng.standard_normal((30, 3))
    centering = numpy.eye(30) - numpy.ones((30, 30)) / 30
    grams = [centering @ (values @ values.T) @ centering for values in (first_values, second_values)]
    expected = float((grams[0] * grams[1]).sum() / (numpy.linalg.norm(grams[0]) * numpy.linalg.norm(grams[1])))
    assert score(cka, rows(first_values), rows(second_values, "second")).value == pytest.approx(expected, abs=1e-12)


@pytest.mark.logic
def test_rbf_cka_uses_rbf_width_squared_times_the_median_squared_distance() -> None:
    """The squared width is `rbf_width` squared times the median of the squared distances, the diagonal included."""
    rng = numpy.random.default_rng(16)
    first_values, second_values = rng.standard_normal((12, 3)), rng.standard_normal((12, 4))
    width = 2.0

    def expected(values: numpy.ndarray) -> numpy.ndarray:
        dot: numpy.ndarray = values @ values.T
        distances: numpy.ndarray = -2.0 * dot + numpy.diag(dot)[:, None] + numpy.diag(dot)[None, :]
        gram: numpy.ndarray = numpy.exp(-distances / (2.0 * width**2 * numpy.median(distances)))
        centering: numpy.ndarray = numpy.eye(len(values)) - numpy.ones((len(values), len(values))) / len(values)
        centered: numpy.ndarray = centering @ gram @ centering
        return centered

    grams = [expected(values) for values in (first_values, second_values)]
    wanted = float((grams[0] * grams[1]).sum() / (numpy.linalg.norm(grams[0]) * numpy.linalg.norm(grams[1])))
    assert score(
        cka, rows(first_values), rows(second_values, "second"), {"kernel": "rbf", "rbf_width": width}
    ).value == pytest.approx(wanted, abs=1e-12)


@pytest.mark.logic
def test_metric_carries_name_unit_and_kept_items() -> None:
    """The metric names its task, is a ratio, and counts the items scored."""
    first = rows([[1.0], [2.0], [3.0], [4.0]])
    second = rows([[1.0], [3.0], [2.0], [4.0]], "second")
    for module, name in ((cca, "cca"), (cka, "cka")):
        metric = score(module, first, second)
        assert (metric.name, metric.unit, metric.items) == (name, "ratio", 4)
        assert metric.numerator is None and metric.denominator is None


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("metrics.cca::", "metrics.cka::", "numpy-cca::", "numpy-cka::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """Each new metric task and backend satisfies the generated contract."""
    case()
