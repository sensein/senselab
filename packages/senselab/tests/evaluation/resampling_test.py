"""Group bootstrap: the draws, the blocks they come in, and when an interval is withheld."""

import numpy
import pytest
from senselab.evaluation import resampling
from senselab.evaluation.resampling import Resampling, bounds, differing, group_draws, interval, worst_coverage

pytestmark = pytest.mark.logic


@pytest.mark.parametrize("groups", [2, 37, 1000])
@pytest.mark.parametrize("cells", [1, 5000, 10**9], ids=["one_draw", "some_draws", "all_draws"])
def test_draws_are_those_of_one_call_per_draw(groups: int, cells: int) -> None:
    """The block size changes memory, never a drawn group."""
    rng = numpy.random.default_rng(3)
    one_by_one = numpy.stack([rng.integers(0, groups, size=groups) for _ in range(41)])
    blocks = list(group_draws(groups, Resampling(min_groups=2, draws=41, seed=3), cells))
    assert numpy.array_equal(numpy.concatenate(blocks), one_by_one)
    assert all(b.size <= max(cells, groups) for b in blocks)


def test_the_interval_is_the_percentiles_of_the_drawn_statistic() -> None:
    """With the group's number as its value, the bounds are percentiles of the draws' means, and a seed fixes them."""
    settings = Resampling(min_groups=2, draws=500, confidence=0.9)
    means = numpy.concatenate(list(group_draws(30, settings))).mean(axis=1)
    found = interval(numpy.arange(30), lambda drawn: drawn.mean(axis=1), settings)
    assert (found.low, found.high) == pytest.approx(tuple(numpy.percentile(means, [5, 95])))
    assert found.reason is None and found == interval(numpy.arange(30), lambda drawn: drawn.mean(axis=1), settings)


def test_too_few_groups_have_no_interval_and_draw_nothing() -> None:
    """There are no bounds, with the count and the minimum as the reason."""

    def never(drawn: numpy.ndarray) -> numpy.ndarray:
        raise AssertionError(drawn)

    found = interval(numpy.arange(4), never, Resampling(min_groups=5))
    assert (found.low, found.high, found.reason) == (None, None, "4 groups, below the minimum of 5")
    few = numpy.array([0, 0, 0, 1])
    found = interval(few, never, Resampling(min_groups=4, min_differing=2))
    assert found.reason == "only 1 of 4 groups differ from the rest, below the minimum of 2"


@pytest.mark.parametrize(("groups", "measured"), [(2, 5), (20, 20), (24, 20), (59, 40)])
def test_the_worst_coverage_is_that_of_the_nearest_number_measured(groups: int, measured: int) -> None:
    """It is never that of more groups than there are, unless none were measured."""
    assert worst_coverage(groups) == (measured, resampling.DEFAULTS["worst_coverage"][measured])


@pytest.mark.parametrize(("undefined", "given"), [(5, True), (6, False)])
def test_an_interval_is_withheld_when_too_many_draws_have_no_value(undefined: int, given: bool) -> None:
    """Up to `max_undefined` of the draws are left out; beyond it there is no interval."""

    def statistic(drawn: numpy.ndarray) -> numpy.ndarray:
        values = drawn.mean(axis=1)
        values[:undefined] = numpy.nan
        return values

    found = interval(numpy.arange(10), statistic, Resampling(min_groups=2, draws=100, max_undefined=0.05))
    assert (found.reason is None) == given and (found.low is not None) == given
    assert given or found.reason == "no value in 6% of the draws"


@pytest.mark.parametrize(
    ("values", "count"),
    [
        ([0, 0, 0, 0.8], 1),
        ([1, 1, 0.5, 0.2], 2),
        ([0, 0, 0], 0),
        ([0.1, 0.2, 0.3], 2),
        ([0, 0, numpy.nan, 1], 1),
        ([], 0),
        ([0.1, 0.09999999999999998, 0.10000000000000002, 0.2], 1),
        ([1000.1, 1000.0999999999999, 2.0], 1),
        ([0.1, 0.1001, 0.1001], 1),
    ],
    ids=[
        "few_with_errors",
        "few_below_full_marks",
        "all_equal",
        "all_different",
        "a_group_without_a_value",
        "none",
        "rounding",
        "rounding_of_large_values",
        "a_small_real_difference",
    ],
)
def test_the_groups_that_differ_are_those_without_the_most_common_value(values: list[float], count: int) -> None:
    """Whether less or more is better, the groups that make an interval wide are counted."""
    assert differing(numpy.array(values, dtype=float)) == count


@pytest.mark.parametrize(
    ("drawn", "p"),
    [([1.0] * 99, 0.02), ([-1.0] * 4 + [1.0] * 95, 0.1), ([0.0] * 99, 1.0), ([1e-17, -1e-17, 0.0], 1.0)],
    ids=["none_across_0", "four_across_0", "no_difference", "rounding"],
)
def test_the_p_value_is_twice_the_smaller_side_and_never_0(drawn: list[float], p: float) -> None:
    """One is added to the draws at or across 0 and to all draws; rounding does not put a 0 on one side."""
    assert bounds(numpy.array(drawn), Resampling()).p_value == pytest.approx(p)


def test_without_an_interval_there_is_no_p_value() -> None:
    """The reason of the interval stands for both."""
    found = interval(numpy.arange(4), lambda drawn: drawn.mean(axis=1), Resampling(min_groups=5))
    assert found.p_value is None and found.reason
