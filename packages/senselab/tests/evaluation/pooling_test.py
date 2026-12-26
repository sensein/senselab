"""The one pooling rule: ratio of sums, or the mean weighted by items scored."""

from collections.abc import Sequence

import numpy
import pytest
from senselab.evaluation.pooling import MixedRatios, parts, pool, ratio
from senselab_core.kernel.results import Metric

pytestmark = pytest.mark.logic


def _metric(value: float, numerator: float | None = None, denominator: float | None = None, items: int = 1) -> Metric:
    return Metric(name="m", value=value, unit="1", items=items, numerator=numerator, denominator=denominator)


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        ([_metric(1.0, 1, 1), _metric(0.0, 0, 9)], 0.1),
        ([_metric(1.0), _metric(0.0)], 0.5),
        ([_metric(1.0, items=3), _metric(0.0, items=1)], 0.75),
        ([], None),
        ([_metric(0.0, 0, 0)], None),
        ([Metric(name="m", value=1.0, unit="1", items=1, numerator=0, denominator=0, empty_value=1.0)], 1.0),
    ],
    ids=["ratio_of_sums", "mean", "mean_weighted_by_items", "no_rows", "nothing_to_score", "declared_empty_value"],
)
def test_pool(rows: Sequence[Metric], expected: float | None) -> None:
    """A long recording weighs more than a short one; a sum over nothing is the declared empty value or None."""
    assert pool(rows) == (None if expected is None else pytest.approx(expected))


def test_rows_with_and_without_ratio_parts_do_not_pool() -> None:
    """Pooling a ratio with a plain value has no meaning and is refused."""
    with pytest.raises(MixedRatios, match="mix ratio parts"):
        pool([_metric(0.5, 1, 2), _metric(0.5)])


def test_the_ratio_of_resampled_sums_is_the_pool_of_the_resampled_rows() -> None:
    """`ratio` over summed `parts` is `pool` of the same rows, so an interval is of the value it stands beside."""
    rows = [_metric(1 / 2, 1, 2), _metric(0.0, 0, 5), _metric(1.0, 3, 3)]
    drawn = numpy.array([[0, 1, 2], [2, 2, 1], [1, 1, 1]])
    held = parts(rows)[drawn].sum(axis=1)
    assert ratio(held, None).tolist() == pytest.approx([pool([rows[i] for i in d]) for d in drawn.tolist()])
    assert numpy.isnan(ratio(numpy.zeros((1, 2)), None)).all() and ratio(numpy.zeros((1, 2)), 1.0).tolist() == [1.0]


def test_without_items_every_plain_value_weighs_alike() -> None:
    """The parts of a value that is not a ratio are the value and one."""
    rows = [_metric(1.0, items=3), _metric(0.0, items=1)]
    assert parts(rows, by_items=False).tolist() == [[1, 1], [0, 1]] and parts(rows).tolist() == [[3, 3], [0, 1]]
