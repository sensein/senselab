"""How the metric values of several items make one: the ratio of their sums, else their mean weighted by `items`."""

from collections.abc import Sequence
from typing import Protocol

import numpy


class Scored(Protocol):
    """One item's metric value, as `Metric` holds it."""

    @property
    def value(self) -> float | None:
        """The value."""
        ...

    @property
    def items(self) -> int | None:
        """How many things (words, samples) the value is over."""
        ...

    @property
    def numerator(self) -> float | None:
        """The value's numerator, None when it is not a ratio of sums."""
        ...

    @property
    def denominator(self) -> float | None:
        """The value's denominator, None when it is not a ratio of sums."""
        ...

    @property
    def empty_value(self) -> float | None:
        """The value declared for a denominator of 0, None when undefined."""
        ...


class MixedRatios(ValueError):
    """Rows to pool some of which carry a numerator and denominator and some of which do not."""


def parts(rows: Sequence[Scored], *, by_items: bool = True) -> numpy.ndarray:
    """Return `(rows, 2)`: what each row adds to the numerator and to the denominator of the pooled value.

    A row that is not a ratio of sums adds its value times its weight, and its weight: its `items`, or 1 without
    `by_items`.

    Raises:
        MixedRatios: some rows are ratios of sums and some are not.
    """
    if len({r.numerator is None for r in rows}) > 1:
        raise MixedRatios(
            "some rows have a numerator and denominator (they mix ratio parts and none), so there is no pooled value"
        )
    weights = [(r.items or 0) if by_items else 1 for r in rows]
    held = [
        ((r.value or 0.0) * weight, weight) if r.numerator is None else (r.numerator, r.denominator or 0)
        for r, weight in zip(rows, weights, strict=True)
    ]
    return numpy.array(held, dtype=numpy.float64).reshape(-1, 2)


def ratio(sums: numpy.ndarray, empty_value: float | None) -> numpy.ndarray:
    """Return numerator over denominator along the last axis of `sums`; over 0, `empty_value`, or NaN for None."""
    numerator, denominator = sums[..., 0], sums[..., 1]
    empty = numpy.full(denominator.shape, numpy.nan if empty_value is None else empty_value)
    return numpy.asarray(numpy.divide(numerator, denominator, out=empty, where=denominator != 0))


def declared_empty(rows: Sequence[Scored]) -> float | None:
    """Return the value the rows' metric declares for nothing to score."""
    return rows[0].empty_value if rows else None


def pool(rows: Sequence[Scored]) -> float | None:
    """Return the one value of `rows`, each of which has a value; None when it is undefined.

    Raises:
        MixedRatios: as `parts`.
    """
    value = float(ratio(parts(rows).sum(axis=0), declared_empty(rows)))
    return None if numpy.isnan(value) else value
