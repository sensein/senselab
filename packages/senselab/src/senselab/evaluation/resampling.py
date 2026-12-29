"""Percentile bootstrap intervals that resample whole groups, since the recordings of one person are not independent."""

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from importlib import resources
from typing import Annotated, Any

import numpy
from pydantic import Field
from senselab_core.kernel._base import Frozen
from senselab_core.runtime.config import load_yaml

DEFAULTS: dict[str, Any] = load_yaml(
    resources.files("senselab").joinpath("evaluation/data/evaluation.yaml"), "evaluation.yaml"
)
"""The packaged settings, `evaluation/data/evaluation.yaml`."""


class Resampling(Frozen):
    """How an interval is made.

    Attributes:
        min_groups: The fewest groups an interval is given for.
        min_differing: The fewest groups with another value than the most common one an interval is given for. Where
            most people have no error and a few have many, the interval rests on those few.
        min_label_groups: The fewest groups with rows of each label that an interval of `classification_report` or
            `compare_classifiers` is given for. A group with rows of two labels counts for both. `compare` has no
            labels and does not read it.
        confidence: The nominal coverage.
        draws: How many times the groups are drawn.
        seed: The seed of the draws.
        max_undefined: The largest share of draws with no value an interval is given for.
    """

    min_groups: Annotated[int, Field(ge=2)] = DEFAULTS["min_groups"]
    min_differing: Annotated[int, Field(ge=0)] = DEFAULTS["min_differing"]
    min_label_groups: Annotated[int, Field(ge=1)] = DEFAULTS["min_label_groups"]
    confidence: Annotated[float, Field(gt=0, lt=1)] = DEFAULTS["confidence"]
    draws: Annotated[int, Field(ge=1)] = DEFAULTS["draws"]
    seed: Annotated[int, Field(ge=0)] = DEFAULTS["seed"]
    max_undefined: Annotated[float, Field(ge=0, lt=1)] = DEFAULTS["max_undefined"]


@dataclass(frozen=True)
class Interval:
    """Bounds of a value, and the p-value of 0, from the same draws; all are None when `reason` says why.

    `p_value` is two-sided: twice the smaller of the shares of draws at or below 0 and at or above 0, each with 1 added
    to the draws counted and to all of them, and at most 1. It is of use for a difference.
    """

    low: float | None
    high: float | None
    reason: str | None = None
    p_value: float | None = None


def differing(values: numpy.ndarray) -> int:
    """Return how many groups have another value than the most common one, given each group's own value or NaN.

    A group's value can be several numbers, a row of `values`. Values no further apart than `same_value`, or that part
    of the largest one, are one value.
    """
    if not len(values):
        return 0
    several = values.reshape(len(values), -1)
    held = several[~numpy.isnan(several).any(axis=1)]
    if not held.size:
        return 0
    apart = DEFAULTS["same_value"] * max(1.0, float(numpy.abs(held).max()))
    kinds = numpy.zeros(len(held), dtype=numpy.int64)
    for column in held.T:
        order = numpy.argsort(column, kind="stable")
        steps = numpy.concatenate([[0], numpy.cumsum(numpy.diff(column[order]) > apart)])
        place = numpy.empty(len(held), dtype=numpy.int64)
        place[order] = steps
        kinds = numpy.unique(numpy.stack([kinds, place]), axis=1, return_inverse=True)[1].reshape(-1)
    return int(len(held) - numpy.bincount(kinds).max())


def group_draws(groups: int, settings: Resampling, cells: int = DEFAULTS["block_cells"]) -> Iterator[numpy.ndarray]:
    """Yield blocks of `(draws, groups)` group numbers, `settings.draws` rows in all, each drawn with replacement.

    A block has at most `cells` numbers, or one draw.

    The rows are those of one `Generator.integers(0, groups, groups)` call per draw, however they are blocked.
    """
    rng = numpy.random.default_rng(settings.seed)
    block = max(1, cells // groups)
    for start in range(0, settings.draws, block):
        yield rng.integers(0, groups, size=(min(block, settings.draws - start), groups))


def refusal(values: numpy.ndarray, settings: Resampling, labels: Mapping[str, int] | None = None) -> str | None:
    """Return why groups with these own values, NaN for none, get no interval; None when they do.

    `labels` has the number of groups with rows of each label.
    """
    groups, differ = len(values), differing(values)
    if groups < settings.min_groups:
        return f"{groups} group{'s' * (groups != 1)}, below the minimum of {settings.min_groups}"
    rarest = min(labels, key=labels.__getitem__) if labels else None
    if labels and rarest is not None and labels[rarest] < settings.min_label_groups:
        few, fewest = labels[rarest], settings.min_label_groups
        return (
            f"{few} group{'s' * (few != 1)} with the label {rarest!r}, below the minimum of {fewest} "
            "(the setting min_label_groups)"
        )
    if differ < settings.min_differing:
        return f"only {differ} of {groups} groups differ from the rest, below the minimum of {settings.min_differing}"
    return None


def bounds(drawn: numpy.ndarray, settings: Resampling) -> Interval:
    """Return the percentile interval of a statistic's value in each draw, NaN where it has none, and its p-value."""
    undefined = numpy.isnan(drawn)
    if undefined.mean() > settings.max_undefined:
        return _none(f"no value in {undefined.mean():.0%} of the draws")
    held = drawn[~undefined]
    tail = 50.0 * (1.0 - settings.confidence)
    low, high = numpy.percentile(held, [tail, 100.0 - tail])
    apart = DEFAULTS["same_value"] * max(1.0, float(numpy.abs(held).max()))
    fewer = min(int((held <= apart).sum()), int((held >= -apart).sum()))
    return Interval(float(low), float(high), p_value=min(1.0, 2 * (fewer + 1) / (held.size + 1)))


def interval(
    values: numpy.ndarray, statistic: Callable[[numpy.ndarray], numpy.ndarray], settings: Resampling
) -> Interval:
    """Return the percentile interval of `statistic`, which gives each row of a `group_draws` block one value or NaN.

    `values` holds each group's own value, or NaN.
    """
    reason = refusal(values, settings)
    if reason is not None:
        return _none(reason)
    return bounds(numpy.concatenate([statistic(block) for block in group_draws(len(values), settings)]), settings)


def worst_coverage(groups: int) -> tuple[int, float]:
    """Return the nearest number of groups measured, not above `groups` if any, and its lowest coverage of 95 %."""
    measured: dict[int, float] = DEFAULTS["worst_coverage"]
    nearest = max((g for g in measured if g <= groups), default=min(measured))
    return nearest, measured[nearest]


def rare_failures() -> str:
    """Return the limit of an interval where a tool fails badly on few people, as `rare_failures` measured it."""
    measured = DEFAULTS["rare_failures"]
    (few, low), (more, high) = sorted(measured["coverage"].items())
    return (
        f"A 95 % interval can be too narrow: if a tool fails badly on about 1 person in {1 / measured['share']:.0f}, "
        f"it held the true value only {10 * low:.0f} times in 10 with {few} people and "
        f"{10 * high:.0f} in 10 with {more}."
    )


def _none(reason: str) -> Interval:
    return Interval(None, None, reason)
