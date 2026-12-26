"""Percentile bootstrap intervals that resample whole groups, since the recordings of one person are not independent."""

from collections.abc import Callable, Iterator, Sequence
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
        confidence: The nominal coverage.
        draws: How many times the groups are drawn.
        seed: The seed of the draws.
        max_undefined: The largest share of draws with no value an interval is given for.
    """

    min_groups: Annotated[int, Field(ge=2)] = DEFAULTS["min_groups"]
    min_differing: Annotated[int, Field(ge=0)] = DEFAULTS["min_differing"]
    confidence: Annotated[float, Field(gt=0, lt=1)] = DEFAULTS["confidence"]
    draws: Annotated[int, Field(ge=1)] = DEFAULTS["draws"]
    seed: Annotated[int, Field(ge=0)] = DEFAULTS["seed"]
    max_undefined: Annotated[float, Field(ge=0, lt=1)] = DEFAULTS["max_undefined"]


@dataclass(frozen=True)
class Interval:
    """Bounds of a value; both are None when `reason` says why there are none."""

    low: float | None
    high: float | None
    reason: str = ""


def group_codes(labels: Sequence[str]) -> tuple[numpy.ndarray, int]:
    """Return the group number of each row, groups numbered by first appearance, and how many groups there are."""
    numbers: dict[str, int] = {}
    codes = [numbers.setdefault(label, len(numbers)) for label in labels]
    return numpy.array(codes, dtype=numpy.int64), len(numbers)


def differing(values: numpy.ndarray) -> int:
    """Return how many groups have another value than the most common one, given each group's own value or NaN."""
    counts = numpy.unique(values[~numpy.isnan(values)], return_counts=True)[1]
    return int(counts.sum() - counts.max()) if counts.size else 0


def group_draws(groups: int, settings: Resampling) -> Iterator[numpy.ndarray]:
    """Yield blocks of `(draws, groups)` group numbers, `settings.draws` rows in all, each drawn with replacement.

    The rows are those of one `Generator.integers(0, groups, groups)` call per draw, however they are blocked.
    """
    rng = numpy.random.default_rng(settings.seed)
    block = max(1, DEFAULTS["block_cells"] // groups)
    for start in range(0, settings.draws, block):
        yield rng.integers(0, groups, size=(min(block, settings.draws - start), groups))


def interval(
    values: numpy.ndarray, statistic: Callable[[numpy.ndarray], numpy.ndarray], settings: Resampling
) -> Interval:
    """Return the percentile interval of `statistic`, which gives each row of a `group_draws` block one value or NaN.

    `values` holds each group's own value, or NaN.
    """
    groups, differ = len(values), differing(values)
    if groups < settings.min_groups:
        return _none(f"{groups} group{'s' * (groups != 1)}, below the minimum of {settings.min_groups}")
    if differ < settings.min_differing:
        return _none(
            f"only {differ} of {groups} groups differ from the rest, below the minimum of {settings.min_differing}"
        )
    drawn = numpy.concatenate([statistic(block) for block in group_draws(groups, settings)])
    undefined = numpy.isnan(drawn)
    if undefined.mean() > settings.max_undefined:
        return _none(f"no value in {undefined.mean():.0%} of the draws")
    tail = 50.0 * (1.0 - settings.confidence)
    low, high = numpy.percentile(drawn[~undefined], [tail, 100.0 - tail])
    return Interval(float(low), float(high))


def worst_coverage(groups: int) -> tuple[int, float]:
    """Return the nearest number of groups measured, not above `groups` if any, and its lowest coverage of 95 %."""
    measured: dict[int, float] = DEFAULTS["worst_coverage"]
    nearest = max((g for g in measured if g <= groups), default=min(measured))
    return nearest, measured[nearest]


def _none(reason: str) -> Interval:
    return Interval(None, None, reason)
