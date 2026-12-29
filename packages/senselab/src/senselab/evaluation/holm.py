"""Holm's adjustment of the p-values of one family of comparisons."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from senselab_core.kernel._base import FrozenMapping

from senselab.evaluation._output import p_text, plain, text_table


@dataclass(frozen=True)
class HolmAdjustment:
    """What `holm` found: print it, or take `to_dict()`.

    Attributes:
        p_values: The adjusted p-value of each name, None where the given one is undefined.
        given: The p-values as given, None for an undefined one.
        family: How many there are, the undefined ones among them: what the smallest is multiplied by.
        undefined: How many are undefined.
    """

    p_values: Mapping[str, float | None]
    given: Mapping[str, float | None]
    family: int
    undefined: int

    def to_dict(self) -> dict[str, Any]:
        """Return the adjustment as plain JSON values."""
        found: dict[str, Any] = plain(self)
        return found

    def __str__(self) -> str:
        """Return both p-values of each name as a text table."""
        more = f", {self.undefined} of them undefined and counted as the largest" if self.undefined else ""
        rows = [(name, p_text(self.given[name]), p_text(p)) for name, p in self.p_values.items()]
        return f"Holm: {self.family} p-values{more}\n\n" + text_table(("name", "p", "adjusted"), rows)


def holm(p_values: Mapping[str, float | None]) -> HolmAdjustment:
    """Return the p-values of one family adjusted by Holm's method, which holds however they depend on each other.

    The smallest of `n` is multiplied by `n`, the next by `n - 1` and so on; none is below the one before it or above 1.
    An adjusted p-value is compared with the level you would use for a single one. Which comparisons are a family is
    yours to say: all those made to answer one question, not only those with a small p-value.

    An undefined p-value (None or NaN), as of a comparison with too few people, stays undefined and counts as the
    largest of the family. So the others are never smaller than they would be without it.

    ```python
    found = sl.evaluation.compare_classifiers(new, old, "unseen_group")
    print(sl.evaluation.holm({name: found.metrics[name].p_value for name in ("balanced_accuracy", "auroc")}))
    ```

    Args:
        p_values: The p-values by name.

    Raises:
        ValueError: there is none, or one is not from 0 to 1.
    """
    given = {name: None if p is None or math.isnan(p) else float(p) for name, p in p_values.items()}
    known = sorted((p, name) for name, p in given.items() if p is not None)
    if not given:
        raise ValueError("a family needs at least one p-value")
    if any(not 0 <= p <= 1 for p, _ in known):
        raise ValueError("a p-value is from 0 to 1")
    adjusted: dict[str, float | None] = dict.fromkeys(given)
    least = 0.0
    for before, (p, name) in enumerate(known):
        least = min(1.0, max(least, (len(given) - before) * p))
        adjusted[name] = least
    return HolmAdjustment(FrozenMapping(adjusted), FrozenMapping(given), len(given), len(given) - len(known))
