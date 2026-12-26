"""The label names of a classifier, as its workers read them. Imports are stdlib only, so any env may hold it."""

from collections import Counter
from collections.abc import Sequence


def check_names(names: Sequence[str], who: str) -> tuple[str, ...]:
    """Return `names` as a tuple, each a column of the scores.

    Raises:
        ValueError: when there is none, or a name repeats (two columns could not be told apart).
    """
    kept = tuple(names)
    repeated = sorted(name for name, count in Counter(kept).items() if count > 1)
    if not kept or repeated:
        raise ValueError(f"{who} needs distinct label names, got {len(kept)} with repeats {repeated}")
    return kept
