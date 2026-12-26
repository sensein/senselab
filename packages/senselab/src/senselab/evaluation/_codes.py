"""Names as whole numbers, which numpy counts and compares."""

from collections.abc import Hashable, Sequence

import numpy


def codes(names: Sequence[Hashable], vocabulary: Sequence[Hashable]) -> numpy.ndarray:
    """Return the position in `vocabulary` of each of `names`.

    Raises:
        ValueError: some names are not in `vocabulary`; the message has their count.
    """
    index = {name: i for i, name in enumerate(vocabulary)}
    unknown = sum(name not in index for name in names)
    if unknown:
        raise ValueError(f"{unknown} of {len(names)} names are not in the vocabulary")
    return numpy.fromiter((index[name] for name in names), dtype=numpy.int64, count=len(names))


def group_codes(groups: Sequence[Hashable]) -> tuple[numpy.ndarray, int]:
    """Return the number of each row's group, numbered by first appearance, and how many groups there are."""
    distinct = tuple(dict.fromkeys(groups))
    return codes(groups, distinct), len(distinct)
