"""Word edit distance."""

from collections.abc import Sequence


def edit_distance(first: Sequence[str], second: Sequence[str]) -> int:
    """Return the fewest insertions, deletions and substitutions of words turning `first` into `second`.

    Bit-parallel (Myers 1999, Hyyrö 2003): a column of the distance table is two integers of `len(first)` bits.
    """
    if not first:
        return len(second)
    full = (1 << len(first)) - 1
    last = 1 << (len(first) - 1)
    at: dict[str, int] = {}
    for i, word in enumerate(first):
        at[word] = at.get(word, 0) | 1 << i
    up, down, distance = full, 0, len(first)
    for word in second:
        match = at.get(word, 0)
        diagonal = ((((match & up) + up) ^ up) | match | down) & full
        right, left = down | (full & ~(diagonal | up)), up & diagonal
        distance += bool(right & last) - bool(left & last)
        right, left = right << 1 | 1, left << 1
        up, down = (left | ~(diagonal | right)) & full, right & diagonal
    return distance
