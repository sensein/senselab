"""The alignment of several sequences of words: which word of each stands at one place."""

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy
from senselab_core.kernel.time import Span

SUBSTITUTION = 4
"""The cost of two sequences with different words at one place: NIST sclite's convention, as in senselab 1.x."""
GAP = 3
"""The cost of a word of one sequence at a place where another has none, by the same convention."""
LARGEST = 1 << 61  # invariant: a cost plus one row's largest step stays inside int64


@dataclass(frozen=True)
class _Sequence:
    """The words of a sequence as numbers, and the start and end of each that is `timed`, in steps of `_scale`."""

    word: numpy.ndarray
    start: numpy.ndarray
    end: numpy.ndarray
    timed: numpy.ndarray


def _scale(lengths: Sequence[int], reach_ns: int) -> tuple[int, int]:
    """Return the weight of a cost over all distances in time, and the step in ns in which times are counted.

    With these no sum of distances reaches a difference in cost, nor any sum `LARGEST`, for sequences of `lengths`
    words whose times lie within `reach_ns`.
    """
    pairs = list(itertools.combinations(lengths, 2))
    most = LARGEST // (GAP * sum(map(sum, pairs)) + SUBSTITUTION * len(lengths) + 1)
    timed = 2 * sum(min(pair) for pair in pairs) + 1
    step = reach_ns * timed // most + 1
    return (reach_ns // step + 1) * timed, step


def _apart(
    one: _Sequence, i: numpy.ndarray | int, other: _Sequence, j: numpy.ndarray | slice, weight: int
) -> numpy.ndarray:
    """Return the cost of words `i` of `one` at the places of words `j` of `other`."""
    distance: numpy.ndarray = abs(one.start[i] - other.start[j])
    distance += abs(one.end[i] - other.end[j])
    distance *= one.timed[i] & other.timed[j]
    distance += (one.word[i] != other.word[j]) * (SUBSTITUTION * weight)
    return distance


def _total(columns: numpy.ndarray, sequences: Sequence[_Sequence], weight: int) -> int:
    """Return the cost of an alignment, over each pair of its sequences; `columns` holds a word of each or -1."""
    total = 0
    for a, b in itertools.combinations(range(len(sequences)), 2):
        i, j = columns[:, a], columns[:, b]
        both = (i >= 0) & (j >= 0)
        total += GAP * weight * int(numpy.count_nonzero((i >= 0) != (j >= 0)))
        total += int(_apart(sequences[a], i[both], sequences[b], j[both], weight).sum())
    return total


def _add(
    columns: numpy.ndarray, sequences: Sequence[_Sequence], added: _Sequence, place: int, weight: int
) -> numpy.ndarray:
    """Return `columns` with the sequence `added` as column `place`, aligned to the others at the least cost.

    The table holds two bits for each column and word: whether the best way there ends with a new column, and else
    whether it ends with the word in this column.
    """
    count, (rows, others) = len(added.word), columns.shape
    new = GAP * weight * others
    ramp = numpy.arange(count + 1, dtype=numpy.int64) * new
    is_new, is_paired = (numpy.zeros((rows, count // 8 + 1), dtype=numpy.uint8) for _ in range(2))
    best, paired = ramp, numpy.empty(count + 1, dtype=numpy.int64)
    for row, column in enumerate(columns.tolist()):
        present = [(sequences[k], i) for k, i in enumerate(column) if i >= 0]
        paired[0] = numpy.iinfo(numpy.int64).max
        paired[1:] = best[:-1] + GAP * weight * (others - len(present))
        for sequence, i in present:
            paired[1:] += _apart(sequence, i, added, slice(None), weight)
        alone = best + GAP * weight * len(present)
        reached = numpy.minimum(paired, alone)
        best = numpy.minimum.accumulate(reached - ramp) + ramp
        is_new[row], is_paired[row] = numpy.packbits(best < reached), numpy.packbits(paired <= alone)
    out = []
    row, word = rows, count
    while row or word:
        byte, bit = word >> 3, 7 - (word & 7)
        if not row or (word and is_new[row - 1, byte] >> bit & 1):
            word -= 1
            out.append((-1, word))
        elif word and is_paired[row - 1, byte] >> bit & 1:
            row, word = row - 1, word - 1
            out.append((row, word))
        else:
            row -= 1
            out.append((row, -1))
    path = numpy.array(out[::-1], dtype=numpy.int64).reshape(-1, 2)
    kept = numpy.where(path[:, :1] >= 0, columns[path[:, 0]] if rows else -1, -1)
    return numpy.insert(kept, place, path[:, 1], axis=1)


def _best(sequences: Sequence[_Sequence], weight: int) -> numpy.ndarray:
    """Return the columns of `sequences`, at least one: each added in turn, then each aligned again to the others.

    That ends when no sequence can be placed at a lower cost beside the others.
    """
    columns = numpy.arange(len(sequences[0].word))[:, None]
    for i in range(1, len(sequences)):
        columns = _add(columns, sequences[:i], sequences[i], i, weight)
    cost, unchanged, i = _total(columns, sequences, weight), 0, 0
    while len(sequences) > 2 and unchanged < len(sequences):  # noqa: PLR2004 - two are aligned at the least cost
        others = numpy.delete(columns, i, axis=1)
        others = others[(others >= 0).any(axis=1)]
        again = _add(others, [*sequences[:i], *sequences[i + 1 :]], sequences[i], i, weight)
        lower = _total(again, sequences, weight)
        unchanged += 1
        if lower < cost:
            columns, cost, unchanged = again, lower, 1
        i = (i + 1) % len(sequences)
    return columns


def align(keys: Sequence[Sequence[str]], spans: Sequence[Sequence[Span | None]]) -> numpy.ndarray:
    """Return a row for each place, with the index of the word of each sequence there or -1.

    `keys` are the words of each sequence and `spans` their times. The places are those at which the costs
    `SUBSTITUTION` and `GAP`, summed over each pair of sequences, are least: exactly so for two sequences, and for more
    such that no one of them could be placed better beside the others. Among places of equal cost the times of the
    words at one place are the nearest. A sequence without words has no part in it.

    The result does not depend on the order of the sequences. Time is the product of the lengths of two sequences, for
    each time that one is aligned to the others, and memory a quarter of a byte for each of these products.
    """
    texts = [tuple(k) for k in keys]
    times = [tuple((-1, -1) if s is None else (s.start_ns, s.end_ns) for s in row) for row in spans]
    order = sorted((i for i, text in enumerate(texts) if text), key=lambda i: (texts[i], times[i]))
    columns = numpy.full((0, len(texts)), -1, dtype=numpy.int64)
    if not order:
        return columns
    number = {word: n for n, word in enumerate(sorted(set(itertools.chain(*texts))))}
    timed = [span for i in order for span in spans[i] if span is not None]
    reach_ns = max(s.end_ns for s in timed) - min(s.start_ns for s in timed) if timed else 0
    weight, step = _scale([len(texts[i]) for i in order], reach_ns)
    sequences = []
    for i in order:
        start, end = numpy.array(times[i], dtype=numpy.int64).T // step
        held = numpy.array([span is not None for span in spans[i]])
        sequences.append(_Sequence(numpy.array([number[w] for w in texts[i]]), start, end, held))
    found = _best(sequences, weight)
    columns = numpy.full((len(found), len(texts)), -1, dtype=numpy.int64)
    columns[:, order] = found
    return columns
