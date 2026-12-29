"""`metrics.expected_words`: what was said of each word of an expected text, and when.

The backend `numpy` and its worker (`load`, `handle`) are this module.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Transcript
from senselab_core.kernel.signals import Text
from senselab_core.kernel.time import Span
from senselab_core.kernel.word_comparison import Status, WordComparison

from senselab.signal.tasks import series
from senselab.words import pieces, written

WORKER_MODULE = "senselab.metrics.tasks.expected_words"


@task(name="metrics.expected_words", version="1", kind="transform")
class ExpectedWords:
    """Compare a `said` transcript with an `expected` text, word by word.

    `words` has a row for each expected word: said `as_expected`, `replaced` by another, or `left_out`. A said word that
    stands for none has a row too, `added`. The rows are those with the fewest edits, that is words replaced, left out,
    or added, and of these those with the most words `as_expected`. `span` is the time of the said word, None where the
    transcript gives none.

    Only the words are compared: their times decide nothing, and are passed on.

    Words are compared without case and punctuation. Fillers, repeated words and what stands in brackets count. In
    scripts written without spaces, such as Chinese, Japanese and Thai, each letter is a word. When a word of the
    transcript is several here, such as `ice-cream`, each has the time of the whole.

    With no word said every expected word is `left_out`, and with an empty expected text every said word is `added`.

    Where several alignments are equally good, the one shown is found from the end of both texts: at each step a said
    word is `added` if it can be, else an expected word is `left_out` if it can be, else the two stand together.
    """

    inputs = {"said": Transcript, "expected": Text}
    outputs = {"words": WordComparison}


@series.host_backend("metrics.expected_words", WORKER_MODULE, requirements=("numpy",))
class Numpy:
    """A word alignment, in numpy."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


_PAIR, _ADDED, _LEFT_OUT = 0, 1, 2


def _moves(expected: Sequence[str], said: Sequence[str]) -> numpy.ndarray:
    """Return the last row of the best alignment of each prefix of `expected` with each prefix of `said`.

    It is `_ADDED` where that is one of the best, else `_LEFT_OUT` where that is, else `_PAIR`: one byte each.
    """
    edit = min(len(expected), len(said)) + 1  # invariant: one edit outweighs every word as expected
    number = {word: n for n, word in enumerate(dict.fromkeys([*expected, *said]))}
    heard = numpy.array([number[word] for word in said], dtype=numpy.int64)
    ramp = numpy.arange(len(said) + 1, dtype=numpy.int64) * edit
    moves = numpy.full((len(expected) + 1, len(said) + 1), _PAIR, dtype=numpy.uint8)
    moves[0] = _ADDED
    cost = ramp
    for i, word in enumerate(expected, 1):
        left_out = cost + edit
        best = left_out.copy()
        numpy.minimum(best[1:], cost[:-1] + numpy.where(heard == number[word], -1, edit), out=best[1:])
        cost = numpy.minimum.accumulate(best - ramp) + ramp
        moves[i, cost == left_out] = _LEFT_OUT
        moves[i, 1:][cost[1:] == cost[:-1] + edit] = _ADDED
    return moves


def _align(expected: Sequence[str], said: Sequence[str]) -> list[tuple[int | None, int | None]]:
    """Return the places in `expected` and `said` of the words of each row, None for the word a row lacks."""
    moves = _moves(expected, said)
    rows: list[tuple[int | None, int | None]] = []
    i, j = len(expected), len(said)
    while i or j:
        move = moves[i, j]
        i, j = i - (move != _ADDED), j - (move != _LEFT_OUT)
        rows.append((None if move == _ADDED else i, None if move == _LEFT_OUT else j))
    return rows[::-1]


def compare(said: Transcript, expected: Text) -> WordComparison:
    """Return the words of `expected` beside those of `said`."""
    wanted = pieces(expected.content)
    heard = [(piece, word.span) for word in written(said) for piece in pieces(word.text)]
    rows: list[tuple[Status, str | None, str | None, Span | None]] = []
    for i, j in _align([piece.key for piece in wanted], [piece.key for piece, _ in heard]):
        want = None if i is None else wanted[i]
        word, span = (None, None) if j is None else heard[j]
        if want is None or word is None:
            status: Status = "added" if want is None else "left_out"
        else:
            status = "as_expected" if want.key == word.key else "replaced"
        rows.append((status, want.text if want else None, word.text if word else None, span))
    return WordComparison(
        status=tuple(row[0] for row in rows),
        expected=tuple(row[1] for row in rows),
        said=tuple(row[2] for row in rows),
        span=tuple(row[3] for row in rows),
    )


def _work(inputs: Mapping[str, Any], params: TaskParams) -> dict[str, Any]:
    return {"words": compare(series.series_of(inputs["said"]), series.series_of(inputs["expected"]))}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"words": <word-comparison@1.0 wire form>}}` per item, or its error."""
    return series.run_items(items, params, TaskParams, _work)
