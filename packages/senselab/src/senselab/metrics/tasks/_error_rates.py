"""The text preparation and word alignment shared by the error-rate metrics.

`metrics.wer`, `metrics.mer`, `metrics.wil` and `metrics.wip` take each transcript's segment texts joined by a
space, normalise them by the leaderboard's English normaliser or leave them as written, split on whitespace, and
align the words by edit distance in which a run of words that concatenates to one word of the other side costs
nothing. `metrics.cer` takes the characters of the same words. With `open_asr` a reference in another language is
refused.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable, Literal

from pydantic import Field
from senselab_core.kernel.declare import TaskParams
from senselab_core.kernel.results import Transcript
from senselab_worker.faults import ContentFault

from senselab.languages import ENGLISH, english_only, language_of
from senselab.metrics.open_asr.normalizer import EnglishTextNormalizer

_NORMALISER: Callable[[str], str] = EnglishTextNormalizer()  # type: ignore[no-untyped-call]


class ErrorRateParams(TaskParams):
    """Params of an error-rate task.

    With `open_asr` a reference in another language is refused. One that names no language is read as English, which
    the run says unless the hypothesis is in English.
    """

    normalise: Literal["open_asr", "none"] = Field(
        default="open_asr",
        description="How both texts are made alike first: `open_asr` (the leaderboard's English normalizer) or `none`.",
    )


def words_of(transcript: Transcript, normalise: str) -> list[str]:
    """Return the words of the segment texts joined by a space, normalised unless `normalise` is `none`."""
    text = " ".join(segment.text for segment in transcript.segments)
    return (_NORMALISER(text) if normalise == "open_asr" else text).split()


def words_scored(inputs: Mapping[str, Any], normalise: str) -> tuple[list[str], list[str]]:
    """Return the words (`words_of`) of `inputs["reference"]` and of `inputs["hypothesis"]`.

    Raises:
        ContentFault: if the reference has no words.
    """
    ref, hyp = (words_of(inputs[port], normalise) for port in ("reference", "hypothesis"))
    if not ref:
        raise ContentFault("the reference has no words to score against")
    return ref, hyp


@dataclass(frozen=True)
class Alignment:
    """The counts of one alignment of a reference word list with a hypothesis word list.

    `correct_ref` and `correct_hyp` count the words on each side that stand in a match or in a compound merge,
    so a merge of two reference words into one hypothesis word counts two and one. A substituted word counts on
    neither side.
    """

    correct_ref: int
    correct_hyp: int
    substitutions: int
    deletions: int
    insertions: int

    @property
    def errors(self) -> int:
        """Return the substitutions, deletions and insertions of the alignment."""
        return self.substitutions + self.deletions + self.insertions


def _merges(words: list[str], at: int, target: str) -> list[int]:
    """Return the lengths `n >= 2` for which `words[at:at + n]` concatenates to `target`."""
    joined, found = words[at], []
    for n in range(2, len(words) - at + 1):
        joined += words[at + n - 1]
        if len(joined) > len(target):
            break
        if joined == target:
            found.append(n)
    return found


def cost_table(ref: list[str], hyp: list[str]) -> tuple[list[list[int]], dict[tuple[int, int], tuple[int, int]]]:
    """Return the fewest errors aligning each prefix of `ref` with each of `hyp`, and the compound merges (free).

    A merge is held by the prefix lengths `(i, j)` it ends at, as its number of reference and of hypothesis words.
    """
    big = len(ref) + len(hyp) + 1
    cost = [[big] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    merges: dict[tuple[int, int], tuple[int, int]] = {}
    cost[0][0] = 0
    for i in range(len(ref) + 1):
        for j in range(len(hyp) + 1):
            here = cost[i][j]
            if i < len(ref):
                cost[i + 1][j] = min(cost[i + 1][j], here + 1)
            if j < len(hyp):
                cost[i][j + 1] = min(cost[i][j + 1], here + 1)
            if i < len(ref) and j < len(hyp):
                cost[i + 1][j + 1] = min(cost[i + 1][j + 1], here + (ref[i] != hyp[j]))
                for n, m in [(n, 1) for n in _merges(ref, i, hyp[j])] + [(1, n) for n in _merges(hyp, j, ref[i])]:
                    cost[i + n][j + m] = min(cost[i + n][j + m], here)
                    merges[i + n, j + m] = n, m
    return cost, merges


def _step(cost: list[list[int]], i: int, j: int, same: bool) -> str:
    """Return the last step of the alignment of the first `i` and `j` words, of those that cost least.

    A deletion is taken first, then an insertion where the hypothesis without its last word costs less against all `i`
    words than against one fewer, then a pair: the order of `rapidfuzz`, which `jiwer` uses.
    """
    here, left, up, pair = cost[i][j], cost[i][j - 1], cost[i - 1][j], cost[i - 1][j - 1]
    if here == up + 1:
        return "deletion"
    paired = here == pair + (not same)
    if here == left + 1 and (left < pair or not paired):
        return "insertion"
    return "pair"


def align(ref: list[str], hyp: list[str]) -> Alignment:
    """Return the counts of the cheapest alignment of `ref` with `hyp`, compound merges free.

    Of the alignments that cost the same, it is the one `jiwer` counts, unless the texts hold a compound merge: equal
    words at both ends are paired first, and the rest is read from its end (`_step`).
    """
    cost, merges = cost_table(ref, hyp)
    i, j = len(ref), len(hyp)
    first = 0
    while not merges and first < min(i, j) and ref[first] == hyp[first]:
        first += 1
    correct_ref = correct_hyp = first
    substitutions = deletions = insertions = 0
    at_end = True
    while i > first and j > first:
        same = ref[i - 1] == hyp[j - 1]
        n, m = merges.get((i, j), (0, 0))
        at_end = at_end and same and cost[i][j] == cost[i - 1][j - 1]
        if n and cost[i][j] == cost[i - n][j - m]:
            correct_ref, correct_hyp, i, j = correct_ref + n, correct_hyp + m, i - n, j - m
            continue
        step = "pair" if at_end else _step(cost, i, j, same)
        if step == "pair":
            correct_ref, correct_hyp, substitutions = correct_ref + same, correct_hyp + same, substitutions + (not same)
        deletions += step == "deletion"
        insertions += step == "insertion"
        i, j = i - (step != "insertion"), j - (step != "deletion")
    return Alignment(correct_ref, correct_hyp, substitutions, deletions + i - first, insertions + j - first)


def information_preserved(ref: list[str], hyp: list[str]) -> float:
    """Return the share of `ref` that is correct times the share of `hyp` that is, 0 for an empty `hyp`."""
    found = align(ref, hyp)
    return (found.correct_ref / len(ref)) * (found.correct_hyp / len(hyp)) if hyp else 0.0


def notes_for(inputs: Mapping[str, Any], normalise: str, task: str) -> list[dict[str, Any]]:
    """Return the notes on the normalizer: the reference says which language is scored, the hypothesis may be wrong."""
    if normalise == "none":
        return []
    said, heard = (language_of(inputs[port]) for port in ("reference", "hypothesis"))
    known = said or (heard if heard == ENGLISH else None)
    return english_only(task, known, "the normalizer `open_asr`", 'use `normalise="none"`')
