"""A transcript read as what its speakers said: timed words, the speaker of each stretch, and its utterances."""

import heapq
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy
from senselab_core.kernel.results import Intervals, Transcript, TranscriptNode
from senselab_worker.faults import ContentFault

from senselab.labels.tasks import _table
from senselab.signal.tasks import series
from senselab.text.tasks.conversation.lexicon import terminal_mark, tokens_of


@dataclass(frozen=True)
class Word:
    """A timed word of a transcript, `node` its leaf."""

    text: str
    start_ns: int
    end_ns: int
    node: TranscriptNode


@dataclass(frozen=True)
class Utterance:
    """Consecutive words of segment `turn` up to a sentence-final mark or the segment's end."""

    turn: int
    speaker: Any
    words: tuple[Word, ...]
    backchannel: bool

    @property
    def tokens(self) -> list[str]:
        """The tokens of the words."""
        return tokens_of([w.text for w in self.words])


@dataclass(frozen=True)
class Contribution:
    """What one speaker said in segment `index` of a transcript: a turn, or a backchannel."""

    index: int
    speaker: Any
    words: tuple[Word, ...]
    backchannel: bool

    def utterances(self) -> list[Utterance]:
        """Return the words split after each sentence-final mark; a backchannel is one utterance."""
        ends = [i + 1 for i, w in enumerate(self.words) if not self.backchannel and terminal_mark(w.text)]
        cuts = sorted({0, *ends, len(self.words)})
        return [
            Utterance(self.index, self.speaker, self.words[a:b], self.backchannel)
            for a, b in zip(cuts, cuts[1:], strict=False)
        ]


def words_of(node: TranscriptNode) -> tuple[Word, ...]:
    """Return the words of `node`: its leaves that hold text.

    Raises:
        ContentFault: a leaf has no time, or holds more than one word.
    """
    found = []
    for leaf in (n for n in node.nodes() if not n.children and n.text.strip()):
        if leaf.span is None:
            raise ContentFault("the transcript has a word with no time; align it first")
        if len(leaf.text.split()) > 1:
            raise ContentFault("the transcript has a stretch that is not divided into words; align it first")
        found.append(Word(leaf.text, leaf.span.start_ns, leaf.span.end_ns, leaf))
    return tuple(found)


def rows_for(starts: numpy.ndarray, ends: numpy.ndarray, speakers: Intervals) -> numpy.ndarray:
    """Return the row of `speakers` that says who spoke in each stretch `[starts[i], ends[i])`.

    When `speakers` has one row per stretch, over the same times in the same order, stretch `i` is row `i`. Else it is
    the row that overlaps the stretch most, or with none the row nearest its midpoint; a tie is the earlier row.

    Raises:
        ContentFault: there are stretches and `speakers` has no row.
    """
    if numpy.array_equal(starts, speakers.start_ns) and numpy.array_equal(ends, speakers.end_ns):
        return numpy.arange(len(starts))
    if not len(speakers.start_ns):
        raise ContentFault("no speaker is given for the transcript's words")
    found = numpy.empty(len(starts), dtype=numpy.int64)
    for i, rows in candidates(starts, ends, speakers):
        found[i] = _best(rows, int(starts[i]), int(ends[i]), speakers)
    return found


def candidates(starts: numpy.ndarray, ends: numpy.ndarray, speakers: Intervals) -> Iterator[tuple[int, list[int]]]:
    """Yield each stretch, in start order, with the rows of `speakers` that touch it and the nearest on each side."""
    begins, stops = speakers.start_ns, speakers.end_ns
    by_begin, by_stop = numpy.argsort(begins, kind="stable"), numpy.lexsort((-numpy.arange(len(stops)), stops))
    after = numpy.searchsorted(begins[by_begin], ends, side="right")
    before = numpy.searchsorted(stops[by_stop], starts, side="left")
    begun = numpy.searchsorted(begins[by_begin], starts, side="right")
    still_open: list[tuple[int, int]] = []
    seen = 0
    for i in numpy.argsort(starts, kind="stable").tolist():
        for row in by_begin[seen : begun[i]].tolist():
            heapq.heappush(still_open, (int(stops[row]), row))
        seen = int(begun[i])
        while still_open and still_open[0][0] < starts[i]:
            heapq.heappop(still_open)
        beside = [*by_stop[max(before[i] - 1, 0) : before[i]].tolist(), *by_begin[begun[i] : after[i] + 1].tolist()]
        yield i, [row for _, row in still_open] + beside


def _best(rows: Sequence[int], start: int, end: int, speakers: Intervals) -> int:
    """Return the row overlapping `[start, end)` most, then nearest its midpoint, then first."""

    def rank(row: int) -> tuple[int, int, int]:
        a, b = int(speakers.start_ns[row]), int(speakers.end_ns[row])
        apart = max(2 * a - (start + end), (start + end) - 2 * b, 0)
        return -max(0, min(end, b) - max(start, a)), apart, row

    return min(rows, key=rank)


def read(inputs: Mapping[str, Any]) -> tuple[Transcript, Intervals]:
    """Return the item's `transcript` and `speakers`, the speakers at the transcript's time step."""
    transcript, speakers = series.series_of(inputs["transcript"]), series.series_of(inputs["speakers"])
    step = transcript.time_step_ns or speakers.time_step_ns
    return transcript, speakers.model_copy(update={"time_step_ns": step})


def contributions(transcript: Transcript, speakers: Intervals) -> tuple[list[Contribution], Intervals]:
    """Return what was said in each segment of `transcript` that has words, and the row of `speakers` of each.

    The rows are those of `rows_for`, over the segments' own times.

    Raises:
        ContentFault: as `words_of` and `rows_for`.
    """
    said = [(i, words) for i, segment in enumerate(transcript.segments) if (words := words_of(segment))]
    starts = numpy.array([min(w.start_ns for w in words) for _, words in said], dtype=numpy.int64)
    ends = numpy.array([max(w.end_ns for w in words) for _, words in said], dtype=numpy.int64)
    rows = rows_for(starts, ends, speakers)
    backchannel = _table.flagged(speakers, _table.BACKCHANNEL)[rows]
    labels = speakers.label[rows]
    of = Intervals(
        start_ns=starts,
        end_ns=ends,
        label=labels,
        clock_id=speakers.clock_id,
        time_step_ns=speakers.time_step_ns,
        value_names=speakers.value_names,
        value_units=speakers.value_units,
        values=None if speakers.values is None else speakers.values[rows],
    )
    return [
        Contribution(index, speaker, words, bool(soft))
        for (index, words), speaker, soft in zip(said, labels.tolist(), backchannel, strict=True)
    ], of


def spoken_minutes(turns: Intervals) -> numpy.ndarray:
    """Return the minutes spoken in each turn: its `speech_s`, or without that column its length."""
    length: numpy.ndarray = _table.seconds(turns.end_ns - turns.start_ns)
    if _table.SPEECH in turns.value_names:
        length = _table.column(turns, _table.SPEECH)
    return length / _table.SECONDS_PER_MINUTE


def spans_of(stretches: Sequence[Sequence[Word]]) -> tuple[list[int], list[int]]:
    """Return the start of the first and the end of the last word of each stretch."""
    return [min(w.start_ns for w in s) for s in stretches], [max(w.end_ns for w in s) for s in stretches]
