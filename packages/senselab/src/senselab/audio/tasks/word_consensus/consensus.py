"""`audio.word_consensus`: the transcripts of several recognizers as one, and how far they agree on each word.

The backend `numpy` and its worker (`load`, `handle`) are this module; `alignment.align` matches the words.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import InputsAgree, TaskParams, task
from senselab_core.kernel.languages import UNDETERMINED
from senselab_core.kernel.results import Transcript, TranscriptNode
from senselab_core.kernel.time import Span, clocks_in
from senselab_core.kernel.word_agreement import WordAgreement
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

from senselab.absences import absence_of_all
from senselab.audio.tasks.word_consensus.alignment import align
from senselab.signal.tasks import series
from senselab.words import joined, pieces, written

WORKER_MODULE = "senselab.audio.tasks.word_consensus.consensus"


class WordConsensusParams(TaskParams):
    """Params of `audio.word_consensus`: how long a word is that a recognizer gave as one instant."""

    point_width_s: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
        description="Seconds a word lasts, centered, where a recognizer gave its start and end as one instant. With 0 "
        "it stays an instant. It changes the times and spreads of the result, but not `span` of the agreement.",
        examples=[0.2],
    )


@task(
    name="audio.word_consensus",
    version="1",
    kind="transform",
    constraints=(InputsAgree(ports=("transcripts", "transcripts"), property="clock_id"),),
    absent={"transcripts": "accept"},
    input_forms={"transcripts": "senselab.signal.tasks.forms:last_absent"},
    by_position=("transcripts",),
)
class WordConsensus:
    """Make one transcript of several recognizers' `transcripts` of one recording, and say how far they agree.

    The transcripts are aligned as sequences of words, and times only decide between alignments that are equally good.
    `transcript` has every word that any recognizer read, in one segment. Where they read different words at one place
    it has the one that most read, written as most wrote it, and of equally many that of the transcript listed first.
    `agreement` has a row for each word of `transcript`: which share of the recognizers read it, how many timed it and
    how far these times lie apart. It also has what each recognizer read there, and when. No word is left out for a low
    agreement: choose the words, or a recognizer whose times to use, from `agreement`.

    A word starts at the median of the recognizers' starts and ends at the median of their ends. Where these run against
    the order of the words, neighbors share one median, and `moved_s` of `agreement` says how far each was moved. A word
    nobody timed has no time.

    Words are compared without case and punctuation. Fillers, repeated words and what stands in brackets count. In
    scripts written without spaces, such as Chinese, Japanese and Thai, each letter is a word. When a recognizer's word
    is several here, such as `ice-cream`, each has the time of the whole.

    A transcript without words counts as a recognizer that heard nothing. An `Absent` one is named in `absent_source`
    and does not count; with every one absent, or one whose cause is the environment's, both outputs are that absence.

    `language` is the one the transcripts name, and `und` when they name several. Time grows with the product of the
    lengths of the transcripts, and memory with a quarter of a byte for each such product.
    """

    inputs = {"transcripts": list[Transcript]}
    outputs = {"transcript": Transcript, "agreement": WordAgreement}
    Params = WordConsensusParams


@series.host_backend("audio.word_consensus", WORKER_MODULE, requirements=("numpy",))
class Numpy:
    """Word alignment over every pair of transcripts, in numpy, in integers."""


@dataclass(frozen=True)
class _Reading:
    """A word a recognizer read: its key and text, whether its next follows unspaced, its time and confidence."""

    key: str
    text: str
    glued: bool
    span: Span | None
    confidence: float | None


def _readings(transcript: Transcript) -> list[_Reading]:
    readings = []
    for word in written(transcript):
        found = pieces(word.text)
        for i, piece in enumerate(found, 1):
            glued = piece.glued or (i == len(found) and word.glued)
            readings.append(_Reading(piece.key, piece.text, glued, word.span, word.confidence))
    return readings


def _most(values: Sequence[str]) -> str:
    """Return the most common of `values`, and of equally common ones the first."""
    return Counter(values).most_common(1)[0][0]


def _placed(span: Span, width_ns: int, extent: Span) -> tuple[int, int]:
    """Return the start and end of `span`; one that is an instant is `width_ns` wide, moved to lie inside `extent`."""
    if span.end_ns > span.start_ns or not width_ns:
        return span.start_ns, span.end_ns
    width = min(width_ns, extent.end_ns - extent.start_ns)
    start = min(max(span.start_ns - width // 2, extent.start_ns), extent.end_ns - width)
    return start, start + width


def _median(times: Sequence[int]) -> int:
    middle = sorted(times)[(len(times) - 1) // 2 : len(times) // 2 + 1]
    return sum(middle) // len(middle)


def in_order(times: Sequence[Sequence[int]]) -> list[int]:
    """Return the median of each of `times`, neighbors that decrease sharing the median of all their times."""
    blocks: list[tuple[list[int], int, int]] = []
    for held in times:
        blocks.append((sorted(held), _median(held), 1))
        while len(blocks) > 1 and blocks[-2][1] > blocks[-1][1]:
            (late, _, n), (early, _, m) = blocks.pop(), blocks.pop()
            together = sorted(early + late)
            blocks.append((together, _median(together), m + n))
    return [median for _, median, count in blocks for _ in range(count)]


def _extent(transcripts: Sequence[Transcript]) -> Span | None:
    extents = [t.extent for t in transcripts if t.extent is not None]
    if not extents:
        return None
    start, end = min(e.start_ns for e in extents), max(e.end_ns for e in extents)
    return Span(start_ns=start, end_ns=end, clock_id=extents[0].clock_id)


def _language(transcripts: Sequence[Transcript]) -> str | None:
    named = {t.language for t in transcripts} - {None}
    return named.pop() if len(named) == 1 else UNDETERMINED if named else None


def _spread_s(times: Sequence[int]) -> float:
    return (max(times) - min(times)) / NS_PER_S if len(times) > 1 else numpy.nan


def _moved_s(times: Sequence[tuple[int, int]], span: Span | None) -> float:
    """Return how far the start or end of `span`, whichever is farther, lies from the median of `times`."""
    if span is None:
        return numpy.nan
    starts, ends = zip(*times, strict=True)
    return max(abs(span.start_ns - _median(starts)), abs(span.end_ns - _median(ends))) / NS_PER_S


def _segments(texts: Sequence[str], glued: Sequence[bool], spans: Sequence[Span | None]) -> tuple[TranscriptNode, ...]:
    """Return the words as one segment over those with a time, none for no words."""
    if not texts:
        return ()
    timed = [s for s in spans if s is not None]
    whole = timed[0].model_copy(update={"end_ns": timed[-1].end_ns}) if timed else None
    children = tuple(TranscriptNode(text=t, span=s) for t, s in zip(texts, spans, strict=True))
    return (TranscriptNode(text=joined(texts, glued), span=whole, children=children),)


def consensus(
    transcripts: Sequence[Transcript | Absent], params: WordConsensusParams
) -> tuple[Transcript, WordAgreement]:
    """Return the one transcript of `transcripts`, of which one or more is present, and the agreement on its words.

    Raises:
        ContentFault: the transcripts are on more than one clock.
    """
    present = [t for t in transcripts if isinstance(t, Transcript)]
    if len(clocks := sorted(clocks_in(present))) > 1:
        raise ContentFault(f"the transcripts are on more than one clock, {clocks}: compare those of one recording")
    extent = _extent(present)
    width_ns = series.seconds_ns(params.point_width_s)
    read = [_readings(t) if isinstance(t, Transcript) else [] for t in transcripts]
    columns = align([[r.key for r in own] for own in read], [[r.span for r in own] for own in read]).tolist()

    texts: list[str] = []
    rows: list[tuple[int, int, _Reading, bool]] = []
    times: list[list[tuple[int, int]]] = []
    for word, column in enumerate(columns):
        here = [(who, read[who][i]) for who, i in enumerate(column) if i >= 0]
        key = _most([r.key for _, r in here])
        texts.append(_most([r.text for _, r in here if r.key == key]))
        rows += [(word, who, r, r.key == key) for who, r in here]
        times.append([_placed(r.span, width_ns, extent) for _, r in here if r.span is not None and extent is not None])
    spans: list[Span | None] = [None] * len(columns)
    timed = [word for word, held in enumerate(times) if held]
    starts, ends = (in_order([[t[side] for t in times[word]] for word in timed]) for side in (0, 1))
    for word, start, end in zip(timed, starts, ends, strict=True):
        assert extent is not None
        spans[word] = Span(start_ns=start, end_ns=max(start, end), clock_id=extent.clock_id)

    glued = [_glued(read, columns[i : i + 2], texts[i : i + 2]) for i in range(len(columns))]
    steps = [t.time_step_ns for t in present if t.time_step_ns is not None]
    transcript = Transcript(
        segments=_segments(texts, glued, spans),
        extent=extent,
        time_step_ns=max(steps, default=None),
        language=_language(present),
    )
    return transcript, _agreement(transcripts, rows, times, spans)


def _glued(read: Sequence[Sequence[_Reading]], columns: Sequence[Sequence[int]], texts: Sequence[str]) -> bool:
    """Return whether a recognizer read the two words `texts`, of two `columns`, one after the other without a space."""
    if len(columns) < 2:  # noqa: PLR2004 - the last word has no next
        return False
    return any(
        i >= 0 and j == i + 1 and own[i].glued and [own[i].text, own[j].text] == texts
        for own, i, j in zip(read, *columns, strict=True)
    )


def _agreement(
    transcripts: Sequence[Transcript | Absent],
    rows: Sequence[tuple[int, int, _Reading, bool]],
    times: Sequence[Sequence[tuple[int, int]]],
    spans: Sequence[Span | None],
) -> WordAgreement:
    absent = [(i, t.cause) for i, t in enumerate(transcripts) if isinstance(t, Absent)]
    word, recognizer = (numpy.array([row[k] for row in rows], dtype=numpy.int64) for k in (0, 1))
    agrees = numpy.array([row[3] for row in rows], dtype=bool)
    readings = [row[2] for row in rows]
    agreeing, read_by = (numpy.bincount(w, minlength=len(times)) for w in (word[agrees], word))
    return WordAgreement(
        transcripts=len(transcripts),
        absent_source=numpy.array([i for i, _ in absent], dtype=numpy.int64),
        absent_cause=tuple(cause for _, cause in absent),
        agreement=agreeing / (len(transcripts) - len(absent)),
        read_by=read_by,
        timed_by=numpy.array([len(held) for held in times], dtype=numpy.int64),
        start_spread_s=numpy.array([_spread_s([start for start, _ in held]) for held in times]),
        end_spread_s=numpy.array([_spread_s([end for _, end in held]) for held in times]),
        moved_s=numpy.array([_moved_s(held, span) for held, span in zip(times, spans, strict=True)]),
        word=word,
        recognizer=recognizer,
        text=tuple(r.text for r in readings),
        agrees=agrees,
        confidence=numpy.array([numpy.nan if r.confidence is None else r.confidence for r in readings]),
        span=tuple(r.span for r in readings),
    )


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: WordConsensusParams) -> dict[str, Any]:
    transcripts = [series.series_of(t) for t in inputs["transcripts"]]
    if not transcripts:
        raise ContentFault("audio.word_consensus takes at least one transcript, got none")
    if (absent := absence_of_all(transcripts)) is not None:
        return {"transcript": absent, "agreement": absent}
    transcript, agreement = consensus(transcripts, params)
    return {"transcript": transcript, "agreement": agreement}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"transcript": ..., "agreement": ...}}` of wire forms per item, or its error."""
    return series.run_items(items, params, WordConsensusParams, _work)
