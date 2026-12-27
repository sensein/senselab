"""`text.disfluencies`: filled pauses, repetitions, cut-off words and prolonged words."""

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy
from pydantic import Field
from senselab_core.kernel.declare import InputsAgree, task
from senselab_core.kernel.results import Intervals, Transcript

from senselab.labels.tasks import _table
from senselab.signal.tasks import series
from senselab.text.tasks.conversation.contributions import (
    Contribution,
    Word,
    contributions,
    read,
    spans_of,
    spoken_minutes,
)
from senselab.text.tasks.conversation.lexicon import Lexicon, is_cutoff, token_of
from senselab.text.tasks.conversation.settings import DATA_SOURCES, FILLERS, SETTINGS, LexiconParams, lexicon_notes

WORKER_MODULE = "senselab.text.tasks.conversation.disfluencies"
FILLED = "filled_pause_"
REPETITION, CUTOFF, PROLONGATION = "repetition", "cutoff", "prolongation"
NAN = float("nan")
READS = (*FILLERS, "repetition_exempt")
"""The lists of the lexicon that the task reads."""


class DisfluenciesParams(LexiconParams):
    """Params of `text.disfluencies`: the repeats and prolongations looked for, and the pause beside a filled pause."""

    repetition_max_words: int = Field(
        default=SETTINGS["repetition_max_words"],
        ge=0,
        description="The longest immediate repeat looked for, in words; 0 finds none.",
    )
    prolongation_z: float = Field(
        default=SETTINGS["prolongation_z"],
        gt=0,
        allow_inf_nan=False,
        description=(
            "A word is prolonged when its duration per letter is over this many standard deviations above the mean "
            "of its speaker."
        ),
    )
    prolongation_min_words: int = Field(
        default=SETTINGS["prolongation_min_words"],
        ge=2,
        description="The fewest words of a speaker prolongations are looked for in.",
    )
    silent_pause_s: float = Field(
        default=SETTINGS["silent_pause_s"],
        ge=0,
        allow_inf_nan=False,
        description="A silence of at least this many seconds beside a filled pause is a pause, in `by_speaker`.",
    )


@task(
    name="text.disfluencies",
    version="1",
    kind="transform",
    constraints=(InputsAgree(ports=("transcript", "speakers"), property="clock_id"),),
    data_sources=DATA_SOURCES,
    input_forms={"transcript": "senselab.text.tasks.conversation.forms:hesitant"},
)
class Disfluencies:
    """Find the disfluencies in what each speaker said, over the times of their words.

    A segment of `transcript` is what one speaker said in one turn, and `speakers` says who: `text.turns` writes both.
    Backchannels are left out. `disfluencies` has one row per event, in start order, labeled `filled_pause_uh`,
    `filled_pause_um`, `filled_pause_other`, `repetition` (words said again at once, filled pauses between them
    skipped), `cutoff` (a word that breaks off) or `prolongation`. Its `turn` is the segment, `word` the place of its
    first word there and `words` how many it spans; a filled pause has the silence `pause_before_s` and
    `pause_after_s` it, NaN at the turn's edge, and `speaker_follows`, 1 when another speaker is heard after it; a
    prolongation has its `zscore`. `by_speaker` has the counts, their rates per 100 words and per minute spoken, and
    the filled pauses by place in the turn and by what follows.

    Limits: the whole transcript is held in memory, so memory use grows with its length. The packaged word lists, of
    filled pauses above all, are for English. A transcript that names no language is read as English, which the run
    says; one in another language is refused until the param `lexicon` gives the lists.
    """

    inputs = {"transcript": Transcript, "speakers": Intervals}
    outputs = {"disfluencies": Intervals, "by_speaker": Intervals}
    Params = DisfluenciesParams


@series.host_backend("text.disfluencies", WORKER_MODULE, requirements=("numpy",), data_sources=DATA_SOURCES)
class Numpy:
    """One pass over each turn's words, then the word lengths of each speaker."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state."""
    series.check_init("numpy", init)


class Event(NamedTuple):
    """A disfluency: `words` of a turn, from place `word` there, and what is measured of its kind."""

    kind: str
    turn: int
    word: int
    words: Sequence[Word]
    pause_before_s: float = NAN
    pause_after_s: float = NAN
    speaker_follows: float = NAN
    zscore: float = NAN


class _Token(NamedTuple):
    at: int
    word: Word
    token: str
    filler: str | None


def _tokens(said: Contribution, lexicon: Lexicon) -> list[_Token]:
    tokens = [token_of(w.text) for w in said.words]
    return [_Token(i, w, t, lexicon.filler_kind(t)) for i, (w, t) in enumerate(zip(said.words, tokens, strict=True))]


def _marks(said: Contribution, tokens: Sequence[_Token], others_until_ns: int) -> list[Event]:
    """Return the filled pauses and cut-off words of a turn; the other speakers are heard until `others_until_ns`."""
    events, words = [], said.words
    for i, word, token, filler in tokens:
        if filler is not None:
            events.append(
                Event(
                    FILLED + filler,
                    said.index,
                    i,
                    [word],
                    pause_before_s=_table.seconds(word.start_ns - words[i - 1].end_ns) if i else NAN,
                    pause_after_s=_table.seconds(words[i + 1].start_ns - word.end_ns) if i + 1 < len(words) else NAN,
                    speaker_follows=float(others_until_ns > word.end_ns),
                )
            )
        elif is_cutoff(token):
            events.append(Event(CUTOFF, said.index, i, [word]))
    return events


def _repetitions(said: Contribution, tokens: Sequence[_Token], longest: int, exempt: frozenset[str]) -> list[Event]:
    """Return the runs of up to `longest` words said twice in a row, the longest first, but those all `exempt`."""
    spoken = [t for t in tokens if t.filler is None and t.token]
    events, i = [], 0
    while i < len(spoken):
        size = min(longest, (len(spoken) - i) // 2)
        while size and not (
            all(a.token == b.token for a, b in zip(spoken[i : i + size], spoken[i + size : i + 2 * size], strict=True))
            and any(t.token not in exempt for t in spoken[i : i + size])
        ):
            size -= 1
        if size:
            events.append(Event(REPETITION, said.index, spoken[i].at, [t.word for t in spoken[i : i + 2 * size]]))
        i += size or 1
    return events


def _prolongations(turns: Sequence[tuple[Contribution, list[_Token]]], z: float, fewest: int) -> list[Event]:
    """Return the words of one speaker whose duration per letter is over `z` standard deviations above the mean."""
    measured = [
        (said.index, t, (t.word.end_ns - t.word.start_ns) / letters)
        for said, tokens in turns
        for t in tokens
        if t.filler is None and t.word.end_ns > t.word.start_ns and (letters := sum(c.isalpha() for c in t.token))
    ]
    lengths = numpy.array([length for *_, length in measured])
    if len(lengths) < fewest or lengths.std() == 0:
        return []
    scores = (lengths - lengths.mean()) / lengths.std()
    return [
        Event(PROLONGATION, turn, t.at, [t.word], zscore=float(score))
        for (turn, t, _), score in zip(measured, scores, strict=True)
        if score > z
    ]


def _heard_until(turns: Sequence[Contribution]) -> dict[Any, int]:
    """Return, for each speaker, when the last word of the other speakers' `turns` ends."""
    last: dict[Any, int] = {}
    for said in turns:
        last[said.speaker] = max(last.get(said.speaker, 0), *(w.end_ns for w in said.words))
    latest = sorted(last.items(), key=lambda item: item[1], reverse=True)[:2]
    return {speaker: next((end for other, end in latest if other != speaker), 0) for speaker in last}


def disfluencies(said: Sequence[Contribution], params: DisfluenciesParams) -> list[Event]:
    """Return the disfluencies of what was `said`, by start, kind and place."""
    lexicon = Lexicon(params.lexicon)
    exempt = lexicon.words("repetition_exempt")
    turns = [c for c in said if not c.backchannel]
    others = _heard_until(turns)
    events: list[Event] = []
    by_speaker: dict[Any, list[tuple[Contribution, list[_Token]]]] = {}
    for turn in turns:
        tokens = _tokens(turn, lexicon)
        by_speaker.setdefault(turn.speaker, []).append((turn, tokens))
        events += _marks(turn, tokens, others[turn.speaker])
        events += _repetitions(turn, tokens, params.repetition_max_words, exempt)
    for own in by_speaker.values():
        events += _prolongations(own, params.prolongation_z, params.prolongation_min_words)
    return sorted(events, key=lambda e: (min(w.start_ns for w in e.words), e.kind, e.turn, e.word))


def _by_speaker(events: Intervals, said: Sequence[Contribution], turns: Intervals, pause_s: float) -> Intervals:
    """Return each speaker's disfluencies: counts, rates, and the length, place and surroundings of filled pauses."""
    held = ~_table.flagged(turns, _table.BACKCHANNEL)
    sizes = {c.index: len(c.words) for c in said}
    spoken_by = {c.index: c.speaker for c in said}
    of_turn = _table.column(events, "turn").astype(int).tolist()
    speaker = numpy.array([spoken_by[t] for t in of_turn], dtype=turns.label.dtype)
    size = numpy.array([sizes[t] for t in of_turn], dtype=float)
    place = _table.column(events, "word")
    words, minutes = numpy.array([len(c.words) for c in said]), spoken_minutes(turns)
    before, after = _table.column(events, "pause_before_s"), _table.column(events, "pause_after_s")
    length = _table.seconds(events.end_ns - events.start_ns)
    kind = events.label
    filled = numpy.char.startswith(kind.astype(str), FILLED)
    alone = size == 1
    kinds = {
        "filled_pauses": filled,
        "repetitions": kind == REPETITION,
        "cutoffs": kind == CUTOFF,
        "prolongations": kind == PROLONGATION,
        "disfluencies": numpy.ones(len(kind), dtype=bool),
    }
    places = {
        "filled_pauses_uh": kind == f"{FILLED}uh",
        "filled_pauses_um": kind == f"{FILLED}um",
        "filled_pauses_alone": filled & alone,
        "filled_pauses_first": filled & ~alone & (place == 0),
        "filled_pauses_last": filled & ~alone & (place == size - 1),
        "filled_pauses_within": filled & (place > 0) & (place < size - 1),
        "filled_pauses_before_pause": filled & (after >= pause_s),
        "filled_pauses_after_pause": filled & (before >= pause_s),
        "filled_pauses_before_speaker": filled & numpy.isnan(after) & _table.flagged(events, "speaker_follows"),
    }

    def counted(mask: numpy.ndarray) -> Any:  # noqa: ANN401 - a function of the speaker
        return lambda s: numpy.sum(mask & (speaker == s))

    def rate(mask: numpy.ndarray, per: numpy.ndarray, scale: float) -> Any:  # noqa: ANN401 - as above
        return lambda s: scale * _table.ratio(numpy.sum(mask & (speaker == s)), per[held & (turns.label == s)].sum())

    def measured(values: numpy.ndarray, statistic: Any) -> Any:  # noqa: ANN401 - as above
        return lambda s: statistic(values[filled & (speaker == s) & ~numpy.isnan(values)])

    columns: dict[str, tuple[str, Any]] = {}
    for name, mask in kinds.items():
        columns[name] = ("count", counted(mask))
        columns[f"{name}_per_100_words"] = ("1", rate(mask, words, 100.0))
        columns[f"{name}_per_min"] = ("1/min", rate(mask, minutes, 1.0))
    columns |= {name: ("count", counted(mask)) for name, mask in places.items()}
    columns |= {
        "filled_pause_mean_s": ("s", measured(length, _table.mean)),
        "filled_pause_median_s": ("s", measured(length, _table.median)),
        "pause_before_mean_s": ("s", measured(before, _table.mean)),
        "pause_after_mean_s": ("s", measured(after, _table.mean)),
    }
    return _table.per_speaker(_table.speakers_of(turns.label), columns, turns)


def _work(inputs: Mapping[str, Any], params: DisfluenciesParams) -> dict[str, Any]:
    said, turns = contributions(*read(inputs))
    events = disfluencies(said, params)
    rows = _table.table(
        *spans_of([e.words for e in events]),
        numpy.array([e.kind for e in events], dtype=str),
        {
            "turn": ("index", [e.turn for e in events]),
            "word": ("index", [e.word for e in events]),
            "words": ("count", [len(e.words) for e in events]),
            "pause_before_s": ("s", [e.pause_before_s for e in events]),
            "pause_after_s": ("s", [e.pause_after_s for e in events]),
            "speaker_follows": ("1", [e.speaker_follows for e in events]),
            "zscore": ("1", [e.zscore for e in events]),
        },
        turns,
    )
    return {"disfluencies": rows, "by_speaker": _by_speaker(rows, said, turns, params.silent_pause_s)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"disfluencies", "by_speaker"}}` of wire forms per item, or its error."""
    return series.run_items(items, params, DisfluenciesParams, _work, lexicon_notes("text.disfluencies", *READS))
