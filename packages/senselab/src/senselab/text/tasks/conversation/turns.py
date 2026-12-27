"""`text.turns`: the inter-pausal units, backchannels and turns of a transcribed conversation."""

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.declare import InputsAgree, task
from senselab_core.kernel.results import Intervals, Transcript, TranscriptNode
from senselab_core.kernel.time import Span

from senselab.labels.tasks import _table
from senselab.signal.tasks import series
from senselab.text.tasks.conversation.contributions import Word, read, rows_for, spans_of, words_of
from senselab.text.tasks.conversation.lexicon import Lexicon, made_of, terminal_mark, tokens_of
from senselab.text.tasks.conversation.settings import DATA_SOURCES, SETTINGS, LexiconParams, lexicon_notes

WORKER_MODULE = "senselab.text.tasks.conversation.turns"


class TurnsParams(LexiconParams):
    """Params of `text.turns`: the pause that ends an inter-pausal unit, and what counts as a backchannel."""

    pause_s: float = Field(
        default=SETTINGS["pause_s"],
        gt=0,
        allow_inf_nan=False,
        description="Silence of at least this many seconds between two words of a speaker ends an inter-pausal unit.",
    )
    backchannel_max_s: float = Field(
        default=SETTINGS["backchannel_max_s"],
        ge=0,
        allow_inf_nan=False,
        description="The longest backchannel, in seconds.",
    )
    backchannel_max_words: int = Field(
        default=SETTINGS["backchannel_max_words"], ge=0, description="The longest backchannel, in words; 0 finds none."
    )
    backchannel_window_s: float = Field(
        default=SETTINGS["backchannel_window_s"],
        ge=0,
        allow_inf_nan=False,
        description="After a backchannel another speaker is talking, or starts within this many seconds.",
    )


@task(
    name="text.turns",
    version="1",
    kind="transform",
    constraints=(InputsAgree(ports=("transcript", "speakers"), property="clock_id"),),
    data_sources=DATA_SOURCES,
)
class Turns:
    """Divide a transcript of timed words into the turns and backchannels of its speakers.

    `speakers` says who spoke when: one row per word of the transcript, or longer spans such as a diarization's, of
    which a word takes the one it overlaps most. Words of a speaker less than `pause_s` apart are an inter-pausal unit
    (`units`). A short unit is a `backchannel` when it is made of the lexicon's `backchannel` words or lies wholly
    inside others' speech, does not answer a question, and leaves another speaker talking. A question whose speaker has
    since gone on to another unit is not one it answers. The other units make turns: a turn lasts until another
    speaker's unit outlasts it, and one wholly inside it is an `embedded` turn.

    `transcript` has one segment per turn or backchannel, in start order, and `turns` its row for row speaker: the
    other `text.*` conversation tasks take the two together. `by_speaker` has one row per speaker, over the turns
    and backchannels: counts, rates per minute of the conversation, seconds spoken and their share, and `labelled_s`,
    the seconds `speakers` gives them.

    Limits: the whole transcript is held in memory, so memory use grows with its length. The packaged `backchannel`
    words are for English. A transcript that names no language is read as English, which the run says; one in another
    language is refused until the param `lexicon` gives the list.
    """

    inputs = {"transcript": Transcript, "speakers": Intervals}
    outputs = {"transcript": Transcript, "turns": Intervals, "units": Intervals, "by_speaker": Intervals}
    Params = TurnsParams


@series.host_backend("text.turns", WORKER_MODULE, requirements=("numpy",), data_sources=DATA_SOURCES)
class Numpy:
    """One pass over the words of each speaker, then one over the units."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state."""
    series.check_init("numpy", init)


@dataclass(frozen=True)
class Unit:
    """An inter-pausal unit of `speaker`; `overlapped` when it overlaps another speaker's."""

    speaker: Any
    words: tuple[Word, ...]
    start_ns: int
    end_ns: int
    overlapped: bool = False
    backchannel: bool = False


@dataclass
class _Turn:
    speaker: Any
    start_ns: int
    end_ns: int
    embedded: bool = False
    backchannel: bool = False
    units: list[int] = field(default_factory=list)


def units_of(words: Sequence[Word], speakers: Sequence[Any], pause_ns: int) -> list[Unit]:
    """Return the units of `words`, which are in start order, by start then speaker."""
    open_words: dict[Any, list[Word]] = {}
    reach: dict[Any, int] = {}
    closed: list[tuple[Any, list[Word]]] = []
    for word, speaker in zip(words, speakers, strict=True):
        if speaker in open_words and word.start_ns - reach[speaker] >= pause_ns:
            closed.append((speaker, open_words.pop(speaker)))
        open_words.setdefault(speaker, []).append(word)
        reach[speaker] = word.end_ns if len(open_words[speaker]) == 1 else max(reach[speaker], word.end_ns)
    closed += open_words.items()
    units = [Unit(s, tuple(w), w[0].start_ns, max(x.end_ns for x in w)) for s, w in closed]
    return sorted(units, key=lambda u: (u.start_ns, u.speaker))


class _Others:
    """The units of each speaker, searched for what the others say around a unit."""

    def __init__(self, units: Sequence[Unit]) -> None:
        self.by_speaker: dict[Any, list[Unit]] = {}
        for unit in units:
            self.by_speaker.setdefault(unit.speaker, []).append(unit)
        self.ends = {s: [u.end_ns for u in own] for s, own in self.by_speaker.items()}

    def after(self, unit: Unit, time_ns: int) -> list[Unit]:
        """Return each other speaker's first unit that ends after `time_ns`."""
        found = []
        for speaker, own in self.by_speaker.items():
            at = bisect_right(self.ends[speaker], time_ns)
            if speaker != unit.speaker and at < len(own):
                found.append(own[at])
        return found

    def asked(self, unit: Unit) -> bool:
        """Return whether the others' unit that ended last by the start of `unit` is a question left waiting.

        It is not when its speaker has started another unit since.
        """
        found = []
        for speaker, own in self.by_speaker.items():
            at = bisect_right(self.ends[speaker], unit.start_ns)
            if speaker != unit.speaker and at > 0:
                went_on = at < len(own) and own[at].start_ns < unit.start_ns
                found.append((own[at - 1], went_on))
        if not found:
            return False
        last, went_on = max(found, key=lambda f: (f[0].end_ns, f[0].start_ns))
        return terminal_mark(last.words[-1].text) == "?" and not went_on

    def cover(self, unit: Unit) -> bool:
        """Return whether the others speak throughout `unit`."""
        reach = unit.start_ns
        while reach < unit.end_ns:
            holding = [u.end_ns for u in self.after(unit, reach) if u.start_ns <= reach]
            if not holding:
                return False
            reach = max(holding)
        return True


def marked(units: Sequence[Unit], params: TurnsParams) -> list[Unit]:
    """Return `units` with `overlapped` and `backchannel` set."""
    others, phrases = _Others(units), Lexicon(params.lexicon)["backchannel"]
    longest, window = series.seconds_ns(params.backchannel_max_s), series.seconds_ns(params.backchannel_window_s)

    def is_backchannel(unit: Unit, overlapped: bool) -> bool:
        if unit.end_ns - unit.start_ns > longest or len(unit.words) > params.backchannel_max_words:
            return False
        if not any(u.start_ns <= unit.end_ns + window for u in others.after(unit, unit.end_ns)):
            return False
        lexical = made_of(tokens_of([w.text for w in unit.words]), phrases)
        return (lexical or (overlapped and others.cover(unit))) and not others.asked(unit)

    found = []
    for unit in units:
        overlapped = any(u.start_ns < unit.end_ns for u in others.after(unit, unit.start_ns))
        found.append(replace(unit, overlapped=overlapped, backchannel=is_backchannel(unit, overlapped)))
    return found


def _turns(units: Sequence[Unit]) -> list[_Turn]:
    """Return the turns and backchannels `units` make, by start, a turn before those inside it."""
    turns: list[_Turn] = []
    floor: _Turn | None = None
    for i, unit in enumerate(units):
        alone = _Turn(unit.speaker, unit.start_ns, unit.end_ns, backchannel=unit.backchannel, units=[i])
        if unit.backchannel:
            turns.append(alone)
        elif floor is not None and unit.speaker == floor.speaker:
            floor.units.append(i)
            floor.end_ns = max(floor.end_ns, unit.end_ns)
        elif floor is not None and unit.end_ns <= floor.end_ns:
            alone.embedded = True
            turns.append(alone)
        else:
            floor = alone
            turns.append(alone)
    return sorted(turns, key=lambda t: (t.start_ns, t.embedded, t.backchannel))


def _by_speaker(turns: Intervals, units: Intervals, speakers: Intervals) -> Intervals:
    """Return each speaker's words, speech, turns and backchannels."""
    spoken = _table.seconds(units.end_ns - units.start_ns)
    held = ~_table.flagged(turns, _table.BACKCHANNEL)
    floor = held & ~_table.flagged(turns, _table.EMBEDDED)
    length, words = _table.seconds(turns.end_ns - turns.start_ns), _table.column(turns, "words")
    soft, overlapped = _table.flagged(units, _table.BACKCHANNEL), _table.flagged(units, "overlapped")
    given = _table.seconds(speakers.end_ns - speakers.start_ns)
    minutes = _table.minutes_of(turns)

    def of_turns(values: numpy.ndarray, statistic: Any) -> Any:  # noqa: ANN401 - functions of an array and a speaker
        return lambda s: statistic(values[held & (turns.label == s)])

    def longest(values: numpy.ndarray) -> float:
        return float(values.max()) if len(values) else float("nan")

    return _table.per_speaker(
        _table.speakers_of(turns.label),
        {
            "words": ("count", lambda s: words[turns.label == s].sum()),
            "turn_words": ("count", of_turns(words, numpy.sum)),
            "speech_s": ("s", lambda s: spoken[units.label == s].sum()),
            "speech_share": ("1", lambda s: _table.ratio(spoken[units.label == s].sum(), spoken.sum())),
            "labelled_s": ("s", lambda s: given[speakers.label == s].sum()),
            "turns": ("count", lambda s: numpy.sum(held & (turns.label == s))),
            "floor_turns": ("count", lambda s: numpy.sum(floor & (turns.label == s))),
            "turns_per_min": ("1/min", lambda s: _table.ratio(numpy.sum(held & (turns.label == s)), minutes)),
            "turn_mean_s": ("s", of_turns(length, _table.mean)),
            "turn_median_s": ("s", of_turns(length, _table.median)),
            "turn_sd_s": ("s", of_turns(length, _table.sample_sd)),
            "turn_longest_s": ("s", of_turns(length, longest)),
            "turn_mean_words": ("count", of_turns(words, _table.mean)),
            "turn_median_words": ("count", of_turns(words, _table.median)),
            "turn_sd_words": ("count", of_turns(words, _table.sample_sd)),
            "turn_longest_words": ("count", of_turns(words, longest)),
            "backchannels": ("count", lambda s: numpy.sum(soft & (units.label == s))),
            "backchannels_overlapped": ("count", lambda s: numpy.sum(soft & overlapped & (units.label == s))),
            "backchannels_per_min": ("1/min", lambda s: _table.ratio(numpy.sum(soft & (units.label == s)), minutes)),
        },
        turns,
    )


def _segment(words: Sequence[Word], turn: _Turn, clock_id: str) -> TranscriptNode:
    return TranscriptNode(
        text=" ".join(w.text for w in words),
        span=Span(start_ns=turn.start_ns, end_ns=turn.end_ns, clock_id=clock_id),
        children=tuple(w.node for w in words),
    )


def _work(inputs: Mapping[str, Any], params: TurnsParams) -> dict[str, Any]:
    transcript, speakers = read(inputs)
    words = [w for segment in transcript.segments for w in words_of(segment)]
    starts, ends = (numpy.array(t, dtype=numpy.int64) for t in spans_of([[w] for w in words]))
    said_by = speakers.label[rows_for(starts, ends, speakers)]
    order = numpy.lexsort((ends, starts))
    units = marked(
        units_of([words[i] for i in order], said_by[order].tolist(), series.seconds_ns(params.pause_s)), params
    )
    turns = _turns(units)
    turn_of = {unit: i for i, turn in enumerate(turns) for unit in turn.units}
    said = [
        sorted((w for u in turn.units for w in units[u].words), key=lambda w: (w.start_ns, w.end_ns)) for turn in turns
    ]
    turn_rows = _table.table(
        [t.start_ns for t in turns],
        [t.end_ns for t in turns],
        numpy.array([t.speaker for t in turns], dtype=said_by.dtype),
        {
            "words": ("count", [len(w) for w in said]),
            _table.SPEECH: (
                "s",
                [_table.seconds(sum(units[u].end_ns - units[u].start_ns for u in t.units)) for t in turns],
            ),
            _table.EMBEDDED: ("1", [t.embedded for t in turns]),
            _table.BACKCHANNEL: ("1", [t.backchannel for t in turns]),
        },
        speakers,
    )
    unit_rows = _table.table(
        [u.start_ns for u in units],
        [u.end_ns for u in units],
        numpy.array([u.speaker for u in units], dtype=said_by.dtype),
        {
            "turn": ("index", [turn_of[i] for i in range(len(units))]),
            "words": ("count", [len(u.words) for u in units]),
            _table.BACKCHANNEL: ("1", [u.backchannel for u in units]),
            "overlapped": ("1", [u.overlapped for u in units]),
        },
        speakers,
    )
    return {
        "transcript": Transcript(
            segments=tuple(_segment(w, t, speakers.clock_id) for w, t in zip(said, turns, strict=True)),
            extent=transcript.extent,
            time_step_ns=transcript.time_step_ns,
            language=transcript.language,
        ),
        "turns": turn_rows,
        "units": unit_rows,
        "by_speaker": _by_speaker(turn_rows, unit_rows, speakers),
    }


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"transcript", "turns", "units", "by_speaker"}}` per item, or its error."""
    return series.run_items(items, params, TurnsParams, _work, lexicon_notes("text.turns", "backchannel"))
