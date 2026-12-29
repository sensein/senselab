"""`text.dialogue_acts`: the task, its acts, and what its backends share once each utterance has an act."""

import math
from collections.abc import Callable, Mapping, Sequence
from importlib import resources
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.declare import InputsAgree, task
from senselab_core.kernel.results import Intervals, Transcript
from senselab_core.runtime.config import load_yaml

from senselab.labels.tasks import _table
from senselab.signal.tasks import series
from senselab.text.tasks.conversation.contributions import Utterance, contributions, read, spans_of
from senselab.text.tasks.conversation.lexicon import Lexicon
from senselab.text.tasks.conversation.settings import DATA_SOURCES, SETTINGS, LexiconParams

ACTS_FILE = "text/data/dialogue_acts.yaml"
ACT_SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(ACTS_FILE), "dialogue_acts.yaml")
ACTS: dict[str, str] = ACT_SETTINGS["acts"]
"""What each act is, in the order in which a turn's utterances compete for the turn's act."""
SOURCES = (*DATA_SOURCES, ACTS_FILE)

QUESTIONS = frozenset({"wh_question", "yes_no_question", "declarative_question"})
RESPONSES = frozenset({"backchannel", "agreement"})
_SUBSTANTIVE = QUESTIONS | {"directive", "statement"}
BACKCHANNEL = ("backchannel", float(ACT_SETTINGS["backchannel_confidence"]))
"""The act and confidence of a contribution that is a backchannel."""

MISSING = "content:invalid-reply"
"""The label of an utterance without an act, `<class>:<cause>` of its absence, as `signal.place` writes one."""

Label = tuple[str, float]
"""An act and the confidence in it."""
UNLABELLED: Label = (MISSING, float("nan"))
"""What a backend gives an utterance whose act the model's reply does not hold."""
Labeller = Callable[[Sequence[Utterance], Lexicon], Sequence[Label]]
"""A backend's labels for the utterances of one item, in start order."""


class DialogueActsParams(LexiconParams):
    """Params of `text.dialogue_acts`: when a turn says more than a response."""

    substantive_min_words: int = Field(
        default=SETTINGS["substantive_min_words"],
        ge=0,
        description=(
            "A turn with a question, directive or statement of at least this many content words takes no response "
            "(agreement, backchannel) as its act."
        ),
    )


@task(
    name="text.dialogue_acts",
    version="1",
    kind="transform",
    constraints=(InputsAgree(ports=("transcript", "speakers"), property="clock_id"),),
    data_sources=SOURCES,
    reply_changes={
        "invalid_replies": "replies that were not the answer asked for, whose utterances have no act",
        "cut_off": "those of them that ended at the token limit",
    },
)
class DialogueActs:
    """Label what each utterance of a conversation does: ask, state, direct, agree, thank and so on.

    A segment of `transcript` is what one speaker said in one turn, and `speakers` says who: `text.turns` writes both.
    Its utterances end at sentence-final marks. `acts` has one row per utterance, in start order, labeled with its
    act, with its `turn` (segment) and `confidence`. `turn_acts` has one row per segment, labeled with the act of
    the utterance that says most, a question before a directive before a response before a statement. `turns` is the
    speaker rows with a column `ends_in_question`, which `labels.floor_transfers` reads. `by_speaker` counts the acts
    of each speaker.

    The backend `rules` reads an English lexicon and punctuation; its confidence is the strength of the rule, not a
    probability. The backend `vllm` asks a language model, and runs when `model` names one. No act is taken from a
    reply of the model that is cut off at the token limit or is not the answer asked for, and it is not asked again:
    each utterance asked for is labeled `content:invalid-reply`, its `confidence` NaN, and so is its turn in
    `turn_acts`. `ends_in_question` is NaN when the turn's last utterance is one, and so are all of its speaker's
    counts. The other utterances keep their acts. Invalid and cut-off replies are counted in
    `results.reply_notes`.

    The rules need no GPU and take well under a second a conversation: use them for most work. The model needs a GPU
    of the size its server declares and several seconds a conversation: use it when agreements have to be told from
    backchannels, or questions found that no question mark or opening word shows.

    Limits: both were compared with human tags on 1 594 utterances of 100 telephone conversations in American English
    (Switchboard Dialog Act Corpus). `rules` gives the human's act to 1 411 (88.5%), `vllm` to 1 446 (90.7%), and
    `statement` for every utterance to 968 (60.7%). Of 111 agreements `rules` finds 18, taking most for backchannels,
    and `vllm` 66, but `vllm` calls 129 utterances agreements and finds 352 of 411 backchannels where `rules` finds 383.
    Of 12 declarative questions they find 4 and 6. Greetings, thanks, apologies and directives were too few to judge.
    The corpus has human punctuation, which the rules read, so expect less on recognized speech. It is public: the model
    may have seen it in training, and its agreement may be too high. In a transcript without punctuation a whole turn is
    one utterance, and with `vllm` a turn too long for the served model's context makes its conversation fail with a
    content fault. The whole transcript is held in memory, so memory use grows with its length. The packaged word lists,
    the rules and the sentence-final marks are for English. A transcript that names no language is read as English,
    which the run says. `rules` refuses one in another language, and `vllm` until the param `lexicon` gives the lists of
    function words and filled pauses, by which it tells what a turn says most. `vllm` runs on Linux only, and a plan for
    another system is accepted and fails later.
    """

    inputs = {"transcript": Transcript, "speakers": Intervals}
    outputs = {"acts": Intervals, "turn_acts": Intervals, "turns": Intervals, "by_speaker": Intervals}
    Params = DialogueActsParams


def turn_act(utterances: Sequence[tuple[Utterance, str]], lexicon: Lexicon, min_words: int) -> str:
    """Return the act of a turn from its `utterances`, each with its act: the first of `ACTS` among those that count.

    An agreement or a backchannel does not count in a turn with a question, directive or statement of at least
    `min_words` content words. With an utterance `MISSING` its act, the turn's is `MISSING`: that act may come first.
    """
    substantive = any(a in _SUBSTANTIVE and len(lexicon.content(u.tokens)) >= min_words for u, a in utterances)
    acts = [a for _, a in utterances]
    if MISSING in acts:
        return MISSING
    counted = [a for a in acts if not (substantive and a in RESPONSES)]
    return next(act for act in ACTS if act in (counted or acts))


def _asks(act: str) -> float:
    return math.nan if act == MISSING else float(act in QUESTIONS)


def _with_questions(turns: Intervals, asked: Sequence[float]) -> Intervals:
    kept = {
        name: (unit, _table.column(turns, name))
        for name, unit in zip(turns.value_names, turns.value_units, strict=True)
        if name != _table.ENDS_IN_QUESTION
    }
    return _table.table(
        turns.start_ns, turns.end_ns, turns.label, {**kept, _table.ENDS_IN_QUESTION: ("1", asked)}, turns
    )


def _by_speaker(turns: Intervals, speaker: numpy.ndarray, acts: numpy.ndarray) -> Intervals:
    minutes, missing = _table.minutes_of(turns), acts == MISSING

    def counted(*wanted: str) -> Any:  # noqa: ANN401 - a function of the speaker
        found = numpy.isin(acts, wanted)
        return lambda s: math.nan if missing[speaker == s].any() else numpy.sum((speaker == s) & found)

    questions = counted(*sorted(QUESTIONS))

    return _table.per_speaker(
        _table.speakers_of(turns.label),
        {
            "questions": ("count", questions),
            "questions_per_min": ("1/min", lambda s: _table.ratio(questions(s), minutes)),
            **{act: ("count", counted(act)) for act in ACTS},
        },
        turns,
    )


def labelled(inputs: Mapping[str, Any], params: DialogueActsParams, label: Labeller) -> dict[str, Any]:
    """Return the task's outputs for one item whose utterances `label` labels."""
    lexicon = Lexicon(params.lexicon)
    said, turns = contributions(*read(inputs))
    utterances = sorted(
        (u for c in said for u in c.utterances()),
        key=lambda u: (min(w.start_ns for w in u.words), max(w.end_ns for w in u.words), u.backchannel),
    )
    labels = label(utterances, lexicon)
    acts = numpy.array([act for act, _ in labels], dtype=str)
    of_turn: dict[int, list[tuple[Utterance, str]]] = {c.index: [] for c in said}
    for utterance, act in zip(utterances, acts.tolist(), strict=True):
        of_turn[utterance.turn].append((utterance, act))
    turn_acts = [turn_act(pairs, lexicon, params.substantive_min_words) for pairs in of_turn.values()]
    turn_column = ("index", list(of_turn))
    return {
        "acts": _table.table(
            *spans_of([u.words for u in utterances]),
            acts,
            {
                "turn": ("index", [u.turn for u in utterances]),
                "confidence": ("1", [confidence for _, confidence in labels]),
            },
            turns,
        ),
        "turn_acts": _table.table(
            turns.start_ns, turns.end_ns, numpy.array(turn_acts, dtype=str), {"turn": turn_column}, turns
        ),
        "turns": _with_questions(turns, [_asks(pairs[-1][1]) for pairs in of_turn.values()]),
        "by_speaker": _by_speaker(turns, numpy.array([u.speaker for u in utterances], turns.label.dtype), acts),
    }


def handle_with(
    label: Labeller, items: list[dict[str, Any]], params: dict[str, Any], notes: series.Notes
) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"acts", "turn_acts", "turns", "by_speaker"}}` an item, and its `notes`, or its error."""
    return series.run_items(
        items, params, DialogueActsParams, lambda inputs, given: labelled(inputs, given, label), notes
    )
