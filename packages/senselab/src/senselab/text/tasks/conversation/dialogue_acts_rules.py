"""Backend `rules` of `text.dialogue_acts`: an utterance's act from its opening words, its cues and its punctuation."""

from collections.abc import Sequence
from typing import Any

from senselab.signal.tasks import series
from senselab.text.tasks.conversation.contributions import Utterance
from senselab.text.tasks.conversation.dialogue_acts import BACKCHANNEL, QUESTIONS, SOURCES, Label, handle_with
from senselab.text.tasks.conversation.lexicon import Lexicon, count, made_of, starts, terminal_mark, without_lead

WORKER_MODULE = "senselab.text.tasks.conversation.dialogue_acts_rules"
SHORT = 3
"""The most words of an utterance read as a bare response."""


@series.host_backend("text.dialogue_acts", WORKER_MODULE, name="rules", requirements=("numpy",), data_sources=SOURCES)
class Rules:
    """The first rule that holds, in a fixed order: questions, directives, social formulas, responses, statement."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state."""
    series.check_init("rules", init)


def _wh_question(tokens: list[str], first: str, mark: str | None, lexicon: Lexicon) -> Label | None:
    """Return the label of a question that a question word opens, or holds before a question mark, else None."""
    wh_words = lexicon.words("wh_words")
    if first in wh_words and mark in ("?", None):
        return "wh_question", 0.9 if mark else 0.6
    if mark == "?" and wh_words.intersection(tokens[1:]) and first not in lexicon.words("auxiliaries"):
        return "wh_question", 0.7
    return None


def _question_or_directive(tokens: list[str], mark: str | None, lexicon: Lexicon) -> Label | None:
    """Return the label of a question or directive that `tokens` word, else None."""
    head = without_lead(tokens, lexicon.words("lead_skip"))
    first = head[0] if head else ""
    wh_question = _wh_question(tokens, first, mark, lexicon)
    if wh_question:
        return wh_question
    if starts(head, lexicon["directive_phrases"]) or (first == "please" and len(head) > 1):
        return "directive", 0.8
    if first in lexicon.words("auxiliaries") and mark in ("?", None) and len(head) > 1:
        return "yes_no_question", 0.9 if mark else 0.6
    imperative = first in lexicon.words("imperative_verbs") and mark != "?" and len(head) > 1
    if imperative or ("please" in tokens and len(tokens) > 2):  # noqa: PLR2004 - more than the word and one other
        return "directive", 0.7
    return ("declarative_question", 0.8) if mark == "?" else None


def _social(tokens: list[str], lexicon: Lexicon) -> Label | None:
    """Return the label of thanks, an apology, a greeting or a closing that `tokens` hold, else None."""
    if count(tokens, lexicon["thanking"]):
        return "thanking", 0.9
    if count(tokens, lexicon["apology"]):
        return "apology", 0.9
    if starts(tokens, lexicon["greeting_start"]) or count(tokens, lexicon["closing"]):
        return "greeting_closing", 0.85
    return None


def _response(tokens: list[str], lexicon: Lexicon, previous: str | None) -> Label | None:
    """Return the label of a response that `tokens` make after another speaker's act `previous`, else None."""
    agreement = lexicon["agreement_phrases"]
    head = without_lead(tokens, lexicon.words("lead_skip")) or tokens
    if starts(head, lexicon["disagreement_phrases"]):
        return "disagreement", 0.7 if len(tokens) <= SHORT else 0.6
    if len(tokens) <= SHORT and made_of(tokens, lexicon["backchannel"]):
        if previous in QUESTIONS and made_of(tokens, lexicon["agreement_tokens"]):
            return "agreement", 0.7
        return ("agreement", 0.6) if made_of(tokens, agreement) else ("backchannel", 0.7)
    if starts(tokens, agreement) or count(tokens, frozenset(p for p in agreement if len(p) > 1)):
        return "agreement", 0.6
    return None


def act_of(utterance: Utterance, lexicon: Lexicon, previous: str | None) -> Label:
    """Return the act of `utterance` and the strength of the rule that gave it.

    `previous` is the act of the latest earlier utterance by another speaker: a bare yes after a question agrees.
    """
    if utterance.backchannel:
        return BACKCHANNEL
    every = utterance.tokens
    tokens = [t for t in every if t not in lexicon.every_filler]
    if not tokens:
        return ("backchannel", 0.5) if made_of(every, lexicon["backchannel"]) else ("statement", 0.1)
    return (
        _question_or_directive(tokens, terminal_mark(utterance.words[-1].text), lexicon)
        or _social(tokens, lexicon)
        or _response(tokens, lexicon, previous)
        or ("statement", 0.3)
    )


def label(utterances: Sequence[Utterance], lexicon: Lexicon) -> list[Label]:
    """Return the act of each utterance, given in start order."""
    labels: list[Label] = []
    latest: dict[Any, str] = {}
    for utterance in utterances:
        previous = next((act for speaker, act in reversed(latest.items()) if speaker != utterance.speaker), None)
        labels.append(act_of(utterance, lexicon, previous))
        latest.pop(utterance.speaker, None)
        latest[utterance.speaker] = labels[-1][0]
    return labels


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {...}}` per item, or its error."""
    return handle_with(label, items, params)
