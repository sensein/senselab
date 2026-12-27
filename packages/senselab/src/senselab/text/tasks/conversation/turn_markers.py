"""`text.turn_markers`: discourse markers, hedges, politeness cues, pronouns and shared words of each turn."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy
from senselab_core.kernel.declare import InputsAgree, task
from senselab_core.kernel.results import Intervals, Transcript

from senselab.labels.tasks import _table
from senselab.signal.tasks import series
from senselab.text.tasks.conversation.contributions import Contribution, contributions, read, spans_of
from senselab.text.tasks.conversation.lexicon import Lexicon, count, starts, tokens_of
from senselab.text.tasks.conversation.settings import CONTENT, DATA_SOURCES, LexiconParams, lexicon_notes

WORKER_MODULE = "senselab.text.tasks.conversation.turn_markers"
NAN = float("nan")
ANYWHERE = (
    "gratitude",
    "apologizing",
    "indirect_btw",
    "counterfactual_modal",
    "indicative_modal",
    "first_person_plural",
    "factuality",
    "positive_lexicon",
    "negative_lexicon",
)
"""Politeness strategies counted wherever a cue occurs."""
AFTER_FIRST = ("please", "first_person", "second_person")
"""Politeness strategies counted wherever a cue occurs but as an utterance's first word."""
OPENING = {
    "please_start": "please",
    "direct_question": "direct_question_start",
    "direct_start": "direct_start",
    "first_person_start": "first_person_start",
    "second_person_start": "second_person_start",
    "deference": "deference_start",
    "greeting": "greeting",
}
"""Politeness strategies that count the utterances a cue opens, and the list `politeness_<name>` that holds it."""
READS = (
    *CONTENT,
    "discourse_markers",
    "hedges",
    "pronouns_i",
    "pronouns_we",
    "pronouns_you",
    *(f"politeness_{name}" for name in (*ANYWHERE, *AFTER_FIRST, *OPENING.values())),
)
"""The lists of the lexicon that the task reads."""
PER_100_WORDS = ("discourse_markers", "hedges", "pronouns_i", "pronouns_we", "pronouns_you")


class TurnMarkersParams(LexiconParams):
    """Params of `text.turn_markers`: the `lexicon` lists that replace the packaged English ones."""


@task(
    name="text.turn_markers",
    version="1",
    kind="transform",
    constraints=(InputsAgree(ports=("transcript", "speakers"), property="clock_id"),),
    data_sources=DATA_SOURCES,
)
class TurnMarkers:
    """Count the words of each turn that manage the conversation, and those taken up from the other speaker.

    A segment of `transcript` is what one speaker said in one turn, and `speakers` says who: `text.turns` writes both.
    `markers` has one row per turn, labeled with its speaker, backchannels left out: `turn` (the segment), `words`,
    and counts of discourse markers, hedges, pronouns and each politeness strategy of Danescu-Niculescu-Mizil et al.
    (2013) that a word list finds. `content_words` counts the turn's distinct words that are neither function words
    nor filled pauses, and `lexical_alignment` is the share of them in the latest earlier turn of another speaker, NaN
    without one. `by_speaker` has the rates per 100 words, the politeness counts and the mean alignment.

    Limits: the whole transcript is held in memory, so memory use grows with its length. The packaged word lists are for
    English. A transcript that names no language is read as English, which the run says; one in another language is
    refused until the param `lexicon` gives the lists.
    """

    inputs = {"transcript": Transcript, "speakers": Intervals}
    outputs = {"markers": Intervals, "by_speaker": Intervals}
    Params = TurnMarkersParams


@series.host_backend("text.turn_markers", WORKER_MODULE, requirements=("numpy",), data_sources=DATA_SOURCES)
class Numpy:
    """Phrase counts over each turn's words."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state."""
    series.check_init("numpy", init)


def politeness(utterances: Sequence[Sequence[str]], lexicon: Lexicon) -> dict[str, int]:
    """Return the count of each politeness strategy, as `politeness_<name>`, over the tokens of each utterance."""
    spoken = [tokens for tokens in utterances if tokens]
    found = {name: sum(count(t, lexicon[f"politeness_{name}"]) for t in spoken) for name in ANYWHERE}
    found |= {name: sum(count(t[1:], lexicon[f"politeness_{name}"]) for t in spoken) for name in AFTER_FIRST}
    found |= {name: sum(starts(t, lexicon[f"politeness_{of}"]) for t in spoken) for name, of in OPENING.items()}
    found["hedges"] = sum(count(t, lexicon["hedges"]) for t in spoken)
    return {f"politeness_{name}": n for name, n in found.items()}


def _content(tokens: Sequence[str], lexicon: Lexicon) -> set[str]:
    return {t.rstrip("-") for t in lexicon.content(tokens) if any(c.isalpha() for c in t)}


def markers(turns: Sequence[Contribution], lexicon: Lexicon) -> list[dict[str, float]]:
    """Return the measures of each turn by name; `turns` are in start order, without backchannels."""
    rows = []
    latest: dict[Any, set[str]] = {}
    for turn in turns:
        tokens = tokens_of([w.text for w in turn.words])
        content = _content(tokens, lexicon)
        previous = next((said for speaker, said in reversed(latest.items()) if speaker != turn.speaker), None)
        latest.pop(turn.speaker, None)
        latest[turn.speaker] = content
        rows.append(
            {
                "turn": turn.index,
                "words": len(turn.words),
                "discourse_markers": count(tokens, lexicon["discourse_markers"]),
                "hedges": count(tokens, lexicon["hedges"]),
                **{name: count(tokens, lexicon[name]) for name in ("pronouns_i", "pronouns_we", "pronouns_you")},
                **politeness([u.tokens for u in turn.utterances()], lexicon),
                "content_words": len(content),
                "lexical_alignment": NAN if previous is None else _table.ratio(len(content & previous), len(content)),
            }
        )
    return rows


def _by_speaker(rows: Intervals, turns: Intervals) -> Intervals:
    words, alignment = _table.column(rows, "words"), _table.column(rows, "lexical_alignment")
    counts = {name: _table.column(rows, name) for name in rows.value_names}

    def per_100_words(name: str) -> Any:  # noqa: ANN401 - a function of the speaker
        return lambda s: 100.0 * _table.ratio(counts[name][rows.label == s].sum(), words[rows.label == s].sum())

    def total(name: str) -> Any:  # noqa: ANN401 - a function of the speaker
        return lambda s: counts[name][rows.label == s].sum()

    return _table.per_speaker(
        _table.speakers_of(turns.label),
        {
            **{f"{name}_per_100_words": ("1", per_100_words(name)) for name in PER_100_WORDS},
            **{name: ("count", total(name)) for name in counts if name.startswith("politeness_")},
            "lexical_alignment_mean": (
                "1",
                lambda s: _table.mean(alignment[(rows.label == s) & (alignment == alignment)]),  # noqa: PLR0124 - NaN
            ),
        },
        turns,
    )


def _work(inputs: Mapping[str, Any], params: TurnMarkersParams) -> dict[str, Any]:
    said, speakers = contributions(*read(inputs))
    lexicon = Lexicon(params.lexicon)
    names = list(markers([Contribution(0, None, (), False)], lexicon)[0])
    held = ~_table.flagged(speakers, _table.BACKCHANNEL)
    order = [i for i in numpy.argsort(speakers.start_ns, kind="stable").tolist() if held[i]]
    turns = [said[i] for i in order]
    measured = markers(turns, lexicon)
    units = {"turn": "index", "lexical_alignment": "1"}
    rows = _table.table(
        *spans_of([t.words for t in turns]),
        speakers.label[order],
        {name: (units.get(name, "count"), [row[name] for row in measured]) for name in names},
        speakers,
    )
    return {"markers": rows, "by_speaker": _by_speaker(rows, speakers)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"markers", "by_speaker"}}` of wire forms per item, or its error."""
    return series.run_items(items, params, TurnMarkersParams, _work, lexicon_notes("text.turn_markers", *READS))
