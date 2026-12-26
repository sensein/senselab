"""`text.turn_markers` and the lexicon it reads."""

import math
from typing import Any

import pytest
from conversation_fixture import Line, column, of, run, said
from hypothesis import given
from hypothesis import strategies as st
from senselab.text.tasks.conversation import turn_markers
from senselab.text.tasks.conversation.lexicon import PACKAGED, count, made_of, terminal_mark, token_of


def _markers(*lines: Line, **params: Any) -> dict[str, Any]:  # noqa: ANN401
    return run(turn_markers, said(*lines), **params)


@pytest.mark.logic
def test_the_cues_of_a_turn_are_counted() -> None:
    """Phrases count once at their longest; a cue that opens an utterance is told from one inside it."""
    out = _markers(("A", 0.0, 5.0, "Well I think you know. Please could you sort of help me? Thank you so much."))
    [row] = out["markers"].values.tolist()
    found = dict(zip(out["markers"].value_names, row, strict=True))
    assert (found["words"], found["discourse_markers"], found["hedges"]) == (16, 3, 2)
    assert (found["pronouns_i"], found["pronouns_we"], found["pronouns_you"]) == (2, 0, 3)
    expected = {"please_start": 1, "please": 0, "counterfactual_modal": 1, "gratitude": 1, "hedges": 2, "greeting": 0}
    assert {name: found[f"politeness_{name}"] for name in expected} == expected
    a = of(out["by_speaker"], "A")
    assert a["hedges_per_100_words"] == pytest.approx(12.5) and a["politeness_gratitude"] == 1


@pytest.mark.logic
def test_alignment_is_the_share_of_a_turns_content_words_the_other_speaker_said_last() -> None:
    """Compared with the latest earlier turn of another speaker; none earlier, or no content word, is missing."""
    out = _markers(
        ("A", 0.0, 2.0, "The coast was cold."),
        ("B", 2.1, 4.0, "Was the coast far?"),
        ("A", 4.1, 5.0, "It was."),
        ("B", 5.1, 7.0, "The cold coast then."),
    )
    alignment = column(out["markers"], "lexical_alignment")
    assert alignment[1] == 0.5 and alignment[3] == 0 and math.isnan(alignment[0]) and math.isnan(alignment[2])
    assert column(out["markers"], "content_words") == [2, 2, 0, 2]
    assert of(out["by_speaker"], "B")["lexical_alignment_mean"] == 0.25


@pytest.mark.logic
def test_backchannels_have_no_row_and_keep_the_turns_numbers() -> None:
    """The `turn` column is the segment of the transcript, whatever is left out."""
    long = "I grew up in a small town by the coast"
    out = _markers(("A", 0.0, 4.0, long), ("B", 1.0, 1.3, "mm-hm"), ("B", 4.5, 6.0, "the coast is lovely"))
    assert out["markers"].label.tolist() == ["A", "B"] and column(out["markers"], "turn") == [0, 2]


@pytest.mark.logic
def test_every_packaged_entry_is_a_word_list_with_yes_and_no_as_words() -> None:
    """The lists hold lower-case phrases that survive normalisation, `no`, `yes` and `true` among them."""
    assert ("no",) in PACKAGED["stopwords"] and {("yes",), ("true",)} <= PACKAGED["agreement_tokens"]
    for name, phrases in PACKAGED.items():
        assert phrases and all(token_of(word) == word for phrase in phrases for word in phrase), name


@pytest.mark.logic
@pytest.mark.parametrize(
    ("word", "token", "mark"),
    [
        ("“Really?”", "really", "?"),
        ("[UH],", "uh", None),
        ("don’t", "don't", None),
        ("wh-", "wh-", None),
        ("so…", "so", "."),
    ],
)
def test_a_word_is_read_without_case_quotes_or_brackets(word: str, token: str, mark: str | None) -> None:
    """The token keeps a trailing dash; the mark is the last one before closing quotes."""
    assert (token_of(word), terminal_mark(word)) == (token, mark)


@pytest.mark.logic
@given(st.lists(st.lists(st.sampled_from("abc"), min_size=1, max_size=3).map(tuple), min_size=1, max_size=5))
def test_phrases_said_one_after_another_are_made_of_the_lexicon(phrases: list[tuple[str, ...]]) -> None:
    """Whatever phrases are joined divide into them again, and at least one is counted."""
    tokens = [word for phrase in phrases for word in phrase]
    assert made_of(tokens, frozenset(phrases)) and 1 <= count(tokens, frozenset(phrases)) <= len(tokens)
    assert not made_of([*tokens, "z"], frozenset(phrases)) and not made_of([], frozenset(phrases))
