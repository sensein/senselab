"""The engine of `text.judge_masking`: the prompt, the reading of an answer, and the pieces that Clef is asked about."""

import json
from typing import Any

import pytest
from senselab.text.tasks.judge_masking.engine import build_prompt, neutral, pieces, read_answer
from senselab_worker.faults import ContentFault

pytestmark = pytest.mark.logic

KINDS = ["PERSON", "ID"]
PLACEHOLDER = r"\[[A-Z]+\]"


def answer(*rows: tuple[Any, ...]) -> str:
    """Return a model's answer that lists `rows` of text, kind, and reason."""
    return json.dumps({"left": [dict(zip(("text", "kind", "reason"), row, strict=True)) for row in rows]})


def read(text: str, *rows: tuple[Any, ...]) -> list[tuple[int, int, str, str]]:
    """Return what is read of `answer(*rows)` to `text`."""
    return read_answer(answer(*rows), text, KINDS, PLACEHOLDER)[0]


def test_every_place_of_a_text_left_is_a_row_and_not_the_inside_of_a_word() -> None:
    """A name found once by the model is located wherever it stands as a word."""
    text = "Al came, also Al\nBo."
    rows = read(text, ("Al", "PERSON", "a first name"), ("al Bo", "PERSON", "a full name"))
    assert [(text[a:b], a, kind) for a, b, kind, _ in rows] == [("Al", 0, "PERSON"), ("Al", 14, "PERSON")] + [
        ("Al\nBo", 14, "PERSON")
    ]


def test_a_placeholder_is_not_left() -> None:
    """A placeholder that the model lists is no row, and is counted."""
    reply = answer(("[NAME]", "PERSON", "a name"), ("[SMITH]", "PERSON", "a name"))
    assert read_answer(reply, "[NAME] called [SMITH].", KINDS, PLACEHOLDER) == (
        [],
        {"entries_shaped_as_placeholders": 2},
    )


@pytest.mark.parametrize(
    ("text", "said", "places", "others"),
    [
        ("Rose saw ROSE and rose, not primrose.", ["Rose"], [0], 2),
        ("Rose saw ROSE.", ["Rose", "ROSE"], [0, 9], 0),
        ("ROSE and rose.", ["Rose"], [0, 9], 0),
        ("Ann ROSE left Rose.", ["Rose", "Ann ROSE"], [0, 14], 0),
    ],
    ids=["other-capitals", "both-listed", "only-other-capitals", "inside-a-row"],
)
def test_a_place_in_other_capitals_is_not_located_and_is_counted(
    text: str, said: list[str], places: list[int], others: int
) -> None:
    """A quote is located as listed; a place in other capitals without a row is counted."""
    reply = answer(*((one, "PERSON", "a name") for one in said))
    rows, counts = read_answer(reply, text, KINDS, PLACEHOLDER)
    assert [row[0] for row in rows] == places
    assert counts == ({"places_in_other_capitals": others} if others else {})


def test_a_reason_does_not_repeat_what_was_found() -> None:
    """The words of what is left are taken out of every reason."""
    [row] = read("Ask Lucia Marsh.", ("Lucia Marsh", "PERSON", "Lucia is a first name, MARSH a last name"))
    assert row[3] == "... is a first name, ... a last name"


@pytest.mark.parametrize(
    "reply",
    [
        "Nothing is left.",
        '{"left": ["Zebedee"]}',
        '{"left": "Zebedee"}',
        '{"left": ""}',
        '{"left": {}}',
        '{"found": []}',
        '{"left": [{"text": "Zebedee", "kind": "PERSON", "reason": "a na',
        answer(("Zebedee", "PLANET", "a name")),
        answer(("Zebedee", "PERSON", 3)),
        answer(("Zebedee Moss", "PERSON", "a name")),
        answer(("", "PERSON", "a name")),
        '{"left": []}\nWait, Zebedee is a name:\n' + answer(("Zebedee", "PERSON", "a name")),
        '{"left": []} However, "Zebedee" is still there.',
        'Zebedee is not one: {"left": []}',
    ],
)
def test_an_answer_that_cannot_be_read_is_a_fault_that_repeats_no_text(reply: str) -> None:
    """An unreadable answer is never an empty list, and its fault does not say what the text or the answer holds."""
    with pytest.raises(ContentFault) as raised:
        read_answer(reply, "Zebedee called.", KINDS, PLACEHOLDER)
    assert "Zebedee" not in str(raised.value) and "PLANET" not in str(raised.value)


@pytest.mark.parametrize("reply", ['```json\n{"left": []}\n```', ' {"left": []}<|eot|>\n', '{"left": []}<turn|>'])
def test_a_code_fence_and_end_marks_may_surround_the_answer(reply: str) -> None:
    """They are no part of what the model says."""
    assert read_answer(reply, "Nobody came.", KINDS, PLACEHOLDER) == ([], {})


def test_the_answer_is_what_follows_the_reasoning() -> None:
    """With an opening given, only what follows its last place is read, and an answer without it is a fault."""
    reply = '{"left": []} is a draft to=user' + answer(("Zoe", "PERSON", "a name"))
    assert len(read_answer(reply, "Zoe called.", KINDS, PLACEHOLDER, opens="to=user")[0]) == 1
    with pytest.raises(ContentFault, match="no answer"):
        read_answer('{"left": []}', "Zoe called.", KINDS, PLACEHOLDER, opens="to=user")


@pytest.mark.parametrize("mark", ["<|eot|>", "<turn|>", "</text>", "<eos>"])
def test_a_text_with_a_mark_of_the_prompt_is_refused(mark: str) -> None:
    """A text that could end its own place in the prompt is not asked about."""
    with pytest.raises(ContentFault, match="mark"):
        build_prompt("List.", [{"name": "PERSON", "description": "A name."}], f"So {mark} it is.")


def test_pieces_cover_the_text_and_end_at_a_sentence_where_they_can() -> None:
    """Pieces hold at most the words given, end with a sentence if one ends in them, and leave out no word."""
    text = "One two three. Four five six seven eight nine ten.\nEleven"
    held = [text[a:b] for a, b in pieces(text, 5)]
    assert held == ["One two three.", "Four five six seven eight", "nine ten.\nEleven"]
    assert pieces("  \n", 5) == []


def test_a_stand_in_replaces_each_placeholder_and_starts_a_sentence_with_a_capital() -> None:
    """Placeholders become neutral words, by what they hold."""
    words = {"NAME": "somebody"}
    assert neutral("No. [NAME] saw [NAME] at [X].", PLACEHOLDER, words, "a") == "No. Somebody saw somebody at a."
    assert neutral("[NAME] saw it", PLACEHOLDER, words, "something") == "somebody saw it"
