"""`senselab.words`: how text divides into words that are compared, in scripts with and without spaces."""

import pytest
from hypothesis import given
from hypothesis import strategies as st
from senselab.words import joined, pieces, tokens, written
from senselab_core.kernel.results import Transcript, TranscriptNode
from senselab_core.kernel.time import Span

pytestmark = pytest.mark.logic


@pytest.mark.parametrize(
    ("text", "keys"),
    [
        ("Hello, World.", ["hello", "world"]),
        ("the ice-cream", ["the", "ice", "cream"]),
        ("don't don’t", ["don't", "don't"]),
        ("'quoted' dogs' ", ["quoted", "dogs"]),
        ("[laughter] so <unk> yes [door slams]", ["so", "yes"]),
        ("1½ x² Ⅳ", ["1½", "x²", "ⅳ"]),
        ("— ... ?", []),
        ("Straße STRASSE", ["strasse", "strasse"]),
        ("caf\u00e9 cafe\u0301", ["caf\u00e9", "caf\u00e9"]),
        ("\uff28\uff29 hi", ["hi", "hi"]),
        ("हिन्दी में", ["हिन्दी", "में"]),
        ("می\u200cخواهم", ["میخواهم"]),
        ("안녕 하세요", ["안녕", "하세요"]),
        ("你好，世界。", ["你", "好", "世", "界"]),
        ("カード です", ["カ", "ー", "ド", "で", "す"]),
        ("GPT模型 v2", ["gpt", "模", "型", "v2"]),
        ("ที่นี่", ["ที่", "นี่"]),
    ],
)
def test_words_of_a_text(text: str, keys: list[str]) -> None:
    """Case, punctuation, width and markers do not tell words apart, and vowel signs do not cut one."""
    assert tokens(text) == keys


def test_a_number_that_is_no_digit_does_not_run_into_one() -> None:
    """One and a half is not eleven halves, nor ten squared 102."""
    assert len({*tokens("1½"), *tokens("11⁄2"), *tokens("10²"), *tokens("102")}) == 5


@given(st.text() | st.text("[]<> ab-'½"))
def test_pieces_hold_every_letter_and_digit(text: str) -> None:
    """Nothing that is written is lost, whatever brackets stand around it."""
    assert [c for p in pieces(text) for c in p.text if c.isalnum()] == [c for c in text if c.isalnum()]


def test_a_piece_keeps_how_it_was_written() -> None:
    """The written form holds the case and the punctuation, and says whether the next piece follows without a space."""
    assert [(p.text, p.glued) for p in pieces("“Well, 3.5 co-ops.”")] == [
        ("“Well,", False),
        ("3.", True),
        ("5", False),
        ("co-", True),
        ("ops.”", False),
    ]


@pytest.mark.parametrize("text", ["“Well, 3.5 co-ops.”", "你好，世界。", "GPT模型 v2", "ที่นี่"])
def test_joined_pieces_are_the_text(text: str) -> None:
    """The pieces of one text, joined, are that text."""
    found = pieces(text)
    assert joined([p.text for p in found], [p.glued for p in found]) == text


def test_characters_that_came_alone_are_joined_without_spaces() -> None:
    """An aligner gives a word node per character; the text made of them has no spaces, but one beside other words."""
    assert joined(["你", "好，", "OK", "世"], [False] * 4) == "你好， OK 世"


@given(st.lists(st.text()))
def test_any_text_divides_and_a_space_ends_a_word(texts: list[str]) -> None:
    """No text raises, no word is empty or holds a space, and texts apart by a space divide as each does alone."""
    each = [piece for text in texts for piece in pieces(text)]
    assert [p.key for p in each] == [p.key for p in pieces(" ".join(texts))]
    assert all(p.key and p.text and not p.text[0].isspace() and not p.text[-1].isspace() for p in each)


def test_words_of_a_transcript_are_its_leaves_and_a_segment_gives_its_words_no_time() -> None:
    """A segment that divides into no words is text without a time: its span is not that of a word."""
    span = Span(start_ns=0, end_ns=10, clock_id="c")
    word = TranscriptNode(text="hi", span=span, confidence=0.5)
    segments = (TranscriptNode(text="hi", span=span, children=(word,)), TranscriptNode(text="you there", span=span))
    held = Transcript(segments=segments, extent=span, time_step_ns=1)
    assert [(w.text, w.span, w.confidence) for w in written(held)] == [("hi", span, 0.5), ("you there", None, None)]


def test_a_word_that_the_segment_writes_against_the_next_is_glued() -> None:
    """`yellow` and `-billed`, timed apart, are one written word; a text that lacks a word tells nothing of it."""

    def glued(text: str, *words: str) -> list[bool]:
        children = tuple(TranscriptNode(text=w) for w in words)
        return [w.glued for w in written(Transcript(segments=(TranscriptNode(text=text, children=children),)))]

    assert glued("a yellow-billed duck", "a", "yellow", "-billed", "duck") == [False, True, False, False]
    assert glued("你好 世界", "你", "好", "世界") == [True, False, False]
    assert glued(" a duck", " a", " duck") == [False, False]
    assert glued("a b", "a", "x", "b") == [False] * 3
