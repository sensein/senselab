"""`metrics.expected_words`: each expected word as said, replaced, left out or added, and when."""

import itertools
from collections import Counter
from collections.abc import Iterator, Sequence

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from senselab.audio.tasks.word_consensus import alignment
from senselab.metrics.tasks import expected_words, wer
from senselab_core.kernel.results import Transcript, TranscriptNode
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.time import Span
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.kernel.word_comparison import WordComparison

pytestmark = pytest.mark.logic
CLOCK = "clock"
SECOND = 1_000_000_000
Row = tuple[str, float, float]


def _span(start_s: float, end_s: float) -> Span:
    return Span(start_ns=round(start_s * SECOND), end_ns=round(end_s * SECOND), clock_id=CLOCK)


def timed(rows: Sequence[Row]) -> Transcript:
    """Return a transcript of one segment of the timed words `(text, start_s, end_s)`."""
    words = tuple(TranscriptNode(text=t, span=_span(a, b)) for t, a, b in rows)
    segment = TranscriptNode(text=" ".join(w.text for w in words), children=words)
    return Transcript(segments=(segment,) if words else (), extent=_span(0, 100), time_step_ns=1)


def untimed(text: str) -> Transcript:
    """Return a transcript of one untimed segment, as a recognizer that gives no times writes it."""
    return Transcript(segments=(TranscriptNode(text=text),) if text else ())


def paced(text: str) -> Transcript:
    """Return a transcript of the words of `text`, one every second, each half a second long."""
    return timed([(word, float(i), i + 0.5) for i, word in enumerate(text.split())])


def run(said: object, expected: object) -> WordComparison:
    """Return the `words` output of the worker, or raise the item's error."""
    item = {"id": "a", "inputs": {"said": wire_form(said), "expected": wire_form(expected)}}  # type: ignore[arg-type]
    expected_words.load({})
    [result] = expected_words.handle(None, [item], {})
    if "error" in result:
        raise result["error"]
    found = from_wire_form(result["outputs"]["words"])
    assert isinstance(found, WordComparison)
    return found


def compared(said: Transcript, text: str) -> WordComparison:
    """Return the rows of `said` against the expected text `text`."""
    return run(said, PlainText(content=text))


def rows(found: WordComparison) -> list[tuple[str, str | None, str | None, Span | None]]:
    """Return the rows of `found` as `(status, expected, said, span)`."""
    return list(zip(found.status, found.expected, found.said, found.span, strict=True))


def test_a_word_replaced_keeps_its_time_and_the_texts_as_written() -> None:
    """Case and punctuation do not separate words; a replacement shows what was said, at its time."""
    found = compared(paced("the DOG, sat"), "The cat sat.")
    assert rows(found) == [
        ("as_expected", "The", "the", _span(0, 0.5)),
        ("replaced", "cat", "DOG,", _span(1, 1.5)),
        ("as_expected", "sat.", "sat", _span(2, 2.5)),
    ]


def test_an_empty_transcript_leaves_every_expected_word_out() -> None:
    """No said word gives no time: every row is `left_out`, with `said` and `span` None."""
    found = compared(untimed(""), "the cat sat")
    assert rows(found) == [
        ("left_out", "the", None, None),
        ("left_out", "cat", None, None),
        ("left_out", "sat", None, None),
    ]


def test_an_empty_expected_text_adds_every_said_word() -> None:
    """No expected word: every said word is `added`, with `expected` None and its time."""
    found = compared(paced("the cat"), "")
    assert rows(found) == [
        ("added", None, "the", _span(0, 0.5)),
        ("added", None, "cat", _span(1, 1.5)),
    ]


def test_both_empty_give_no_rows() -> None:
    """No expected word and no said word is an empty table, not a fault."""
    assert rows(compared(untimed(""), "")) == []


def test_a_repeated_word_counts_the_earliest_one_as_expected() -> None:
    """`the the cat` against `the cat`: the first `the` is expected, the second is added."""
    found = compared(untimed("the the cat"), "the cat")
    assert [row[0] for row in rows(found)] == ["as_expected", "added", "as_expected"]
    assert [row[1] for row in rows(found)] == ["the", None, "cat"]


def test_a_word_expected_twice_and_said_once_leaves_the_later_one_out() -> None:
    """`the cat` against `the the cat`: the first `the` is expected, the second is left out."""
    found = compared(untimed("the cat"), "the the cat")
    assert [row[0] for row in rows(found)] == ["as_expected", "left_out", "as_expected"]


def test_a_restart_shows_the_first_reading_and_the_restart_added() -> None:
    """`I went, I went home` against `I went home`: the first `I went` counts, the restart is added."""
    found = compared(untimed("I went, I went home"), "I went home")
    assert [row[0] for row in rows(found)] == [
        "as_expected",
        "as_expected",
        "added",
        "added",
        "as_expected",
    ]


def test_a_word_broken_off_is_added_when_the_word_follows() -> None:
    """`I wen went home` against `I went home`: the broken-off `wen` is added, `went` is expected."""
    found = compared(untimed("I wen went home"), "I went home")
    assert [row[0] for row in rows(found)] == ["as_expected", "added", "as_expected", "as_expected"]


def test_a_word_broken_off_alone_is_a_replacement() -> None:
    """`ca` against `cat` is one word said instead of the expected one, not a left-out word and an added one."""
    found = compared(untimed("ca"), "cat")
    assert rows(found) == [("replaced", "cat", "ca", None)]


def test_only_part_read_shows_the_part_and_the_rest_left_out() -> None:
    """A part of the text read shows as said, with the unread part left out; nothing says it was completed."""
    found = compared(untimed("the cat"), "the cat sat on the mat")
    assert [row[0] for row in rows(found)] == [
        "as_expected",
        "as_expected",
        "left_out",
        "left_out",
        "left_out",
        "left_out",
    ]


def test_a_text_read_twice_shows_the_second_reading_added() -> None:
    """The second reading of `go home` is added; the first counts as the expected one."""
    found = compared(untimed("go home go home"), "go home")
    assert [row[0] for row in rows(found)] == ["as_expected", "as_expected", "added", "added"]


def test_a_segment_without_words_gives_no_time() -> None:
    """A segment that is not divided into words times none of its words, as in `audio.word_consensus`."""
    segment = TranscriptNode(text="good day", span=_span(1, 9))
    transcript = Transcript(segments=(segment,), extent=_span(0, 10), time_step_ns=1)
    found = compared(transcript, "good day")
    assert [row[0] for row in rows(found)] == ["as_expected", "as_expected"]
    assert [row[3] for row in rows(found)] == [None, None]


def test_letters_of_a_script_without_spaces_are_words() -> None:
    """Each letter of Chinese is a word, with the time of the said word it is part of."""
    found = compared(timed([("你好", 1, 2), ("世界。", 2, 3)]), "你好世界")
    assert rows(found) == [
        ("as_expected", "你", "你", _span(1, 2)),
        ("as_expected", "好", "好", _span(1, 2)),
        ("as_expected", "世", "世", _span(2, 3)),
        ("as_expected", "界", "界。", _span(2, 3)),
    ]
    missing = compared(untimed("你好世"), "你好世界")
    assert [row[0] for row in rows(missing)] == ["as_expected", "as_expected", "as_expected", "left_out"]


def test_a_combining_mark_is_part_of_its_letter() -> None:
    """A decomposed `e` with a combining acute has the same key as a composed `é`."""
    found = compared(untimed("café"), "café")
    assert rows(found) == [("as_expected", "café", "café", None)]


def test_right_to_left_text_keeps_the_order_it_was_written_in() -> None:
    """Rows follow the logical order of the texts, not the visual order of a right-to-left script."""
    found = compared(untimed("שלום עולם"), "שלום עולם")
    assert [row[0] for row in rows(found)] == ["as_expected", "as_expected"]
    assert [row[1] for row in rows(found)] == ["שלום", "עולם"]


def test_numbers_and_spellings_are_different_words() -> None:
    """`20` against `twenty` is a replacement; a hyphen divides as a space does."""
    found = compared(untimed("20 dogs ice cream"), "twenty dogs ice-cream")
    assert [row[0] for row in rows(found)] == ["replaced", "as_expected", "as_expected", "as_expected"]


def test_the_alignment_of_word_consensus_would_give_more_edits() -> None:
    """`audio.word_consensus` weighs edits as `sclite` does: five edits here, where four are enough."""
    expected, said = list("abba"), list("cccab")
    columns = alignment.align([expected, said], [[None] * 4, [None] * 5]).tolist()
    assert sum(i < 0 or j < 0 or expected[i] != said[j] for i, j in columns) == 5
    found = compared(untimed(" ".join(said)), " ".join(expected))
    assert list(found.status) == ["replaced", "replaced", "replaced", "as_expected", "added"]


def test_a_word_said_after_fillers_is_as_expected() -> None:
    """Three edits either way: the one with a word as expected is shown, not two replacements and an added word."""
    found = compared(paced("um uh good"), "good morning")
    assert [row[:3] for row in rows(found)] == [
        ("added", None, "um"),
        ("added", None, "uh"),
        ("as_expected", "good", "good"),
        ("left_out", "morning", None),
    ]


def test_of_two_words_that_changed_places_the_one_said_first_is_as_expected() -> None:
    """The other is left out where it is expected, and added where it was said."""
    found = compared(paced("sat cat"), "cat sat")
    assert [row[:3] for row in rows(found)] == [
        ("left_out", "cat", None),
        ("as_expected", "sat", "sat"),
        ("added", None, "cat"),
    ]


Pairs = list[tuple[int | None, int | None]]
LETTERS = st.lists(st.sampled_from("abc"), max_size=6)


def _every(expected: Sequence[str], said: Sequence[str]) -> Iterator[Pairs]:
    """Yield every alignment of the two."""
    i, j = len(expected) - 1, len(said) - 1
    if i < 0 and j < 0:
        yield []
    if j >= 0:
        yield from ([*held, (None, j)] for held in _every(expected, said[:-1]))
    if i >= 0:
        yield from ([*held, (i, None)] for held in _every(expected[:-1], said))
    if i >= 0 and j >= 0:
        yield from ([*held, (i, j)] for held in _every(expected[:-1], said[:-1]))


@given(expected=st.lists(st.sampled_from("abc"), max_size=5), said=st.lists(st.sampled_from("abc"), max_size=5))
@settings(deadline=None)
@example(expected=["a", "b"], said=["c", "c", "a"])
def test_no_alignment_has_fewer_edits_or_as_few_and_more_words_as_expected(
    expected: list[str], said: list[str]
) -> None:
    """Against every alignment of short texts."""

    def quality(pairs: Pairs) -> tuple[int, int]:
        same = sum(i is not None and j is not None and expected[i] == said[j] for i, j in pairs)
        return len(pairs) - same, -same

    found = expected_words._align(expected, said)
    assert quality(found) == min(map(quality, _every(expected, said)))


@given(expected=LETTERS, between=st.lists(LETTERS, min_size=7, max_size=7))
@settings(deadline=None)
def test_a_text_said_whole_and_in_order_counts_each_word_the_first_time_it_can(
    expected: list[str], between: list[list[str]]
) -> None:
    """Whatever else was said before, between and after its words."""
    said = [*between[0], *(word for k, own in enumerate(expected) for word in (own, *between[k + 1]))]
    places, at = [], 0
    for word in expected:
        places.append(said.index(word, at))
        at = places[-1] + 1
    found = expected_words._align(expected, said)
    assert [(i, j) for i, j in found if i is not None] == list(enumerate(places))


@given(expected=LETTERS, said=LETTERS)
@settings(deadline=None)
def test_of_a_word_several_times_in_a_row_the_first_ones_count(expected: list[str], said: list[str]) -> None:
    """In the words said and in those expected."""
    found = expected_words._align(expected, said)
    for words, used in (
        (expected, {i for i, j in found if j is not None}),
        (said, {j for i, j in found if i is not None}),
    ):
        assert not any(a == b and k not in used and k + 1 in used for k, (a, b) in enumerate(itertools.pairwise(words)))


def test_the_way_back_takes_one_byte_for_each_pair_of_words() -> None:
    """An hour of speech has 81 million pairs."""
    assert expected_words._moves(["a"] * 10, ["b"] * 20).nbytes == 11 * 21


def test_a_transcript_can_be_the_expected_text() -> None:
    """`Text` is what has `content`: here the transcript of another recognizer."""
    assert run(paced("the cat"), paced("the cat")).status == ("as_expected", "as_expected")


def test_the_words_of_a_compound_share_its_time() -> None:
    """The transcript gives one time for both."""
    found = compared(timed([("ice-cream", 1, 2)]), "ice cream")
    assert found.status == ("as_expected", "as_expected") and found.span == (_span(1, 2), _span(1, 2))


def test_a_filler_is_added_and_stands_for_a_word_only_where_one_is_missing() -> None:
    """A filler, and what a recognizer writes in brackets, is a word like any other."""
    assert compared(paced("the um cat [laughter] sat"), "the cat sat").said == ("the", "um", "cat", "[laughter]", "sat")
    assert rows(compared(paced("the um sat"), "the cat sat"))[1][:3] == ("replaced", "cat", "um")


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (0, 40, 41, 42), (3, 2, 1, 0)])
def test_times_do_not_decide_a_match(order: Sequence[int]) -> None:
    """The same words with other times are the same rows with those times."""
    said = ["the", "the", "cat", "sat"]
    found = compared(timed([(word, at, at + 1) for word, at in zip(said, order, strict=True)]), "the cat sat")
    assert found.status == ("as_expected", "added", "as_expected", "as_expected")
    assert found.span == tuple(_span(at, at + 1) for at in order)


def test_a_repeated_word_keeps_the_earliest_ones_time() -> None:
    """`the the cat` at one second each: the expected `the` is the first, at 0 s, and the second is added."""
    found = compared(timed([("the", 0, 0.5), ("the", 1, 1.5), ("cat", 2, 2.5)]), "the cat")
    assert rows(found) == [
        ("as_expected", "the", "the", _span(0, 0.5)),
        ("added", None, "the", _span(1, 1.5)),
        ("as_expected", "cat", "cat", _span(2, 2.5)),
    ]


def test_a_text_read_twice_with_a_word_wrong_in_the_first_takes_words_from_both() -> None:
    """The words before the wrong one are taken from the first reading, the others from the second."""
    text = "the cat sat on the mat and the dog ran"
    first = "the dog sat on the mat and the dog ran"
    found = compared(untimed(f"{first} {text}"), text)
    assert [row[0] for row in rows(found)] == ["as_expected"] + ["added"] * 10 + ["as_expected"] * 9
    assert rows(found)[1] == ("added", None, "dog", None)
    assert rows(found)[11] == ("as_expected", "cat", "cat", None)


def test_the_counts_give_a_share_said_from_the_output_alone() -> None:
    """The share of expected words said as expected is a count of the output, with no other tool."""
    found = compared(untimed("the dog sat"), "the cat sat on the mat")
    counts = Counter(found.status)
    said_share = counts["as_expected"] / (counts["as_expected"] + counts["replaced"] + counts["left_out"])
    assert said_share == pytest.approx(2 / 6)


_WORDS = ["aa", "bb", "cc", "dog", "cat", "the"]


@given(
    expected=st.lists(st.sampled_from(_WORDS), min_size=1, max_size=8),
    said=st.lists(st.sampled_from(_WORDS), max_size=8),
)
@settings(deadline=None)
def test_the_counts_give_metrics_wer_on_the_same_words(expected: list[str], said: list[str]) -> None:
    """Replaced, left-out and added over the expected words is `metrics.wer` with `normalise="none"`.

    The vocabulary holds no word that is the joining of two others, so `metrics.wer`'s free compound merging
    never applies, and its whitespace split gives the same words as `senselab.words`.
    """
    found = compared(untimed(" ".join(said)), " ".join(expected))
    counts = Counter(found.status)
    errors = counts["replaced"] + counts["left_out"] + counts["added"]
    expected_rows = counts["as_expected"] + counts["replaced"] + counts["left_out"]
    assert expected_rows == len(expected)
    metric = wer.score(
        {"reference": untimed(" ".join(expected)), "hypothesis": untimed(" ".join(said))},
        wer.WerParams(normalise="none"),
    )
    assert errors / len(expected) == pytest.approx(metric.value)
    assert (metric.numerator, metric.denominator) == (errors, len(expected))
