"""`audio.word_consensus`: words matched across recognizers, their agreement and times, silence, absence and clocks."""

import itertools
import json
import tracemalloc
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy
import pytest
from hypothesis import given
from hypothesis import strategies as st
from senselab.audio.tasks.word_consensus import alignment, consensus
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.results import Transcript, TranscriptNode
from senselab_core.kernel.time import Span
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.kernel.word_agreement import WordAgreement
from senselab_worker.faults import ContentFault

pytestmark = pytest.mark.logic
CLOCK = "clock"
SECOND = 1_000_000_000
EXTENT_S = 100
NAN = float("nan")
GOLDEN = json.loads((Path(__file__).parent / "data" / "word_consensus_1x.json").read_text("utf-8"))
Row = tuple[str, float | None, float | None]


def _span(start_s: float, end_s: float, clock: str = CLOCK) -> Span:
    return Span(start_ns=round(start_s * SECOND), end_ns=round(end_s * SECOND), clock_id=clock)


def of(rows: Sequence[Row], clock: str = CLOCK, extent_s: float = EXTENT_S, language: str | None = None) -> Transcript:
    """Return a transcript of one segment of the words `(text, start_s, end_s)`."""
    words = tuple(
        TranscriptNode(text=t, span=None if a is None or b is None else _span(a, b, clock), confidence=0.5)
        for t, a, b in rows
    )
    segment = TranscriptNode(text=" ".join(w.text for w in words), children=words)
    return Transcript(
        segments=(segment,) if words else (), extent=_span(0, extent_s, clock), time_step_ns=1, language=language
    )


def said(text: str) -> Transcript:
    """Return a transcript of one segment without words or times, as a recognizer that gives no times writes it."""
    return Transcript(segments=(TranscriptNode(text=text),) if text else ())


def paced(text: str, at: float = 0.0) -> Transcript:
    """Return a transcript of the words of `text`, one every second from `at` on, each half a second long."""
    return of([(word, at + i, at + i + 0.5) for i, word in enumerate(text.split())])


def run(transcripts: Sequence[object], **params: Any) -> dict[str, Any]:  # noqa: ANN401 - params by name
    """Return the two outputs of the worker, or raise the item's error."""
    item = {"id": "a", "inputs": {"transcripts": [wire_form(t) for t in transcripts]}}  # type: ignore[arg-type]
    consensus.load({})
    [result] = consensus.handle(None, [item], params)
    if "error" in result:
        raise result["error"]
    return {port: from_wire_form(form) for port, form in result["outputs"].items()}


def compared(*transcripts: object, **params: Any) -> tuple[Transcript, WordAgreement]:  # noqa: ANN401 - as `run`
    """Return the consensus transcript and the agreement of `transcripts`."""
    outputs = run(transcripts, **params)
    return outputs["transcript"], outputs["agreement"]


def words_of(transcript: Transcript) -> list[TranscriptNode]:
    """Return the words of a transcript of at most one segment."""
    assert len(transcript.segments) <= 1
    return [word for segment in transcript.segments for word in segment.children]


def table(agreement: WordAgreement) -> list[dict[int, str]]:
    """Return what each recognizer read at each word."""
    rows: list[dict[int, str]] = [{} for _ in agreement.agreement]
    for word, who, text in zip(agreement.word, agreement.recognizer, agreement.text, strict=True):
        rows[word][int(who)] = text
    return rows


@pytest.mark.parametrize("make", [said, paced])
def test_added_words_are_matched_by_the_word_and_not_by_position(make: Any) -> None:  # noqa: ANN401 - a maker
    """`um` that two recognizers add is one word two read, though one of them has another word before it."""
    transcript, agreement = compared(make("go home"), make("go um home"), make("go uh um home"))
    assert transcript.content == "go uh um home"
    assert table(agreement) == [
        {0: "go", 1: "go", 2: "go"},
        {2: "uh"},
        {1: "um", 2: "um"},
        {0: "home", 1: "home", 2: "home"},
    ]
    assert agreement.agreement == pytest.approx([1, 1 / 3, 2 / 3, 1])


@pytest.mark.parametrize("order", itertools.permutations(range(3)))
def test_added_words_are_matched_whichever_recognizer_lacks_them(order: tuple[int, ...]) -> None:
    """The word two recognizers add is one word, listed first or last, though the third has neither addition."""
    texts = ("go home now", "go um home", "go uh um home now")
    transcript, agreement = compared(*(said(texts[i]) for i in order))
    assert transcript.content == "go uh um home now"
    assert agreement.agreement == pytest.approx([1, 1 / 3, 2 / 3, 1, 2 / 3])
    assert agreement.read_by.tolist() == [3, 1, 2, 3, 2]


@pytest.mark.parametrize("texts", itertools.permutations(("we", "we go", "go")))
def test_a_later_recognizer_can_part_two_that_were_taken_for_different(texts: tuple[str, ...]) -> None:
    """`we` and `go` alone look like two readings of one word, until a third recognizer reads both."""
    transcript, agreement = compared(*map(said, texts))
    assert transcript.content == "we go" and agreement.agreement == pytest.approx([2 / 3, 2 / 3])


def test_another_word_at_the_place_of_one_that_two_added_is_a_reading_of_it() -> None:
    """Two recognizers add a word and a third another one there: one word, read by three, that two agree on."""
    transcript, agreement = compared(said("a b"), said("a very b"), said("a really b"), said("a really b"))
    assert transcript.content == "a really b"
    assert table(agreement)[1] == {1: "very", 2: "really", 3: "really"}
    assert (agreement.agreement[1], agreement.read_by[1]) == (0.5, 3)
    assert agreement.agrees.tolist() == [True] * 4 + [False, True, True] + [True] * 4


@pytest.mark.parametrize("make", [said, paced])
@given(texts=st.lists(st.text() | st.text("[]<> ab-'½"), min_size=1, max_size=3))
def test_every_word_of_every_recognizer_is_a_reading(make: Any, texts: list[str]) -> None:  # noqa: ANN401 - a maker
    """Whatever a recognizer wrote, each letter and digit of it is in its readings, in order."""
    _, agreement = compared(*map(make, texts))
    for i, text in enumerate(texts):
        mine = [t for t, who in zip(agreement.text, agreement.recognizer, strict=True) if who == i]
        assert [c for t in mine for c in t if c.isalnum()] == [c for c in text if c.isalnum()]


@pytest.mark.parametrize("make", [said, paced])
def test_words_in_brackets_are_words(make: Any) -> None:  # noqa: ANN401 - a maker
    """A name in brackets, or between two signs, is read like any other: a rule may drop it, the tool does not."""
    assert compared(make("ask [John Smith] now"))[1].text == ("ask", "[John", "Smith]", "now")
    assert compared(make("x < y said John Smith > ok"))[1].agreement.tolist() == [1] * 6


def test_repeated_syllables_and_fillers_keep_their_vote() -> None:
    """A run of one syllable, a repeated word and a filler count like any other word, however often they come."""
    text = "um pa pa pa pa papapapapapapapapapapapapa uh"
    transcript, agreement = compared(said(text), said(text), said("pa pa"))
    assert transcript.content == text
    assert sorted(agreement.agreement.tolist()) == pytest.approx([2 / 3] * 5 + [1, 1])


def test_of_a_repeated_word_the_one_nearest_in_time_is_matched() -> None:
    """The one `no` of a recognizer is matched with the `no` said at that time, by its times and not by its position."""
    said_thrice = of([("no", 1, 1.5), ("no", 5, 5.5), ("no", 9, 9.5)])
    for i, at in enumerate((1.1, 5.1, 9.1)):
        _, agreement = compared(said_thrice, of([("no", at, at + 0.5)]))
        assert [len(row) for row in table(agreement)] == [2 if k == i else 1 for k in range(3)]


def test_a_word_without_a_time_does_not_pull_the_others() -> None:
    """The timed `no` is matched with the `no` said at that time, though its recognizer read another without one."""
    _, agreement = compared(of([("no", 1, 1), ("no", 5, 5), ("no", 20, 20)]), of([("no", 5, 5), ("no", None, None)]))
    assert [len(row) for row in table(agreement)] == [1, 2, 2]


def test_a_recognizer_that_heard_nothing_counts() -> None:
    """Silence is an answer: it lowers the agreement on every word, and changes no word."""
    transcript, agreement = compared(paced("yes please"), paced("yes please"), of([]), said(""))
    assert transcript.content == "yes please"
    assert agreement.compared == 4 and agreement.agreement.tolist() == [0.5, 0.5]


@pytest.mark.parametrize("silent", [[of([])], [said(""), of([])], [said("[...]"), said(" ... ")]])
def test_no_speech_is_an_empty_transcript(silent: list[Transcript]) -> None:
    """With no word from any recognizer there is no segment and no row, and it is not an error."""
    transcript, agreement = compared(*silent)
    assert transcript.segments == () and len(agreement.agreement) == len(agreement.word) == 0
    assert agreement.compared == len(silent)


def test_an_absent_transcript_is_named_and_not_compared() -> None:
    """One that could not be made says nothing about a word: the share is of the others, which keep their places."""
    gone = Absent(cause_class="content", cause="unreadable")
    transcript, agreement = compared(paced("yes"), gone, paced("yes"), of([]))
    assert transcript.content == "yes"
    assert (agreement.transcripts, agreement.compared) == (4, 3)
    assert (agreement.absent_source.tolist(), agreement.absent_cause) == ([1], ("unreadable",))
    assert agreement.recognizer.tolist() == [0, 2] and agreement.agreement == pytest.approx([2 / 3])


def test_absent_transcripts_alone_or_of_the_environment_make_both_outputs_absent() -> None:
    """With none left the outputs are the first absence; one that a rerun may fill is never left out."""
    gone, other = (Absent(cause_class="content", cause=c) for c in ("unreadable", "no-speech"))
    passing = Absent(cause_class="environment", cause="unreadable")
    assert run([gone, other]) == {"transcript": gone, "agreement": gone}
    assert run([paced("yes"), gone, passing]) == {"transcript": passing, "agreement": passing}


def test_no_transcripts_and_different_clocks_are_refused() -> None:
    """There is nothing to compare in an empty list, and times on two clocks do not compare."""
    with pytest.raises(ContentFault, match="at least one"):
        run([])
    with pytest.raises(ContentFault, match="more than one clock"):
        run([paced("yes"), of([("yes", 0, 1)], clock="other")])


def test_a_word_without_a_time_gets_none() -> None:
    """A word no recognizer timed has no span, between words that have one, and its spreads are missing."""
    transcript, agreement = compared(of([("a", 1, 2), ("b", None, None), ("c", 3, 4)]), said("a b c"))
    assert [w.span for w in words_of(transcript)] == [_span(1, 2), None, _span(3, 4)]
    assert agreement.timed_by.tolist() == [1, 0, 1]
    assert numpy.isnan(agreement.start_spread_s).all() and numpy.isnan(agreement.end_spread_s).all()
    untimed, _ = compared(said("a b"), said("a"))
    assert untimed.extent is None and [w.span for w in words_of(untimed)] == [None, None]


def test_the_time_of_a_segment_is_not_that_of_its_words() -> None:
    """A segment that is not divided into words times none of them."""
    segment = TranscriptNode(text="good day", span=_span(1, 9))
    transcript, agreement = compared(Transcript(segments=(segment,), extent=_span(0, 10), time_step_ns=1))
    assert [w.span for w in words_of(transcript)] == [None, None] and agreement.timed_by.tolist() == [0, 0]


def test_times_are_medians_and_their_spread_is_told() -> None:
    """A word starts at the median start and ends at the median end; the readings keep each recognizer's own."""
    rows = [("hi", 1.0, 1.4), ("Hi", 1.1, 1.5), ("hi,", 3.0, 3.4)]
    transcript, agreement = compared(*(of([row]) for row in rows))
    assert words_of(transcript)[0].span == _span(1.1, 1.5)
    assert agreement.start_spread_s == pytest.approx([2.0]) and agreement.end_spread_s == pytest.approx([2.0])
    assert agreement.span == tuple(_span(a, b) for _, a, b in rows)
    assert agreement.text == ("hi", "Hi", "hi,") and agreement.confidence.tolist() == [0.5] * 3


def test_times_that_contradict_the_order_of_the_words_are_put_in_order() -> None:
    """Words whose median times run backward share the median of their times, so that a later word is never earlier."""
    transcript, agreement = compared(of([("a", 5, 6), ("b", 1, 2), ("c", 8, 9)]))
    assert [w.span for w in words_of(transcript)] == [_span(3, 4), _span(3, 4), _span(8, 9)]
    assert agreement.span[:2] == (_span(5, 6), _span(1, 2))


def test_how_far_a_time_was_moved_is_told() -> None:
    """Two speakers at once, one written after the other: their words are moved, and `moved_s` says how far."""
    rows = [(f"{who}{i}", i, i + 0.5) for who in "ab" for i in range(3)]
    transcript, agreement = compared(of(rows), of(rows))
    starts = [w.span.start_ns / SECOND for w in words_of(transcript) if w.span is not None]
    assert starts == [0, 1, 1, 1, 1, 2]
    assert agreement.moved_s.tolist() == [0, 0, 1, 1, 0, 0]
    assert set(agreement.start_spread_s.tolist()) == {0.0}


def test_a_median_a_width_and_a_missing_time_are_not_moves() -> None:
    """A word at the median of its times, or read over `point_width_s`, was not moved; one without a time has none."""
    _, agreement = compared(of([("a", 1, 1), ("b", None, None)]), of([("a", 3, 3)]), point_width_s=1.0)
    assert agreement.moved_s.tolist() == [0, pytest.approx(NAN, nan_ok=True)]


def test_an_instant_stays_one_unless_a_width_is_asked_for() -> None:
    """A word timed as one instant is one; with `point_width_s` it is read over that width, inside the recording."""
    given = of([("a", 0.1, 0.1), ("b", 5, 5), ("c", 10, 10)], extent_s=10)
    assert [w.span for w in words_of(compared(given)[0])] == [_span(0.1, 0.1), _span(5, 5), _span(10, 10)]
    wide, agreement = compared(given, point_width_s=1.0)
    assert [w.span for w in words_of(wide)] == [_span(0, 1), _span(4.5, 5.5), _span(9, 10)]
    assert agreement.span[0] == _span(0.1, 0.1)
    short = of([("a", 0.1, 0.1)], extent_s=0.4)
    assert words_of(compared(short, point_width_s=1.0)[0])[0].span == _span(0, 0.4)


def test_letters_of_a_script_without_spaces_are_compared() -> None:
    """Recognizers that cut Chinese into words of other lengths agree on what they both read."""
    first = of([("你好", 1, 2), ("世界。", 2, 3)])
    second = of([("你", 1, 1.4), ("好世", 1.4, 2.4), ("界", 2.4, 3)])
    transcript, agreement = compared(first, second, said("你们好，世界"))
    assert transcript.content == "你们好世界"
    assert agreement.agreement == pytest.approx([1, 1 / 3, 1, 1, 1])


def test_a_compound_agrees_with_its_parts() -> None:
    """`ice-cream` agrees with `ice cream`, and the words are written as the most recognizers wrote them."""
    transcript, agreement = compared(said("ice-cream, 3.5 pounds"), said("ice cream 3.5 pounds"), said("ice cream"))
    assert transcript.content == "ice cream 3.5 pounds"
    assert agreement.agreement == pytest.approx([1, 1, 2 / 3, 2 / 3, 2 / 3])


def test_a_compound_timed_in_parts_is_written_as_its_recognizer_wrote_it() -> None:
    """The parts of `yellow-billed` have a time each, and no space comes between them."""
    parts = tuple(TranscriptNode(text=t, span=_span(i, i + 1)) for i, t in enumerate(("yellow", "-billed", "duck")))
    given = Transcript(
        segments=(TranscriptNode(text="yellow-billed duck", children=parts),), extent=_span(0, 9), time_step_ns=1
    )
    assert compared(given)[0].content == "yellow-billed duck"


@pytest.mark.parametrize(
    ("languages", "language"),
    [(["en", None], "en"), (["en", "en"], "en"), (["en", "fr"], "und"), ([None, None], None), (["en", "und"], "und")],
)
def test_the_language_is_the_one_they_name(languages: list[str | None], language: str | None) -> None:
    """The transcript is in the language the recognizers name, and `und` when they name two."""
    found, _ = compared(*(of([("a", 0, 1)], language=code) for code in languages))
    assert found.language == language


def test_one_transcript_is_its_own_consensus() -> None:
    """A list of one gives its words and times back, each with an agreement of 1."""
    given = paced("“Well, it is late.”")
    transcript, agreement = compared(given)
    assert transcript.content == given.content
    assert [(w.text, w.span) for w in words_of(transcript)] == [(w.text, w.span) for w in words_of(given)]
    assert set(agreement.agreement.tolist()) == {1.0}


def test_equal_votes_go_to_the_first_in_the_list() -> None:
    """The one thing the order of the list decides: the word, and how it is written, among those as many read."""
    for first, second in itertools.permutations(("Cat", "hat")):
        transcript, agreement = compared(said(first), said(second))
        assert transcript.content == first and agreement.agreement.tolist() == [0.5]
    assert compared(said("Cat"), said("cat"))[0].content == "Cat"


def test_a_pipeline_can_make_its_rules_from_the_outputs() -> None:
    """Words two of three read, each at the times of the recognizer trusted most, need no recognizer again."""
    transcript, agreement = compared(paced("so um we go"), paced("so we go", at=0.1), paced("so we know", at=0.2))
    enough = numpy.flatnonzero(agreement.agreement >= 0.5)
    own = {
        int(word): span
        for word, who, span in zip(agreement.word, agreement.recognizer, agreement.span, strict=True)
        if who == 1
    }
    kept = [(words_of(transcript)[i].text, own[int(i)]) for i in enough]
    assert kept == [("so", _span(0.1, 0.6)), ("we", _span(1.1, 1.6)), ("go", _span(2.1, 2.6))]


# Four words in up to three transcripts of up to six: enough for every kind of tie. Times may contradict the order.
_TIMES = st.none() | st.tuples(st.integers(0, 90), st.integers(0, 9))
_ROWS = st.lists(st.tuples(st.sampled_from(["a", "b", "c", "a-b"]), _TIMES), max_size=6)


def _drawn(rows: list[tuple[str, tuple[int, int] | None]]) -> Transcript:
    return of([(t, None, None) if at is None else (t, at[0], at[0] + at[1]) for t, at in rows])


@given(st.lists(_ROWS, min_size=1, max_size=4), st.randoms(use_true_random=False))
def test_the_order_of_the_list_decides_only_ties(drawn: list[Any], random: Any) -> None:  # noqa: ANN401 - hypothesis
    """Listed in another order, each recognizer reads the same at the same words, with the same shares and times."""
    order = list(range(len(drawn)))
    random.shuffle(order)
    held = [_drawn(rows) for rows in drawn]
    (one, first), (other, second) = compared(*held), compared(*(held[i] for i in order))

    def told(agreement: WordAgreement, place: Sequence[int]) -> list[list[tuple[str, Any]]]:
        rows = zip(agreement.word, agreement.recognizer, agreement.text, agreement.span, strict=True)
        # Two transcripts that are the same cannot be told apart, so a reading is named by its transcript's content.
        named = sorted((int(w), str(drawn[place[r]]), t, str(s)) for w, r, t, s in rows)
        return [[row[1:] for row in group] for _, group in itertools.groupby(named, key=lambda row: row[0])]  # type: ignore[misc]

    assert told(first, range(len(drawn))) == told(second, order)
    assert first.agreement.tolist() == second.agreement.tolist()
    assert [w.span for w in words_of(one)] == [w.span for w in words_of(other)]


@given(st.lists(_ROWS, min_size=1, max_size=4))
def test_every_reading_is_kept_once_in_order_and_times_are_in_order(drawn: list[Any]) -> None:
    """No word is lost, doubled or moved, a word is timed when somebody timed it, and times stay inside in order."""
    transcript, agreement = compared(*(_drawn(rows) for rows in drawn))
    for i, rows in enumerate(drawn):
        mine = [t for t, who in zip(agreement.text, agreement.recognizer, strict=True) if who == i]
        assert "".join(mine) == "".join(t for t, _ in rows)
    words = words_of(transcript)
    assert [w.span is not None for w in words] == (agreement.timed_by > 0).tolist()
    spans = [w.span for w in words if w.span is not None]
    assert [s.start_ns for s in spans] == sorted(s.start_ns for s in spans)
    assert [s.end_ns for s in spans] == sorted(s.end_ns for s in spans)
    assert all(0 <= s.start_ns <= s.end_ns <= EXTENT_S * SECOND for s in spans)


@pytest.mark.parametrize("order", itertools.permutations(range(3)))
def test_equally_good_alignments_are_chosen_without_regard_to_the_order_of_the_list(order: tuple[int, ...]) -> None:
    """`b` can stand with the one `b` or beside the other `a`; which it is does not depend on who is listed first."""
    texts = ("a", "a b", "b c")

    def read(places: Sequence[int]) -> list[dict[int, str]]:
        found = table(compared(*(said(texts[i]) for i in places))[1])
        return [{places[who]: text for who, text in row.items()} for row in found]

    assert read(order) == read(range(3))


def _fewest(first: str, second: str) -> int:
    row = [alignment.GAP * j for j in range(len(second) + 1)]
    for i, a in enumerate(first, 1):
        new = [alignment.GAP * i]
        for j, b in enumerate(second, 1):
            new.append(
                min(row[j - 1] + (a != b) * alignment.SUBSTITUTION, row[j] + alignment.GAP, new[-1] + alignment.GAP)
            )
        row = new
    return row[-1]


@given(st.text("abc", max_size=9), st.text("abc", max_size=9))
def test_two_transcripts_are_aligned_at_the_least_cost(first: str, second: str) -> None:
    """The costs of the columns of two transcripts sum to the least there is, by a table written out in full."""
    columns = alignment.align([list(first), list(second)], [[None] * len(first), [None] * len(second)])
    cost = sum(
        alignment.GAP if i < 0 or j < 0 else alignment.SUBSTITUTION * (first[i] != second[j]) for i, j in columns
    )
    assert cost == _fewest(first, second)


def test_the_table_takes_less_than_a_byte_a_cell() -> None:
    """Memory for a long recording: two bits for each pair of words, not a number."""
    count = 4000
    keys = [[str(i % 97) for i in range(count)], [str(i % 97) for i in range(count) if i % 10]]
    tracemalloc.start()
    alignment.align(keys, [[None] * len(k) for k in keys])
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < len(keys[0]) * len(keys[1])


def _cost(columns: Sequence[Mapping[int, str]], count: int) -> int:
    pairs = [(c.get(a), c.get(b)) for c in columns for a, b in itertools.combinations(range(count), 2)]
    return sum(0 if x == y else alignment.GAP if None in (x, y) else alignment.SUBSTITUTION for x, y in pairs)


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda c: f"{len(c['heard'])}-recognizers")
def test_the_consensus_is_1x_s_or_aligned_at_a_lower_cost(case: dict[str, Any]) -> None:
    """Two recognizers give what 1.x gave: words, shares, times and spreads. Three do too, unless 1.x aligned worse."""
    heard, old = case["heard"], case["words"]
    transcript, agreement = compared(*(of([(t, a, b) for t, a, b in rows]) for rows in heard))
    theirs = [{int(who): text for who, text in word[1].items()} for word in old]
    if table(agreement) != theirs:
        assert len(heard) > 2
        assert _cost(table(agreement), len(heard)) <= _cost(theirs, len(heard))
        return
    words = words_of(transcript)
    assert [w.text for w in words] == [word[0] for word in old]
    assert agreement.agreement == pytest.approx([word[2] for word in old])
    spans = [w.span for w in words if w.span is not None]
    assert [(s.start_ns / SECOND, s.end_ns / SECOND) for s in spans] == [pytest.approx(word[3]) for word in old]
    several = agreement.timed_by > 1
    for column, held in enumerate((agreement.start_spread_s, agreement.end_spread_s), 4):
        assert held[several] == pytest.approx(numpy.array([word[column] for word in old])[several])
