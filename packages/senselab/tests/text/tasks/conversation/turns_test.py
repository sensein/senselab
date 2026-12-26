"""`text.turns`: inter-pausal units, backchannels and turns from timed words and who said them."""

import math
from typing import Any

import numpy
import pytest
from conversation_fixture import column, of, rows, run, seconds, turned, words
from hypothesis import example, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab._api.packaged import register
from senselab.text.tasks.conversation import turns
from senselab.text.tasks.conversation.contributions import candidates, rows_for
from senselab.text.tasks.conversation.turns import TurnsParams
from senselab_core.kernel.declare import Registry
from senselab_core.kernel.results import Transcript, TranscriptNode
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault

DECLARED = Registry()
register(DECLARED)
TASKS = ("text.turns", "text.dialogue_acts", "text.disfluencies", "text.turn_markers")


@pytest.mark.logic
def test_a_pause_ends_a_unit_and_not_a_turn() -> None:
    """Words 100 ms apart are one unit and words 300 ms apart two, in one turn; `pause_s` moves the bar."""
    lines = (("A", 0.0, 0.5, "first"), ("A", 0.6, 1.0, "second"), ("A", 1.3, 1.6, "third"))
    out = turned(*lines)
    assert out["units"].start_ns.tolist() == [0, 1_300_000_000] and column(out["units"], "words") == [2, 1]
    assert out["turns"].label.tolist() == ["A"] and column(out["turns"], "speech_s") == pytest.approx([1.3])
    assert [s.text for s in out["transcript"].segments] == ["first second third"]
    assert len(turned(*lines, pause_s=0.4)["units"].label) == 1


@pytest.mark.logic
def test_a_unit_inside_anothers_turn_is_embedded_and_one_that_outlasts_it_takes_the_floor() -> None:
    """An utterance wholly inside A's turn leaves A the floor; one that ends after it opens the next turn."""
    long = ("A", 0.0, 6.0, "so the main thing we learned from the study was that people adapt")
    out = turned(long, ("B", 2.0, 3.0, "no that is wrong"), ("B", 5.5, 7.0, "because they never did"))
    assert out["turns"].label.tolist() == ["A", "B", "B"] and column(out["turns"], "embedded") == [0, 1, 0]
    assert of(out["by_speaker"], "B")["turns"] == 2 and of(out["by_speaker"], "B")["floor_turns"] == 1


@pytest.mark.logic
def test_backchannels_over_speech_and_in_a_pause_take_no_turn() -> None:
    """A lexical response over speech, any short one wholly inside it, and a lexical one in a pause."""
    out = turned(
        ("A", 0.0, 3.0, "I grew up in a small town by the coast"),
        ("B", 1.0, 1.3, "mm-hm"),
        ("B", 1.8, 2.3, "the coast"),
        ("A", 3.5, 4.0, "near the harbour"),
        ("B", 4.1, 4.4, "yeah."),
        ("A", 4.6, 6.0, "and we moved away later"),
    )
    units = out["units"]
    assert column(units, "backchannel") == [float(s == "B") for s in units.label]
    b = of(out["by_speaker"], "B")
    assert (b["backchannels"], b["backchannels_overlapped"], b["turns"]) == (3, 2, 0)
    assert b["backchannels_per_min"] == pytest.approx(30) and math.isnan(b["turn_mean_s"])
    assert out["turns"].label.tolist() == ["A", "B", "B", "B"] and column(units, "turn") == [0, 1, 2, 0, 3, 0]


@pytest.mark.logic
@pytest.mark.parametrize(
    "lines",
    [
        pytest.param(
            (("A", 0.0, 1.5, "Do you like your job?"), ("B", 1.8, 2.1, "Yes."), ("A", 2.5, 4.0, "What do you like?")),
            id="it_answers_a_question",
        ),
        pytest.param(
            (("A", 0.0, 1.5, "Do you like it?"), ("C", 1.7, 5.0, "well I do most days"), ("B", 2.5, 2.8, "yeah")),
            id="it_answers_a_question_another_speaker_is_answering",
        ),
        pytest.param(
            (("A", 0.0, 2.0, "that was the story"), ("B", 2.1, 2.4, "yeah"), ("B", 2.7, 5.0, "I think that is right")),
            id="its_speaker_goes_on",
        ),
        pytest.param(
            (("A", 0.0, 2.0, "that was the story"), ("B", 2.1, 2.4, "nurses"), ("A", 2.7, 5.0, "I think")),
            id="it_is_a_word_of_its_own_in_a_pause",
        ),
    ],
)
def test_a_short_unit_is_a_turn_when(lines: Any) -> None:  # noqa: ANN401 - lines of a conversation
    """A short unit that answers, goes on or says something alone is no backchannel."""
    assert not any(column(turned(*lines)["units"], "backchannel"))


@pytest.mark.logic
def test_a_question_whose_speaker_has_gone_on_is_not_answered_by_a_backchannel() -> None:
    """A asks and starts a new sentence, and B's short response is to that one."""
    asked = ("A", 0.0, 1.5, "Do you like your job?")
    out = turned(asked, ("A", 1.8, 5.0, "because I left mine last year"), ("B", 2.5, 2.8, "yeah"))
    assert column(out["units"], "backchannel") == [0, 0, 1] and out["turns"].label.tolist() == ["A", "B"]


@pytest.mark.logic
def test_backchannel_words_come_from_the_lexicon_a_call_gives() -> None:
    """A list a call gives replaces the packaged one; the name of a list that does not exist is refused."""
    lines = (("A", 0.0, 2.0, "that was the story"), ("B", 2.1, 2.4, "aha"), ("A", 2.7, 5.0, "I think"))
    assert column(turned(*lines)["units"], "backchannel") == [0, 0, 0]
    assert column(turned(*lines, lexicon={"backchannel": ["aha"]})["units"], "backchannel") == [0, 1, 0]
    with pytest.raises(ValidationError, match="no list"):
        TurnsParams(lexicon={"backchannels": ("aha",)})


@pytest.mark.logic
def test_the_summary_of_each_speaker() -> None:
    """Speech, its share, and the length of the turns, in seconds and words."""
    out = turned(
        ("A", 0.0, 2.0, "one two three four"),
        ("B", 3.0, 4.0, "five six seven eight"),
        ("A", 5.0, 9.0, "nine ten eleven twelve thirteen fourteen"),
    )
    a, b = of(out["by_speaker"], "A"), of(out["by_speaker"], "B")
    assert (a["words"], a["turns"], a["speech_s"], a["labelled_s"]) == pytest.approx((10, 2, 6, 6))
    assert (a["speech_share"], a["turns_per_min"]) == pytest.approx((6 / 7, 2 / (9 / 60)))
    assert (a["turn_mean_s"], a["turn_median_s"], a["turn_sd_s"], a["turn_longest_s"]) == pytest.approx(
        (3, 3, 2**0.5, 4)
    )
    assert (a["turn_mean_words"], a["turn_longest_words"]) == (5, 6) and math.isnan(b["turn_sd_s"])


@pytest.mark.logic
def test_diarized_speech_attributes_each_word_to_the_span_it_overlaps_most() -> None:
    """A word takes the span overlapping it most, the nearest when none does, the earlier on a tie."""
    transcript, _ = words(("x", 0.0, 4.0, "one two three four"))
    speakers = rows(*seconds([(0.0, 1.4), (1.4, 3.0)]), ["A", "B"])
    out = run(turns, {"transcript": transcript, "speakers": speakers})
    assert [s.text for s in out["transcript"].segments] == ["one", "two three four"]
    assert of(out["by_speaker"], "B")["labelled_s"] == pytest.approx(1.6)


SHORT = st.tuples(st.integers(0, 40), st.integers(0, 6))
LONG = st.tuples(st.integers(0, 10), st.integers(20, 40))


@pytest.mark.logic
@settings(max_examples=300, deadline=None)
@given(
    spans=st.tuples(st.lists(SHORT, min_size=1, max_size=20), st.lists(LONG, max_size=2)).flatmap(
        lambda drawn: st.permutations([*drawn[0], *drawn[1]])
    ),
    stretches=st.lists(st.tuples(st.integers(0, 60), st.integers(0, 9)), min_size=1, max_size=8),
)
@example(spans=[(0, 40), (2, 4), (2, 4), (10, 4)], stretches=[(1, 5), (3, 2), (11, 2), (50, 3)])
@example(spans=[(8, 2), (2, 2)], stretches=[(5, 2), (20, 0), (0, 0)])
def test_the_search_finds_the_most_overlapping_span(spans: Any, stretches: Any) -> None:  # noqa: ANN401
    """The row found is the best of every row, under long spans over short ones, ties, and stretches in no span."""
    speakers = rows([a for a, _ in spans], [a + n for a, n in spans], ["A"] * len(spans))
    starts, ends = numpy.array([a for a, _ in stretches]), numpy.array([a + n for a, n in stretches])
    if starts.tolist() == speakers.start_ns.tolist() and ends.tolist() == speakers.end_ns.tolist():
        return
    for row, a, b in zip(rows_for(starts, ends, speakers), starts.tolist(), ends.tolist(), strict=True):

        def rank(i: int, a: int = a, b: int = b) -> tuple[int, int, int]:
            s, e = int(speakers.start_ns[i]), int(speakers.end_ns[i])
            return -max(0, min(b, e) - max(a, s)), max(2 * s - a - b, a + b - 2 * e, 0), i

        assert row == min(range(len(spans)), key=rank)


@pytest.mark.logic
def test_of_spans_that_end_together_before_a_word_the_first_row_is_taken() -> None:
    """Rows 0 and 1 end at 9, equally near the word at 11 in no span: row 0 is taken, though row 1 starts first."""
    speakers = rows([2, 1, 2], [9, 9, 6], ["A", "B", "C"])
    assert rows_for(numpy.array([11]), numpy.array([15]), speakers).tolist() == [0]


@pytest.mark.logic
def test_a_long_span_adds_one_comparison_to_each_word_it_covers() -> None:
    """A word is compared with the spans open at it and one on each side, however many the long span covers."""
    n = 500
    starts = numpy.arange(n) * 10
    speakers = rows([*starts.tolist(), 0], [*(starts + 8).tolist(), 10 * n], ["B"] * n + ["A"])
    assert rows_for(starts, starts + 8, speakers).tolist() == list(range(n))
    compared = [len(found) for _, found in candidates(starts, starts + 8, speakers)]
    open_at_once, beside = 2, 2
    assert len(compared) == n and max(compared) <= open_at_once + beside


@pytest.mark.logic
def test_an_empty_transcript_has_no_turns() -> None:
    """No words, no rows; the speakers may be empty too."""
    out = run(turns, {"transcript": Transcript(segments=()), "speakers": rows([], [], [])})
    assert out["transcript"].segments == () and not len(out["turns"].label) and not len(out["by_speaker"].label)


@pytest.mark.logic
def test_words_that_cannot_be_placed_are_content_faults_that_do_not_quote_them() -> None:
    """A word with no time, a stretch not divided into words and words with no speaker are refused."""
    transcript, speakers = words(("A", 0.0, 1.0, "private words"))
    untimed = Transcript(segments=(TranscriptNode(text="private"),))
    whole = transcript.segments[0].model_copy(update={"children": (), "span": transcript.extent})
    undivided = transcript.model_copy(update={"segments": (whole,)})
    for given_transcript, given_speakers, why in (
        (untimed, speakers, "no time"),
        (undivided, speakers, "not divided into words"),
        (transcript, rows([], [], []), "no speaker"),
    ):
        with pytest.raises(ContentFault, match=why) as raised:
            run(turns, {"transcript": given_transcript, "speakers": given_speakers})
        assert "private" not in str(raised.value)


LINES = st.lists(
    st.tuples(
        st.sampled_from("ABC"),
        st.integers(0, 60),
        st.integers(1, 30),
        st.lists(st.sampled_from(["yeah", "mm-hm", "job?", "work.", "coast"]), min_size=1, max_size=5),
    ),
    min_size=1,
    max_size=10,
)


@pytest.mark.logic
@settings(max_examples=60, deadline=None)
@given(LINES)
def test_every_word_is_in_one_turn_and_every_unit_inside_its_own(drawn: Any) -> None:  # noqa: ANN401
    """Turns hold every word once, in time order, and each unit lies in a turn of its speaker."""
    lines = [(s, a / 10, (a + n) / 10, " ".join(w)) for s, a, n, w in drawn]
    out = turned(*lines)
    said = sorted(w for *_, w in drawn for w in w)
    assert sorted(leaf.text for s in out["transcript"].segments for leaf in s.children) == said
    segments = out["transcript"].segments
    assert [(s.span.start_ns, s.span.end_ns) for s in segments] == list(
        zip(out["turns"].start_ns.tolist(), out["turns"].end_ns.tolist(), strict=True)
    )
    units, table = out["units"], out["turns"]
    turn = numpy.array(column(units, "turn"), dtype=int)
    assert (units.label == table.label[turn]).all() and column(units, "backchannel") == [
        column(table, "backchannel")[t] for t in turn
    ]
    assert (table.start_ns[turn] <= units.start_ns).all() and (units.end_ns <= table.end_ns[turn]).all()
    assert sum(column(out["by_speaker"], "words")) == len(said)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(case, id=name)
        for name, case in contract_cases(DECLARED, lock_records=packaged_lock_records("senselab"))
        if name.startswith(TASKS)
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The conversation tasks and their backends satisfy the generated contract."""
    case()
