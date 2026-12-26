"""`text.disfluencies`: filled pauses, repetitions, cut-off words and prolongations."""

import math
from typing import Any

import pytest
from conversation_fixture import Line, column, of, run, said
from senselab.text.tasks.conversation import disfluencies


def _found(*lines: Line, **params: Any) -> dict[str, Any]:  # noqa: ANN401
    return run(disfluencies, said(*lines), **params)


@pytest.mark.logic
def test_a_filled_pause_has_its_family_place_and_the_silences_around_it() -> None:
    """Case and brackets are ignored; the silence at a turn's edge is missing, and who is heard next is said."""
    out = _found(
        ("A", 0.0, 0.4, "[UH]"),
        ("A", 0.9, 1.5, "the town"),
        ("A", 1.6, 2.0, "Um,"),
        ("B", 2.5, 3.5, "it was small hmm"),
    )
    events = out["disfluencies"]
    assert events.label.tolist() == ["filled_pause_uh", "filled_pause_um", "filled_pause_other"]
    assert column(events, "turn") == [0, 0, 1] and column(events, "word") == [0, 3, 3]
    before, after = column(events, "pause_before_s"), column(events, "pause_after_s")
    assert before[1:] == pytest.approx([0.1, 0.0]) and after[0] == pytest.approx(0.5)
    assert math.isnan(before[0]) and math.isnan(after[1]) and column(events, "speaker_follows") == [1, 1, 0]
    a = of(out["by_speaker"], "A")
    places = ("first", "last", "within", "alone", "before_pause", "after_pause", "before_speaker")
    assert [a[f"filled_pauses_{p}"] for p in places] == [1, 1, 0, 0, 1, 0, 1]
    assert a["filled_pauses_per_100_words"] == 50 and a["filled_pauses_per_min"] == pytest.approx(2 / (1.5 / 60))
    assert of(_found(("A", 0.0, 0.4, "um"))["by_speaker"], "A")["filled_pauses_alone"] == 1


@pytest.mark.logic
@pytest.mark.parametrize(
    ("text", "spans"),
    [
        ("the the town", [(0, 2)]),
        ("in the in the town", [(0, 4)]),
        ("I uh I went", [(0, 2)]),
        ("we went and he went", []),
        ("yeah yeah it is", []),
        ("the town the town the town", [(0, 4), (2, 4)]),
    ],
)
def test_words_said_again_at_once_are_a_repetition(text: str, spans: list[tuple[int, int]]) -> None:
    """The longest repeat is taken at each place; a filled pause between is skipped and an exempt word is not one."""
    events = _found(("A", 0.0, 3.0, text))["disfluencies"]
    kept = [i for i, label in enumerate(events.label) if label == "repetition"]
    assert [(column(events, "word")[i], column(events, "words")[i]) for i in kept] == spans
    assert "repetition" not in _found(("A", 0.0, 3.0, text), repetition_max_words=0)["disfluencies"].label


@pytest.mark.logic
def test_a_word_that_breaks_off_is_a_cutoff() -> None:
    """A trailing dash after a letter breaks off; a hyphen inside a word or alone does not."""
    events = _found(("A", 0.0, 3.0, "wh- well-known basi— -"))["disfluencies"]
    assert events.label.tolist() == ["cutoff", "cutoff"] and column(events, "word") == [0, 2]


@pytest.mark.logic
def test_a_word_far_longer_than_its_speakers_usual_is_prolonged() -> None:
    """The z-score is of the duration per letter; too few words give none."""
    even = [("A", i * 0.4, i * 0.4 + 0.3, w) for i, w in enumerate("cats dogs town coast ships boats".split())]
    more = [("A", 2.4 + i * 0.4, 2.7 + i * 0.4, w) for i, w in enumerate("fish birds trees".split())]
    long = ("A", 3.6, 6.0, "sooo")
    events = _found(*even, *more, long)["disfluencies"]
    assert events.label.tolist() == ["prolongation"] and column(events, "word") == [9]
    assert 2 < column(events, "zscore")[0] <= 3
    assert not len(_found(*even, *more, long, prolongation_min_words=11)["disfluencies"].label)


@pytest.mark.logic
def test_a_backchannel_is_not_searched() -> None:
    """A listener's `um` over speech is no disfluency of a turn, and a speaker with no turn has no rate."""
    out = _found(("A", 0.0, 4.0, "I grew up in a small town by the coast"), ("B", 1.0, 1.3, "hm"))
    assert not len(out["disfluencies"].label)
    b = of(out["by_speaker"], "B")
    assert b["disfluencies"] == 0 and math.isnan(b["disfluencies_per_100_words"])
