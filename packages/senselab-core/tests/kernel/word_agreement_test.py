"""`WordAgreement`: its invariants, wire form, comparison, and that a change of clock moves the times in it."""

from collections.abc import Mapping
from typing import cast

import numpy
import pytest
from pydantic import ValidationError
from senselab_core.kernel.time import Span, TimeAnchor, TimeMap, rebind
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.kernel.word_agreement import WordAgreement
from senselab_core.runtime.compare import RunConfigFile, compare
from senselab_core.testing.values import samples_of

pytestmark = pytest.mark.logic
NAN = float("nan")


def _held() -> WordAgreement:
    return cast(WordAgreement, samples_of(WordAgreement)[0])


def test_it_round_trips_with_what_is_missing() -> None:
    """The value survives the wire, a word without a time and an absent transcript included."""
    held = _held()
    assert cast(WordAgreement, from_wire_form(wire_form(held))) == held
    assert held.compared == 2 and held.span[2] is None


def test_no_word_is_a_value() -> None:
    """Recognizers that heard nothing make an agreement without rows."""
    held = _held()
    rows = {
        name: getattr(held, name)[:0] for name in WordAgreement.model_fields if name not in ("format", "transcripts")
    }
    empty = WordAgreement.model_validate(rows | {"transcripts": 2})
    assert cast(WordAgreement, from_wire_form(wire_form(empty))) == empty


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"recognizer": [2, 0, 0]}, "in the order of the words"),
        ({"recognizer": [0, 3, 0]}, "place among the 3 transcripts"),
        ({"recognizer": [0, 1, 0]}, "absent and hold rows"),
        ({"absent_source": [0, 1, 2], "absent_cause": ("unreadable",) * 3}, "absent"),
        ({"agrees": [False, False, True]}, "agreement is the share"),
        ({"timed_by": [2, 1]}, "timed_by counts"),
        ({"end_spread_s": [NAN, NAN]}, "a word has a spread when"),
        ({"start_spread_s": [-0.1, NAN]}, "not negative"),
        ({"moved_s": [-0.1, NAN]}, "not negative"),
        ({"moved_s": [0.0, 0.0]}, "moved_s is NaN"),
        ({"moved_s": [0.0]}, "words differ in length"),
        ({"confidence": [1.1, NAN, 0.8]}, "from 0 to 1"),
        ({"agrees": [1, 1, 0]}, "booleans"),
    ],
)
def test_rows_that_contradict_each_other_are_refused(changes: Mapping[str, object], message: str) -> None:
    """Each count and share is what the readings say, and each refusal names what is wrong."""
    fields = {name: getattr(_held(), name) for name in WordAgreement.model_fields}
    with pytest.raises(ValidationError, match=message):
        WordAgreement.model_validate(fields | dict(changes))


def test_a_change_of_clock_moves_the_times() -> None:
    """The spans of the readings follow the recording to the clock it is read on."""
    old, new = (TimeAnchor(clock_id=c, absolute_start_ns=None) for c in ("c", "d"))
    moved = rebind(_held(), old, new, TimeMap(source="c", target="d", offset_ns=100))
    assert moved.span == (
        Span(start_ns=100, end_ns=110, clock_id="d"),
        Span(start_ns=105, end_ns=115, clock_id="d"),
        None,
    )


def test_two_values_that_differ_in_a_time_or_a_word_are_told_apart() -> None:
    """The comparison names a time, a spread or a share past its threshold and a word that changed."""
    held, thresholds = _held(), RunConfigFile.load().thresholds
    assert compare(wire_form(held), wire_form(held), thresholds).agree
    for name, value in {
        "text": ("Good", "food", "day."),
        "start_spread_s": numpy.array([0.5, NAN]),
        "moved_s": numpy.array([0.5, NAN]),
        "span": (held.span[0], Span(start_ns=5, end_ns=2_000_015, clock_id="c"), None),
        "confidence": numpy.array([0.9, NAN, NAN]),
    }.items():
        other = held.model_copy(update={name: value})
        found = compare(wire_form(held), wire_form(other), thresholds)
        assert not found.agree and all(d.path.startswith(name) for d in found.differences), name
