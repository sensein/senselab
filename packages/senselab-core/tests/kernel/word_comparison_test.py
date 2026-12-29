"""`WordComparison`: what it refuses, its wire form, and that a change of clock moves the times in it."""

from collections.abc import Mapping
from typing import cast

import pytest
from pydantic import ValidationError
from senselab_core.kernel.time import Span, TimeAnchor, TimeMap, rebind
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.kernel.word_comparison import WordComparison
from senselab_core.runtime.compare import RunConfigFile, compare
from senselab_core.testing.values import samples_of

pytestmark = pytest.mark.logic


def _held() -> WordComparison:
    return cast(WordComparison, samples_of(WordComparison)[0])


def test_it_round_trips_with_and_without_rows() -> None:
    """Also with a word left out, which has no time."""
    held = _held()
    assert held.span[2] is None
    for value in (held, WordComparison(status=(), expected=(), said=(), span=())):
        assert from_wire_form(wire_form(value)) == value


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"said": ("cat", "duck", None)}, "differ in length"),
        ({"expected": (None, "dog", "sat", None)}, "row 0 is as_expected"),
        ({"expected": ("cat", "dog", "sat", "again")}, "row 3 is added"),
        ({"said": ("cat", "duck", "sat", "again")}, "row 2 is left_out"),
        ({"said": ("cat", None, None, "again")}, "row 1 is replaced"),
        ({"span": (Span(start_ns=0, end_ns=1, clock_id="c"),) * 4}, "left out, so it has no span"),
        ({"span": (*(Span(start_ns=0, end_ns=1, clock_id=c) for c in "cd"), None, None)}, "more than one clock"),
        ({"status": ("said",) * 4}, "status"),
    ],
)
def test_rows_that_contradict_each_other_are_refused(changes: Mapping[str, object], message: str) -> None:
    """The words and the time of a row are what its status says."""
    fields = {name: getattr(_held(), name) for name in WordComparison.model_fields}
    with pytest.raises(ValidationError, match=message):
        WordComparison.model_validate(fields | dict(changes))


def test_a_change_of_clock_moves_the_times() -> None:
    """The spans follow the recording to the clock it is read on."""
    old, new = (TimeAnchor(clock_id=c, absolute_start_ns=None) for c in ("c", "d"))
    moved = rebind(_held(), old, new, TimeMap(source="c", target="d", offset_ns=100))
    assert moved.span == (
        Span(start_ns=100, end_ns=110, clock_id="d"),
        Span(start_ns=110, end_ns=120, clock_id="d"),
        None,
        Span(start_ns=120, end_ns=130, clock_id="d"),
    )


def test_two_values_that_differ_in_a_time_or_a_word_are_told_apart() -> None:
    """The comparison names the column."""
    held, thresholds = _held(), RunConfigFile.load().thresholds
    assert compare(wire_form(held), wire_form(held), thresholds).agree
    for name, value in {
        "said": ("cat", "fox", None, "again"),
        "span": (held.span[0], None, None, held.span[3]),
    }.items():
        found = compare(wire_form(held), wire_form(held.model_copy(update={name: value})), thresholds)
        assert not found.agree and all(d.path.startswith(name) for d in found.differences), name


def test_times_apart_by_less_than_the_threshold_are_the_same() -> None:
    """A word's end 1 ns later agrees, 2 ms later it does not."""
    held, thresholds = _held(), RunConfigFile.load().thresholds
    first = held.span[0]
    assert first is not None
    for later_ns, agree in ((1, True), (2_000_000, False)):
        moved = first.model_copy(update={"end_ns": first.end_ns + later_ns})
        other = held.model_copy(update={"span": (moved, *held.span[1:])})
        assert compare(wire_form(held), wire_form(other), thresholds).agree is agree


def test_an_inconsistent_row_is_named_by_its_number_alone() -> None:
    """Neither the message nor pydantic's echo of the input holds a word."""
    with pytest.raises(ValidationError, match="row 0 is added") as raised:
        WordComparison(status=("added",), expected=("Zelvira",), said=("Quonsett",), span=(None,))
    assert "Zelvira" not in str(raised.value) and "Quonsett" not in str(raised.value)
