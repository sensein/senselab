"""`OptionProbabilities`: the rows it takes, those it refuses, and its wire form."""

import math
from typing import Any

import pytest
from pydantic import ValidationError
from senselab_core.kernel.option_probabilities import OptionProbabilities
from senselab_core.kernel.wire import from_wire_form, wire_form

pytestmark = pytest.mark.logic

ROWS: dict[str, Any] = {"question": ["a: b", "a: b", "c"], "option": ["x", "y: z", "x"], "probability": [0.2, 0.8, 1]}


def test_a_name_may_hold_any_character_and_the_rows_survive_their_wire_form() -> None:
    """The question and the option are columns of their own, so nothing is taken apart."""
    held = OptionProbabilities.model_validate(ROWS)
    assert (held.question.tolist(), held.option.tolist()) == (["a: b", "a: b", "c"], ["x", "y: z", "x"])
    assert from_wire_form(wire_form(held)) == held
    none = OptionProbabilities(question=(), option=(), probability=[])
    assert from_wire_form(wire_form(none)) == none


@pytest.mark.parametrize(
    "change",
    [
        {"probability": [0.2, 0.8]},
        {"question": ["a", "a"]},
        {"option": ["x", "x", "x"], "question": ["a", "a", "c"]},
        {"probability": [0.2, math.nan, 1]},
        {"probability": [0.2, 1.1, 1]},
        {"probability": [-0.1, 0.8, 1]},
        {"option": ["x", "", "x"]},
        {"option": [0, 1, 2]},
    ],
)
def test_rows_that_are_no_probabilities_of_options_are_refused(change: dict[str, Any]) -> None:
    """Unequal columns, an option twice, an empty name, a number for a name, or a number that is no probability."""
    with pytest.raises(ValidationError):
        OptionProbabilities.model_validate(ROWS | change)
