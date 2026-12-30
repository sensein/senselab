"""The questions `text.decide` takes, and those it refuses before anything runs."""

from typing import Any

import pytest
from pydantic import ValidationError
from senselab.text.tasks.decide.api import DecideParams

pytestmark = pytest.mark.logic

OUTAGE = {"name": "outage", "type": "noul", "instructions": "Is a service down?"}
TEAM = {"name": "team", "type": "choice", "criteria": {"technical": "Bugs or outages", "billing": "Payments"}}
URGENCY = {"name": "urgency", "type": "score", "criteria": ["Can wait", "This week", "Today"]}


@pytest.mark.parametrize(
    "wrong",
    [
        [],
        [OUTAGE, OUTAGE],
        [{**OUTAGE, "name": ""}],
        [{**OUTAGE, "type": "likert"}],
        [{**OUTAGE, "instructions": ""}],
        [{**OUTAGE, "criteria": {"maybe": "It may be down."}}],
        [{**OUTAGE, "criteria": ["No", "Yes"]}],
        [{**TEAM, "criteria": None}],
        [{**TEAM, "criteria": {"billing": "Payments"}}],
        [{**TEAM, "criteria": {"billing": "Payments", "": "None"}}],
        [{**TEAM, "criteria": ["Payments", "Bugs"]}],
        [{**URGENCY, "criteria": {"0": "Can wait", "1": "Today"}}],
        [{**URGENCY, "criteria": ["Today"]}],
    ],
)
def test_a_question_the_model_cannot_be_asked_is_refused(wrong: list[dict[str, Any]]) -> None:
    """Before anything runs."""
    with pytest.raises(ValidationError):
        DecideParams.model_validate({"questions": wrong})


@pytest.mark.parametrize("names", [[], ["a", "a"], ["a", ""]])
def test_names_of_the_texts_are_given_once_each(names: list[str]) -> None:
    """An empty or a repeated name is refused."""
    with pytest.raises(ValidationError):
        DecideParams.model_validate({"questions": [OUTAGE], "names": names})


def test_a_question_and_an_option_may_be_named_with_any_characters() -> None:
    """The results hold them in columns of their own."""
    given = {**TEAM, "name": "team: first", "criteria": {"a: b": "One", "c d": "Two"}}
    [question] = DecideParams.model_validate({"questions": [given]}).questions
    assert question.name == "team: first"
