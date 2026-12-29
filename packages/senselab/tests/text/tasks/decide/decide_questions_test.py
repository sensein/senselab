"""The questions of `text.decide`, and the tables made of their probabilities."""

import math
from typing import Any

import pytest
from pydantic import ValidationError
from senselab.text.tasks.decide.api import DecideParams
from senselab.text.tasks.decide.questions import Question, tables
from senselab_worker.faults import ContentFault

pytestmark = pytest.mark.logic

OUTAGE = {"name": "outage", "type": "noul", "instructions": "Is a service down?"}
TEAM = {"name": "team", "type": "choice", "criteria": {"technical": "Bugs or outages", "billing": "Payments"}}
URGENCY = {"name": "urgency", "type": "score", "criteria": ["Can wait", "This week", "Today"]}
FOUND = {
    "outage": {"true": 0.9, "false": 0.1},
    "team": {"billing": 0.5, "technical": 0.5},
    "urgency": {"0": 0.1, "1": 0.2, "2": 0.7},
}


def _questions(*given: dict[str, Any]) -> tuple[Question, ...]:
    return DecideParams.model_validate({"questions": given}).questions


def test_each_option_has_a_row_and_each_question_its_most_probable_one() -> None:
    """A tie goes to the first option by name; only a score has an expected level."""
    made = tables(_questions(OUTAGE, TEAM, URGENCY), FOUND)
    rows, answers = made["probabilities"], made["answers"]
    assert rows.values is not None and answers.values is not None
    assert list(rows.label) == [
        *("outage: true", "outage: false", "team: billing", "team: technical"),
        *("urgency: 0", "urgency: 1", "urgency: 2"),
    ]
    assert rows.values[:, 0].tolist() == [0.9, 0.1, 0.5, 0.5, 0.1, 0.2, 0.7]
    assert list(answers.label) == ["outage: true", "team: billing", "urgency: 2"]
    assert answers.values[:, 0].tolist() == [0.9, 0.5, 0.7]
    assert [math.isnan(v) for v in answers.values[:, 1]] == [True, True, False]
    assert answers.values[2, 1] == pytest.approx(1.6)


@pytest.mark.parametrize(
    "found",
    [
        {},
        {"outage": {"true": 1.0}},
        {"outage": {"true": 0.5, "false": 0.5, "perhaps": 0.0}},
        {"outage": {"true": math.nan, "false": 0.5}},
        {"outage": {"true": math.inf, "false": 0.0}},
        {"outage": {"true": 1.5, "false": -0.5}},
        {"outage": {"true": 0.5, "false": 0.4}},
    ],
)
def test_an_answer_that_is_no_distribution_over_the_options_is_a_fault(found: dict[str, dict[str, float]]) -> None:
    """No probability is made up for one that is missing or no number."""
    with pytest.raises(ContentFault, match="question outage"):
        tables(_questions(OUTAGE), found)


@pytest.mark.parametrize(
    "wrong",
    [
        [],
        [OUTAGE, OUTAGE],
        [{**OUTAGE, "name": "out: age"}],
        [{**OUTAGE, "type": "likert"}],
        [{**OUTAGE, "instructions": ""}],
        [{**OUTAGE, "criteria": {"maybe": "It may be down."}}],
        [{**OUTAGE, "criteria": ["No", "Yes"]}],
        [{**TEAM, "criteria": None}],
        [{**TEAM, "criteria": {"billing": "Payments"}}],
        [{**TEAM, "criteria": {"billing": "Payments", " ": "None"}}],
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
