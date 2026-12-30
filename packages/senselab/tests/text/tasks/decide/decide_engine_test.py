"""The engine of `text.decide`: what the model reads, the tables of its answers, and every fault of a partial one."""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from senselab.text.tasks.decide import clef, engine
from senselab.untimed import UNTIMED
from senselab_core.kernel.option_probabilities import OptionProbabilities
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.wire import from_wire_form
from senselab_worker.faults import ContentFault

pytestmark = pytest.mark.logic

OUTAGE = {"name": "outage", "type": "noul", "instructions": "Is a service down?", "criteria": None}
TEAM = {"name": "team", "type": "choice", "criteria": {"technical": "Bugs or outages", "billing": "Payments"}}
URGENCY = {"name": "urgency", "type": "score", "criteria": ["Can wait", "This week", "Today"]}
FOUND = {
    "outage": {"true": 0.9, "false": 0.1},
    "team": {"billing": 0.5, "technical": 0.5},
    "urgency": {"0": 0.1, "1": 0.2, "2": 0.7},
}


class _Model:
    def __init__(self, found: Mapping[str, Mapping[str, float]]) -> None:
        self.found = found
        self.read: list[object] = []

    def ask(self, state: object, questions: Sequence[Mapping[str, Any]], limit: int) -> engine.Asked:
        self.read.append(state)
        return engine.Asked(self.found, 7, 90, limit)


def _run(
    found: Mapping[str, Mapping[str, float]],
    *questions: dict[str, Any],
    texts: Sequence[str] = ("orders fail",),
    names: Sequence[str] | None = None,
) -> tuple[dict[str, Any], _Model]:
    model = _Model(found)
    item = {"id": "a", "inputs": {"texts": [PlainText(content=t).model_dump() for t in texts]}}
    params = {"questions": questions, "names": names, "backend_params": {"max_input_tokens": 100}}
    return engine.handle(engine.State(model), [item], params)[0], model


def _rows(result: dict[str, Any], port: str) -> list[tuple[str, str, float]]:
    held = from_wire_form(result["outputs"][port])
    assert isinstance(held, OptionProbabilities)
    return list(zip(held.question, held.option, held.probability.tolist(), strict=True))


def _table(result: dict[str, Any], port: str) -> tuple[list[str], tuple[str, ...], list[list[float]]]:
    held = from_wire_form(result["outputs"][port])
    assert isinstance(held, Intervals) and held.values is not None and held.clock_id == UNTIMED
    return held.label.tolist(), held.value_names, held.values.tolist()


def test_each_option_is_a_row_with_its_question_beside_it() -> None:
    """In the order of the questions; true before false, a choice by name, and the levels from 0."""
    result, _ = _run(FOUND, OUTAGE, TEAM, URGENCY)
    assert _rows(result, "probabilities") == [
        ("outage", "true", 0.9),
        ("outage", "false", 0.1),
        ("team", "billing", 0.5),
        ("team", "technical", 0.5),
        ("urgency", "0", 0.1),
        ("urgency", "1", 0.2),
        ("urgency", "2", 0.7),
    ]


def test_the_most_probable_option_is_given_and_a_tie_has_a_row_for_each() -> None:
    """No option of a tie is taken over the other."""
    result, _ = _run(FOUND, OUTAGE, TEAM, URGENCY)
    assert _rows(result, "answers") == [
        ("outage", "true", 0.9),
        ("team", "billing", 0.5),
        ("team", "technical", 0.5),
        ("urgency", "2", 0.7),
    ]


def test_only_a_score_has_an_expected_level() -> None:
    """The mean of the levels by their probabilities; without a score there is no row."""
    result, _ = _run(FOUND, OUTAGE, URGENCY)
    labels, columns, values = _table(result, "levels")
    assert (labels, columns) == (["urgency"], ("expected_level",))
    assert values[0][0] == pytest.approx(1.6)
    none, _ = _run(FOUND, OUTAGE)
    assert _table(none, "levels") == ([], ("expected_level",), [])
    assert _table(none, "size")[1:] == (("text_tokens", "input_tokens", "max_input_tokens"), [[7.0, 90.0, 100.0]])


@pytest.mark.parametrize(
    "held",
    [
        {},
        {"true": 1.0},
        {"true": 0.5, "false": 0.5, "perhaps": 0.0},
        {"true": math.nan, "false": 0.5},
        {"true": math.inf, "false": 0.0},
        {"true": 1.5, "false": -0.5},
        {"true": 0.5, "false": 0.4},
    ],
)
def test_an_answer_that_is_no_distribution_over_the_options_fails_the_item(held: dict[str, float]) -> None:
    """No probability is made up for one that is missing or no number."""
    result, _ = _run({**FOUND, "outage": held}, TEAM, OUTAGE)
    assert isinstance(result["error"], ContentFault) and "'outage'" in str(result["error"])


def test_one_text_is_read_as_it_is_and_several_under_their_names() -> None:
    """The model reads a plain text or named fields."""
    _, model = _run(FOUND, OUTAGE)
    assert model.read == ["orders fail"]
    _, model = _run(FOUND, OUTAGE, texts=("orders fail", ""), names=("message", "reply"))
    assert model.read == [{"message": "orders fail", "reply": ""}]


@pytest.mark.parametrize(
    "texts, names, why",
    [
        (("a", "b"), None, "one text"),
        ((), None, "one text"),
        (("a",), ("message", "reply"), "2 names"),
        ((" \n",), None, "no word"),
        (("", " "), ("message", "reply"), "no word"),
    ],
)
def test_texts_that_cannot_be_asked_about_fail_the_item(
    texts: tuple[str, ...], names: tuple[str, ...] | None, why: str
) -> None:
    """The model is not asked."""
    result, model = _run(FOUND, OUTAGE, texts=texts, names=names)
    assert isinstance(result["error"], ContentFault) and why in str(result["error"])
    assert not model.read


@pytest.mark.parametrize("given", [{}, {"max_input_tokens": 5, "bogus": 1}])
def test_the_worker_takes_max_input_tokens_and_nothing_else(given: dict[str, int]) -> None:
    """A request without the bound, or with another param, is refused."""
    with pytest.raises(ValueError, match="max_input_tokens"):
        engine.handle(engine.State(_Model(FOUND)), [], {"questions": [OUTAGE], "backend_params": given})


def test_the_stub_answers_each_option_and_refuses_a_text_over_the_limit() -> None:
    """The fake stack keeps the rules of the model."""
    state = clef.load({"stub": True, "device": "cpu"})
    asked = state.model.ask("orders fail", [OUTAGE, TEAM], 100)
    assert engine.answered([OUTAGE, TEAM], asked)["probabilities"]["option"].tolist() == [
        "true",
        "false",
        "billing",
        "technical",
    ]
    with pytest.raises(ContentFault, match="raise max_input_tokens"):
        state.model.ask("orders fail" * 10, [OUTAGE], 100)
