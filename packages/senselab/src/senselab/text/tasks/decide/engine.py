"""The engine of `text.decide`, shared by its backends; imports numpy, `senselab_worker` and `senselab.item_faults`.

`state_of` makes what the model reads of the texts, `answered` turns the probabilities it gives into the outputs, and
`handle` is the worker entry point: it asks `State.model.ask(state, questions)` once per item.
"""

import math
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault

from senselab.item_faults import per_item

NOUL_OPTIONS = ("true", "false")
"""The options of a `noul` question."""
UNTIMED = "untimed"
"""The clock id of a result about no time, as `senselab.untimed`."""
SUM_TOLERANCE = 1e-3
"""How far the probabilities of a question may sum from 1, above the rounding of a softmax in single precision."""


@dataclass(frozen=True)
class Asked:
    """What a model answered: the probability of each option by question, and the tokens it read.

    `text_tokens` are those of the texts, `input_tokens` those of the whole input, and `limit` the most it takes.
    """

    found: Mapping[str, Mapping[str, float]]
    text_tokens: int
    input_tokens: int
    limit: int


def options_of(question: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the options of `question`: true and false, those of a choice by name, or the levels from 0."""
    if question["type"] == "noul":
        return NOUL_OPTIONS
    criteria = question["criteria"]
    return tuple(sorted(criteria)) if isinstance(criteria, Mapping) else tuple(map(str, range(len(criteria))))


def state_of(texts: Sequence[str], names: Sequence[str] | None) -> str | dict[str, str]:
    """Return what the model reads: the one text as it is, or each of `texts` under its name.

    Raises:
        ContentFault: the texts are not as many as the names, or one without names; or none holds a word.
    """
    if len(texts) != (1 if names is None else len(names)):
        wanted = "one text, or `names` for several" if names is None else f"a text for each of {len(names)} names"
        raise ContentFault(f"{len(texts)} texts were given, not {wanted}")
    if not any(text.strip() for text in texts):
        raise ContentFault("the text holds no word, so there is nothing to answer about")
    return texts[0] if names is None else dict(zip(names, texts, strict=True))


def _checked(name: str, options: Sequence[str], held: Mapping[str, float]) -> list[float]:
    if set(held) != set(options):
        raise ContentFault(f"question {name!r}: the model did not answer for each option, and no other")
    values = [float(held[option]) for option in options]
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
        raise ContentFault(f"question {name!r}: a probability is not a number from 0 to 1")
    if not math.isclose(math.fsum(values), 1, abs_tol=SUM_TOLERANCE):
        raise ContentFault(f"question {name!r}: the probabilities sum to {math.fsum(values):.6g}, not 1")
    return values


def answered(questions: Sequence[Mapping[str, Any]], asked: Asked) -> dict[str, Any]:
    """Return the outputs of `text.decide` in their wire forms.

    Raises:
        ContentFault: a question or an option has no probability, one is not a finite number from 0 to 1, or those of
            a question do not sum to 1.
    """
    rows: list[tuple[str, str, float]] = []
    tops: list[tuple[str, str, float]] = []
    levels: list[tuple[str, list[float]]] = []
    for question in questions:
        name, options = question["name"], options_of(question)
        values = _checked(name, options, asked.found.get(name, {}))
        own = [(name, option, value) for option, value in zip(options, values, strict=True)]
        rows += own
        tops += [row for row in own if row[2] == max(values)]
        if question["type"] == "score":
            levels.append((name, [math.fsum(i * v for i, v in enumerate(values))]))
    size = [float(asked.text_tokens), float(asked.input_tokens), float(asked.limit)]
    return {
        "probabilities": _options(rows),
        "answers": _options(tops),
        "levels": _table(levels, ("expected_level",)),
        "size": _table([("input", size)], ("text_tokens", "input_tokens", "max_input_tokens")),
    }


def _options(rows: Sequence[tuple[str, str, float]]) -> dict[str, Any]:
    return {
        "format": "option-probabilities@1.0",
        "question": numpy.array([r[0] for r in rows], dtype=str),
        "option": numpy.array([r[1] for r in rows], dtype=str),
        "probability": numpy.array([r[2] for r in rows], dtype=numpy.float64),
    }


def _table(rows: Sequence[tuple[str, list[float]]], columns: tuple[str, ...]) -> dict[str, Any]:
    return {
        "format": "intervals@3.0",
        "start_ns": numpy.zeros(len(rows), dtype=numpy.int64),
        "end_ns": numpy.zeros(len(rows), dtype=numpy.int64),
        "label": numpy.array([r[0] for r in rows], dtype=str),
        "clock_id": UNTIMED,
        "time_step_ns": 1,
        "value_names": list(columns),
        "value_units": ["1"] * len(columns),
        "values": numpy.array([r[1] for r in rows], dtype=numpy.float64).reshape(len(rows), len(columns)),
    }


class StubModel:
    """The fake stack's model: its probabilities are set by the characters of the state and of each option."""

    def ask(self, state: str | Mapping[str, str], questions: Sequence[Mapping[str, Any]], limit: int) -> Asked:
        """Return a probability for each option; a token is a character."""
        read = str(state)
        found = {}
        for question in questions:
            options = options_of(question)
            weights = [1 + zlib.crc32(f"{read}/{question['name']}/{option}".encode()) for option in options]
            found[question["name"]] = {o: w / sum(weights) for o, w in zip(options, weights, strict=True)}
        within(len(read), len(read), limit)
        return Asked(found, len(read), len(read), limit)


def within(text_tokens: int, input_tokens: int, limit: int) -> None:
    """Check that the input has no more than `limit` tokens.

    Raises:
        ContentFault: it has more.
    """
    if input_tokens > limit:
        raise ContentFault(
            f"the text has {text_tokens} tokens and with the questions {input_tokens}, over the limit of {limit}: "
            "give a shorter text or fewer questions, or raise max_input_tokens"
        )


@dataclass(frozen=True)
class State:
    """A loaded backend: the model, a stub or a decision model."""

    model: Any  # noqa: ANN401 - a StubModel or a model with its `ask`


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {...}}` per item with the outputs of `text.decide`, or its typed fault.

    `params["backend_params"]` holds `max_input_tokens`, the most tokens the texts and the questions may have.

    Raises:
        ValueError: the backend params are not `max_input_tokens` alone.
    """
    given = params.get("backend_params") or {}
    if set(given) != {"max_input_tokens"}:
        raise ValueError(f"backend params {sorted(given)} are not ['max_input_tokens']")
    questions, limit = params["questions"], int(given["max_input_tokens"])

    def outputs(item: dict[str, Any]) -> dict[str, Any]:
        read = state_of([text["content"] for text in item["inputs"]["texts"]], params.get("names"))
        return answered(questions, state.model.ask(read, questions, limit))

    return per_item(items, injected(params), outputs)
