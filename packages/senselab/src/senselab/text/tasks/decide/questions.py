"""Typed questions about a text, each with a closed set of answers, and the tables of their probabilities."""

import math
from collections.abc import Mapping, Sequence
from enum import StrEnum

import numpy
from pydantic import Field, model_validator
from senselab_core.kernel.declare import DeclaredParams
from senselab_core.kernel.results import Intervals
from senselab_worker.faults import ContentFault

from senselab.untimed import UNTIMED

NAME = r"^[A-Za-z0-9_-]+$"
"""What a question is named with, so that the label `<question>: <option>` is read in one way."""
SUM_TOLERANCE = 1e-3
"""How far the probabilities of a question may sum from 1: the rounding of a softmax in single precision is under it."""


class Kind(StrEnum):
    """What the answers to a question are."""

    NOUL = "noul"
    CHOICE = "choice"
    SCORE = "score"


NOUL_OPTIONS = ("true", "false")
"""The options of a `noul` question."""


class Question(DeclaredParams):
    """One question: its `type`, what is asked, and its options, with a description each, as the type takes them."""

    name: str = Field(
        pattern=NAME, description="A short name, each once; the labels of the results hold it.", examples=["outage"]
    )
    type: Kind = Field(
        description="`noul`: true or false. `choice`: one of named options. `score`: one of ordered levels.",
        examples=["noul"],
    )
    instructions: str | None = Field(
        default=None,
        min_length=1,
        description="What is asked; the name stands for it when it is left out.",
        examples=["Is a service down?"],
    )
    criteria: dict[str, str] | tuple[str, ...] | None = Field(
        default=None,
        description="The options. For `choice`: a description for each option's name. For `score`: a description of "
        "each level, the lowest first; the levels count from 0. For `noul`: optional descriptions of `true` and "
        "`false`.",
        examples=[{"billing": "Payments or invoices", "technical": "Bugs or outages"}],
    )

    @model_validator(mode="after")
    def _criteria_are_those_of_the_type(self) -> "Question":
        given = self.criteria
        if self.type is Kind.NOUL:
            if given is not None and not (isinstance(given, dict) and given and given.keys() <= set(NOUL_OPTIONS)):
                raise ValueError(f"question {self.name!r}: a noul takes criteria for {list(NOUL_OPTIONS)} alone")
        else:
            form, named = (dict, "options by name") if self.type is Kind.CHOICE else (tuple, "levels in order")
            if not isinstance(given, form) or len(given) < 2:  # noqa: PLR2004 - one option leaves nothing to decide
                raise ValueError(f"question {self.name!r}: a {self.type} takes two or more {named} as criteria")
            if isinstance(given, dict) and any(not option.strip() for option in given):
                raise ValueError(f"question {self.name!r}: an option has no name")
        return self

    @property
    def options(self) -> tuple[str, ...]:
        """The names of the options in the order of the results: true and false, by name, or the levels from 0."""
        if self.type is Kind.NOUL:
            return NOUL_OPTIONS
        assert self.criteria is not None
        return tuple(sorted(self.criteria) if isinstance(self.criteria, dict) else map(str, range(len(self.criteria))))


def _table(labels: Sequence[str], columns: Mapping[str, Sequence[float]]) -> Intervals:
    """Return a table of `columns`, a row per label, about no time."""
    empty = numpy.zeros(len(labels), dtype=numpy.int64)
    return Intervals(
        start_ns=empty,
        end_ns=empty,
        label=numpy.array(labels, dtype=str),
        clock_id=UNTIMED,
        time_step_ns=1,
        value_names=tuple(columns),
        value_units=("1",) * len(columns),
        values=numpy.array(list(columns.values()), dtype=numpy.float64).T,
    )


def named_once(questions: Sequence[Question]) -> None:
    """Check that no two questions have one name.

    Raises:
        ValueError: two have.
    """
    names = [q.name for q in questions]
    if repeated := sorted({n for n in names if names.count(n) > 1}):
        raise ValueError(f"questions are named once each, and {repeated} are repeated")


def tables(questions: Sequence[Question], found: Mapping[str, Mapping[str, float]]) -> dict[str, Intervals]:
    """Return the outputs `probabilities` and `answers` of the probabilities `found`, by question and option.

    `probabilities` is a row per option of each question, labeled `<question>: <option>`. `answers` is a row per
    question, labeled with its most probable option, the first on a tie, with the `probability` of it and the
    `expected_level` of a `score`, NaN for the other types.

    Raises:
        ContentFault: a question or an option has no probability, one is not a finite number from 0 to 1, or those of
            a question do not sum to 1.
    """
    rows: list[tuple[str, float]] = []
    answers: list[tuple[str, float, float]] = []
    for question in questions:
        options, held = question.options, found.get(question.name, {})
        if set(held) != set(options):
            raise ContentFault(f"question {question.name}: the model did not answer for each option, and no other")
        values = [held[option] for option in options]
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
            raise ContentFault(f"question {question.name}: a probability is not a number from 0 to 1")
        if not math.isclose(math.fsum(values), 1, abs_tol=SUM_TOLERANCE):
            raise ContentFault(f"question {question.name}: the probabilities sum to {math.fsum(values):.6g}, not 1")
        rows += [(f"{question.name}: {option}", value) for option, value in zip(options, values, strict=True)]
        top = values.index(max(values))
        level = math.fsum(i * v for i, v in enumerate(values)) if question.type is Kind.SCORE else math.nan
        answers.append((f"{question.name}: {options[top]}", values[top], level))
    return {
        "probabilities": _table([r[0] for r in rows], {"probability": [r[1] for r in rows]}),
        "answers": _table(
            [a[0] for a in answers],
            {"probability": [a[1] for a in answers], "expected_level": [a[2] for a in answers]},
        ),
    }
