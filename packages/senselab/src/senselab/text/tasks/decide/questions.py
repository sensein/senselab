"""The declaration of a typed question about a text: a closed set of answers, described as its type takes them."""

from collections.abc import Sequence
from enum import StrEnum

from pydantic import Field, model_validator
from senselab_core.kernel.declare import DeclaredParams

from senselab.text.tasks.decide.engine import NOUL_OPTIONS


class Kind(StrEnum):
    """What the answers to a question are."""

    NOUL = "noul"
    CHOICE = "choice"
    SCORE = "score"


class Question(DeclaredParams):
    """One question: its `type`, what is asked, and its options, with a description each, as the type takes them."""

    name: str = Field(
        min_length=1, description="A name, each once; the results name the question by it.", examples=["outage"]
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
            return self
        form, named = (dict, "options by name") if self.type is Kind.CHOICE else (tuple, "levels in order")
        if not isinstance(given, form) or len(given) < 2:  # noqa: PLR2004 - one option leaves nothing to choose
            raise ValueError(f"question {self.name!r}: a {self.type} takes two or more {named} as criteria")
        if isinstance(given, dict) and not all(given):
            raise ValueError(f"question {self.name!r}: an option has no name")
        return self


def named_once(questions: Sequence[Question]) -> None:
    """Check that no two questions have one name.

    Raises:
        ValueError: two have.
    """
    names = [q.name for q in questions]
    if repeated := sorted({n for n in names if names.count(n) > 1}):
        raise ValueError(f"questions are named once each, and {repeated} are repeated")
