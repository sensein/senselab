"""The task `text.judge_masking`: the names, dates, and numbers that a masking left in a text."""

import re

from pydantic import Field, field_validator
from senselab_core.kernel.declare import DeclaredParams, TaskParams, task
from senselab_core.kernel.results import TextSpans
from senselab_core.kernel.signals import Text

from senselab.text.tasks.judge_masking.engine import IN_OTHER_CAPITALS, SHAPED_AS_PLACEHOLDERS
from senselab.text.tasks.judge_masking.settings import SETTINGS_SOURCE, packaged


class LeftKind(DeclaredParams):
    """One kind of thing that a masking should have replaced."""

    name: str = Field(min_length=1, pattern=r"^[A-Z][A-Z_]*$", description="The label of a row.", examples=["PERSON"])
    description: str = Field(min_length=1, description="What it covers, as a language model reads it.")
    question: str = Field(min_length=1, description="The yes-or-no question that `clef` answers.")


class JudgeMaskingParams(TaskParams):
    """Params of `text.judge_masking`: what is looked for, and what a placeholder looks like."""

    instruction: str = Field(
        default_factory=lambda: packaged()["task"]["instruction"],
        min_length=1,
        description="What a language model is told, before the kinds and the text. `clef` does not read it.",
    )
    kinds: tuple[LeftKind, ...] = Field(
        default_factory=lambda: tuple(LeftKind(**kind) for kind in packaged()["task"]["kinds"]),
        min_length=1,
        description="The kinds looked for, given whole: each a `name`, a `description`, and a `question`.",
        examples=[
            [
                {
                    "name": "PERSON",
                    "description": "The actual name of a person.",
                    "question": "Does the text state the actual name of a person?",
                }
            ]
        ],
    )
    placeholder: str = Field(
        default_factory=lambda: packaged()["task"]["placeholder"],
        min_length=1,
        description="The regular expression that a placeholder of the masking matches. A placeholder is never left.",
        examples=[r"<[A-Z]+>"],
    )

    @field_validator("placeholder")
    @classmethod
    def _is_a_pattern(cls, value: str) -> str:
        try:
            pattern = re.compile(value)
        except re.error as error:
            raise ValueError(f"placeholder is not a regular expression: {error}") from error
        if pattern.search(""):
            raise ValueError("placeholder matches an empty text; write a pattern that needs a character")
        return value

    @field_validator("kinds")
    @classmethod
    def _names_differ(cls, value: tuple[LeftKind, ...]) -> tuple[LeftKind, ...]:
        names = [kind.name for kind in value]
        if len(set(names)) < len(names):
            raise ValueError("kinds repeat a name; give each kind once")
        return value


@task(
    name="text.judge_masking",
    version="1",
    kind="transform",
    data_sources=(SETTINGS_SOURCE,),
    other_counts={
        SHAPED_AS_PLACEHOLDERS: "entries of the model's list that match the placeholder pattern and have no row",
        IN_OTHER_CAPITALS: "places where something listed stands in other capitals and has no row",
    },
)
class JudgeMasking:
    """Find the names, places, dates, and numbers that a masking left in a text.

    `text` is the masked text, with a placeholder such as `[NAME]` for each thing masked. `left` is a row for each
    place of something left, labeled with its kind. `reasons` has the same rows, labeled with the model's reason, in
    which the words found are replaced by `...`. The text is not changed, and nothing says that it is safe: an empty
    list is no proof that nothing is left. The result holds what was left unmasked, so keep it as private as the text.
    A reply that cannot be read, that holds more than its answer, or that names something that is not in the text,
    fails the item. What a model lists is located in the capitals listed, and in other capitals only when it stands
    nowhere as listed. The note `places_in_other_capitals` counts the places in other capitals that have no row, and
    `entries_shaped_as_placeholders` the entries left out because they match `placeholder`.

    The backend `clef` asks about pieces of the text: its rows are whole pieces, with a `score`, the probability that
    the piece holds that kind, and `reasons` is `Absent` (`not-measured`).
    """

    inputs = {"text": Text}
    outputs = {"left": TextSpans, "reasons": TextSpans}
    Params = JudgeMaskingParams
