"""The task `text.classify`: the scores of a text over a model's labels."""

from collections.abc import Mapping
from typing import Annotated, Any, Literal, Self

from pydantic import Field, model_validator
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.languages import LANGUAGE_FORMS, LanguageCode
from senselab_core.kernel.results import TextSpans
from senselab_core.kernel.signals import Text

OVERLAP_TOKENS = 64
"""The tokens consecutive windows share when a call names none."""

OverlapTokens = Annotated[
    int | None,
    Field(
        ge=0,
        description=(
            f"Tokens each window shares with the one before it, {OVERLAP_TOKENS} when none are given; under the tokens "
            "the model takes. Not taken with `truncate`."
        ),
        examples=[128],
    ),
]
"""The param `overlap_tokens` of a task that reads a long text in windows."""


class LongTextParams(TaskParams):
    """The params of a task that reads a text longer than the model takes in windows, or cuts it to its first."""

    long_text: Literal["window", "truncate"] = "window"
    overlap_tokens: OverlapTokens = None

    @model_validator(mode="before")
    @classmethod
    def _default_overlap(cls, given: Any) -> Any:  # noqa: ANN401 - pydantic's input, checked after
        windowed = isinstance(given, Mapping) and given.get("long_text", "window") == "window"
        if windowed and given.get("overlap_tokens") is None:
            return {**given, "overlap_tokens": OVERLAP_TOKENS}
        return given

    @model_validator(mode="after")
    def _overlap_belongs_to_windows(self) -> Self:
        if self.long_text != "window" and self.overlap_tokens is not None:
            raise ValueError(f"overlap_tokens applies to long_text window, not {self.long_text}")
        return self


class TextClassifyParams(LongTextParams):
    """Params of `text.classify`: the `language`, and how a text longer than the model takes is read."""

    language: LanguageCode | None = Field(
        default=None,
        description=(
            f"The language of the text: {LANGUAGE_FORMS}. Left out, it is that of a transcript that "
            "names it. A language the model is not for is refused; with none known, the result says which was assumed."
        ),
        examples=["en"],
    )
    long_text: Literal["window", "truncate"] = Field(
        default="window",
        description=(
            "A text longer than the model takes is scored in windows that cover it (`window`), or on its first window "
            "alone (`truncate`), when the span of `scores` ends before the text does."
        ),
        examples=["truncate"],
    )


@task(name="text.classify", version="1", kind="transform")
class TextClassify:
    """Score a text against a model's labels (sentiment or emotion): a probability per label, summing to one.

    `scores` is a row per label over the characters scored, in the model's label order: the mean over the windows,
    weighted by their tokens. `windows` is a row per window and label. A blank text has no rows.
    """

    inputs = {"text": Text}
    outputs = {"scores": TextSpans, "windows": TextSpans}
    Params = TextClassifyParams
