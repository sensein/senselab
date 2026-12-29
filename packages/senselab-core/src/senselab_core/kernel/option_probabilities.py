"""The probability of each option of closed questions, one row per question and option."""

from typing import Annotated

import numpy
from pydantic import BeforeValidator, model_validator

from senselab_core.kernel._base import ArrayForm, NonEmptyStr, as_numeric_array, require_finite
from senselab_core.kernel.formats import FormatTag, Formatted


def _probabilities(v: object) -> numpy.ndarray:
    a = require_finite(as_numeric_array(v, 1), "probabilities")
    if numpy.any(a < 0) or numpy.any(a > 1):
        raise ValueError("a probability is from 0 to 1")
    return a


class OptionProbabilities(Formatted):
    """How probable `option` is as the answer to `question`, by row, in the order the questions were asked.

    A question has as many rows as options are listed for it: all of them, or the most probable alone. No option is
    listed twice for one question.
    """

    format: FormatTag = "option-probabilities@1.0"

    question: tuple[NonEmptyStr, ...]
    option: tuple[NonEmptyStr, ...]
    probability: Annotated[
        numpy.ndarray,
        BeforeValidator(_probabilities),
        ArrayForm(("number",), 1, None, "One probability per row, from 0 to 1."),
    ]

    @model_validator(mode="after")
    def _check_rows(self) -> "OptionProbabilities":
        if {len(self.question), len(self.option)} != {len(self.probability)}:
            raise ValueError("the columns differ in length")
        if len(set(zip(self.question, self.option, strict=True))) != len(self.option):
            raise ValueError("an option is listed twice for one question")
        return self
