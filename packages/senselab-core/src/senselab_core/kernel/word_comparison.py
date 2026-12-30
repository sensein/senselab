"""The words of an expected text beside the words said, one row per place."""

from typing import Literal

from pydantic import ConfigDict, model_validator

from senselab_core.kernel._base import NonEmptyStr
from senselab_core.kernel.formats import FormatTag, Formatted
from senselab_core.kernel.time import Span

Status = Literal["as_expected", "replaced", "left_out", "added"]


class WordComparison(Formatted):
    """What was said of each word of an expected text, and when.

    One row per expected word, and one per said word that stands for none; both texts are in their order. `status` is
    `as_expected` or `replaced` where a said word stands for the expected one, `left_out` where none does, and `added`
    for a said word that stands for none. `expected` and `said` are the words as written: `expected` is None on an
    `added` row, and `said` on a `left_out` one. `span` is the time of the said word, None where there is none.
    """

    model_config = ConfigDict(hide_input_in_errors=True)

    format: FormatTag = "word-comparison@1.0"

    status: tuple[Status, ...]
    expected: tuple[NonEmptyStr | None, ...]
    said: tuple[NonEmptyStr | None, ...]
    span: tuple[Span | None, ...]

    @model_validator(mode="after")
    def _check_rows(self) -> "WordComparison":
        if {len(column) for column in (self.expected, self.said, self.span)} != {len(self.status)}:
            raise ValueError("the columns differ in length")
        for row, (status, expected, said, span) in enumerate(
            zip(self.status, self.expected, self.said, self.span, strict=True)
        ):
            if (expected is None) != (status == "added") or (said is None) != (status == "left_out"):
                raise ValueError(f"row {row} is {status}, which its expected and said words do not fit")
            if said is None and span is not None:
                raise ValueError(f"row {row} is left out, so it has no span")
        if len({span.clock_id for span in self.span if span is not None}) > 1:
            raise ValueError("the spans are on more than one clock")
        return self
