"""The task `text.embeddings`: a vector for each text, in the space of the model that produced it."""

from typing import Any, Literal

from pydantic import Field, model_validator
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Embedding, EmbeddingRows
from senselab_core.kernel.signals import Text

from senselab.text.tasks.classify.api import OverlapTokens, check_overlap_of_windows, with_default_overlap


class TextEmbeddingsParams(TaskParams):
    """Params of `text.embeddings`: pooling, normalization, the instruction before a text, and long texts."""

    pool: Literal["mean", "cls", "last", "none"] | None = Field(
        default=None,
        description=(
            "`mean`: the mean over the real tokens of the output layer; `cls`: the first token; `last`: the last real "
            "token; `none`: no pooling, one vector per real token in `tokens`, and `embedding` is `Absent`. When not "
            "given: the model's own, as its repository states it."
        ),
        examples=["cls"],
    )
    normalize: bool | None = Field(
        default=None,
        description=(
            "Divide each vector by its length. When not given: the model's own for a text vector, as its repository "
            "states it, and off for `none`, the token vectors as the model gives them."
        ),
        examples=[False],
    )
    instruction: str | None = Field(
        default=None,
        description=(
            "Text put before each input, as some models advise, such as a task prefix. Vectors made with and without "
            "one, or with different ones, are not to be compared. A text read in windows holds it in the first only."
        ),
        examples=["task: sentence similarity | query: "],
    )
    long_text: Literal["window", "truncate"] = Field(
        default="window",
        description=(
            "A text longer than the model takes is embedded in windows that cover it (`window`), their vectors "
            "combined by their token counts, or on its first window alone (`truncate`)."
        ),
        examples=["truncate"],
    )
    overlap_tokens: OverlapTokens = None

    @model_validator(mode="before")
    @classmethod
    def _defaults(cls, given: Any) -> Any:  # noqa: ANN401 - pydantic's input, checked after
        return with_default_overlap(given)

    @model_validator(mode="after")
    def _overlap_belongs_to_windows(self) -> "TextEmbeddingsParams":
        check_overlap_of_windows(self.long_text, self.overlap_tokens)
        return self


@task(name="text.embeddings", version="1", kind="transform")
class TextEmbeddings:
    """Embed a text in the space of the model that produced it: one `Embedding` for the text, or a turn given as it.

    When `pool` or `normalize` is not given, it is what the model's repository states (`modules.json` and the pooling
    module's `config.json`); a model that states none this task has is refused with a message that says which to give.
    `mean`, `cls` and `last` give one vector in `embedding` and `tokens` is `Absent` (`not-requested`); `none` gives one
    vector per token in `tokens`, the special tokens the model adds included, and `embedding` is `Absent`. The rows of
    a text read in windows are those of each window in turn, so shared and special tokens appear once per window. A
    blank text gives `Absent` (`too-short`) in both.
    Map over the texts of a transcript's turns to get one vector per turn. A text longer than the model takes is
    windowed as `text.classify` windows it, or cut to its first window with `long_text="truncate"`.
    """

    inputs = {"text": Text}
    outputs = {"embedding": Embedding, "tokens": EmbeddingRows}
    Params = TextEmbeddingsParams
