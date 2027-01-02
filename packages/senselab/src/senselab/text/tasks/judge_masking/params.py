"""The backend params of the language models of `text.judge_masking`."""

from pydantic import Field
from senselab_core.kernel.declare import BackendParams

from senselab.text.tasks.judge_masking.settings import packaged


class VllmParams(BackendParams):
    """Backend params of `vllm`: how the model is asked."""

    max_new_tokens: int = Field(
        default_factory=lambda: packaged()["vllm"]["max_new_tokens"],
        ge=1,
        description="The most tokens of an answer, its reasoning included. A longer one fails the item. The text and "
        "the answer share the engine's `max_model_len`.",
    )
    template: dict[str, str | bool] = Field(
        default_factory=lambda: packaged()["vllm"]["template"],
        description="What the model's chat template takes besides the message.",
        examples=[{"enable_thinking": True}],
    )
    answer_opens: str | None = Field(
        default_factory=lambda: packaged()["vllm"]["answer_opens"],
        min_length=1,
        description="The mark that a reply's answer follows, for a model that writes its reasoning first. Gemma 4 with "
        "`enable_thinking` needs `<channel|>`; without the mark its replies are refused.",
    )
