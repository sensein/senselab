"""Backends `vllm` and `glimmer` of `text.judge_masking`: two language models, each served by vLLM in its env."""

from importlib import resources

from pydantic import Field
from senselab_core.kernel.declare import BackendParams
from senselab_core.kernel.variations import Variation

from senselab.text.tasks.judge_masking.language_model import WORKER_MODULE
from senselab.text.tasks.judge_masking.settings import SETTINGS_SOURCE, packaged
from senselab.text.tasks.pii_spans.vllm_backend import served_backend, server_config

GLIMMER_ID = "meta-models/Muse-Glimmer-1.5-30B"
VLLM_SERVER = "data/server_settings/judge_masking_vllm.yaml"
GLIMMER_SERVER = "data/server_settings/judge_masking_glimmer.yaml"


class VllmParams(BackendParams):
    """Backend params of `vllm`: how the model is asked."""

    max_new_tokens: int = Field(
        default_factory=lambda: packaged()["vllm"]["max_new_tokens"],
        ge=1,
        description="The most tokens of an answer, its reasoning included. A longer one fails the item. The text and "
        "the answer share the server's `max_model_len`.",
    )
    template: dict[str, str | bool] = Field(
        default_factory=lambda: packaged()["vllm"]["template"],
        description="What the model's chat template takes besides the message.",
        examples=[{"enable_thinking": True}],
    )
    answer_opens: str | None = Field(
        default_factory=lambda: packaged()["vllm"]["answer_opens"],
        min_length=1,
        description="The mark that a reply's answer follows, for a model that writes its reasoning first.",
    )


class GlimmerParams(VllmParams):
    """Backend params of `glimmer`: those of `vllm`, with its own defaults."""

    max_new_tokens: int = Field(
        default_factory=lambda: packaged()["glimmer"]["max_new_tokens"],
        ge=1,
        description=str(VllmParams.model_fields["max_new_tokens"].description),
    )
    template: dict[str, str | bool] = Field(
        default_factory=lambda: packaged()["glimmer"]["template"],
        description="What the model's chat template takes besides the message: how long it reasons, and the date it is "
        "told.",
        examples=[{"reasoning_effort": "low", "current_date": "2026-12-29"}],
    )
    answer_opens: str | None = Field(
        default_factory=lambda: packaged()["glimmer"]["answer_opens"],
        min_length=1,
        description=str(VllmParams.model_fields["answer_opens"].description),
    )


@served_backend(
    "text.judge_masking",
    WORKER_MODULE,
    version="1",
    server=server_config(resources.files("senselab").joinpath(VLLM_SERVER)),
    params=VllmParams,
    data_sources=(SETTINGS_SOURCE, VLLM_SERVER, GLIMMER_SERVER),
    varies=(Variation(on="cuda"),),
)
class Vllm:
    """The catalogue's language model asked for a list of what is left; each text alone."""


@served_backend(
    "text.judge_masking",
    WORKER_MODULE,
    name="glimmer",
    version="1",
    env="vllm-glimmer",
    model=GLIMMER_ID,
    server=server_config(resources.files("senselab").joinpath(GLIMMER_SERVER)),
    params=GlimmerParams,
    data_sources=(SETTINGS_SOURCE, VLLM_SERVER, GLIMMER_SERVER),
    varies=(Variation(on="cuda"),),
)
class Glimmer:
    """Muse Glimmer 1.5 30B asked for the same list, after reasoning; it comes with a use policy."""
