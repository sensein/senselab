"""Backend `glimmer` of `text.judge_masking`: vLLM's engine over Muse Glimmer in the isolated `vllm-glimmer` env."""

from importlib import resources

from pydantic import Field

from senselab.device_memory import stated_bytes
from senselab.multimodal.glimmer import glimmer_backend
from senselab.multimodal.vllm_settings import EngineSettings, engine_settings
from senselab.text.tasks.judge_masking.glimmer import WORKER_MODULE
from senselab.text.tasks.judge_masking.params import VllmParams
from senselab.text.tasks.judge_masking.settings import SETTINGS_SOURCE, packaged

GLIMMER_ID = "meta-models/Muse-Glimmer-1.5-30B"
GLIMMER_ENGINE = "data/server_settings/judge_masking_glimmer.yaml"
GLIMMER_MEMORY = "data/device_memory/judge_masking_glimmer.yaml"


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
    settings: EngineSettings = Field(
        default_factory=lambda: engine_settings(resources.files("senselab").joinpath(GLIMMER_ENGINE)),
        description="The engine's arguments, each named as vLLM names it.",
    )


@glimmer_backend(
    "text.judge_masking",
    WORKER_MODULE,
    "senselab.text.tasks.judge_masking.engine",
    models=(GLIMMER_ID,),
    params=GlimmerParams,
    batch_invariant=True,
    device_memory_bytes=stated_bytes(resources.files("senselab").joinpath(GLIMMER_MEMORY)),
    data_sources=(SETTINGS_SOURCE, GLIMMER_ENGINE, GLIMMER_MEMORY),
)
class Glimmer:
    """Muse Glimmer 1.5 30B asked for the same list, after reasoning, one text at a time; it has a use policy."""
