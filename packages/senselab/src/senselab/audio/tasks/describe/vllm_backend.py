"""Backend `vllm` of `audio.describe`: vLLM's engine over Qwen3-Omni in the isolated `vllm-video` env."""

from importlib import resources

from pydantic import Field
from senselab_core.kernel.declare import Env, backend
from senselab_core.kernel.variations import Variation

from senselab.audio.tasks.describe.reply import EXPECTED_RATE
from senselab.audio.tasks.describe.vllm import QWEN3_OMNI, WORKER_MODULE
from senselab.multimodal.backend import VLLM_ENGINE, worker_sources
from senselab.multimodal.vllm_settings import LAUNCH_VARIABLES, EngineParams, EngineSettings, engine_settings

SETTINGS_SOURCE = "data/server_settings/describe_audio_vllm.yaml"


class VllmParams(EngineParams):
    """Backend params of `vllm`: the engine `settings`, the packaged ones unless given."""

    MODALITY = "audio"

    settings: EngineSettings = Field(
        default_factory=lambda: engine_settings(resources.files("senselab").joinpath(SETTINGS_SOURCE))
    )


@backend(
    task="audio.describe",
    name="vllm",
    version="1",
    stack="vllm",
    env=Env.isolated("vllm-video"),
    models=(QWEN3_OMNI,),
    params=VllmParams,
    devices=("cuda",),
    varies=(Variation(on="cuda"),),
    precision={"cuda": "bfloat16"},
    load_stub={"stub": True, "device": "cpu"},
    batch_invariant=True,
    audio_channels=1,
    audio_rate=EXPECTED_RATE,
    launch_variables=LAUNCH_VARIABLES,
    worker=WORKER_MODULE,
    worker_sources=worker_sources(WORKER_MODULE, "senselab.audio.tasks.describe.reply", VLLM_ENGINE),
    data_sources=(SETTINGS_SOURCE,),
)
class Vllm:
    """Qwen3-Omni's thinker in vLLM's offline engine, greedy, each item alone; a cut-off reply is absent."""
