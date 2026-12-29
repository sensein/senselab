"""Backend `vllm` of `video.describe_scene`: vLLM's engine over Qwen3-VL in the isolated `vllm-video` env."""

from importlib import resources

from pydantic import Field
from senselab_core.kernel.declare import Env, backend
from senselab_core.kernel.variations import Variation

from senselab.multimodal.backend import FRAMES, ROWS, VLLM_ENGINE, WINDOWING, worker_sources
from senselab.multimodal.vllm_settings import LAUNCH_VARIABLES, EngineParams, EngineSettings, engine_settings
from senselab.video.tasks.describe_scene.describe import QWEN3_VL, SHARED
from senselab.video.tasks.describe_scene.vllm import WORKER_MODULE

SETTINGS_SOURCE = "data/server_settings/describe_scene_vllm.yaml"


class VllmParams(EngineParams):
    """Backend params of `vllm`: the engine `settings`, the packaged ones unless given."""

    MODALITY = "image"

    settings: EngineSettings = Field(
        default_factory=lambda: engine_settings(resources.files("senselab").joinpath(SETTINGS_SOURCE))
    )


@backend(
    task="video.describe_scene",
    name="vllm",
    version="2",
    stack="vllm",
    env=Env.isolated("vllm-video"),
    models=(QWEN3_VL,),
    params=VllmParams,
    devices=("cuda",),
    varies=(Variation(on="cuda"),),
    precision={"cuda": "bfloat16"},
    load_stub={"stub": True, "device": "cpu"},
    batch_invariant=False,
    output_affecting=("batch_formation",),
    reads_clips=True,
    launch_variables=LAUNCH_VARIABLES,
    worker=WORKER_MODULE,
    worker_sources=worker_sources(WORKER_MODULE, *SHARED, FRAMES, ROWS, VLLM_ENGINE, WINDOWING),
    data_sources=(SETTINGS_SOURCE,),
)
class Vllm:
    """Qwen3-VL in vLLM's offline engine, greedy, each item alone, its replies constrained to the JSON schema."""
