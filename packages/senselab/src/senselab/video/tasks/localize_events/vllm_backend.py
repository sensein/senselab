"""Backend `vllm` of `video.localize_events`: vLLM's engine over Qwen3-Omni in the isolated `vllm-video` env."""

from importlib import resources

from pydantic import Field
from senselab_core.kernel.declare import MODEL_RATE, Env, backend
from senselab_core.kernel.variations import Variation

from senselab.multimodal.backend import FRAME_NOTES, FRAMES, VLLM_ENGINE, WINDOWING, worker_sources
from senselab.multimodal.vllm_settings import LAUNCH_VARIABLES, EngineParams, EngineSettings, engine_settings
from senselab.video.tasks.localize_events.vllm import EMPTY_OUTPUTS_ALLOWED, MIN_FRAME_PX, QWEN3_OMNI, WORKER_MODULE

SETTINGS_SOURCE = "data/server_settings/localize_events_vllm.yaml"


class VllmParams(EngineParams):
    """Backend params of `vllm`: the engine `settings`, the packaged ones unless given."""

    MODALITY = "video"

    settings: EngineSettings = Field(
        default_factory=lambda: engine_settings(resources.files("senselab").joinpath(SETTINGS_SOURCE))
    )


@backend(
    task="video.localize_events",
    name="vllm",
    version="7",
    audio_channels=1,
    audio_rate=MODEL_RATE,
    stack="vllm",
    env=Env.isolated("vllm-video"),
    models=(QWEN3_OMNI,),
    devices=("cuda",),
    varies=(Variation(on="cuda"),),
    precision={"cuda": "bfloat16"},
    params=VllmParams,
    load_stub={"stub": True, "device": "cpu"},
    batch_invariant=True,
    reads_clips=True,
    min_frame_px=MIN_FRAME_PX,
    empty_outputs_allowed=EMPTY_OUTPUTS_ALLOWED,
    launch_variables=LAUNCH_VARIABLES,
    worker=WORKER_MODULE,
    worker_sources=worker_sources(
        WORKER_MODULE, FRAMES, FRAME_NOTES, VLLM_ENGINE, WINDOWING, "senselab.video.tasks.localize_events.reply"
    ),
    data_sources=(SETTINGS_SOURCE,),
)
class Vllm:
    """Qwen3-Omni's thinker in vLLM's offline engine, greedy, each item alone; a clip is read from its span alone."""
