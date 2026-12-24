"""Backend `vllm` of `video.localize_events`: vLLM's engine over Qwen3-Omni in the isolated `vllm-video` env."""

from functools import cache
from importlib import resources
from typing import Literal

from pydantic import Field
from senselab_core.kernel.declare import BackendParams, DeclaredParams, Env, backend
from senselab_core.runtime.config import load_yaml

from senselab.multimodal.backend import FRAMES, worker_sources
from senselab.video.tasks.localize_events.vllm import QWEN3_OMNI, WORKER_MODULE

SETTINGS_FILE = "localize_events_vllm.yaml"
SETTINGS_FORMAT = "server-settings@2.0"
SETTINGS_SOURCE = f"data/server_settings/{SETTINGS_FILE}"


class Modalities(DeclaredParams):
    """Items of each modality one request may carry."""

    image: int = Field(ge=0)
    video: int = Field(ge=1)
    audio: int = Field(ge=0)


class EngineSettings(DeclaredParams):
    """The engine's arguments, each named as vLLM names it; `flashinfer_sampler` is its sampler switch.

    `mm_processor_cache_gb` is 0: a cached audio item is not given to the processor beside its uncached video, which
    `use_audio_in_video` then refuses, so the cache stays off.
    """

    max_model_len: int = Field(ge=1)
    max_num_seqs: int = Field(ge=1)
    gpu_memory_utilization: float = Field(gt=0, le=1)
    kv_cache_dtype: Literal["auto"]
    generation_config: Literal["vllm"]
    limit_mm_per_prompt: Modalities
    enable_prefix_caching: bool
    mm_processor_cache_gb: Literal[0]
    flashinfer_sampler: bool


@cache
def packaged_engine() -> EngineSettings:
    """Return the packaged engine settings.

    Raises:
        ValueError: if the file is not a `server-settings@2.0` document of this shape.
    """
    raw = load_yaml(resources.files("senselab").joinpath("data", "server_settings", SETTINGS_FILE), SETTINGS_FILE)
    if raw.get("format") != SETTINGS_FORMAT:
        raise ValueError(f"{SETTINGS_FILE} is tagged {raw.get('format')!r}, not the {SETTINGS_FORMAT} this build reads")
    return EngineSettings.model_validate(raw["settings"])


class VllmParams(BackendParams):
    """Backend params of `vllm`: the engine `settings`, the packaged ones unless given."""

    settings: EngineSettings = Field(default_factory=packaged_engine)


@backend(
    task="video.localize_events",
    name="vllm",
    version="1",
    stack="vllm",
    env=Env.isolated("vllm-video"),
    models=(QWEN3_OMNI,),
    devices=("cuda",),
    params=VllmParams,
    load_stub={"stub": True, "device": "cpu"},
    batch_invariant=True,
    reads_clips=True,
    launch_variables={"VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
    worker=WORKER_MODULE,
    worker_sources=worker_sources(
        WORKER_MODULE, FRAMES, "senselab.video.tasks.localize_events.reply", "senselab.signal.tasks.windowing"
    ),
    data_sources=(SETTINGS_SOURCE,),
)
class Vllm:
    """Qwen3-Omni's thinker in vLLM's offline engine, greedy, each item alone; a clip is read from its span alone."""
