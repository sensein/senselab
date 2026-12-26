"""The settings of a backend that runs vLLM's offline engine in its worker, read from `data/server_settings/`."""

from importlib.resources.abc import Traversable
from typing import Final, Literal

from pydantic import Field
from senselab_core.kernel.declare import DeclaredParams
from senselab_core.runtime.config import load_yaml

SETTINGS_FORMAT = "server-settings@2.0"
LAUNCH_VARIABLES: Final = {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
"""What the worker of an in-process engine is launched with: the engine core is spawned, never forked."""


class Modalities(DeclaredParams):
    """Items of each modality one request may carry."""

    image: int = Field(ge=0)
    video: int = Field(ge=0)
    audio: int = Field(ge=0)


class EngineSettings(DeclaredParams):
    """The engine's arguments, each named as vLLM names it; `flashinfer_sampler` is its sampler switch."""

    max_model_len: int = Field(ge=1)
    max_num_seqs: int = Field(ge=1)
    gpu_memory_utilization: float = Field(gt=0, le=1)
    kv_cache_dtype: Literal["auto"]
    generation_config: Literal["vllm"]
    limit_mm_per_prompt: Modalities
    enable_prefix_caching: bool
    mm_processor_cache_gb: Literal[0]
    flashinfer_sampler: bool


def engine_settings(path: Traversable) -> EngineSettings:
    """Return the engine settings of the packaged file `path`.

    Raises:
        ValueError: if the file is not a `server-settings@2.0` document of this shape.
    """
    raw = load_yaml(path, path.name)
    if raw.get("format") != SETTINGS_FORMAT:
        raise ValueError(f"{path.name} is tagged {raw.get('format')!r}, not the {SETTINGS_FORMAT} this build reads")
    return EngineSettings.model_validate(raw["settings"])
