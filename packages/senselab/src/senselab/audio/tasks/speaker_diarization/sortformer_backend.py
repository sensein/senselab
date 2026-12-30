"""Backend `sortformer` of `audio.diarize`: NVIDIA Sortformer in the locked `nemo` env."""

from importlib import resources
from pathlib import Path
from typing import Any, Self

from pydantic import Field, model_validator
from senselab_core.kernel.declare import BackendParams, Env, backend
from senselab_core.runtime.config import load_yaml

from senselab.audio.tasks.isolated_host import ISOLATED_CUDA_CPU
from senselab.audio.tasks.speaker_diarization.sortformer import (
    EXPECTED_RATE,
    MIN_INPUT_NS,
    MODEL_ID,
    STREAMING_MODEL_ID,
    THRESHOLDS,
    WORKER_MODULE,
)

SETTINGS_FILE = "audio/data/diarize_sortformer.yaml"
STREAMING: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(SETTINGS_FILE), "diarize_sortformer.yaml")
_STREAMING_ONLY = f" Of `{STREAMING_MODEL_ID}` only; version 1 reads a recording whole and takes no notice of it."
_HERE = Path(__file__).parent
_WORKER_SOURCES = {
    WORKER_MODULE: str(_HERE / "sortformer.py"),
    "senselab.audio.tasks.speaker_diarization.turns": str(_HERE / "turns.py"),
    "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
}


class SortformerParams(BackendParams):
    """Backend params of `sortformer`."""

    onset: float = Field(
        default=THRESHOLDS["onset"],
        ge=0,
        le=1,
        allow_inf_nan=False,
        description="The model's probability that a speaker talks above which a turn starts. Raising it leaves out "
        "quiet and doubtful turns, and with them a speaker who has no others. Not below `offset`.",
    )
    offset: float = Field(
        default=THRESHOLDS["offset"],
        ge=0,
        le=1,
        allow_inf_nan=False,
        description="The probability below which a turn ends. Raising it ends turns sooner. Not above `onset`, so "
        "give both when `onset` is to be below 0.5 or `offset` above it.",
    )

    chunk_len: int = Field(
        default=STREAMING["chunk_len"],
        ge=1,
        description="The frames of 80 ms that are read at a time." + _STREAMING_ONLY,
    )
    chunk_right_context: int = Field(
        default=STREAMING["chunk_right_context"],
        ge=0,
        description="The frames after a chunk that the model sees with it." + _STREAMING_ONLY,
    )
    fifo_len: int = Field(
        default=STREAMING["fifo_len"],
        ge=0,
        description="The frames of the latest chunks that are kept in a queue." + _STREAMING_ONLY,
    )
    spkcache_update_period: int = Field(
        default=STREAMING["spkcache_update_period"],
        ge=1,
        description="The frames moved from the queue into the speaker cache at a time." + _STREAMING_ONLY,
    )
    spkcache_len: int = Field(
        default=STREAMING["spkcache_len"],
        ge=1,
        description="The frames the speaker cache holds, the model's memory of the voices it has heard. NeMo refuses "
        "too few for its four speakers." + _STREAMING_ONLY,
    )

    @model_validator(mode="after")
    def _ends_below_its_start(self) -> Self:
        if self.offset > self.onset:
            raise ValueError(
                f"`offset` {self.offset} is above `onset` {self.onset} (their defaults are {THRESHOLDS}): "
                "speech between them would start and end at every step"
            )
        return self


@backend(
    task="audio.diarize",
    name="sortformer",
    version="1",
    audio_channels=1,
    audio_rate=EXPECTED_RATE,
    stack="nemo",
    env=Env.isolated("nemo"),
    models=(MODEL_ID, STREAMING_MODEL_ID),
    params=SortformerParams,
    data_sources=(SETTINGS_FILE,),
    worker=WORKER_MODULE,
    worker_sources=_WORKER_SOURCES,
    min_input_ns=MIN_INPUT_NS,
    supports={"num_speakers": (None,), "min_speakers": (None,), "max_speakers": (None,)},
    **ISOLATED_CUDA_CPU,
)
class Sortformer:
    """NVIDIA Sortformer over a pinned catalogue model: up to four speakers, overlapping turns, no speaker hints.

    `nvidia/diar_sortformer_4spk-v1` reads a recording whole and is CC-BY-NC-4.0: not for commercial use.
    `nvidia/diar_streaming_sortformer_4spk-v2` reads it chunk by chunk and is CC-BY-4.0.
    """
