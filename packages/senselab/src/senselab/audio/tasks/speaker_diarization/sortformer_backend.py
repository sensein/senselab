"""Backend `sortformer` of `audio.diarize`: NVIDIA Sortformer in the locked `nemo` env."""

from pathlib import Path
from typing import Self

from pydantic import Field, model_validator
from senselab_core.kernel.declare import BackendParams, Env, backend

from senselab.audio.tasks.isolated_host import ISOLATED_CUDA_CPU
from senselab.audio.tasks.speaker_diarization.sortformer import (
    EXPECTED_RATE,
    MIN_INPUT_NS,
    MODEL_ID,
    THRESHOLDS,
    WORKER_MODULE,
)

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
    models=(MODEL_ID,),
    params=SortformerParams,
    worker=WORKER_MODULE,
    worker_sources=_WORKER_SOURCES,
    min_input_ns=MIN_INPUT_NS,
    supports={"num_speakers": (None,), "min_speakers": (None,), "max_speakers": (None,)},
    **ISOLATED_CUDA_CPU,
)
class Sortformer:
    """NVIDIA Sortformer over the pinned catalogue model: up to four speakers, overlapping turns, no speaker hints.

    The model is CC-BY-NC-4.0: not for commercial use.
    """
