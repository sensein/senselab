"""Backend `sepformer` of `audio.enhance`: the SpeechBrain SepFormer in its locked isolated env."""

from pathlib import Path

from pydantic import Field, field_validator, model_validator
from senselab_core.kernel.declare import BackendParams, Env, backend

from senselab.audio.tasks.enhancement.speechbrain import (
    DEFAULT_MEMORY_BUDGET_GB,
    DEFAULT_SILENCE_PEAK,
    EXPECTED_RATE,
    MIN_INPUT_NS,
    MODEL_ID,
    WORKER_MODULE,
    check_memory_budget_gb,
    check_segment_s,
    check_silence_peak,
    segment_samples,
)
from senselab.audio.tasks.isolated_host import ISOLATED_CUDA_CPU

_HERE = Path(__file__).parent
_WORKER_SOURCES = {
    WORKER_MODULE: str(_HERE / "speechbrain.py"),
    "senselab.audio.tasks.enhancement.common": str(_HERE / "common.py"),
    "senselab.audio.tasks.enhancement.data.sepformer_memory": str(_HERE / "data" / "sepformer_memory.py"),
    "senselab.audio.tasks.pinned_speechbrain": str(_HERE.parent / "pinned_speechbrain.py"),
    "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
}


class SepformerParams(BackendParams):
    """Backend params of `sepformer`: the segment an item is cut into, by length or memory, and `silence_peak`."""

    segment_s: float | None = Field(
        default=None,
        description="Seconds of one segment; a longer item is enhanced in segments, each alone. Not with a budget.",
    )
    memory_budget_gb: float | None = Field(
        default=None,
        description=(
            "GB one segment's forward pass may use above the loaded model; the segment is the longest that fits, "
            f"at most the model's limit. Not with segment_s. Neither given: {DEFAULT_MEMORY_BUDGET_GB} GB."
        ),
    )
    silence_peak: float = Field(
        default=DEFAULT_SILENCE_PEAK,
        description="Peak amplitude under which the input is silence and the output is exact silence.",
    )

    @field_validator("segment_s", mode="before")
    @classmethod
    def _segment(cls, value: object) -> float | None:
        return None if value is None else check_segment_s(value)

    @field_validator("memory_budget_gb", mode="before")
    @classmethod
    def _budget(cls, value: object) -> float | None:
        return None if value is None else check_memory_budget_gb(value)

    @model_validator(mode="after")
    def _one_segment_rule(self) -> "SepformerParams":
        segment_samples(self.segment_s, self.memory_budget_gb)
        return self

    @field_validator("silence_peak", mode="before")
    @classmethod
    def _silence(cls, value: object) -> float:
        return check_silence_peak(value)


@backend(
    task="audio.enhance",
    name="sepformer",
    version="2",
    audio_channels=1,
    audio_rate=EXPECTED_RATE,
    stack="speechbrain",
    env=Env.isolated("speechbrain"),
    models=(MODEL_ID,),
    params=SepformerParams,
    worker=WORKER_MODULE,
    worker_sources=_WORKER_SOURCES,
    min_input_ns=MIN_INPUT_NS,
    **{**ISOLATED_CUDA_CPU, "precision": {"cuda": "float32/tf32", "cpu": "float32"}},
)
class Sepformer:
    """The SpeechBrain SepFormer over the pinned catalogue model it is called with, a long item in segments.

    The output is polarity-inverted against the input (correlation about -0.98), as in 1.x.
    """
