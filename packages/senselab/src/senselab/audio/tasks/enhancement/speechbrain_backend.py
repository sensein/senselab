"""Backend `sepformer` of `audio.enhance`: the SpeechBrain SepFormer in its locked isolated env."""

from pathlib import Path

from pydantic import Field, field_validator
from senselab_core.kernel.declare import BackendParams, Env, backend

from senselab.audio.tasks.enhancement.speechbrain import (
    DEFAULT_SEGMENT_SECONDS,
    DEFAULT_SILENCE_PEAK,
    MIN_INPUT_NS,
    MODEL_ID,
    WORKER_MODULE,
    check_segment_s,
    check_silence_peak,
)
from senselab.audio.tasks.isolated_host import ISOLATED_CUDA_CPU

_HERE = Path(__file__).parent
_WORKER_SOURCES = {
    WORKER_MODULE: str(_HERE / "speechbrain.py"),
    "senselab.audio.tasks.pinned_speechbrain": str(_HERE.parent / "pinned_speechbrain.py"),
    "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
}


class SepformerParams(BackendParams):
    """Backend params of `sepformer`: the `segment_s` an item is cut into and the `silence_peak` of silence."""

    segment_s: float = Field(
        default=DEFAULT_SEGMENT_SECONDS,
        description="Seconds of one segment; a longer item is enhanced in segments, each alone.",
    )
    silence_peak: float = Field(
        default=DEFAULT_SILENCE_PEAK,
        description="Peak amplitude under which the input is silence and the output is exact silence.",
    )

    @field_validator("segment_s", mode="before")
    @classmethod
    def _segment(cls, value: object) -> float:
        return check_segment_s(value)

    @field_validator("silence_peak", mode="before")
    @classmethod
    def _silence(cls, value: object) -> float:
        return check_silence_peak(value)


@backend(
    task="audio.enhance",
    name="sepformer",
    version="1",
    stack="speechbrain",
    env=Env.isolated("speechbrain"),
    models=(MODEL_ID,),
    params=SepformerParams,
    worker=WORKER_MODULE,
    worker_sources=_WORKER_SOURCES,
    min_input_ns=MIN_INPUT_NS,
    **ISOLATED_CUDA_CPU,
)
class Sepformer:
    """The SpeechBrain SepFormer over the pinned catalogue model it is called with, a long item in segments.

    The output is polarity-inverted against the input (correlation about -0.98), as in 1.x.
    """
