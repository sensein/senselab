"""Backend `pyannote` of `audio.diarize`: the pyannote.audio pipeline in its locked isolated env."""

from pathlib import Path

from pydantic import Field
from senselab_core.kernel.declare import BackendParams, Env, backend

from senselab.audio.tasks.speaker_diarization.pyannote import (
    EXPECTED_RATE,
    GROUPING,
    MIN_INPUT_NS,
    MODEL_ID,
    WORKER_MODULE,
)

_HERE = Path(__file__).parent
_WORKER_SOURCES = {
    WORKER_MODULE: str(_HERE / "pyannote.py"),
    "senselab.audio.tasks.speaker_diarization.turns": str(_HERE / "turns.py"),
    "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
}


class PyannoteParams(BackendParams):
    """Backend params of `pyannote`."""

    exclusive: bool = Field(
        default=True, description="Give one speaker at each instant. False: turns overlap where people speak at once."
    )
    clustering_threshold: float = Field(
        default=GROUPING["clustering_threshold"],
        ge=0,
        allow_inf_nan=False,
        description="How far apart two voice prints may be, from 0 to 2, and still start as one speaker. "
        "`evidence_weight` and `speaker_penalty` then correct this start, so a change of it often does nothing; far "
        "above the default, people are merged. pyannote calls it `threshold`.",
    )
    evidence_weight: float = Field(
        default=GROUPING["evidence_weight"],
        ge=0,
        allow_inf_nan=False,
        description="How much each stretch of voice counts when speakers are kept or merged. Raising it keeps more "
        "speakers. pyannote calls it `Fa`.",
    )
    speaker_penalty: float = Field(
        default=GROUPING["speaker_penalty"],
        gt=0,
        allow_inf_nan=False,
        description="What each further speaker costs. Raising it gives fewer speakers. pyannote calls it `Fb`.",
    )
    min_active_ratio: float = Field(
        default=GROUPING["min_active_ratio"],
        ge=0,
        le=1,
        allow_inf_nan=False,
        description="The share of a window that a voice must speak alone to help form the speakers; 0.2 is 2 s of the "
        "model's 10 s. A voice below it in every window goes to the most similar speaker. Raising it leaves out more "
        "short voices.",
    )


@backend(
    task="audio.diarize",
    name="pyannote",
    version="3",
    audio_channels=1,
    audio_rate=EXPECTED_RATE,
    stack="pyannote",
    env=Env.isolated("pyannote"),
    models=(MODEL_ID,),
    params=PyannoteParams,
    devices=("cuda", "mps", "cpu"),
    precision={"cuda": "float32", "mps": "float32", "cpu": "float32"},
    batch_invariant=True,
    worker=WORKER_MODULE,
    load_stub={"stub": True, "device": "cpu"},
    worker_sources=_WORKER_SOURCES,
    min_input_ns=MIN_INPUT_NS,
)
class Pyannote:
    """The pyannote.audio diarization pipeline over the pinned catalogue model it is called with."""
