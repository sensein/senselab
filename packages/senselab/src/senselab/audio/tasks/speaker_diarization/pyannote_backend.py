"""Backend `pyannote` of `audio.diarize`: the pyannote.audio pipeline in its locked isolated env."""

from pathlib import Path

from pydantic import Field
from senselab_core.kernel.declare import BackendParams, Env, backend

from senselab.audio.tasks.speaker_diarization.pyannote import EXPECTED_RATE, MIN_INPUT_NS, MODEL_ID, WORKER_MODULE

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
