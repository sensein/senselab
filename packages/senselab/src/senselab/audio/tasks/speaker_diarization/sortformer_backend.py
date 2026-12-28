"""Backend `sortformer` of `audio.diarize`: NVIDIA Sortformer in the locked `nemo` env."""

from pathlib import Path

from senselab_core.kernel.declare import Env, backend

from senselab.audio.tasks.isolated_host import ISOLATED_CUDA_CPU
from senselab.audio.tasks.speaker_diarization.sortformer import EXPECTED_RATE, MIN_INPUT_NS, MODEL_ID, WORKER_MODULE

_HERE = Path(__file__).parent
_WORKER_SOURCES = {
    WORKER_MODULE: str(_HERE / "sortformer.py"),
    "senselab.audio.tasks.speaker_diarization.turns": str(_HERE / "turns.py"),
    "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
}


@backend(
    task="audio.diarize",
    name="sortformer",
    version="1",
    audio_channels=1,
    audio_rate=EXPECTED_RATE,
    stack="nemo",
    env=Env.isolated("nemo"),
    models=(MODEL_ID,),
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
