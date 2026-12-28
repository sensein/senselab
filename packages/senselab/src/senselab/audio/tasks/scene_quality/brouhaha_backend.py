"""Backend `brouhaha` of `audio.scene_quality`: Brouhaha in its locked isolated env."""

from pathlib import Path

from senselab_core.kernel.declare import Env, backend

from senselab.audio.tasks.isolated_host import ISOLATED_CUDA_CPU
from senselab.audio.tasks.scene_quality.brouhaha import EXPECTED_RATE, MIN_INPUT_NS, MODEL_ID, WORKER_MODULE

_HERE = Path(__file__).parent
_WORKER_SOURCES = {
    WORKER_MODULE: str(_HERE / "brouhaha.py"),
    "senselab.audio.tasks.classify.common": str(_HERE.parent / "classify" / "common.py"),
    "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
}


@backend(
    task="audio.scene_quality",
    name="brouhaha",
    version="2",
    audio_channels=1,
    audio_rate=EXPECTED_RATE,
    stack="brouhaha",
    env=Env.isolated("brouhaha"),
    models=(MODEL_ID,),
    worker=WORKER_MODULE,
    worker_sources=_WORKER_SOURCES,
    min_input_ns=MIN_INPUT_NS,
    **{**ISOLATED_CUDA_CPU, "precision": {"cuda": "float32", "cpu": "float32"}},
)
class Brouhaha:
    """Brouhaha over the pinned catalogue model it is called with: voice activity, SNR and C50 of each frame."""
