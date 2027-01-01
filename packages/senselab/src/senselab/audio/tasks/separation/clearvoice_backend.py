"""Backend `clearvoice` of `audio.separate`: MossFormer2_SS_16K in its locked isolated env."""

from pathlib import Path

from senselab_core.kernel.declare import Env, backend

from senselab.audio.tasks.clearvoice import EXPECTED_RATE
from senselab.audio.tasks.separation.clearvoice import MODEL_ID, WORKER_MODULE

_HERE = Path(__file__).parent
_WORKER_SOURCES = {
    WORKER_MODULE: str(_HERE / "clearvoice.py"),
    "senselab.audio.tasks.clearvoice": str(_HERE.parent / "clearvoice.py"),
    "senselab.audio.tasks.enhancement.common": str(_HERE.parent / "enhancement" / "common.py"),
    "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
}


@backend(
    task="audio.separate",
    name="clearvoice",
    version="1",
    audio_channels=1,
    audio_rate=EXPECTED_RATE,
    stack="clearvoice",
    env=Env.isolated("clearvoice"),
    models=(MODEL_ID,),
    worker=WORKER_MODULE,
    worker_sources=_WORKER_SOURCES,
    batch_invariant=True,
    devices=("cuda", "cpu"),
    precision={"cuda": "float32", "cpu": "float32"},
    load_stub={"stub": True, "device": "cpu"},
)
class ClearVoiceSeparate:
    """MossFormer2_SS_16K over the pinned catalogue model it is called with, two sources per item."""
