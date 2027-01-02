"""Backend `clearvoice` of `audio.separate`: MossFormer2_SS_16K in its locked isolated env."""

from pathlib import Path

from senselab_core.kernel.declare import backend

from senselab.audio.tasks.clearvoice_host import CLEARVOICE_HOST, SHARED_SOURCES
from senselab.audio.tasks.separation.clearvoice import MODEL_ID, WORKER_MODULE


@backend(
    task="audio.separate",
    models=(MODEL_ID,),
    worker=WORKER_MODULE,
    worker_sources={WORKER_MODULE: str(Path(__file__).parent / "clearvoice.py"), **SHARED_SOURCES},
    **CLEARVOICE_HOST,
)
class ClearVoiceSeparate:
    """MossFormer2_SS_16K over the pinned catalogue model it is called with, two sources per item."""
