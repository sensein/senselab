"""Backend `clearvoice` of `audio.enhance`: FRCRN_SE_16K in its locked isolated env."""

from pathlib import Path

from senselab_core.kernel.declare import backend

from senselab.audio.tasks.clearvoice_host import CLEARVOICE_HOST, SHARED_SOURCES
from senselab.audio.tasks.enhancement.clearvoice import MODEL_ID, WORKER_MODULE


@backend(
    task="audio.enhance",
    models=(MODEL_ID,),
    worker=WORKER_MODULE,
    worker_sources={WORKER_MODULE: str(Path(__file__).parent / "clearvoice.py"), **SHARED_SOURCES},
    **CLEARVOICE_HOST,
)
class ClearVoiceEnhance:
    """FRCRN_SE_16K over the pinned catalogue model it is called with, one source per item."""
