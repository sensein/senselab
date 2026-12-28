"""Backend `mms` of `audio.align`: MMS-1B-All with a per-language adapter, in the senselab host env."""

from senselab_core.kernel.declare import backend

from senselab.audio.tasks.forced_alignment.mms import EXPECTED_RATE, LANGUAGES, MODEL_ID, WORKER_MODULE
from senselab.transformers_host import TRANSFORMERS_HOST


@backend(
    task="audio.align",
    models=(MODEL_ID,),
    audio_channels=1,
    audio_rate=EXPECTED_RATE,
    worker=WORKER_MODULE,
    supports={"language": (None, *LANGUAGES)},
    **{**TRANSFORMERS_HOST, "name": "mms", "version": "6"},
)
class Mms:
    """MMS-1B-All CTC alignment of each segment's words, a frame a character; not for commercial use (CC-BY-NC-4.0).

    A word holds the frames of its characters, so the silence around it is not part of it; ends come a little early.
    """
