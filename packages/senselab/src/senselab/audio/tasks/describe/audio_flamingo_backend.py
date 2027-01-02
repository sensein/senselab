"""Backend `audio-flamingo-3` of `audio.describe`: Audio Flamingo 3 by transformers in the host env."""

from senselab_core.kernel.declare import backend
from senselab_core.kernel.variations import Variation

from senselab.audio.tasks.describe.api import SETTINGS_SOURCE
from senselab.audio.tasks.describe.audio_flamingo import MODEL_ID, WORKER_MODULE
from senselab.audio.tasks.describe.reply import EXPECTED_RATE
from senselab.transformers_host import TRANSFORMERS_HOST


@backend(
    task="audio.describe",
    models=(MODEL_ID,),
    worker=WORKER_MODULE,
    audio_channels=1,
    audio_rate=EXPECTED_RATE,
    data_sources=(SETTINGS_SOURCE,),
    varies=(Variation(on="cuda"),),
    **{
        **TRANSFORMERS_HOST,
        "name": "audio-flamingo-3",
        "version": "1",
        "precision": {"cuda": "bfloat16", "cpu": "float32"},
        "batch_invariant": False,
    },
    output_affecting=("batch_formation",),
)
class AudioFlamingo:
    """Audio Flamingo 3 by transformers, greedy, each item alone; a reply cut off at `max_new_tokens` is absent.

    The model is not for commercial use.
    """
