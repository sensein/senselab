"""Backend `transformers` of `audio.embeddings`: a transformers audio encoder in the host env."""

from senselab_core.kernel.declare import backend

from senselab.audio.tasks.embeddings.memory import PROFILE_FILE
from senselab.audio.tasks.embeddings.transformers import (
    EXPECTED_RATE,
    MIN_INPUT_NS,
    WAV2VEC2_MODEL,
    WHISPER_MODEL,
    WORKER_MODULE,
)
from senselab.transformers_host import TRANSFORMERS_HOST


@backend(
    task="audio.embeddings",
    models=(WAV2VEC2_MODEL, WHISPER_MODEL),
    worker=WORKER_MODULE,
    min_input_ns=MIN_INPUT_NS,
    audio_channels=1,
    audio_rate=EXPECTED_RATE,
    data_sources=(PROFILE_FILE,),
    **{**TRANSFORMERS_HOST, "version": "4", "precision": {"cuda": "float32", "cpu": "float32"}},
)
class Transformers:
    """A transformers audio encoder over the pinned catalogue model it is called with; each item is encoded alone.

    It gives every `layers` and `pool` of the task.
    """
