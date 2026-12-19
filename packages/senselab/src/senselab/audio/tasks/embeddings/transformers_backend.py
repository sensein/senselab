"""Backend `transformers` of `audio.embeddings`: a transformers audio encoder in the host env."""

from senselab_core.kernel.declare import backend

from senselab.audio.tasks.embeddings.memory import PROFILE_FILE
from senselab.audio.tasks.embeddings.transformers import (
    MIN_INPUT_NS,
    WAV2VEC2_MODEL,
    WHISPER_MODEL,
    WORKER_MODULE,
    TransformersParams,
)
from senselab.audio.tasks.transformers_host import TRANSFORMERS_HOST


@backend(
    task="audio.embeddings",
    models=(WAV2VEC2_MODEL, WHISPER_MODEL),
    worker=WORKER_MODULE,
    min_input_ns=MIN_INPUT_NS,
    params=TransformersParams,
    data_sources=(PROFILE_FILE,),
    **{**TRANSFORMERS_HOST, "version": "3"},
)
class Transformers:
    """A transformers audio encoder over the pinned catalogue model it is called with; each item is encoded alone.

    It gives every `layers` and `pool` of the task.
    """
