"""Backend `transformers` of `audio.vocal_affect`: a WavLM regression model in the host env."""

from senselab_core.kernel.declare import backend

from senselab.audio.tasks.classify.transformers_backend import SPEECH_HOST
from senselab.audio.tasks.vocal_affect.api import SETTINGS_FILE
from senselab.audio.tasks.vocal_affect.transformers import MODEL_ID, WORKER_MODULE


@backend(
    task="audio.vocal_affect",
    models=(MODEL_ID,),
    worker=WORKER_MODULE,
    **{**SPEECH_HOST, "data_sources": (*SPEECH_HOST["data_sources"], SETTINGS_FILE)},
)
class Transformers:
    """The pinned catalogue model it is called with, over windows that are scored alone."""
