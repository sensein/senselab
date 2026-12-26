"""Backend `transformers` of `text.classify`: a transformers sequence classifier in the host env."""

from senselab_core.kernel.declare import backend

from senselab.text.tasks.classify.transformers import EMOTION_MODEL, SENTIMENT_MODEL, SETTINGS_FILE, WORKER_MODULE
from senselab.transformers_host import TRANSFORMERS_HOST


@backend(
    task="text.classify",
    models=(SENTIMENT_MODEL, EMOTION_MODEL),
    worker=WORKER_MODULE,
    data_sources=(SETTINGS_FILE,),
    **{**TRANSFORMERS_HOST, "version": "2"},
)
class Transformers:
    """A transformers sequence classifier over the pinned catalogue model it is called with; each text alone."""
