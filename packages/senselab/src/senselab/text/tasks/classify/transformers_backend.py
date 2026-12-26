"""Backend `transformers` of `text.classify`: a transformers sequence classifier in the host env."""

from senselab_core.kernel.declare import backend

from senselab.audio.tasks.transformers_host import TRANSFORMERS_HOST
from senselab.text.tasks.classify.transformers import EMOTION_MODEL, SENTIMENT_MODEL, WORKER_MODULE


@backend(
    task="text.classify",
    models=(SENTIMENT_MODEL, EMOTION_MODEL),
    worker=WORKER_MODULE,
    **TRANSFORMERS_HOST,
)
class Transformers:
    """A transformers sequence classifier over the pinned catalogue model it is called with; each window alone."""
