"""Backend `transformers` of `text.embeddings`: a transformers encoder in the host env."""

from senselab_core.kernel.declare import backend

from senselab.text.tasks.classify.transformers import SETTINGS_FILE
from senselab.text.tasks.embeddings.transformers import (
    GEMMA_MODEL,
    GRANITE_MODEL,
    HARRIER_MODEL,
    MINILM_MODEL,
    QWEN_MODEL,
    SETTINGS,
    WORKER_MODULE,
)
from senselab.transformers_host import TRANSFORMERS_HOST


@backend(
    task="text.embeddings",
    models=(GEMMA_MODEL, GRANITE_MODEL, MINILM_MODEL, QWEN_MODEL, HARRIER_MODEL),
    worker=WORKER_MODULE,
    data_sources=(SETTINGS_FILE, SETTINGS),
    **TRANSFORMERS_HOST,
)
class Transformers:
    """A transformers encoder over the pinned catalogue model it is called with; each text alone."""
