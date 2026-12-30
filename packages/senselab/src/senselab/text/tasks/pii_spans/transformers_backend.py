"""Backend `transformers` of `text.pii_spans`: a pinned instruction-tuned language model in its locked isolated env."""

from importlib import resources

from senselab.device_memory import stated_bytes
from senselab.text.tasks.loaded import loaded_backend
from senselab.text.tasks.pii_spans.transformers import MODEL_ID, WORKER_MODULE

MEMORY_FILE = "data/device_memory/pii_spans_transformers.yaml"


@loaded_backend(
    task="text.pii_spans",
    name="transformers",
    version="3",
    env="pii-spans",
    model=MODEL_ID,
    worker=WORKER_MODULE,
    memory_bytes=stated_bytes(resources.files("senselab").joinpath(MEMORY_FILE)),
    data_sources=(MEMORY_FILE,),
)
class Transformers:
    """The catalogue's language model answering the profile's prompt with greedy decoding; each item alone."""
