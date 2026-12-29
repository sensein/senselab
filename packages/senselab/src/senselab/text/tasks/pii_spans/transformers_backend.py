"""Backend `transformers` of `text.pii_spans`: a pinned instruction-tuned language model in its locked isolated env."""

from importlib import resources
from pathlib import Path

from senselab_core.kernel.declare import Env, backend

from senselab.device_memory import stated_bytes
from senselab.text.tasks.pii_spans.transformers import MODEL_ID, WORKER_MODULE

MEMORY_FILE = "data/device_memory/pii_spans_transformers.yaml"

_HERE = Path(__file__).parent
_WORKER_SOURCES = {
    WORKER_MODULE: str(_HERE / "transformers.py"),
    "senselab.text.tasks.pii_spans.engine": str(_HERE / "engine.py"),
    "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
}


@backend(
    task="text.pii_spans",
    name="transformers",
    version="2",
    stack="transformers",
    env=Env.isolated("pii-spans"),
    models=(MODEL_ID,),
    worker=WORKER_MODULE,
    worker_sources=_WORKER_SOURCES,
    devices=("cuda",),
    varies_on=("cuda",),
    precision={"cuda": "bfloat16"},
    recorded_precision=True,
    load_stub={"stub": True, "device": "cpu"},
    batch_invariant=True,
    device_memory_bytes=stated_bytes(resources.files("senselab").joinpath(MEMORY_FILE)),
    data_sources=(MEMORY_FILE,),
)
class Transformers:
    """The catalogue's language model answering the profile's prompt with greedy decoding; each item alone."""
