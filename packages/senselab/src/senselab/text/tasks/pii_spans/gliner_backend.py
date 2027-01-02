"""Backend `gliner` of `text.pii_spans`: NVIDIA's GLiNER PII model in its own locked `gliner` env."""

from importlib import resources
from pathlib import Path

from senselab_core.kernel.declare import Env, backend
from senselab_core.kernel.variations import Variation

from senselab.device_memory import stated_bytes
from senselab.text.tasks.pii_spans.gliner import MODEL_ID, WORKER_MODULE

_HERE = Path(__file__).parent
MEMORY_FILE = "data/device_memory/pii_spans_gliner.yaml"


@backend(
    task="text.pii_spans",
    name="gliner",
    version="1",
    stack="gliner",
    env=Env.isolated("gliner"),
    models=(MODEL_ID,),
    worker=WORKER_MODULE,
    worker_sources={
        WORKER_MODULE: str(_HERE / "gliner.py"),
        "senselab.text.tasks.pii_spans.engine": str(_HERE / "engine.py"),
        "senselab.text.tasks.pii_spans.coverage": str(_HERE / "coverage.py"),
        "senselab.text.tasks.pii_spans.scanning": str(_HERE / "scanning.py"),
        "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
    },
    devices=("cuda", "cpu"),
    precision={"cuda": "float32", "cpu": "float32"},
    device_memory_bytes=stated_bytes(resources.files("senselab").joinpath(MEMORY_FILE)),
    data_sources=(MEMORY_FILE,),
    load_stub={"stub": True, "device": "cpu"},
    batch_invariant=True,
    varies=(Variation(on="cuda"),),
)
class Gliner:
    """NVIDIA's GLiNER PII model, asked the flat HIPAA-18 labels of 1.x, in overlapping windows of its own length."""
