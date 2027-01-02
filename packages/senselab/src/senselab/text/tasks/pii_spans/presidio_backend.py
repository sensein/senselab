"""Backend `presidio` of `text.pii_spans`: Microsoft Presidio with spaCy, in its own locked env, on the CPU."""

from pathlib import Path

from senselab_core.kernel.declare import Env, backend

from senselab.text.tasks.pii_spans.presidio import WORKER_MODULE

MODEL_ID = (
    "https://github.com/explosion/spacy-models/releases/download/"
    "en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl"
)
"""The release wheel of the pipeline, a file at a URL."""
_HERE = Path(__file__).parent


@backend(
    task="text.pii_spans",
    name="presidio",
    version="1",
    stack="presidio",
    env=Env.isolated("presidio"),
    models=(MODEL_ID,),
    worker=WORKER_MODULE,
    worker_sources={
        WORKER_MODULE: str(_HERE / "presidio.py"),
        "senselab.text.tasks.pii_spans.scanning": str(_HERE / "scanning.py"),
        "senselab.text.tasks.pii_spans.engine": str(_HERE / "engine.py"),
        "senselab.text.tasks.pii_spans.coverage": str(_HERE / "coverage.py"),
        "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
        "senselab.spacy_pipelines": str(_HERE.parents[2] / "spacy_pipelines.py"),
        "senselab.url_files": str(_HERE.parents[2] / "url_files.py"),
        "senselab.url_weights": str(_HERE.parents[2] / "url_weights.py"),
    },
    devices=("cpu",),
    precision={"cpu": "float32"},
    load_stub={"stub": True, "device": "cpu"},
    batch_invariant=True,
)
class Presidio:
    """Microsoft Presidio's recognizers and spaCy's `en_core_web_lg`, asked the entity types of 1.x."""
