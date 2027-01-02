"""Backend `spacy` of `text.syntax`: spaCy's small English pipeline in its isolated env, on the CPU."""

from pathlib import Path

from senselab_core.kernel.declare import Env, backend

from senselab.text.tasks.syntax.common import PARSER
from senselab.text.tasks.syntax.spacy import WORKER_MODULE

MODEL_ID = (
    "https://github.com/explosion/spacy-models/releases/download/"
    "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
)
"""The release wheel of the pipeline, a file at a URL."""
_HERE = Path(__file__).parent


@backend(
    task="text.syntax",
    name="spacy",
    version="1",
    stack="spacy",
    env=Env.isolated("spacy"),
    models=(MODEL_ID,),
    devices=("cpu",),
    precision={"cpu": "float32"},
    worker=WORKER_MODULE,
    worker_sources={
        WORKER_MODULE: str(_HERE / "spacy.py"),
        "senselab.text.tasks.syntax.common": str(_HERE / "common.py"),
        "senselab.text.tasks.syntax.measures": str(_HERE / "measures.py"),
        "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
        "senselab.untimed": str(_HERE.parents[2] / "untimed.py"),
        "senselab.spacy_pipelines": str(_HERE.parents[2] / "spacy_pipelines.py"),
        "senselab.url_files": str(_HERE.parents[2] / "url_files.py"),
        "senselab.url_weights": str(_HERE.parents[2] / "url_weights.py"),
    },
    **PARSER,
)
class Spacy:
    """spaCy's `en_core_web_sm` pipeline from its pinned release wheel, then the measures; each text alone.

    The sentences are the dependency parser's. A text over 1,000,000 characters is a fault of its item.
    """
