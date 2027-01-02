"""Backend `stanza` of `text.syntax`: Stanza's English parser in its isolated env."""

from pathlib import Path

from senselab_core.kernel.declare import Env, backend

from senselab.text.tasks.syntax.stanza import MODEL_ID, WORKER_MODULE

_HERE = Path(__file__).parent


@backend(
    task="text.syntax",
    name="stanza",
    version="1",
    stack="stanza",
    env=Env.isolated("stanza"),
    models=(MODEL_ID,),
    devices=("cuda", "cpu"),
    precision={"cuda": "float32/tf32-conv", "cpu": "float32"},
    batch_invariant=True,
    load_stub={"stub": True, "device": "cpu"},
    supports={"language": ("en",)},
    worker=WORKER_MODULE,
    worker_sources={
        WORKER_MODULE: str(_HERE / "stanza.py"),
        "senselab.text.tasks.syntax.common": str(_HERE / "common.py"),
        "senselab.text.tasks.syntax.measures": str(_HERE / "measures.py"),
        "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
        "senselab.untimed": str(_HERE.parents[2] / "untimed.py"),
    },
)
class Stanza:
    """Stanza's English parser over the pinned catalogue model, then the measures; each text alone.

    The sentences are the parser's own, so where they end in a text without punctuation is the model's guess.
    """
