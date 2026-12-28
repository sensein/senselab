"""Backend `speechbrain` of `audio.embeddings`: the SpeechBrain ECAPA encoder in its locked isolated env."""

from pathlib import Path

from senselab_core.kernel.declare import Env, backend

from senselab.audio.tasks.embeddings.speechbrain import EXPECTED_RATE, MIN_INPUT_NS, MODEL_ID, WORKER_MODULE

_HERE = Path(__file__).parent
_WORKER_SOURCES = {
    WORKER_MODULE: str(_HERE / "speechbrain.py"),
    "senselab.audio.tasks.embeddings.common": str(_HERE / "common.py"),
    "senselab.audio.tasks.pinned_speechbrain": str(_HERE.parent / "pinned_speechbrain.py"),
    "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
}


@backend(
    task="audio.embeddings",
    name="speechbrain",
    version="4",
    audio_channels=1,
    stack="speechbrain",
    env=Env.isolated("speechbrain"),
    models=(MODEL_ID,),
    audio_rate=EXPECTED_RATE,
    worker=WORKER_MODULE,
    worker_sources=_WORKER_SOURCES,
    devices=("cuda", "mps", "cpu"),
    precision={"cuda": "float32/tf32", "mps": "float32", "cpu": "float32"},
    load_stub={"stub": True, "device": "cpu"},
    batch_invariant=True,
    min_input_ns=MIN_INPUT_NS,
    supports={"layers": ("output",), "pool": ("mean",)},
    embedding_purpose="tells-people-apart",
)
class SpeechBrain:
    """The SpeechBrain speaker encoder over the pinned catalogue model it is called with; each item is encoded alone."""
