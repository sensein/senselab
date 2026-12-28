"""Backend `yamnet` of `audio.classify`: YAMNet in its locked TensorFlow env."""

from pathlib import Path

from senselab_core.kernel.declare import Env, backend

from senselab.audio.tasks.classify.yamnet import EXPECTED_RATE, MODEL_ID, WORKER_MODULE

_HERE = Path(__file__).parent
_WORKER_SOURCES = {
    WORKER_MODULE: str(_HERE / "yamnet.py"),
    "senselab.audio.tasks.classify.common": str(_HERE / "common.py"),
    "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
    "senselab.label_names": str(_HERE.parents[2] / "label_names.py"),
}


@backend(
    task="audio.classify",
    name="yamnet",
    version="1",
    audio_channels=1,
    audio_rate=EXPECTED_RATE,
    stack="tensorflow",
    env=Env.isolated("yamnet"),
    models=(MODEL_ID,),
    devices=("cpu",),
    precision={"cpu": "float32"},
    batch_invariant=True,
    worker=WORKER_MODULE,
    load_stub={"stub": True},
    worker_sources=_WORKER_SOURCES,
    supports={"win_length_s": (None,), "hop_length_s": (None,)},
)
class Yamnet:
    """YAMNet over the pinned catalogue mirror of its hub archive; its frames are 0.96 s every 0.48 s."""
