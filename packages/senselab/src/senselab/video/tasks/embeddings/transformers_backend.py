"""Backend `transformers` of `video.embeddings`: a transformers video encoder in the `video-transformers` env."""

from senselab_core.kernel.declare import Env, backend

from senselab.multimodal.backend import FRAMES, worker_sources
from senselab.video.tasks.embeddings.transformers import VJEPA2_VITG, VJEPA2_VITL, WORKER_MODULE

_FLOAT32 = "senselab.float32"


@backend(
    task="video.embeddings",
    name="transformers",
    version="1",
    stack="transformers",
    env=Env.isolated("video-transformers"),
    models=(VJEPA2_VITL, VJEPA2_VITG),
    devices=("cuda", "cpu"),
    precision={"cuda": "float32", "cpu": "float32"},
    load_stub={"stub": True, "device": "cpu"},
    batch_invariant=True,
    reads_clips=True,
    supports={"layers": ("output",), "pool": ("mean",)},
    worker=WORKER_MODULE,
    worker_sources=worker_sources(WORKER_MODULE, FRAMES, _FLOAT32),
)
class Transformers:
    """A transformers video encoder over the pinned catalogue model it is called with; each item is encoded alone.

    A clip is decoded from its span alone, by the frame reader, in the worker.
    """
