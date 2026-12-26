"""Backend `transformers` of `video.describe_scene`: Qwen3-VL in the `video-transformers` env, on cuda, mps or cpu."""

from senselab_core.kernel.declare import Env, backend

from senselab.multimodal.backend import FRAMES, ROWS, WINDOWING, worker_sources
from senselab.video.tasks.describe_scene.describe import QWEN3_VL, SHARED
from senselab.video.tasks.describe_scene.transformers import WORKER_MODULE


@backend(
    task="video.describe_scene",
    name="transformers",
    version="1",
    stack="transformers",
    env=Env.isolated("video-transformers"),
    models=(QWEN3_VL,),
    devices=("cuda", "mps", "cpu"),
    precision={"cuda": "bfloat16", "mps": "float32", "cpu": "float32"},
    load_stub={"stub": True, "device": "cpu"},
    batch_invariant=False,
    output_affecting=("batch_formation",),
    reads_clips=True,
    worker=WORKER_MODULE,
    worker_sources=worker_sources(WORKER_MODULE, *SHARED, FRAMES, ROWS, WINDOWING),
)
class Transformers:
    """Qwen3-VL by transformers, greedy, each item alone; its replies are validated, not constrained."""
