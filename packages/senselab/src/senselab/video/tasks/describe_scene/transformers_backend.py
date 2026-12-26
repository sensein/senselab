"""Backend `transformers` of `video.describe_scene`: Qwen3-VL in the `video-transformers` env, on cuda, mps or cpu."""

from importlib import resources

from senselab_core.kernel.declare import Env, backend

from senselab.deterministic import LAUNCH_VARIABLES
from senselab.device_memory import stated_bytes
from senselab.multimodal.backend import FRAMES, ROWS, WINDOWING, worker_sources
from senselab.video.tasks.describe_scene.describe import QWEN3_VL, SHARED
from senselab.video.tasks.describe_scene.transformers import WORKER_MODULE

_DETERMINISTIC = "senselab.deterministic"
MEMORY_SOURCE = "data/device_memory/describe_scene_transformers.yaml"


@backend(
    task="video.describe_scene",
    name="transformers",
    version="2",
    stack="transformers",
    env=Env.isolated("video-transformers"),
    models=(QWEN3_VL,),
    devices=("cuda", "mps", "cpu"),
    load_stub={"stub": True, "device": "cpu"},
    batch_invariant=False,
    output_affecting=("batch_formation",),
    launch_variables=LAUNCH_VARIABLES,
    device_memory_bytes=stated_bytes(resources.files("senselab").joinpath(MEMORY_SOURCE)),
    data_sources=(MEMORY_SOURCE,),
    reads_clips=True,
    worker=WORKER_MODULE,
    worker_sources=worker_sources(WORKER_MODULE, *SHARED, _DETERMINISTIC, FRAMES, ROWS, WINDOWING),
)
class Transformers:
    """Qwen3-VL by transformers, greedy, each item alone; its replies are validated, not constrained."""
