"""Backend `transformers` of `video.describe_scene`: Qwen3-VL in the `video-transformers` env, on cuda, mps or cpu."""

from importlib import resources

from pydantic import Field
from senselab_core.kernel.declare import BackendParams, Env, backend
from senselab_core.kernel.variations import Variation

from senselab.deterministic import LAUNCH_VARIABLES
from senselab.device_memory import stated_bytes
from senselab.multimodal.backend import FRAMES, ROWS, WINDOWING, worker_sources
from senselab.video.tasks.describe_scene.describe import QWEN3_VL, SHARED
from senselab.video.tasks.describe_scene.transformers import WORKER_MODULE

_DETERMINISTIC = "senselab.deterministic"
MEMORY_SOURCE = "data/device_memory/describe_scene_transformers.yaml"
FAST_MEMORY_SOURCE = "data/device_memory/describe_scene_transformers_not_deterministic.yaml"


class TransformersParams(BackendParams):
    """Backend params of `transformers`: whether a GPU gives the same frame the same reply in every run."""

    deterministic: bool = Field(
        default=True,
        description="On cuda, use only operations that give the same reply to the same frame in every run, on one kind "
        "of GPU with the locked env. It costs memory, about 20 GB in all against 10 for a 16:9 frame at `long_side_px` "
        "1920 and about twice that for a square one (an estimate), and once warm about 1.7 times the time. Set it to "
        "false for a smaller card; replies may then differ from run to run. "
        "On cpu and mps it changes nothing.",
        examples=[False],
    )

    def needed_device_memory(self, stated: int | None) -> int | None:
        """Return the memory this choice needs for a frame of the default size."""
        if self.deterministic:
            return stated
        return stated_bytes(resources.files("senselab").joinpath(FAST_MEMORY_SOURCE))


@backend(
    task="video.describe_scene",
    name="transformers",
    version="3",
    stack="transformers",
    env=Env.isolated("video-transformers"),
    models=(QWEN3_VL,),
    params=TransformersParams,
    devices=("cuda", "mps", "cpu"),
    varies=(
        Variation(
            on="cuda",
            when={"deterministic": (False,)},
            measured="10 of 16 frames, chosen as hard to decide, did not get one reply in four runs",
        ),
        Variation(on="mps"),
    ),
    precision={"cuda": "bfloat16", "mps": "float32", "cpu": "float32"},
    load_stub={"stub": True, "device": "cpu"},
    batch_invariant=False,
    output_affecting=("batch_formation",),
    launch_variables=LAUNCH_VARIABLES,
    device_memory_bytes=stated_bytes(resources.files("senselab").joinpath(MEMORY_SOURCE)),
    data_sources=(MEMORY_SOURCE, FAST_MEMORY_SOURCE),
    reads_clips=True,
    worker=WORKER_MODULE,
    worker_sources=worker_sources(WORKER_MODULE, *SHARED, _DETERMINISTIC, FRAMES, ROWS, WINDOWING),
)
class Transformers:
    """Qwen3-VL by transformers, greedy, each item alone; its replies are validated, not constrained."""
