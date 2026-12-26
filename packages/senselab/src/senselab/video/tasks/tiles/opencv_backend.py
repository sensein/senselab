"""Backend `opencv` of `video.tiles`: dark gutters and image seams in numpy, faces with OpenCV's Haar cascade."""

from pydantic import Field
from senselab_core.kernel.declare import BackendParams, Env, backend

from senselab.multimodal.backend import FRAMES, worker_sources
from senselab.video.tasks.tiles.opencv import WORKER_MODULE
from senselab.video.tasks.tiles.settings import SETTINGS_SOURCE, TilesSettings, packaged_settings
from senselab.video.tile_rows import TILE_ROWS


class OpencvParams(BackendParams):
    """Backend params of `opencv`: `settings`, the packaged ones unless given."""

    settings: TilesSettings = Field(default_factory=packaged_settings)


@backend(
    task="video.tiles",
    name="opencv",
    version="1",
    stack="opencv",
    env=Env.isolated("opencv"),
    devices=("cpu",),
    params=OpencvParams,
    batch_invariant=True,
    reads_clips=True,
    load_stub={"stub": True, "device": "cpu"},
    worker=WORKER_MODULE,
    worker_sources=worker_sources(
        WORKER_MODULE, FRAMES, *TILE_ROWS, "senselab.video.tasks.tiles.gutters", "senselab.video.tasks.tiles.splits"
    ),
    data_sources=(SETTINGS_SOURCE,),
)
class Opencv:
    """Tiles from a sample of the video's frames, on the CPU."""
