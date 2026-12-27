"""Backend `opencv` of `video.tiles`: dark gutters and image seams in numpy, faces with OpenCV's Haar cascade."""

from pydantic import Field
from senselab_core.kernel.companions import Companion
from senselab_core.kernel.declare import BackendParams, Env, backend

from senselab.multimodal.backend import FRAMES, worker_sources
from senselab.video.tasks.tiles.opencv import FACES, WORKER_MODULE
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
    companions=(
        Companion(
            role=FACES,
            model=(
                "package:opencv-python-headless==4.14.0.94/cv2/data/haarcascade_frontalface_default.xml"
                "#sha256=0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0"
            ),
        ),
    ),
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
