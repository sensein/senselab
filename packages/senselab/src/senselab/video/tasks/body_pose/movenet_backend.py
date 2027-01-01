"""Backend `movenet` of `video.body_pose`: MoveNet Thunder in its isolated env."""

from pydantic import Field
from senselab_core.kernel.declare import BackendParams, Env

from senselab.video.backend import tile_backend
from senselab.video.tasks.body_pose.boxes import BOXES
from senselab.video.tasks.body_pose.movenet import WORKER_MODULE
from senselab.video.tasks.body_pose.rtmw import WORKER_MODULE as POINTS_MODULE
from senselab.video.tasks.body_pose.settings import SETTINGS_SOURCE, MovenetSettings, packaged_movenet

MODEL_ID = (
    "https://www.kaggle.com/api/v1/models/google/movenet/TfLite/singlepose-thunder-tflite-float16/1/download/4.tflite"
)


class MovenetParams(BackendParams):
    """Backend params of `movenet`: `settings`, the packaged ones unless given."""

    settings: MovenetSettings = Field(default_factory=packaged_movenet)


@tile_backend(
    "video.body_pose",
    WORKER_MODULE,
    SETTINGS_SOURCE,
    name="movenet",
    stack="body-pose",
    imported=(BOXES, POINTS_MODULE, "senselab.url_files", "senselab.url_weights"),
    env=Env.isolated("body-pose"),
    models=(MODEL_ID,),
    devices=("cpu",),
    precision={"cpu": "float32"},
    params=MovenetParams,
)
class Movenet:
    """MoveNet Thunder at 256 by 256 pixels in the box of each person, on the CPU: 17 points of the body, in 2D."""
