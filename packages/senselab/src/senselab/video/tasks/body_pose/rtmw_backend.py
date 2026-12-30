"""Backend `rtmw` of `video.body_pose`: RTMW in its isolated env."""

from pydantic import Field
from senselab_core.kernel.declare import BackendParams, Env

from senselab.video.backend import tile_backend
from senselab.video.tasks.body_pose.boxes import BOXES
from senselab.video.tasks.body_pose.rtmw import MODEL_ID, WORKER_MODULE
from senselab.video.tasks.body_pose.settings import SETTINGS_SOURCE, RtmwSettings, packaged_rtmw


class RtmwParams(BackendParams):
    """Backend params of `rtmw`: `settings`, the packaged ones unless given."""

    settings: RtmwSettings = Field(default_factory=packaged_rtmw)


@tile_backend(
    "video.body_pose",
    WORKER_MODULE,
    SETTINGS_SOURCE,
    name="rtmw",
    stack="body-pose",
    imported=(BOXES,),
    env=Env.isolated("body-pose"),
    models=(MODEL_ID,),
    devices=("cpu",),
    precision={"cpu": "float32"},
    params=RtmwParams,
)
class Rtmw:
    """RTMW-l at 384 by 288 pixels in the box of each person, on the CPU: 133 points of body, feet, face, and hands."""
