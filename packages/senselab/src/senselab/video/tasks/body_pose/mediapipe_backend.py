"""Backend `mediapipe` of `video.body_pose`: the network of MediaPipe's Pose Landmarker in its isolated env."""

from pydantic import Field
from senselab_core.kernel.declare import BackendParams, Env

from senselab.video.backend import tile_backend
from senselab.video.tasks.body_pose.boxes import BOXES
from senselab.video.tasks.body_pose.mediapipe import MODEL_ID, WORKER_MODULE
from senselab.video.tasks.body_pose.settings import SETTINGS_SOURCE, MediapipeSettings, packaged_mediapipe


class MediapipeParams(BackendParams):
    """Backend params of `mediapipe`: `settings`, the packaged ones unless given."""

    settings: MediapipeSettings = Field(default_factory=packaged_mediapipe)


@tile_backend(
    "video.body_pose",
    WORKER_MODULE,
    SETTINGS_SOURCE,
    imported=(BOXES,),
    name="mediapipe",
    stack="body-pose",
    env=Env.isolated("body-pose"),
    params=MediapipeParams,
    models=(MODEL_ID,),
    devices=("cpu",),
    precision={"cpu": "float32"},
)
class Mediapipe:
    """MediaPipe's heavy landmark network in the box of each person, on the CPU: 33 points, also in 3D.

    It runs on LiteRT, without the package `mediapipe` and its own finder of people, so it says something of every box.
    """
