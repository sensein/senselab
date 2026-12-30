"""Backend `mediapipe` of `video.face_landmarks`: MediaPipe's Face Landmarker in its isolated env."""

from pydantic import Field
from senselab_core.kernel.declare import BackendParams, Env

from senselab.video.backend import tile_backend
from senselab.video.tasks.face_landmarks.mediapipe import MODEL_ID, WORKER_MODULE
from senselab.video.tasks.face_landmarks.pose import __name__ as POSE
from senselab.video.tasks.face_landmarks.settings import SETTINGS_SOURCE, LandmarksSettings, packaged_settings


class MediapipeParams(BackendParams):
    """Backend params of `mediapipe`: `settings`, the packaged ones unless given."""

    settings: LandmarksSettings = Field(default_factory=packaged_settings)


@tile_backend(
    "video.face_landmarks",
    WORKER_MODULE,
    SETTINGS_SOURCE,
    imported=(POSE,),
    name="mediapipe",
    version="5",
    stack="mediapipe",
    env=Env.isolated("mediapipe-face"),
    models=(MODEL_ID,),
    devices=("cpu",),
    precision={"cpu": "float32"},
    params=MediapipeParams,
)
class Mediapipe:
    """The Face Landmarker measuring the faces of each tile through the video, on the CPU.

    It runs on `mediapipe` 0.10.33 only. Releases of MediaPipe from 0.10.35 on send figures about their use to Google
    when a landmarker closes: how many frames, how long they took, the version of Python. They do not send the video
    or what was found in it, but Google also sees the network address. 0.10.33 has no code that sends anything, and
    another release is refused. It has no build for Linux on aarch64 (ARM), so the worker is refused there.
    """
