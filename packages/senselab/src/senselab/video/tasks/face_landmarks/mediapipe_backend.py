"""Backend `mediapipe` of `video.face_landmarks`: MediaPipe's Face Landmarker in its isolated env."""

from pydantic import Field
from senselab_core.kernel.declare import BackendParams, Env

from senselab.video.backend import tile_backend
from senselab.video.tasks.face_landmarks.mediapipe import MODEL_ID, WORKER_MODULE
from senselab.video.tasks.face_landmarks.settings import SETTINGS_SOURCE, LandmarksSettings, packaged_settings


class MediapipeParams(BackendParams):
    """Backend params of `mediapipe`: `settings`, the packaged ones unless given."""

    settings: LandmarksSettings = Field(default_factory=packaged_settings)


@tile_backend(
    "video.face_landmarks",
    WORKER_MODULE,
    SETTINGS_SOURCE,
    name="mediapipe",
    stack="mediapipe",
    env=Env.isolated("mediapipe-face"),
    models=(MODEL_ID,),
    devices=("cpu",),
    params=MediapipeParams,
)
class Mediapipe:
    """The Face Landmarker tracking the face of each tile through the video, on the CPU."""
