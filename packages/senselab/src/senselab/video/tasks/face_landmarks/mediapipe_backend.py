"""Backend `mediapipe` of `video.face_landmarks`: MediaPipe's Face Landmarker in its isolated env."""

from pydantic import Field
from senselab_core.kernel.declare import BackendParams, Env, backend

from senselab.multimodal.backend import worker_sources
from senselab.video.tasks.face_landmarks.mediapipe import MODEL_ID, WORKER_MODULE
from senselab.video.tasks.face_landmarks.settings import SETTINGS_SOURCE, LandmarksSettings, packaged_settings
from senselab.video.tile_frames import TILE_FRAMES


class MediapipeParams(BackendParams):
    """Backend params of `mediapipe`: `settings`, the packaged ones unless given."""

    settings: LandmarksSettings = Field(default_factory=packaged_settings)


@backend(
    task="video.face_landmarks",
    name="mediapipe",
    version="1",
    stack="mediapipe",
    env=Env.isolated("mediapipe-face"),
    models=(MODEL_ID,),
    devices=("cpu",),
    params=MediapipeParams,
    batch_invariant=True,
    reads_clips=True,
    load_stub={"stub": True, "device": "cpu"},
    worker=WORKER_MODULE,
    worker_sources=worker_sources(WORKER_MODULE, *TILE_FRAMES),
    data_sources=(SETTINGS_SOURCE,),
)
class Mediapipe:
    """The Face Landmarker tracking the face of each tile through the video, on the CPU."""
