"""Backend `mediapipe` of `video.face_boxes`: MediaPipe's full-range face detector in the env of the landmarks."""

from importlib import resources

from pydantic import ConfigDict, Field
from senselab_core.kernel.declare import Env

from senselab.video.backend import tile_backend
from senselab.video.found_faces import FOUND_FACES
from senselab.video.tasks.face_boxes.mediapipe import MODEL_ID, WORKER_MODULE
from senselab.video.tasks.face_boxes.parts import PARTS
from senselab.video.tasks.face_boxes.settings import BoxesParams, BoxesSettings, packaged_settings
from senselab.video.tasks.face_landmarks.mediapipe import WORKER_MODULE as LANDMARKS
from senselab.video.tasks.face_landmarks.pose import __name__ as POSE
from senselab.video.tasks.packaged import packaged_defaults

_FILE = resources.files("senselab").joinpath("video", "data", "face_boxes_mediapipe.yaml")
SETTINGS_SOURCE = "video/data/face_boxes_mediapipe.yaml"
"""The packaged file's path under `senselab`, as the declaration's `data_sources` names it."""


class MediapipeBoxesSettings(BoxesSettings):
    """The settings of `mediapipe`."""

    file = _FILE
    tag = "face-boxes-mediapipe-settings@1.0"
    model_config = ConfigDict(json_schema_extra=packaged_defaults(_FILE))


class MediapipeBoxesParams(BoxesParams):
    """Backend params of `mediapipe`: `settings`, the packaged ones unless given."""

    settings: MediapipeBoxesSettings = Field(default_factory=lambda: packaged_settings(MediapipeBoxesSettings))


@tile_backend(
    "video.face_boxes",
    WORKER_MODULE,
    SETTINGS_SOURCE,
    imported=(FOUND_FACES, PARTS, LANDMARKS, POSE),
    name="mediapipe",
    params=MediapipeBoxesParams,
    models=(MODEL_ID,),
    stack="mediapipe",
    env=Env.isolated("mediapipe-face"),
    devices=("cpu",),
    precision={"cpu": "float32"},
)
class MediapipeBoxes:
    """MediaPipe's full-range face detector on each tile, whole and in overlapping parts, on the CPU.

    It runs on `mediapipe` 0.10.33 only, as `video.face_landmarks` does: later releases send figures about their use to
    Google. It has no build for Linux on aarch64 (ARM), so the worker is refused there.
    """
