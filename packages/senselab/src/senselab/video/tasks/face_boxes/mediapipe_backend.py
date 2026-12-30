"""Backend `mediapipe` of `video.face_boxes`: MediaPipe's full-range face detector in the env of the landmarks."""

from typing import Self

from pydantic import Field, model_validator
from senselab_core.kernel.declare import BackendParams, Env

from senselab.video.backend import tile_backend
from senselab.video.found_faces import FOUND_FACES
from senselab.video.tasks.face_boxes.mediapipe import MODEL_ID, WORKER_MODULE
from senselab.video.tasks.face_boxes.settings import SETTINGS_SOURCE, MediapipeBoxesSettings, packaged_settings
from senselab.video.tasks.face_landmarks.mediapipe import WORKER_MODULE as LANDMARKS
from senselab.video.tasks.face_landmarks.pose import __name__ as POSE


class MediapipeBoxesParams(BackendParams):
    """Backend params of `mediapipe`: `settings`, the packaged ones unless given."""

    settings: MediapipeBoxesSettings = Field(default_factory=packaged_settings)

    @model_validator(mode="after")
    def _no_gap(self) -> Self:
        """Refuse parts that leave a gap between them."""
        parts, share = self.settings.parts, self.settings.part_share
        if parts > 1 and parts * share < 1:
            raise ValueError(f"{parts} parts of {share:g} of a tile leave gaps between them: give a larger part_share")
        return self


@tile_backend(
    "video.face_boxes",
    WORKER_MODULE,
    SETTINGS_SOURCE,
    imported=(FOUND_FACES, LANDMARKS, POSE),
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
