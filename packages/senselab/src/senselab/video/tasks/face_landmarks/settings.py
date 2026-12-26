"""The packaged settings of `video.face_landmarks`: the rate and size of the frames, the model's thresholds."""

from functools import cache
from importlib import resources

from pydantic import Field
from senselab_core.kernel.declare import DeclaredParams

from senselab.video.tasks.packaged import video_settings

SETTINGS_FORMAT = "face-landmarks-settings@1.0"
SETTINGS_SOURCE = "video/data/face_landmarks.yaml"
"""The packaged file's path under `senselab`, as a declaration's `data_sources` names it."""


class LandmarksSettings(DeclaredParams):
    """What shapes the measures: `max_fps`, the tile widths and the Face Landmarker's options."""

    max_fps: float = Field(gt=0)
    tile_width: int = Field(ge=2)
    motion_width: int = Field(ge=1)
    num_faces: int = Field(ge=1)
    min_face_detection_confidence: float = Field(ge=0, le=1)
    min_face_presence_confidence: float = Field(ge=0, le=1)
    min_tracking_confidence: float = Field(ge=0, le=1)


@cache
def packaged_settings() -> LandmarksSettings:
    """Return the packaged settings."""
    source = resources.files("senselab").joinpath("video", "data", "face_landmarks.yaml")
    return video_settings(source, SETTINGS_FORMAT, LandmarksSettings)
