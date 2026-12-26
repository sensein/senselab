"""The packaged settings of `video.facial_affect`: the rate and size of the frames, the batch, the face detector."""

from functools import cache
from importlib import resources

from pydantic import Field
from senselab_core.kernel.declare import DeclaredParams

from senselab.video.tasks.packaged import video_settings

SETTINGS_FORMAT = "facial-affect-settings@1.0"
SETTINGS_SOURCE = "video/data/facial_affect.yaml"
"""The packaged file's path under `senselab`, as a declaration's `data_sources` names it."""


class AffectSettings(DeclaredParams):
    """What shapes the measures: `max_fps`, `tile_width`, `batch_size`, and how faces are found and cropped."""

    max_fps: float = Field(gt=0)
    tile_width: int = Field(ge=2)
    batch_size: int = Field(ge=1)
    batch_pixels: int = Field(ge=1)
    face_detection_threshold: float = Field(ge=0, le=1)
    face_overlap: float = Field(ge=0, le=1)
    face_margin: float = Field(gt=0, allow_inf_nan=False)


@cache
def packaged_settings() -> AffectSettings:
    """Return the packaged settings."""
    source = resources.files("senselab").joinpath("video", "data", "facial_affect.yaml")
    return video_settings(source, SETTINGS_FORMAT, AffectSettings)
