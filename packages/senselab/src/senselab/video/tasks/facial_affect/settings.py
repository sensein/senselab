"""The packaged settings of `video.facial_affect`: the rate and size of the frames, the batch, the face detector."""

from functools import cache
from importlib import resources

from pydantic import ConfigDict, Field
from senselab_core.kernel.declare import DeclaredParams

from senselab.video.tasks.packaged import packaged_defaults, video_settings

_FILE = resources.files("senselab").joinpath("video", "data", "facial_affect.yaml")
SETTINGS_FORMAT = "facial-affect-settings@1.0"
SETTINGS_SOURCE = "video/data/facial_affect.yaml"
"""The packaged file's path under `senselab`, as a declaration's `data_sources` names it."""


class AffectSettings(DeclaredParams):
    """What shapes the measures: `max_fps`, `tile_width`, `batch_size`, and how faces are found and cropped."""

    model_config = ConfigDict(json_schema_extra=packaged_defaults(_FILE))

    max_fps: float = Field(
        gt=0,
        description="The frames analyzed per second when the call gives no `fps`; every frame of a slower video.",
    )
    tile_width: int = Field(
        ge=2,
        description="The width in pixels that the widest tile is scaled down to; none is enlarged.",
    )
    batch_size: int = Field(
        ge=1,
        description="The most tiles in one forward pass; only tiles of one item and of one size share a pass.",
    )
    batch_pixels: int = Field(
        ge=1,
        description=(
            "The most pixels in one forward pass, whatever the shape of the tiles; a single tile with more is "
            "read alone. Raising it raises the GPU memory used, which the backend declares for the default."
        ),
    )
    face_detection_threshold: float = Field(
        ge=0,
        le=1,
        description="The face detector's score below which a face is not one.",
    )
    face_overlap: float = Field(
        ge=0,
        le=1,
        description="Two found boxes with a larger intersection over union than this are one face.",
    )
    face_margin: float = Field(
        gt=0,
        allow_inf_nan=False,
        description=(
            "The side of the square crop a face is read from, over the longer side of its box; the model was "
            "trained at the default."
        ),
    )


@cache
def packaged_settings() -> AffectSettings:
    """Return the packaged settings."""
    return video_settings(_FILE, SETTINGS_FORMAT, AffectSettings)
