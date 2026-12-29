"""The packaged settings of the backend `mediapipe` of `video.face_boxes`."""

from functools import cache
from importlib import resources

from pydantic import ConfigDict, Field

from senselab.video.tasks.packaged import SampledSettings, packaged_defaults, video_settings

_FILE = resources.files("senselab").joinpath("video", "data", "face_boxes_mediapipe.yaml")
SETTINGS_FORMAT = "face-boxes-mediapipe-settings@1.0"
SETTINGS_SOURCE = "video/data/face_boxes_mediapipe.yaml"
"""The packaged file's path under `senselab`, as a declaration's `data_sources` names it."""


class MediapipeBoxesSettings(SampledSettings):
    """What shapes the faces found: `max_fps`, the tile width, the parts of a tile, and the detector's options."""

    model_config = ConfigDict(json_schema_extra=packaged_defaults(_FILE))

    score_threshold: float = Field(ge=0, le=1, description="The score from which the detector takes a face for one.")
    parts: int = Field(
        ge=1,
        description="How many overlapping parts each side of a tile is cut into, so 2 gives 4 parts. The tile is "
        "searched whole and then in its parts, where smaller faces are found. 1: only whole, in about a quarter of "
        "the time of 2.",
    )
    part_share: float = Field(
        gt=0,
        le=1,
        description="The share of the tile's width and height that each part has. `parts` times it is at least 1, so "
        "that the parts leave no gap.",
    )
    face_overlap: float = Field(
        ge=0,
        le=1,
        description="The overlap, as intersection over union, above which two boxes are taken for one face.",
    )
    face_share: float = Field(
        ge=0,
        le=1,
        description="The share of the smaller of two boxes in the other one above which they are taken for one face, "
        "as a part can show only a piece of it.",
    )


@cache
def packaged_settings() -> MediapipeBoxesSettings:
    """Return the packaged settings."""
    return video_settings(_FILE, SETTINGS_FORMAT, MediapipeBoxesSettings)
