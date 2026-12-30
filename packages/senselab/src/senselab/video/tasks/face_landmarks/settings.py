"""The packaged settings of `video.face_landmarks`: the frames, the camera, the model's thresholds."""

from functools import cache
from importlib import resources

from pydantic import ConfigDict, Field

from senselab.video.tasks.packaged import SampledSettings, packaged_defaults, video_settings

_FILE = resources.files("senselab").joinpath("video", "data", "face_landmarks.yaml")
SETTINGS_FORMAT = "face-landmarks-settings@3.0"
SETTINGS_SOURCE = "video/data/face_landmarks.yaml"
"""The packaged file's path under `senselab`, as a declaration's `data_sources` names it."""


class LandmarksSettings(SampledSettings):
    """What shapes the measures: `max_fps`, the tile widths, the camera and the Face Landmarker's options."""

    model_config = ConfigDict(json_schema_extra=packaged_defaults(_FILE))

    long_side_fov_deg: float = Field(
        gt=0,
        lt=180,
        description="The degrees that the camera of a tile spans along the longer side of the tile (its width, or its "
        "height for an upright one). The head's angles and position are fitted with it.",
    )
    motion_width: int = Field(
        ge=1,
        description="The width in pixels, about, that each tile is thinned to for `motion_energy`.",
    )
    num_faces: int | None = Field(
        ge=1,
        description="The most faces measured in a tile; None: every face the model finds. With a limit the model "
        "follows the faces it found first, looks for no other while it has that many, and can measure "
        "none in a frame in which it loses them. With 1 it also smooths the measures over time: for a "
        "tile with one person. The result says in how many frames a tile had more faces than that "
        "(`frames_over_num_faces`).",
    )
    min_face_detection_confidence: float = Field(
        ge=0,
        le=1,
        description="The score from which the model's detector takes a face for one, also for `n_faces`.",
    )
    min_face_presence_confidence: float = Field(
        ge=0,
        le=1,
        description="The score of the mesh below which the model looks for the face again.",
    )
    min_tracking_confidence: float = Field(
        ge=0,
        le=1,
        description=(
            "The overlap, as intersection over union, from which a face is taken for the one in the frame before."
        ),
    )


@cache
def packaged_settings() -> LandmarksSettings:
    """Return the packaged settings."""
    return video_settings(_FILE, SETTINGS_FORMAT, LandmarksSettings)
