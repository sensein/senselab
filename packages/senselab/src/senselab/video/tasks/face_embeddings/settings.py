"""The packaged settings of `video.face_embeddings`: the rate and size of the frames, the face detector's thresholds."""

from functools import cache
from importlib import resources

from pydantic import ConfigDict, Field

from senselab.video.tasks.packaged import SampledSettings, packaged_defaults, video_settings

_FILE = resources.files("senselab").joinpath("video", "data", "face_embeddings.yaml")
SETTINGS_FORMAT = "face-embeddings-settings@1.0"
SETTINGS_SOURCE = "video/data/face_embeddings.yaml"
"""The packaged file's path under `senselab`, as a declaration's `data_sources` names it."""


class FaceEmbeddingsSettings(SampledSettings):
    """What shapes the faces found: `max_fps`, the tile width and the face detector's options."""

    model_config = ConfigDict(json_schema_extra=packaged_defaults(_FILE))

    score_threshold: float = Field(ge=0, le=1, description="The score from which the detector takes a face for one.")
    face_overlap: float = Field(
        ge=0,
        le=1,
        description="The overlap, as intersection over union, above which two boxes are taken for one face.",
    )
    max_candidates: int = Field(
        ge=1,
        description="The most boxes of a tile, by score, that the detector joins into faces: no more faces are found.",
    )


@cache
def packaged_settings() -> FaceEmbeddingsSettings:
    """Return the packaged settings."""
    return video_settings(_FILE, SETTINGS_FORMAT, FaceEmbeddingsSettings)
