"""The packaged settings of `video.face_embeddings`: the rate and size of the frames, the face detector's thresholds."""

from functools import cache
from importlib import resources

from pydantic import ConfigDict, Field

from senselab.video.tasks.packaged import SampledSettings, packaged_defaults, video_settings

_FILE = resources.files("senselab").joinpath("video", "data", "face_embeddings.yaml")
SETTINGS_FORMAT = "face-embeddings-settings@2.0"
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
    close_height: int = Field(
        ge=1,
        description="The height in pixels above which a face counts as close: it is looked for once more in a smaller "
        "copy of its tile. A tile that is not higher is read once.",
    )
    unseen_height: int = Field(
        ge=1,
        description="The height in pixels above which a face that only the copy shows is added though it is not close. "
        "A lower one would be seen in the tile too, so it is taken for no face.",
    )
    close_reduction: int = Field(ge=2, description="How many times smaller that copy is, each way.")
    close_share: float = Field(
        ge=0,
        le=1,
        description="The share of a box above which it is taken for a close face it lies in, when it is itself higher "
        "than `close_height` and the copy shows no other face there.",
    )


@cache
def packaged_settings() -> FaceEmbeddingsSettings:
    """Return the packaged settings."""
    return video_settings(_FILE, SETTINGS_FORMAT, FaceEmbeddingsSettings)
