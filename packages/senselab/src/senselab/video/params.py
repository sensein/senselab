"""The params of the tasks that measure the faces in the tiles of a video."""

from typing import Literal

from pydantic import Field
from senselab_core.kernel.declare import TaskParams

from senselab.video.tasks.rate import DESCRIPTION, ExactRate


class TileParams(TaskParams):
    """Params of a task that reads the tiles of a video at a rate: `fps`, kept as an exact ratio."""

    fps: ExactRate = Field(
        default=None,
        description=f"{DESCRIPTION} None: the backend's `max_fps`.",
        examples=["15/2"],
        json_schema_extra={"contract_probe": "5"},
    )


class LandmarksParams(TileParams):
    """Params of `video.face_landmarks`."""

    face: Literal["tracked", "largest", "all"] = Field(
        default="tracked",
        description="The face measured in a tile: `tracked`, one the model follows from frame to frame, smoothed over "
        "time, which need not be the largest; `largest`, the largest measured in each frame; `all`, a row for each. "
        "The last two are not smoothed, and measure at most the backend's `num_faces`.",
        examples=["largest"],
    )


class AffectParams(TileParams):
    """Params of `video.facial_affect`."""

    face: Literal["largest", "all"] = Field(
        default="largest",
        description="The face measured in a tile: `largest`, the largest in each frame; `all`, a row for each.",
        examples=["all"],
    )


class FaceEmbeddingsParams(TileParams):
    """Params of `video.face_embeddings`."""

    face: Literal["all", "largest"] = Field(
        default="all",
        description="The faces embedded in a tile: `all`, a row for each; `largest`, the largest in each frame.",
        examples=["largest"],
    )
