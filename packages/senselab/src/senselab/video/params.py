"""The params that several tasks on a video share."""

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


class BoxParams(TaskParams):
    """Params of a task that reads the box of each row it is given."""

    box: str | None = Field(
        default=None,
        description="What the names of the box's columns start with: `face_` for `face_x`, `face_y`, `face_width`, and "
        "`face_height`, an empty text for `x`, `y`, `width`, and `height`. None: the only box the rows have.",
        examples=["face_"],
    )
