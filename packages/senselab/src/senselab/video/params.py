"""The params the tasks that read the tiles of a video share."""

from pydantic import Field
from senselab_core.kernel.declare import TaskParams

from senselab.video.tasks.rate import DESCRIPTION, ExactRate


class TileParams(TaskParams):
    """Params of a task that reads the tiles of a video at a rate: `fps`, kept as an exact ratio."""

    fps: ExactRate = Field(
        default=None,
        description=f"{DESCRIPTION} None: the fastest such rate that is at most the backend's `max_fps`.",
        examples=["15/2"],
        json_schema_extra={"contract_probe": "5"},
    )
