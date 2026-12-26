"""The params the tasks that read the tiles of a video share."""

from pydantic import Field
from senselab_core.kernel.declare import TaskParams


class TileParams(TaskParams):
    """Params of a task that reads the tiles of a video at a rate: `fps`, the backend's own when None."""

    fps: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Frames analysed per second, each the nearest earlier frame of the video; over the video's rate, every "
            "frame once. None: the backend's setting."
        ),
        examples=[16.0],
        json_schema_extra={"contract_probe": 5.0},
    )
