"""The params of the tasks that measure the faces in the tiles of a video, and what the counts of frames say."""

from collections.abc import Mapping
from typing import Final

from pydantic import Field
from senselab_core.kernel._base import FrozenMapping
from senselab_core.kernel.declare import TaskParams

from senselab.video.tasks.rate import DESCRIPTION, ExactRate

FRAME_COUNTS: Final[Mapping[str, str]] = FrozenMapping(
    {
        "held_frames": "instants of the rate at which no new frame was there and the one before was still on screen",
        "late_frames": "instants whose frame may be one too late, by the rounding of the frame times",
        "passed_over": "instants that a frame is just too early for, so that the next one was taken",
    }
)
"""What the counts of `senselab.multimodal.frame_notes` say, as a task's `other_counts` holds them."""
READ_COUNTS: Final[Mapping[str, str]] = FrozenMapping(
    {**FRAME_COUNTS, "covered_ns": "nanoseconds that the frames read cover"}
)
"""`FRAME_COUNTS`, and the time covered."""


class TileParams(TaskParams):
    """Params of a task that reads the tiles of a video at a rate: `fps`, kept as an exact ratio."""

    fps: ExactRate = Field(
        default=None,
        description=f"{DESCRIPTION} None: the backend's `max_fps`.",
        examples=["15/2"],
        json_schema_extra={"contract_probe": "5"},
    )
