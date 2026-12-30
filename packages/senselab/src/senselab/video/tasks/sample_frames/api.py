"""The task `video.sample_frames` and its packaged settings (`video/data/sample_frames.yaml`)."""

from functools import cache
from importlib import resources

from pydantic import Field, field_validator
from senselab_core.kernel.declare import DeclaredParams, TaskParams, task
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals

from senselab.video.params import READ_COUNTS
from senselab.video.tasks.packaged import video_settings

SETTINGS_SOURCE = "video/data/sample_frames.yaml"
"""The packaged settings' path under `senselab`, as a declaration's `data_sources` names it."""
MAX_BINS = 256  # invariant: the levels of an 8-bit channel


class Comparison(DeclaredParams):
    """What two frames are compared on: each reduced to `size` (width, height), `bins` histogram bins per channel."""

    size: tuple[int, int]
    bins: int = Field(ge=2, le=MAX_BINS)

    @field_validator("size")
    @classmethod
    def _positive(cls, value: tuple[int, int]) -> tuple[int, int]:
        if min(value) < 1:
            raise ValueError(f"size is a width and a height of at least 1 pixel, got {list(value)}")
        return value

    @field_validator("bins")
    @classmethod
    def _power_of_two(cls, value: int) -> int:
        if value & (value - 1):
            raise ValueError(f"bins is a power of two, so every bin holds as many levels, got {value}")
        return value


class SampleFramesSettings(DeclaredParams):
    """The packaged defaults of the task's params."""

    interval_s: float
    scene_threshold: float
    analysis_fps: float
    min_scene_gap_s: float
    comparison: Comparison


@cache
def packaged_settings() -> SampleFramesSettings:
    """Return the packaged settings.

    Raises:
        ValueError: if the file is not a `sample-frames-settings@1.0` document of this shape.
    """
    return video_settings(
        resources.files("senselab").joinpath(SETTINGS_SOURCE), "sample-frames-settings@1.0", SampleFramesSettings
    )


class SampleFramesParams(TaskParams):
    """Params of `video.sample_frames`: the regular instants, and what counts as a scene cut between them."""

    interval_s: float = Field(
        default_factory=lambda: packaged_settings().interval_s,
        gt=0,
        allow_inf_nan=False,
        description="Keep the first frame at or after every multiple of this many seconds.",
        examples=[60.0],
        json_schema_extra={"contract_probe": 0.4},
    )
    scene_threshold: float = Field(
        default_factory=lambda: packaged_settings().scene_threshold,
        ge=0,
        le=1,
        description="Also keep a frame whose histogram distance to the frame compared before it is above this, from 0 "
        "(one color distribution) to 1 (disjoint).",
        examples=[0.3],
    )
    max_frames: int | None = Field(
        default=None, ge=1, description="Stop after this many frames, from the start; None keeps all.", examples=[100]
    )
    analysis_fps: float = Field(
        default_factory=lambda: packaged_settings().analysis_fps,
        gt=0,
        allow_inf_nan=False,
        description="How many frames per second are compared for scene cuts, at most.",
    )
    min_scene_gap_s: float = Field(
        default_factory=lambda: packaged_settings().min_scene_gap_s,
        ge=0,
        allow_inf_nan=False,
        description="The least time from the frame kept before to a scene cut, in seconds.",
    )
    comparison: Comparison = Field(
        default_factory=lambda: packaged_settings().comparison,
        description="The size frames are compared at and the histogram bins per channel.",
    )


@task(
    name="video.sample_frames",
    version="2",
    kind="transform",
    data_sources=(SETTINGS_SOURCE,),
    other_counts=READ_COUNTS,
)
class SampleFrames:
    """Choose still frames of a video by content: one at each scene cut, and one per interval between them.

    Regular instants count from the video's zero, or a clip's start, not from its first frame. Regular frames alone need
    no such choice: they are the first frames of `signal.windows` of the interval's length.

    `frames` has a row per kept frame, from its time to the next frame's (so `signal.crop` cuts a clip of that frame
    alone), labeled `interval` or `scene_cut`; a cut that falls on a regular instant is `interval`. The column
    `histogram_distance` is the distance to the frame compared before it: half the L1 distance between the two
    frames' per-channel color histograms, averaged over channels, from 0 to 1; missing for a frame that was not
    compared. A cut inside a cross-fade gives one frame, since cuts are `min_scene_gap_s` from the frame kept before.

    The result's record, under `senselab:validation`, says how much time was covered (`covered_ns`), and how many
    instants of the interval have no frame of their own (`held_frames`), one that may be too late (`late_frames`) or
    one after a frame that reads just too early (`passed_over`), and where.

    A rotation that the file states, as many phone videos do, is applied: frames are upright. A file that states a
    mirroring, an angle that is no multiple of 90 degrees or a rotation that changes is refused.
    """

    inputs = {"video": Video}
    outputs = {"frames": Intervals}
    Params = SampleFramesParams
