"""The task `video.frame_metrics` and its packaged settings (`video/data/frame_metrics.yaml`)."""

from functools import cache
from importlib import resources

from pydantic import Field, field_validator
from senselab_core.kernel.declare import DeclaredParams, TaskParams, task
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals

from senselab.video.params import READ_COUNTS
from senselab.video.tasks.packaged import video_settings
from senselab.video.tasks.rate import DESCRIPTION, ExactRate

SETTINGS_SOURCE = "video/data/frame_metrics.yaml"
"""The packaged settings' path under `senselab`, as a declaration's `data_sources` names it."""
LUMA_MAX = 255  # invariant: the largest luma of an 8-bit frame


class NearBlack(DeclaredParams):
    """A near-black block: `block` pixels square, mean luma at most `max_mean`, its deviation at most `max_std`."""

    block: int = Field(ge=1)
    max_mean: float = Field(ge=0, le=LUMA_MAX)
    max_std: float = Field(ge=0, le=LUMA_MAX)


class Bars(DeclaredParams):
    """A bar's rows or columns are at most `max_mean` and `max_std` in luma; a pair is centred and not too large."""

    max_mean: float = Field(ge=0, le=LUMA_MAX)
    max_std: float = Field(ge=0, le=LUMA_MAX)
    max_fraction: float = Field(gt=0, lt=1)
    symmetry_tolerance: float = Field(ge=0, le=1)


class CameraOff(DeclaredParams):
    """A tile is camera-off when at least `tile_min_near_black` of its area is near-black."""

    tile_min_near_black: float = Field(gt=0, le=1)


class FrameMetricsSettings(DeclaredParams):
    """The packaged defaults of the task's params."""

    long_side_px: int
    near_black: NearBlack
    bars: Bars
    camera_off: CameraOff


@cache
def packaged_settings() -> FrameMetricsSettings:
    """Return the packaged settings.

    Raises:
        ValueError: if the file is not a `frame-metrics-settings@1.0` document of this shape.
    """
    return video_settings(
        resources.files("senselab").joinpath(SETTINGS_SOURCE), "frame-metrics-settings@1.0", FrameMetricsSettings
    )


class FrameMetricsParams(TaskParams):
    """Params of `video.frame_metrics`: which frames, at what size, the call's tiles, and what counts as dark."""

    fps: ExactRate = Field(
        default=None,
        description=f"{DESCRIPTION} None: every frame.",
        examples=["1"],
        json_schema_extra={"contract_probe": "5"},
    )
    long_side_px: int = Field(
        default_factory=lambda: packaged_settings().long_side_px,
        ge=2,
        multiple_of=2,
        description="Frames are reduced to this many pixels on their longer side first; a smaller frame is measured "
        "as it is. `laplacian_variance` and the near-black blocks depend on it.",
        examples=[896],
    )
    tiles: tuple[tuple[int, int, int, int], ...] = Field(
        default=(),
        description="The participant tiles of a recorded call, each `[x, y, width, height]` in the pixels of "
        "the upright frame, before it is reduced; each is measured on its own, in the output `tiles`.",
        examples=[[[0, 0, 640, 720], [640, 0, 640, 720]]],
    )
    near_black: NearBlack = Field(
        default_factory=lambda: packaged_settings().near_black, description="What a near-black block is."
    )
    bars: Bars = Field(
        default_factory=lambda: packaged_settings().bars, description="What a letterbox or pillarbox bar is."
    )
    camera_off: CameraOff = Field(
        default_factory=lambda: packaged_settings().camera_off, description="What a camera-off tile is."
    )

    @field_validator("tiles")
    @classmethod
    def _boxes_have_an_area(cls, value: tuple[tuple[int, int, int, int], ...]) -> tuple[tuple[int, int, int, int], ...]:
        bad = [list(box) for box in value if min(box[:2]) < 0 or min(box[2:]) < 1]
        if bad:
            raise ValueError(f"a tile is [x, y, width, height] from 0 with a width and height of at least 1, got {bad}")
        return value


@task(
    name="video.frame_metrics",
    version="2",
    kind="transform",
    data_sources=(SETTINGS_SOURCE,),
    other_counts=READ_COUNTS,
)
class FrameMetrics:
    """Measure the light, sharpness, color and dark area of frames of a video; no model.

    `measures` has a row per frame taken, over the frame's own span, labeled by its position among them, with columns
    `brightness` and `contrast` (mean and standard deviation of luma, as a fraction of full scale),
    `laplacian_variance` (higher is sharper; comparable only at one frame size), `colourfulness` (Hasler and
    Suesstrunk, 0 for a grey frame), `near_black_fraction` (area in dark, flat blocks), `bar_fraction` (area in
    letterbox and pillarbox bars) and `near_black_fraction_inside_bars` (the dark, flat area of what the bars leave).
    `tiles` has a row per frame and tile, labeled by the tile's position in the param `tiles`, with its
    `near_black_fraction` and `camera_off` (1 or 0); a tile smaller than a block has neither (NaN). With no tiles
    given it is `Absent` (`not-requested`).

    The result's record, under `senselab:validation`, says how much time was covered (`covered_ns`), from the first
    frame to the end of the last, gaps included, and how many instants of `fps` have no frame of their own
    (`held_frames`), one that may be too late (`late_frames`) or one after a frame that reads just too early
    (`passed_over`), and where. Without `fps` these three are 0: a gap is then a row much longer than the others.

    A rotation that the file states, as many phone videos do, is applied: frames are upright. A file that states a
    mirroring, an angle that is no multiple of 90 degrees or a rotation that changes is refused.
    """

    inputs = {"video": Video}
    outputs = {"measures": Intervals, "tiles": Intervals}
    Params = FrameMetricsParams
