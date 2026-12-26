"""The packaged settings of `video.tiles`: how frames are sampled, and what makes a gutter, a seam and a tile."""

from functools import cache
from importlib import resources

from pydantic import ConfigDict, Field, model_validator
from senselab_core.kernel.declare import DeclaredParams

from senselab.video.tasks.packaged import packaged_defaults, video_settings

_FILE = resources.files("senselab").joinpath("video", "data", "tiles.yaml")
SETTINGS_FORMAT = "tiles-settings@1.0"
SETTINGS_SOURCE = "video/data/tiles.yaml"
"""The packaged file's path under `senselab`, as a declaration's `data_sources` names it."""


class SplitSettings(DeclaredParams):
    """How a rectangle that holds several tiles is split: at seams, then by the faces in it."""

    model_config = ConfigDict(json_schema_extra=packaged_defaults(_FILE, "split"))

    sample_frames: int = Field(
        ge=1,
        description="How many of the sampled frames are read in detail to split a rectangle.",
    )
    width: int = Field(
        ge=2,
        description="The width in pixels those frames are scaled down to.",
    )
    aspects: tuple[float, ...] = Field(
        min_length=1,
        description="The width over height a tile can have; grids with such cells are tried.",
    )
    aspect_tolerance: float = Field(
        ge=0,
        description="The largest relative error of a cell's aspect.",
    )
    max_grid: int = Field(
        ge=1,
        description="The most columns or rows of a grid.",
    )
    seam_search_fraction: float = Field(
        gt=0,
        lt=1,
        description="How far from a grid's line a seam is looked for, as a share of the rectangle's side.",
    )
    seam_min_z: float = Field(
        gt=0,
        description="The least score of a seam, in robust standard deviations above the rectangle's other lines.",
    )
    seam_dominance: float = Field(
        gt=0,
        description="The least multiple a seam's score must be of the other lines' at `seam_percentile`.",
    )
    seam_percentile: float = Field(
        ge=0,
        le=100,
        description="The percentile of the other lines' scores that a seam is compared with.",
    )
    seam_max_gutter_px: int = Field(
        ge=0,
        description="The most dark pixels trimmed on each side of a seam.",
    )
    seam_lags: tuple[int, ...] = Field(
        min_length=1,
        description="Over how many pixels on each side of a line the brightness is compared, one score each.",
    )
    seam_band_inset: float = Field(
        ge=0,
        lt=0.5,
        description="The share of a cell left out at each end when a seam is looked for.",
    )
    face_width: int = Field(
        ge=2,
        description="The width in pixels a rectangle is scaled down to for the face detector.",
    )
    face_scale_step: float = Field(
        gt=1,
        description="The step between the face sizes the detector looks for.",
    )
    face_neighbours: int = Field(
        ge=0,
        description="How many overlapping finds the detector needs for a face.",
    )
    face_min_fraction: float = Field(
        gt=0,
        le=1,
        description="The share of the frames in which a cell, or a group, must show a face.",
    )
    face_max_straddle: float = Field(
        ge=0,
        le=1,
        description="The largest share of the faces that may lie across a line of the split.",
    )
    face_gap_widths: float = Field(
        gt=0,
        description="The gap that parts two groups of faces, in widths of a median face.",
    )
    face_cell_aspects: tuple[float, float] = Field(
        description="The least and the largest width over height of a tile cut between groups of faces.",
    )

    @model_validator(mode="after")
    def _ordered(self) -> "SplitSettings":
        low, high = self.face_cell_aspects
        if not 0 < low <= high:
            raise ValueError(f"face_cell_aspects is a range of positive ratios, got {self.face_cell_aspects}")
        return self


class TilesSettings(DeclaredParams):
    """What shapes the tiles: the frames sampled, the canvas, the tile, its label and border, and the `split`."""

    model_config = ConfigDict(json_schema_extra=packaged_defaults(_FILE))

    sample_frames: int = Field(
        ge=1,
        description="How many frames, spread over the video, are looked at.",
    )
    sample_margin: float = Field(
        ge=0,
        lt=0.5,
        description="The share of the video's length left out at each end.",
    )
    analysis_width: int = Field(
        ge=2,
        description="The width in pixels the frames are scaled down to before gutters are looked for.",
    )
    dark_level: float = Field(
        gt=0,
        lt=1,
        description="A pixel darker than this, 0 to 1, is canvas.",
    )
    gutter_fraction: float = Field(
        gt=0,
        le=1,
        description="A row or column with at least this share of canvas is a gutter between tiles.",
    )
    min_tile_fraction: float = Field(
        gt=0,
        lt=1,
        description="The smallest side of a tile, as a share of the frame's.",
    )
    match_iou: float = Field(
        gt=0,
        le=1,
        description="Two rectangles with at least this intersection over union are one tile.",
    )
    signature_fraction: float = Field(
        gt=0,
        lt=1,
        description="Frames are grouped into layouts on a grid of this share of the frame.",
    )
    refine_iou: float = Field(
        gt=0,
        le=1,
        description=(
            "A rectangle measured over all frames of a layout replaces the first one it overlaps at least this much."
        ),
    )
    equalize_tolerance: float = Field(
        ge=0,
        lt=1,
        description="Tiles at most this much smaller than the largest, as a share, are grown to its size.",
    )
    label_width_fraction: float = Field(
        ge=0,
        le=1,
        description="The width of the name label at a tile's lower left, as a share of the tile's.",
    )
    label_height_fraction: float = Field(
        ge=0,
        le=1,
        description="The height of the name label, as a share of the tile's.",
    )
    border_inset_fraction: float = Field(
        ge=0,
        lt=0.5,
        description="What is cut off on each side to clear a tile's border, as a share of its shorter side.",
    )
    split: SplitSettings = Field(
        description="How a rectangle that holds several tiles with no gutter between them is split.",
    )


@cache
def packaged_settings() -> TilesSettings:
    """Return the packaged settings."""
    return video_settings(_FILE, SETTINGS_FORMAT, TilesSettings)
