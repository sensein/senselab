"""The packaged settings of `video.tiles`: how frames are sampled, and what makes a gutter, a seam and a tile."""

from functools import cache
from importlib import resources

from pydantic import Field, model_validator
from senselab_core.kernel.declare import DeclaredParams

from senselab.video.tasks.packaged import video_settings

SETTINGS_FORMAT = "tiles-settings@1.0"
SETTINGS_SOURCE = "video/data/tiles.yaml"
"""The packaged file's path under `senselab`, as a declaration's `data_sources` names it."""


class SplitSettings(DeclaredParams):
    """How a rectangle that holds several tiles is split: at seams, then by the faces in it."""

    sample_frames: int = Field(ge=1)
    width: int = Field(ge=2)
    aspects: tuple[float, ...] = Field(min_length=1)
    aspect_tolerance: float = Field(ge=0)
    max_grid: int = Field(ge=1)
    seam_search_fraction: float = Field(gt=0, lt=1)
    seam_min_z: float = Field(gt=0)
    seam_dominance: float = Field(gt=0)
    seam_percentile: float = Field(ge=0, le=100)
    seam_max_gutter_px: int = Field(ge=0)
    seam_lags: tuple[int, ...] = Field(min_length=1)
    seam_band_inset: float = Field(ge=0, lt=0.5)
    face_width: int = Field(ge=2)
    face_scale_step: float = Field(gt=1)
    face_neighbours: int = Field(ge=0)
    face_min_fraction: float = Field(gt=0, le=1)
    face_max_straddle: float = Field(ge=0, le=1)
    face_gap_widths: float = Field(gt=0)
    face_cell_aspects: tuple[float, float]

    @model_validator(mode="after")
    def _ordered(self) -> "SplitSettings":
        low, high = self.face_cell_aspects
        if not 0 < low <= high:
            raise ValueError(f"face_cell_aspects is a range of positive ratios, got {self.face_cell_aspects}")
        return self


class TilesSettings(DeclaredParams):
    """What shapes the tiles: the frames sampled, the canvas, the tile, its label and border, and the `split`."""

    sample_frames: int = Field(ge=1)
    sample_margin: float = Field(ge=0, lt=0.5)
    analysis_width: int = Field(ge=2)
    dark_level: float = Field(gt=0, lt=1)
    gutter_fraction: float = Field(gt=0, le=1)
    min_tile_fraction: float = Field(gt=0, lt=1)
    match_iou: float = Field(gt=0, le=1)
    signature_fraction: float = Field(gt=0, lt=1)
    refine_iou: float = Field(gt=0, le=1)
    equalize_tolerance: float = Field(ge=0, lt=1)
    label_width_fraction: float = Field(ge=0, le=1)
    label_height_fraction: float = Field(ge=0, le=1)
    border_inset_fraction: float = Field(ge=0, lt=0.5)
    split: SplitSettings


@cache
def packaged_settings() -> TilesSettings:
    """Return the packaged settings."""
    source = resources.files("senselab").joinpath("video", "data", "tiles.yaml")
    return video_settings(source, SETTINGS_FORMAT, TilesSettings)
