"""The packaged settings of the backends of `video.face_boxes` that search a tile whole and in parts."""

from importlib.resources.abc import Traversable
from typing import ClassVar, Self, TypeVar

from pydantic import Field, model_validator
from senselab_core.kernel.declare import BackendParams

from senselab.video.tasks.packaged import SampledSettings, video_settings

Settings = TypeVar("Settings", bound="BoxesSettings")


class BoxesSettings(SampledSettings):
    """What shapes the faces found: `max_fps`, the tile width, the parts of a tile, and the detector's options."""

    file: ClassVar[Traversable]
    """The packaged file of a backend that holds the values."""
    tag: ClassVar[str]
    """The format that the file states."""

    score_threshold: float = Field(ge=0, le=1, description="The score from which the detector takes a face for one.")
    parts: int = Field(
        ge=1,
        description="How many overlapping parts each side of a tile is cut into, so 2 gives 4 parts. The tile is "
        "searched whole and then in its parts, where smaller faces are found. 1: only whole, in about a quarter of "
        "the time of 2.",
    )
    part_share: float = Field(
        gt=0,
        le=1,
        description="The share of the tile's width and height that each part has. `parts` times it is at least 1, so "
        "that the parts leave no gap.",
    )
    face_overlap: float = Field(
        ge=0,
        le=1,
        description="The overlap, as intersection over union, above which two boxes are taken for one face.",
    )
    face_share: float = Field(
        ge=0,
        le=1,
        description="The share of the smaller of two boxes in the other one above which they are taken for one face, "
        "as a part can show only a piece of it.",
    )


def packaged_settings(kind: type[Settings]) -> Settings:
    """Return the packaged settings of the backend that declares `kind`."""
    return video_settings(kind.file, kind.tag, kind)


class BoxesParams(BackendParams):
    """Backend params with the `settings` of a search in parts."""

    settings: BoxesSettings

    @model_validator(mode="after")
    def _no_gap(self) -> Self:
        """Refuse parts that leave a gap between them."""
        parts, share = self.settings.parts, self.settings.part_share
        if parts > 1 and parts * share < 1:
            raise ValueError(f"{parts} parts of {share:g} of a tile leave gaps between them: give a larger part_share")
        return self
