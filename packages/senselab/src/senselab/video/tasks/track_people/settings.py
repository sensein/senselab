"""The packaged settings of `video.track_people`."""

from functools import cache
from importlib import resources
from typing import Self

from pydantic import ConfigDict, Field, model_validator

from senselab.video.tasks.packaged import SampledSettings, packaged_defaults, video_settings

_FILE = resources.files("senselab").joinpath("video", "data", "track_people.yaml")
SETTINGS_FORMAT = "track-people-settings@1.0"
SETTINGS_SOURCE = "video/data/track_people.yaml"
"""The packaged file's path under `senselab`, as a declaration's `data_sources` names it."""


class TrackPeopleSettings(SampledSettings):
    """What shapes the tracks: `max_fps`, the tile width, the pieces, and when two of them hold one person."""

    model_config = ConfigDict(json_schema_extra=packaged_defaults(_FILE))

    piece_s: float = Field(
        gt=0,
        description="The seconds of video that are followed at a time. People who left are held to the end of a piece, "
        "so a longer one takes more memory and time a frame, and finds more of those who come back.",
    )
    shared_s: float = Field(
        gt=0,
        description="The seconds that each piece shares with the next, in which the same people are looked for. Less "
        "than `piece_s`; the model reads them twice.",
    )
    join_overlap: float = Field(
        gt=0,
        le=1,
        description="The overlap of two boxes, as intersection over union and as a mean over the shared frames that "
        "have both, from which a person of one piece and one of the next have the same number. Under it the "
        "track ends.",
    )
    least_part: float = Field(
        ge=0,
        le=1,
        description="The smallest part of a person that counts for the box, as a share of the largest one. A person "
        "behind a pole has two parts; a wrong speck far off makes the box too large. 0 takes every part, 1 the "
        "largest alone.",
    )

    @model_validator(mode="after")
    def _goes_forward(self) -> Self:
        if self.shared_s >= self.piece_s:
            raise ValueError(f"shared_s {self.shared_s:g} must be less than piece_s {self.piece_s:g}")
        return self


@cache
def packaged_settings() -> TrackPeopleSettings:
    """Return the packaged settings."""
    return video_settings(_FILE, SETTINGS_FORMAT, TrackPeopleSettings)
