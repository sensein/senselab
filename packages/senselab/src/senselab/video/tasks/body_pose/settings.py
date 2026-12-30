"""The packaged settings of the backends of `video.body_pose`: how much around a box the model looks at."""

from functools import cache
from importlib import resources
from typing import TypeVar

from pydantic import ConfigDict, Field
from senselab_core.kernel.declare import DeclaredParams
from senselab_core.runtime.config import load_yaml

from senselab.video.tasks.packaged import packaged_defaults

_FILE = resources.files("senselab").joinpath("video", "data", "body_pose.yaml")
SETTINGS_FORMAT = "body-pose-settings@1.0"
SETTINGS_SOURCE = "video/data/body_pose.yaml"
"""The packaged file's path under `senselab`, as a declaration's `data_sources` names it."""
_Settings = TypeVar("_Settings", bound=DeclaredParams)


class RtmwSettings(DeclaredParams):
    """What `rtmw` looks at."""

    model_config = ConfigDict(json_schema_extra=packaged_defaults(_FILE, "rtmw"))

    box_scale: float = Field(
        gt=0,
        description="How many times larger than the box the part of the frame is that the model looks at.",
    )


class MovenetSettings(RtmwSettings):
    """What `movenet` looks at."""

    model_config = ConfigDict(json_schema_extra=packaged_defaults(_FILE, "movenet"))


class MediapipeSettings(RtmwSettings):
    """What `mediapipe` looks at, and how often."""

    model_config = ConfigDict(json_schema_extra=packaged_defaults(_FILE, "mediapipe"))

    looks: int = Field(
        ge=1,
        description="How often the model looks at a person: first at the part around the box, then each time at the "
        "part that its last answer puts around the body, turned so that the body is upright.",
    )


def _packaged(backend: str, model: type[_Settings]) -> _Settings:
    raw = load_yaml(_FILE, _FILE.name)
    if raw.get("format") != SETTINGS_FORMAT:
        raise ValueError(f"{_FILE.name} is not {SETTINGS_FORMAT}: {raw.get('format')!r}")
    return model.model_validate(raw[backend])


@cache
def packaged_mediapipe() -> MediapipeSettings:
    """Return the packaged settings of `mediapipe`."""
    return _packaged("mediapipe", MediapipeSettings)


@cache
def packaged_movenet() -> MovenetSettings:
    """Return the packaged settings of `movenet`."""
    return _packaged("movenet", MovenetSettings)


@cache
def packaged_rtmw() -> RtmwSettings:
    """Return the packaged settings of `rtmw`."""
    return _packaged("rtmw", RtmwSettings)
