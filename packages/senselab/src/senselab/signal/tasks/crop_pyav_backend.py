"""Backend `pyav` of `signal.crop`: the clips of a video, decoded and re-encoded by PyAV in its own env."""

from functools import cache
from importlib import resources

from pydantic import Field
from senselab_core.kernel.declare import BackendParams, DeclaredParams
from senselab_core.runtime.config import load_yaml

from senselab.multimodal.backend import FRAMES, pyav_backend
from senselab.signal.tasks.crop_video import WORKER_MODULE

SETTINGS_FORMAT = "crop-video-settings@1.0"
SETTINGS_SOURCE = "signal/data/crop_video.yaml"
"""The packaged file's path under `senselab`, as a declaration's `data_sources` names it."""


class Encode(DeclaredParams):
    """The x264 `preset` and `crf` and `threads` a clip is encoded with, and its time base `1 / ticks_per_second` s."""

    crf: int = Field(ge=0, le=51)
    preset: str = Field(min_length=1)
    threads: int = Field(ge=1)
    frame_rate: int = Field(ge=1)
    ticks_per_second: int = Field(ge=1)


class CropVideoSettings(DeclaredParams):
    """What shapes a clip's bytes beside the call's params; a change of any makes other clips."""

    encode: Encode


@cache
def packaged_settings() -> CropVideoSettings:
    """Return the packaged settings.

    Raises:
        ValueError: the file is not a `crop-video-settings@1.0` document of this shape.
    """
    raw = load_yaml(resources.files("senselab").joinpath("signal", "data", "crop_video.yaml"), "crop video settings")
    if raw.get("format") != SETTINGS_FORMAT:
        raise ValueError(f"crop_video.yaml is not {SETTINGS_FORMAT}: {raw.get('format')!r}")
    return CropVideoSettings.model_validate({k: v for k, v in raw.items() if k != "format"})


class CropVideoParams(BackendParams):
    """Backend params of `pyav` of `signal.crop`: `settings`, the packaged ones unless given."""

    settings: CropVideoSettings = Field(default_factory=packaged_settings)


@pyav_backend(
    "signal.crop",
    WORKER_MODULE,
    FRAMES,
    "senselab.signal.tasks.windowing",
    params=CropVideoParams,
    input_types={"series": "Video"},
    data_sources=(SETTINGS_SOURCE,),
)
class PyAv:
    """The frames of each span, decoded in one pass and re-encoded as H.264 in an MP4, named by what they decode to."""
