"""The packaged settings of `video.standardize`: the profiles' encoder settings, the GOP rule and the output checks."""

from collections.abc import Mapping
from functools import cache
from importlib import resources

from pydantic import Field, field_validator
from senselab_core.kernel._base import refuse_unknown
from senselab_core.kernel.declare import DeclaredParams
from senselab_core.runtime.config import load_yaml

SETTINGS_FORMAT = "standardize-settings@1.0"
SETTINGS_SOURCE = "video/data/standardize.yaml"
"""The packaged file's path under `senselab`, as a declaration's `data_sources` names it."""
PROFILES = ("archival", "transient")


class Profile(DeclaredParams):
    """One profile: the x264 `preset`, the CRF both x264 and NVENC `-cq` take, and the NVENC preset when it has one."""

    preset: str = Field(min_length=1)
    crf: int = Field(ge=0, le=51)
    nvenc_preset: str | None = Field(default=None, pattern=r"^p[1-7]$")


class Gop(DeclaredParams):
    """The keyframe interval: `round(fps)` frames at most `max_keyint`, `unknown_rate_keyint` for an unknown rate."""

    max_keyint: int = Field(ge=1)
    unknown_rate_keyint: int = Field(ge=1)


class AudioRates(DeclaredParams):
    """AAC bitrates in kbit/s: `stereo_kbps` up to two channels, `kbps_per_channel` for each channel above that."""

    stereo_kbps: int = Field(ge=1)
    kbps_per_channel: int = Field(ge=1)


class Geometry(DeclaredParams):
    """`min_multiple`: the multiple every output side is floored to when the call names none; yuv420p needs 2."""

    min_multiple: int = Field(ge=2)


class Check(DeclaredParams):
    """The post-encode check's tolerances.

    Timestamps within `pts_tolerance_ms`; audio duration within `audio_tolerance_s`; a resampled count within
    `resampled_count_tolerance` frames; frame spacings differ by more than `vfr_relative_gap` of the median and
    `vfr_min_gap_s` for a variable frame rate.
    """

    pts_tolerance_ms: float = Field(gt=0)
    audio_tolerance_s: float = Field(gt=0)
    resampled_count_tolerance: int = Field(ge=0)
    vfr_relative_gap: float = Field(gt=0)
    vfr_min_gap_s: float = Field(gt=0)


class Timeouts(DeclaredParams):
    """Seconds an `ffmpeg` encode (`encode_s`) and an `ffprobe` read (`probe_s`) may take."""

    encode_s: float = Field(gt=0)
    probe_s: float = Field(gt=0)


class StandardizeSettings(DeclaredParams):
    """What shapes the output beside the call's params; `threads` is the x264 thread count that fixes its bytes."""

    profiles: dict[str, Profile]
    gop: Gop
    audio: AudioRates
    threads: int = Field(ge=1)
    geometry: Geometry
    check: Check
    timeouts: Timeouts

    @field_validator("profiles", mode="before")
    @classmethod
    def _profiles_are_the_declared_ones(cls, value: object) -> object:
        if isinstance(value, Mapping):
            refuse_unknown("profile", value, PROFILES)
            if missing := sorted(set(PROFILES) - set(value)):
                raise ValueError(f"profiles {missing} are missing")
        return value


@cache
def packaged_settings() -> StandardizeSettings:
    """Return the packaged settings.

    Raises:
        ValueError: the file is not a `standardize-settings@1.0` document of this shape.
    """
    raw = load_yaml(resources.files("senselab").joinpath("video", "data", "standardize.yaml"), "standardize settings")
    if raw.get("format") != SETTINGS_FORMAT:
        raise ValueError(f"standardize.yaml is not {SETTINGS_FORMAT}: {raw.get('format')!r}")
    return StandardizeSettings.model_validate({k: v for k, v in raw.items() if k != "format"})
