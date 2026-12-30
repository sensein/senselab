"""The numbers of the input features of the active-speaker model, read from a packaged YAML file."""

from dataclasses import dataclass
from functools import cache
from importlib import resources
from typing import Any

from senselab_core.runtime.config import load_yaml

_SETTINGS_FILE = "data/active_speaker.yaml"
"""The packaged file under `senselab`, as `resources.files("senselab")` names it."""
SETTINGS_FORMAT = "active-speaker-settings@2.0"
"""The `format` value of `_SETTINGS_FILE`."""


@dataclass(frozen=True)
class ActiveSpeakerSettings:
    """The numbers of the MFCC features, the face crop, and the duration averaging.

    Every field is required: the packaged values come from `packaged_settings`, and a caller that
    builds one by hand names each number. The defaults of `python_speech_features.mfcc` that the
    original evaluation call leaves unset are held here too, so the MFCC computation has no hidden
    choice.
    """

    sample_rate: int
    winlen_s: float
    winstep_s: float
    numcep: int
    numfilt: int
    lowfreq_hz: float
    highfreq_hz: float | None
    preemphasis: float
    nfft: int
    lifter: int
    crop_scale: float
    median_kernel: int
    pad_value: int
    crop_size: int
    center_crop_size: int
    video_fps: int
    audio_frames_per_second: int
    audio_frames_per_video_frame: int
    durations_s: tuple[int, ...]


def _number(raw: dict[str, Any], name: str) -> Any:  # noqa: ANN401 - the YAML value, cast by the caller
    """Return `raw[name]`, refusing a file without it, naming the key."""
    if name not in raw:
        raise ValueError(f"{_SETTINGS_FILE} has no {name!r}")
    return raw[name]


@cache
def packaged_settings() -> ActiveSpeakerSettings:
    """Return the `ActiveSpeakerSettings` of the packaged `data/active_speaker.yaml`.

    Raises:
        ValueError: if the file has another `format`, or lacks a field of `ActiveSpeakerSettings`.
    """
    raw = load_yaml(resources.files("senselab").joinpath(_SETTINGS_FILE), "active_speaker.yaml")
    if raw.get("format") != SETTINGS_FORMAT:
        raise ValueError(f"active_speaker.yaml is not {SETTINGS_FORMAT}: {raw.get('format')!r}")
    return ActiveSpeakerSettings(
        sample_rate=int(_number(raw, "sample_rate")),
        winlen_s=float(_number(raw, "winlen_s")),
        winstep_s=float(_number(raw, "winstep_s")),
        numcep=int(_number(raw, "numcep")),
        numfilt=int(_number(raw, "numfilt")),
        lowfreq_hz=float(_number(raw, "lowfreq_hz")),
        highfreq_hz=(None if _number(raw, "highfreq_hz") is None else float(_number(raw, "highfreq_hz"))),
        preemphasis=float(_number(raw, "preemphasis")),
        nfft=int(_number(raw, "nfft")),
        lifter=int(_number(raw, "lifter")),
        crop_scale=float(_number(raw, "crop_scale")),
        median_kernel=int(_number(raw, "median_kernel")),
        pad_value=int(_number(raw, "pad_value")),
        crop_size=int(_number(raw, "crop_size")),
        center_crop_size=int(_number(raw, "center_crop_size")),
        video_fps=int(_number(raw, "video_fps")),
        audio_frames_per_second=int(_number(raw, "audio_frames_per_second")),
        audio_frames_per_video_frame=int(_number(raw, "audio_frames_per_video_frame")),
        durations_s=tuple(int(value) for value in _number(raw, "durations_s")),
    )
