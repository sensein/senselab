"""Backends `libx264` and `nvenc` of `video.standardize`: `ffmpeg` in the isolated `ffmpeg` env."""

from pathlib import Path

from pydantic import Field
from senselab_core.kernel.declare import BackendParams, Env, backend

from senselab.video.tasks.standardize.ffmpeg import WORKER_MODULE
from senselab.video.tasks.standardize.settings import SETTINGS_SOURCE, StandardizeSettings, packaged_settings

_HERE = Path(__file__).parent
_WORKER_SOURCES = {
    WORKER_MODULE: str(_HERE / "ffmpeg.py"),
    "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
}


class FfmpegParams(BackendParams):
    """Backend params of `libx264` and `nvenc`: `settings`, the packaged ones unless given."""

    settings: StandardizeSettings = Field(default_factory=packaged_settings)


@backend(
    task="video.standardize",
    name="libx264",
    version="3",
    stack="ffmpeg",
    env=Env.isolated("ffmpeg"),
    devices=("cpu",),
    params=FfmpegParams,
    batch_invariant=True,
    worker=WORKER_MODULE,
    load_stub={"stub": True, "device": "cpu"},
    worker_sources=_WORKER_SOURCES,
    data_sources=(SETTINGS_SOURCE,),
)
class Libx264:
    """x264 on the CPU, the reference: byte-reproducible for one ffmpeg build and thread count."""


NVENC_MIN_SIDE_PX = 160  # invariant: above the 145x49 minimum frame of the oldest NVENC H.264 encoders


@backend(
    task="video.standardize",
    name="nvenc",
    version="3",
    stack="ffmpeg",
    env=Env.isolated("ffmpeg"),
    devices=("cuda",),
    batch_invariant=True,
    min_frame_px=NVENC_MIN_SIDE_PX,
    worker=WORKER_MODULE,
    load_stub={"stub": True, "device": "cpu", "encoder": "h264_nvenc"},
    worker_sources=_WORKER_SOURCES,
    params=FfmpegParams,
    supports={"profile": ("transient",)},
    data_sources=(SETTINGS_SOURCE,),
)
class Nvenc:
    """H.264 on the GPU: its `-cq` is not x264's CRF, so it serves `transient` only and `archival` is refused."""
