"""The task `video.standardize`."""

from typing import Literal

from pydantic import Field
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.media import Video

from senselab.video.tasks.standardize.settings import SETTINGS_SOURCE


class StandardizeParams(TaskParams):
    """Params of `video.standardize`: the `profile` and the targets; a target left `None` keeps the source's."""

    profile: Literal["archival", "transient"] = Field(
        description="`archival`: the dataset-wide standard (x264 `slow`); `transient`: on-the-fly preparation.",
        examples=["archival"],
        json_schema_extra={"contract_probe": "transient"},
    )
    resolution: int | tuple[int, int] | None = Field(
        default=None,
        description="An int: the longest side at most that many pixels, never upscaled; `(width, height)`: per mode.",
        examples=[448, [640, 360]],
    )
    resolution_mode: Literal["fit", "pad", "crop", "stretch"] = Field(
        default="fit",
        description="How a `(width, height)` target is reached: `fit`, `pad` with black, `crop` or `stretch`.",
    )
    resolution_multiple: int | None = Field(
        default=None,
        ge=2,
        description="Every side is floored to a multiple of this; None: 2, which yuv420p needs.",
        examples=[28],
    )
    fps: float | None = Field(
        default=None,
        gt=0,
        description="Resample to this constant rate, each output tick taking the nearest source frame; None: keep.",
        examples=[4.0],
    )
    audio_rate: int | None = Field(default=None, gt=0, description="Resample the audio to this rate, in Hz.")
    audio_channels: int | None = Field(default=None, gt=0, description="Remix the audio to this many channels.")


@task(name="video.standardize", version="2", kind="transform", like={"video": "video"}, data_sources=(SETTINGS_SOURCE,))
class Standardize:
    """Re-encode a video to one seek-friendly H.264 and AAC MP4, keeping its native timestamps.

    The output is H.264 High, `yuv420p`, AAC, `+faststart`, metadata stripped, no B-frames, a keyframe every
    `round(fps)` frames, rotation applied, odd sizes cropped to even, the first video and first audio stream only,
    also where only a later audio stream has a decoder. It is on the input's clock. A source that already conforms is
    remuxed, and one whose audio alone differs has only the audio re-encoded. A file with no video stream (`no-video`)
    or no frame (`no-frames`), or whose data is no video (`unreadable`), is an `Absent` output; a file that could not
    be probed in time, or whose codec this build of FFmpeg does not decode, is a fault. An output that fails its check
    (frame count, timestamps within the tolerance, GOP, no B-frames, geometry, audio) is a content fault and leaves no
    file. A clip is refused: standardize the whole video, then cut the result.
    """

    inputs = {"video": Video}
    outputs = {"video": Video}
    Params = StandardizeParams
