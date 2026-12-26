"""The task `multimodal.demux`."""

from pydantic import Field
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.media import Video
from senselab_core.kernel.signals import Audio


class DemuxParams(TaskParams):
    """Params of `multimodal.demux`: `stream`, the audio stream taken."""

    stream: int | None = Field(
        default=None,
        ge=0,
        description="Index, in the container, of the audio stream to take; None takes the first audio stream.",
        examples=[1],
    )


@task(name="multimodal.demux", version="2", kind="transform")
class Demux:
    """The audio of a video, on the video's clock.

    The audio keeps its stream's sampling rate and channels, as float32 full scale, and carries the video's anchor:
    its time zero is the container's start, the earliest start of any stream. An audio stream that starts later than
    the container is preceded by silence for the difference, rounded half to even to whole samples, so sample `k` is
    `k / sampling_rate` seconds after the container's start. A video with no audio stream has an `Absent` audio
    (`no-audio`), which a task that accepts one reads as a silent video; a `stream` that is not an audio stream of it
    is a content fault. Resampling and mixing down are `signal.resample` and `signal.channels`.
    """

    inputs = {"video": Video}
    outputs = {"audio": Audio}
    Params = DemuxParams
