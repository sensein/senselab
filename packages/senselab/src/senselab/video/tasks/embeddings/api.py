"""The task `video.embeddings`."""

from typing import Literal

from pydantic import Field
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Embedding

from senselab.video.params import READ_COUNTS
from senselab.video.tasks.rate import DESCRIPTION, ExactRate


class EmbeddingsParams(TaskParams):
    """Params of `video.embeddings`: the clip's `fps` and `frames_per_clip`, each the model's or the video's if None."""

    fps: ExactRate = Field(
        default=None,
        description=f"{DESCRIPTION} None: keep the frame rate.",
        examples=["10000/1001", 5],
        json_schema_extra={"contract_probe": 5},
    )
    frames_per_clip: int | None = Field(
        default=None,
        ge=1,
        description="Frames in the clip, after resampling; None: the model's own `frames_per_clip`.",
        examples=[16],
        json_schema_extra={"contract_probe": 5},
    )

    layers: Literal["output"] = Field(default="output", description="The model's output layer.")
    pool: Literal["mean"] = Field(default="mean", description="The mean of the output layer's tokens.")


@task(name="video.embeddings", version="2", kind="transform", other_counts=READ_COUNTS)
class Embeddings:
    """Embed one clip of a video in the space of the model that produced it.

    The item is the clip: `frames_per_clip` frames, or one more, after resampling to `fps`; one vector. An item with
    fewer, as a gap in its frame times leaves, is `Absent` (`too-short`); one with more is refused (`UnsupportedInput`).
    A longer video is windowed and cropped first, one clip per item. A clip, a `Video` with a span, is read from its
    span alone.

    The result's record, under `senselab:validation`, says how much time the frames embedded cover (`covered_ns`), which
    is more than `frames_per_clip` at `fps` for a rate above the video's own, and how many instants of `fps` have no
    frame of their own (`held_frames`), one that may be too late (`late_frames`) or one after a frame that reads just
    too early (`passed_over`), and where.

    A rotation that the file states, as many phone videos do, is applied: frames are upright. A file that states a
    mirroring, an angle that is no multiple of 90 degrees or a rotation that changes is refused.
    """

    inputs = {"video": Video}
    outputs = {"embedding": Embedding}
    Params = EmbeddingsParams
