"""Backend `pyav` of `video.frame_metrics`: frames decoded by PyAV and measured in numpy, in the `av` env."""

from senselab.multimodal.backend import FRAME_NOTES, FRAMES, ROWS, WINDOWING, pyav_backend
from senselab.video.tasks.frame_metrics.pyav import WORKER_MODULE


@pyav_backend("video.frame_metrics", WORKER_MODULE, FRAMES, FRAME_NOTES, ROWS, WINDOWING, version="3", reads_clips=True)
class PyAv:
    """The frames of a container's first video stream, or of a clip's span, measured as they are decoded."""
