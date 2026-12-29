"""Backend `pyav` of `video.sample_frames`: one decode of a video's frames by PyAV in its own env."""

from senselab.multimodal.backend import FRAME_NOTES, FRAMES, ROWS, WINDOWING, pyav_backend
from senselab.video.tasks.sample_frames.pyav import WORKER_MODULE


@pyav_backend("video.sample_frames", WORKER_MODULE, FRAMES, FRAME_NOTES, ROWS, WINDOWING, version="3", reads_clips=True)
class PyAv:
    """The frames of a container's first video stream, or of a clip's span, decoded once and compared in numpy."""
