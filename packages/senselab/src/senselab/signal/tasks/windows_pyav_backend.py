"""Backend `pyav` of `signal.windows`: the windows of a video, planned over its frame times in its own env."""

from senselab.multimodal.backend import FRAMES, pyav_backend
from senselab.signal.tasks.windows_video import WORKER_MODULE


@pyav_backend(
    "signal.windows", WORKER_MODULE, FRAMES, "senselab.signal.tasks.windowing", input_types={"series": "Video"}
)
class PyAv:
    """The frame times of a container's first video stream, read from its packets over a chunk-checked read."""
