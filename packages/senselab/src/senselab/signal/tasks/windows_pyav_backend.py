"""Backend `pyav` of `signal.windows`: the windows of a video, planned over its frame times in its own env."""

from senselab.multimodal.backend import cut_backend
from senselab.signal.tasks.windows_video import WORKER_MODULE


@cut_backend("signal.windows", WORKER_MODULE, version="2")
class PyAv:
    """The frame times of a container's first video stream, read from its packets over a chunk-checked read."""
