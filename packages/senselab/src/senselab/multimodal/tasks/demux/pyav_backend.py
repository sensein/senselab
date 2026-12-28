"""Backend `pyav` of `multimodal.demux`: the audio stream of a container, decoded by PyAV in its own env."""

from senselab.multimodal.backend import FRAMES, pyav_backend
from senselab.multimodal.tasks.demux.pyav import WORKER_MODULE


@pyav_backend("multimodal.demux", WORKER_MODULE, FRAMES, version="3", reads_clips=True)
class PyAv:
    """The audio stream of a container file, decoded by PyAV over a read that checks every chunk against the stamp."""
