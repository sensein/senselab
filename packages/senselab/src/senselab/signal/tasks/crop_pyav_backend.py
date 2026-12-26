"""Backend `pyav` of `signal.crop`: the clips of a video, each a span of its source, digested by PyAV in its own env."""

from senselab.multimodal.backend import cut_backend
from senselab.signal.tasks.crop_video import WORKER_MODULE


@cut_backend("signal.crop", WORKER_MODULE, version="2")
class PyAv:
    """The frames of each span, decoded from a seek and digested in one pass; nothing is written."""
