"""Backend `pyav` of `signal.crop`: the clips of a video, each a span of its source, digested by PyAV in its own env."""

from senselab.multimodal.backend import FRAMES, pyav_backend
from senselab.signal.tasks.crop_video import WORKER_MODULE


@pyav_backend("signal.crop", WORKER_MODULE, FRAMES, "senselab.signal.tasks.windowing", input_types={"series": "Video"})
class PyAv:
    """The frames and audio packets of each span, decoded from a seek and digested in one pass; nothing is written."""
