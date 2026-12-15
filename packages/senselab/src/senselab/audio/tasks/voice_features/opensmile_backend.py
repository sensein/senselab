"""Backend `opensmile` of `audio.voice_features`: the eGeMAPSv02 functionals in its locked isolated env (audEERING)."""

from pathlib import Path

from senselab.audio.tasks.voice_features.declaration import voice_backend
from senselab.audio.tasks.voice_features.opensmile import WORKER_MODULE

_HERE = Path(__file__).parent
_WORKER_SOURCES = {
    WORKER_MODULE: str(_HERE / "opensmile.py"),
    "senselab.audio.tasks.voice_features.common": str(_HERE / "common.py"),
    "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
}


@voice_backend(
    "opensmile",
    WORKER_MODULE,
    _WORKER_SOURCES,
    supports={"output": ("summary",), "f0_range_hz": (None,), "win_length_s": (None,), "hop_length_s": (None,)},
)
class OpenSmile:
    """The 88 eGeMAPSv02 functionals of mono audio at any rate, over its own framing."""
