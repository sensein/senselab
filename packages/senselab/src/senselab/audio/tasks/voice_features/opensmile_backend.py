"""Backend `opensmile` of `audio.voice_features`: the eGeMAPSv02 functionals in its locked isolated env (audEERING)."""

from pathlib import Path

from senselab.audio.tasks.voice_features.declaration import voice_backend
from senselab.audio.tasks.voice_features.opensmile import EGEMAPS_FEATURES, WORKER_MODULE

_HERE = Path(__file__).parent
_WORKER_SOURCES = {
    WORKER_MODULE: str(_HERE / "opensmile.py"),
    "senselab.audio.tasks.voice_features.common": str(_HERE / "common.py"),
    "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
}


@voice_backend(
    "opensmile",
    "1",
    WORKER_MODULE,
    _WORKER_SOURCES,
    {"summary": EGEMAPS_FEATURES},
    supports={"output": ("summary",), "f0_range_hz": (None,), "win_length_s": (None,), "hop_length_s": (None,)},
)
class OpenSmile:
    """The 88 eGeMAPSv02 functionals of mono audio at any rate, over its own framing.

    Not for commercial use: the openSMILE core is under the audEERING Research License, which grants non-commercial
    use and requires a license from audEERING for the rest. A run whose license policy refuses
    `LicenseRef-audEERING-Research` is refused this backend at plan time.
    """
