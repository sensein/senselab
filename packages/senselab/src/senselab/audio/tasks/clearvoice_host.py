"""The fields of the `clearvoice` backends of `audio.enhance` and `audio.separate`; imports no model stack."""

from pathlib import Path
from typing import Any

from senselab_core.kernel.declare import Env

from senselab.audio.tasks.clearvoice import EXPECTED_RATE

_TASKS = Path(__file__).parent

CLEARVOICE_HOST: dict[str, Any] = {
    "name": "clearvoice",
    "version": "1",
    "audio_channels": 1,
    "audio_rate": EXPECTED_RATE,
    "stack": "clearvoice",
    "env": Env.isolated("clearvoice"),
    "batch_invariant": True,
    "devices": ("cuda", "cpu"),
    "precision": {"cuda": "float32", "cpu": "float32"},
    "load_stub": {"stub": True, "device": "cpu"},
}

SHARED_SOURCES = {
    "senselab.audio.tasks.clearvoice": str(_TASKS / "clearvoice.py"),
    "senselab.audio.tasks.enhancement.common": str(_TASKS / "enhancement" / "common.py"),
    "senselab.item_faults": str(_TASKS.parents[1] / "item_faults.py"),
}
"""The modules both workers import beside their own."""
