"""The `mms` worker on its stub model, whatever `init` names, so a run exercises the backend without weights."""

from typing import Any

from senselab.audio.tasks.forced_alignment import mms
from senselab.audio.tasks.forced_alignment.common import State

handle = mms.handle
state_bytes = mms.state_bytes


def load(init: dict[str, Any]) -> State:
    """Return the stub worker's state."""
    return mms.load({"stub": True, "device": str(init.get("device", "cpu"))})
