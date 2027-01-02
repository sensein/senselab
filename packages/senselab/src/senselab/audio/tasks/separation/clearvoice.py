"""Worker of backend `clearvoice` of `audio.separate`: MossFormer2_SS_16K, in the locked ClearVoice env.

The shared logic is `senselab.audio.tasks.clearvoice`; this module names its upstream task and model.
"""

from typing import Any

from senselab.audio.tasks.clearvoice import Kind, handle_for, load_for

WORKER_MODULE = "senselab.audio.tasks.separation.clearvoice"
MODEL_ID = "alibabasglab/MossFormer2_SS_16K"
MODEL_NAME = "MossFormer2_SS_16K"
UPSTREAM_TASK = "speech_separation"


def load(init: dict[str, Any]) -> Any:  # noqa: ANN401 - the shared State
    """Return the worker's state for MossFormer2_SS_16K from `init`, a pinned model or `"stub": True`."""
    return load_for(init, task=UPSTREAM_TASK, name=MODEL_NAME, who="clearvoice")


def handle(state: Any, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:  # noqa: ANN401
    """Return `separated`, two channels in the model's order, or each item's typed fault."""
    return handle_for(state, items, params, Kind(UPSTREAM_TASK, MODEL_NAME, "clearvoice"))
