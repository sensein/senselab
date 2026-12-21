"""A host backend that writes one file per item into the request's output directory and returns it as a video."""

import hashlib
from pathlib import Path
from typing import Any

from senselab_worker.files import OUTPUT_DIR_KEY, video_wire

ANCHOR = {"absolute_start_ns": None, "clock_id": "content:" + "ab" * 32}
"""The clock every output video is on."""


def load(init: dict[str, Any]) -> object:
    """Return `init` as the state."""
    return init


def handle(state: object, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Write `<text>.mp4` of the item's text into the output directory; return its video form."""
    entries: list[dict[str, Any]] = []
    for item in items:
        text = str(next(iter(item["inputs"].values())))
        path = Path(params[OUTPUT_DIR_KEY]) / (hashlib.sha256(text.encode()).hexdigest()[:16] + ".mp4")
        path.write_bytes(b"video of " + text.encode())
        entries.append({"outputs": {"video": video_wire(path, ANCHOR)}, "notes": [{"mode": "encode", "encoder": "fx"}]})
    return entries


def state_bytes(state: object) -> int:  # noqa: ARG001 - the state is its init, which holds no weights
    """Return 0."""
    return 0
