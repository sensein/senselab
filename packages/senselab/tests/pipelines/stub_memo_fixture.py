"""The worker of `multimodal.demux` on its stub, for made files whose bytes say what comes of them."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from senselab.item_faults import UNREADABLE
from senselab.multimodal.tasks.demux import pyav
from senselab_worker.faults import ContentFault
from stub_crop_fixture import wired


def load(init: Mapping[str, Any]) -> pyav.State:  # noqa: ARG001 - the stub needs nothing
    """Return the stub's state."""
    return pyav.load({"stub": True})


def handle(state: pyav.State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Take the sound of each item's file, or give what its bytes say."""
    return [_one(state, item, params) for item in wired(items)]


def _one(state: pyav.State, item: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    held = Path(item["inputs"]["video"]["source"]).read_bytes()
    if b"none" in held:
        return {"outputs": {"audio": pyav.NO_AUDIO}}
    if b"cut" in held:
        return {"outputs": {"audio": UNREADABLE}}
    if b"bad" in held:
        return {"error": ContentFault("no decoder for its sound")}
    if b"lost" in held:
        return {"error": RuntimeError("the worker lost its library")}
    if b"odd" in held:
        return {"outputs": {"audio": {"format": "audio@5.0"}}}
    return pyav.handle(state, [item], params)[0]
