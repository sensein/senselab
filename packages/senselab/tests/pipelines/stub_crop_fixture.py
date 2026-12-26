"""The worker of `signal.crop` over a video, on the stub frames, run in the host's process."""

from collections.abc import Mapping
from typing import Any

from senselab.multimodal.frames import StubFrames
from senselab.signal.tasks import crop_video
from senselab_core.kernel.wire import wire_form


def wired(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return `items` with the wire form of each input, as a worker in an env of its own gets them."""
    return [{**item, "inputs": {port: wire_form(value) for port, value in item["inputs"].items()}} for item in items]


def load(init: Mapping[str, Any]) -> StubFrames:  # noqa: ARG001 - the stub needs nothing
    """Return the frame reader."""
    return StubFrames()


def handle(state: StubFrames, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Cut each item's video."""
    return crop_video.handle(state, wired(items), params)
