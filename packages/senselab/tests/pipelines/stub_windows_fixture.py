"""The worker of `signal.windows` over a video, on the stub frames, run in the host's process."""

from typing import Any

from senselab.multimodal.frames import StubFrames
from senselab.signal.tasks import windows_video
from stub_crop_fixture import load, wired

__all__ = ["handle", "load"]


def handle(state: StubFrames, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Cut the timeline of each item's video."""
    return windows_video.handle(state, wired(items), params)
