"""The worker of `multimodal.demux` on its stub, run in the host's process: the sound differs with the file."""

from collections.abc import Mapping
from typing import Any

from senselab.multimodal.tasks.demux import pyav
from stub_crop_fixture import wired


def load(init: Mapping[str, Any]) -> pyav.State:  # noqa: ARG001 - the stub needs nothing
    """Return the stub's state."""
    return pyav.load({"stub": True})


def handle(state: pyav.State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Take the sound of each item's video."""
    return pyav.handle(state, wired(items), params)
