"""A host worker for `audio.diarize`: the worker of `sortformer` on its stub, which gives turns by the length."""

from collections.abc import Mapping
from typing import Any

from senselab.audio.tasks.speaker_diarization import sortformer
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.audio_io import SoundFileReader


def load(init: Mapping[str, Any]) -> sortformer.State:  # noqa: ARG001 - the stub needs nothing
    """Return the stub."""
    return sortformer.load({"stub": True, "device": "cpu"})


def state_bytes(state: sortformer.State) -> int:  # noqa: ARG001 - the stub holds none
    """Return the size of the stub."""
    return 0


def handle(state: sortformer.State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the stub's turns of each item, whose audio a host worker is given as an object."""
    wired = [{**i, "inputs": {"audio": wire_form(i["inputs"]["audio"], SoundFileReader())}} for i in items]
    result: list[dict[str, Any]] = sortformer.handle(state, wired, params)
    return result
