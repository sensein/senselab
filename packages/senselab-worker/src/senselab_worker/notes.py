"""The notes an item's result carries beside its outputs: what a backend left out of them, and why."""

from typing import Any, Final

from senselab_worker.faults import classify, wire_text

NOTES_KEY: Final = "_notes"  # invariant: the key of an item's outputs that holds its notes, never a task's port
"""The key of an item's `outputs` that holds its notes, a list; the host reads it out before the outputs are typed."""


def unplaced(segment: int, backend: str, exc: BaseException) -> dict[str, Any]:
    """Return the note that segment `segment` of an item was left without spans by `backend`, because of `exc`.

    It holds the segment's index, the backend's name, the fault class of `exc` and its message as wire text.
    """
    return {"segment": segment, "backend": backend, "fault": classify(exc).value, "message": wire_text(str(exc))}
