"""The notes of an item's result, `{"outputs": ..., "notes": [...]}`: what a backend left out or repaired, and why."""

from typing import Any

from senselab_worker.faults import classify, wire_text


def unplaced(segment: int, backend: str, exc: BaseException) -> dict[str, Any]:
    """Return the note that segment `segment` of an item was left without spans by `backend`, because of `exc`.

    It holds the segment's index, the backend's name, the fault class of `exc` and its message as wire text.
    """
    return {"segment": segment, "backend": backend, "fault": classify(exc).value, "message": wire_text(str(exc))}


def validation(backend: str, counts: dict[str, int]) -> dict[str, Any]:
    """Return the note of what `backend` counted while validating an item's model reply, `counts` by name."""
    return {"backend": backend, "counts": {str(k): int(v) for k, v in counts.items()}}
