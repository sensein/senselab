"""A host backend whose items carry notes: `note` leaves a segment unplaced, `badnote` is malformed."""

from typing import Any

from senselab_worker.faults import ContentFault
from senselab_worker.notes import unplaced


def load(init: dict[str, Any]) -> object:
    """Return `init` as the state."""
    return init


def handle(state: object, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:  # noqa: ARG001
    """Return each item's input as its `value`, with the note its input asks for."""
    entries: list[dict[str, Any]] = []
    for item in items:
        value = str(next(iter(item["inputs"].values())))
        entry: dict[str, Any] = {"outputs": {"value": value}}
        if value == "note":
            entry["notes"] = [unplaced(1, "noting", ContentFault("a segment holds 10 ms"))]
        elif value == "badnote":
            entry["notes"] = [{"segment": "one"}]
        elif value == "_notes":
            entry["outputs"]["_notes"] = [{"segment": 1}]
        entries.append(entry)
    return entries


def state_bytes(state: object) -> int:  # noqa: ARG001 - the state is its init, which holds no weights
    """Return 0."""
    return 0
