"""A host backend whose items carry notes: `note` leaves segment 1 unplaced, `badnote` and `textnote` send bad ones."""

from typing import Any

from senselab_worker.faults import ContentFault
from senselab_worker.notes import NOTES_KEY, unplaced


def load(init: dict[str, Any]) -> object:
    """Return `init` as the state."""
    return init


def handle(state: object, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:  # noqa: ARG001
    """Return each item's input as its `value`, with the note its input asks for."""
    entries: list[dict[str, Any]] = []
    for item in items:
        value = str(next(iter(item["inputs"].values())))
        outputs: dict[str, Any] = {"value": value}
        if value == "note":
            outputs[NOTES_KEY] = [unplaced(1, "noting", ContentFault("a segment holds 10 ms"))]
        elif value == "badnote":
            outputs[NOTES_KEY] = [{"segment": "one"}]
        elif value == "textnote":
            outputs[NOTES_KEY] = "a segment"
        entries.append({"outputs": outputs})
    return entries


def state_bytes(state: object) -> int:  # noqa: ARG001 - the state is its init, which holds no weights
    """Return 0."""
    return 0
