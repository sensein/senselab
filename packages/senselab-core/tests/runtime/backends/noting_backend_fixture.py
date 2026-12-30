"""A host backend with notes.

`note` is unplaced, `counted` and `odd` are counts, `spoken` and `heard` are language notes, and `badnote` is
malformed.
"""

from typing import Any

from senselab_worker.faults import ContentFault
from senselab_worker.notes import language, unplaced, validation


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
        elif value == "counted":
            entry["notes"] = [validation("noting", {"bad_label": 2, "clamped": 0}, {"held": [(0, 40), (80, 120)]})]
        elif value == "odd":
            entry["notes"] = [validation("noting", {"my name is\nJane Doe": 1, "new_count": 3})]
        elif value == "spoken":
            entry["notes"] = [language("noting", "assumed", ["en"])]
        elif value == "heard":
            entry["notes"] = [language("noting", "detected", ["fr"])]
        elif value == "badnote":
            entry["notes"] = [{"segment": "one"}]
        elif value == "_notes":
            entry["outputs"]["_notes"] = [{"segment": 1}]
        entries.append(entry)
    return entries


def state_bytes(state: object) -> int:  # noqa: ARG001 - the state is its init, which holds no weights
    """Return 0."""
    return 0
