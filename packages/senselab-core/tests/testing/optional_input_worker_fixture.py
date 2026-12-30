"""A worker of a task whose `floor` may be left out: `load`'s `needs_floor` makes it read `floor` in every item."""

from typing import Any


def load(init: dict[str, Any]) -> bool:
    """Return whether every item's `floor` is read."""
    return bool(init["needs_floor"])


def handle(needs_floor: bool, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return "read" for each item, after taking the clock of its `floor` when it is given or needed."""
    for item in items:
        if needs_floor or item["inputs"]["floor"] is not None:
            item["inputs"]["floor"]["anchor"]
    return [{"outputs": {"value": "read"}} for _ in items]
