"""A host backend that holds no state: its `load` returns None."""

from typing import Any


def load(init: dict[str, Any]) -> None:  # noqa: ARG001 - nothing to load
    """Return no state."""


def handle(state: object, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:  # noqa: ARG001
    """Answer each item with its own id."""
    return [{"outputs": {"value": str(item["id"])}} for item in items]
