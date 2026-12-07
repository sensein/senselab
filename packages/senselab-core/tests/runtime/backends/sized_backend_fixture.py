"""A host backend whose state counts `SIZE[0]` bytes, keeping a weak reference to each state it loads."""

import weakref
from typing import Any

SIZE: list[Any] = [0]
"""The bytes `state_bytes` reports for every state."""

LOADED: list[weakref.ref[object]] = []
"""A weak reference to each state loaded, in order."""


class State:
    """A loaded state: nothing but its identity."""


def load(init: dict[str, Any]) -> State:  # noqa: ARG001 - every init loads the same state
    """Return a new state, recorded in `LOADED`."""
    state = State()
    LOADED.append(weakref.ref(state))
    return state


def state_bytes(state: object) -> Any:  # noqa: ANN401, ARG001 - every state counts the same, bad sizes included
    """Return `SIZE[0]`."""
    return SIZE[0]


def handle(state: object, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:  # noqa: ARG001
    """Answer each item with its own id."""
    return [{"outputs": {"value": str(item["id"])}} for item in items]
