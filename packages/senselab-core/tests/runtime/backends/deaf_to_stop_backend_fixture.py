"""A backend whose worker, told to stop or given end of file, does not exit until it is signalled."""

import atexit
import threading
from typing import Any


def load(init: dict[str, Any]) -> object:  # noqa: ARG001 - no model
    """Make this process's exit wait until a signal ends it, then return an empty state."""
    atexit.register(threading.Event().wait)
    return {}


def handle(state: object, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:  # noqa: ARG001
    """Return empty outputs for every item."""
    return [{"outputs": {}} for _ in items]
