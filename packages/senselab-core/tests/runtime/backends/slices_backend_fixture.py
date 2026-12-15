"""A host backend that answers each item with the sha256 of the JSON of the request's `slices`, or of none."""

import hashlib
import json
from typing import Any


def load(init: dict[str, Any]) -> object:
    """Return `init`, which holds no weights."""
    return init


def handle(state: object, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return `{"value": sha256(JSON of params["slices"] or null)}` per item."""
    given = json.dumps(params.get("slices"), sort_keys=True).encode()
    return [{"outputs": {"value": hashlib.sha256(given).hexdigest()}} for _ in items]


def state_bytes(state: object) -> int:  # noqa: ARG001 - the state is its init, which holds no weights
    """Return 0."""
    return 0
