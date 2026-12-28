"""TRIAL: `stand_in_backend_fixture` for a backend that names a model, its results on its input's clock."""

from typing import Any

import stand_in_backend_fixture as every
from stand_in_backend_fixture import StandIn, load

__all__ = ["StandIn", "handle", "load", "state_bytes"]


def state_bytes(state: object) -> int:  # noqa: ARG001 - the stand-in holds none
    """Return the size of the stand-in's state."""
    return 0


def _on(clock: str, value: Any) -> Any:  # noqa: ANN401 - a wire form
    """Return `value` with each clock it names replaced by `clock`."""
    if isinstance(value, dict):
        return {k: clock if k == "clock_id" and v is not None else _on(clock, v) for k, v in value.items()}
    return type(value)(_on(clock, v) for v in value) if isinstance(value, (list, tuple)) else value


def handle(state: object, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the stand-in's outputs, on the clock of the item's `audio` when it has one."""
    given = every.handle(state, items, params)
    for item, made in zip(items, given, strict=True):
        anchor = getattr(item["inputs"].get("audio"), "anchor", None)
        if anchor is not None:
            made["outputs"] = _on(anchor.clock_id, made["outputs"])
    return given
