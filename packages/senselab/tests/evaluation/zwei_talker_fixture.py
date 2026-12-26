"""The backend of `talker_fixture` with every transcript starting with `zwei`."""

from typing import Any

from talker_fixture import handle

__all__ = ["handle", "load"]


def load(init: dict[str, Any]) -> str:  # noqa: ARG001 - a worker load
    """Return the word every transcript starts with."""
    return "zwei"
