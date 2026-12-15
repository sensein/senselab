"""A slice checker for tests: the slice is a mapping that must give `level` and may give `note`."""

from collections.abc import Mapping
from typing import Any


def check(value: Any, params: Mapping[str, Any]) -> None:  # noqa: ANN401, ARG001 - a slice's JSON value, the node's params
    """Raise `LookupError` when `level` is missing and `ValueError` when the slice gives a key but those two."""
    unknown = sorted(set(value) - {"level", "note"})
    if unknown:
        raise ValueError(f"gives {unknown}, which the profile does not have")
    if "level" not in value:
        raise LookupError("gives no `level`")
