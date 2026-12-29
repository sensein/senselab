"""A host backend that keeps a temporary folder as long as its model, and names it in the file `SENSELAB_TEST_KEPT`."""

import os
import tempfile
from pathlib import Path
from typing import Any


def load(init: dict[str, Any]) -> object:  # noqa: ARG001 - a Load
    """Return a new temporary folder that holds a file."""
    folder = tempfile.TemporaryDirectory(prefix="kept-")
    (Path(folder.name) / "weights").write_text("w")
    with Path(os.environ["SENSELAB_TEST_KEPT"]).open("a") as named:
        named.write(f"{folder.name}\n")
    return folder


def handle(state: object, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:  # noqa: ARG001
    """Return each item's input as its `value`."""
    return [{"outputs": {"value": str(next(iter(item["inputs"].values())))}} for item in items]
