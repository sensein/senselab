"""A stand-in for the `nagisa` package, whose model file the Qwen workers check before they load their library."""

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from senselab.audio.tasks.forced_alignment.qwen_aligner import SPLITTER

MODEL_FILE = "nagisa/data/nagisa_v001.model"
CONTENT = b"the splitter's weights"


def install_splitter(folder: Path, monkeypatch: pytest.MonkeyPatch, content: bytes = CONTENT) -> None:
    """Make a `nagisa` package in `folder` whose model file holds `content` the one that is found."""
    model = folder / MODEL_FILE
    model.parent.mkdir(parents=True, exist_ok=True)
    (folder / "nagisa" / "__init__.py").touch()
    model.write_bytes(content)
    monkeypatch.syspath_prepend(folder)


def splitter_pinned(companions: Mapping[str, Any]) -> dict[str, Any]:
    """Return the `companions` of a worker's init with the splitter pinned to `CONTENT`."""
    pinned = {
        "source": "package",
        "id": f"nagisa==0/{MODEL_FILE}",
        "identity": hashlib.sha256(CONTENT).hexdigest(),
    }
    return {**companions, SPLITTER: pinned}
