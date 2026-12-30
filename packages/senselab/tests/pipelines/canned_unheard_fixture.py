"""`canned_cut_off_fixture`'s worker with a diarizer that hears nobody speak, whatever the recognizer writes."""

from typing import Any

import canned_cut_off_fixture as canned
import canned_silent_fixture
from canned_cut_off_fixture import load, state_bytes

__all__ = ["handle", "load", "state_bytes"]


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Find no turn; do every other step as `canned_cut_off_fixture` does."""
    worker = canned_silent_fixture if "num_speakers" in params else canned
    done: list[dict[str, Any]] = worker.handle(state, items, params)
    return done
