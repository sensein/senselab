"""A host backend that takes a list of texts and says them as one."""

from typing import Any

from senselab_core.kernel.results import Transcript, TranscriptNode
from senselab_core.kernel.wire import wire_form


def load(init: dict[str, Any]) -> None:  # noqa: ARG001 - a worker load
    """Load nothing."""


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:  # noqa: ARG001 - a worker handle
    """Return, per item, one transcript of its texts."""
    said = [" ".join(item["inputs"]["texts"]) for item in items]
    return [{"outputs": {"transcript": wire_form(Transcript(segments=(TranscriptNode(text=t),)))}} for t in said]
