"""A host backend that says the same words for every recording."""

from typing import Any

from senselab_core.kernel.results import Transcript, TranscriptNode
from senselab_core.kernel.wire import wire_form


def load(init: dict[str, Any]) -> None:  # noqa: ARG001 - a worker load
    """Load nothing."""


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:  # noqa: ARG001 - a worker handle
    """Return, per item, a transcript saying `oak elm`."""
    said = wire_form(Transcript(segments=(TranscriptNode(text="oak elm"),)))
    return [{"outputs": {"transcript": said}} for _ in items]
