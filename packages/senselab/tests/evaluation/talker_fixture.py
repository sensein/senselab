"""A host backend that says each payload's `text`; one with `fail` fails its item, one with `crash` the call.

`crash_after` names a file: once it exists, the call fails.
"""

from pathlib import Path
from typing import Any

from senselab_core.kernel.results import Transcript, TranscriptNode
from senselab_core.kernel.wire import wire_form


def load(init: dict[str, Any]) -> str | None:  # noqa: ARG001 - a worker load
    """Return the word every transcript starts with instead of its own: none."""
    return None


def handle(state: str | None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:  # noqa: ARG001 - a worker handle
    """Return, per item, a transcript of its payload's text, or a `ValueError` when the payload says `fail`."""
    out: list[dict[str, Any]] = []
    for item in items:
        payload = item["inputs"]["payload"]
        if payload.get("crash") or Path(payload.get("crash_after", "none")).exists():
            raise RuntimeError("stereo unsupported")
        first, *rest = payload["text"].split()
        said = Transcript(segments=(TranscriptNode(text=" ".join([state or first, *rest])),))
        failed = ValueError("asked to fail") if payload.get("fail") else None
        out.append({"error": failed} if failed else {"outputs": {"transcript": wire_form(said)}})
    return out
