"""The `transcript@3` wire form and the note of a changed text the speech-to-text workers share.

Imports are the standard library and `senselab_worker`.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from senselab_worker.notes import validation

REPEATS_REMOVED = "repeats_removed"
"""The count of the copies taken out where the model wrote one piece of text many times on end."""
DECODED_AGAIN = "windows_decoded_again"
"""The count of the windows whose text is from another decode than the first."""
Changes = Mapping[str, tuple[int, Sequence[tuple[int, int] | None]]]
"""What a backend changed in the model's text: per count, the number and the spans in ns, None for one not known."""


def changed_notes(backend: str, changes: Changes) -> list[dict[str, Any]]:
    """Return the note of the `changes` `backend` made: none when each count is 0."""
    made = {name: change for name, change in changes.items() if change[0]}
    counts = {name: count for name, (count, _) in made.items()}
    spans = {name: [span for span in where if span is not None] for name, (_, where) in made.items()}
    return [validation(backend, counts, spans)] if made else []


def doc(
    segments: list[dict[str, Any]],
    *,
    extent: dict[str, Any] | None,
    step_ns: int | None,
    language: str | None = None,
) -> dict[str, Any]:
    """Return a transcript of `segments` over `extent`, its times on a `step_ns` grid; an untimed one has neither.

    `language` is the ISO 639 code of its language; a transcript without one is a `transcript@3.0`, without the field.
    """
    form = {"format": "transcript@3.0", "segments": segments, "extent": extent, "time_step_ns": step_ns}
    return form if language is None else {**form, "format": "transcript@3.1", "language": language}


def node(
    text: str, span: dict[str, Any] | None, confidence: float | None, children: list[dict[str, Any]]
) -> dict[str, Any]:
    """Return a transcript node of `text`, timed by `span` when given, dividing into `children`."""
    return {"text": text, "span": span, "confidence": confidence, "children": children}
