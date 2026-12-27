"""The `transcript@3` wire form the speech-to-text workers share; imports nothing but the standard library."""

from typing import Any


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
