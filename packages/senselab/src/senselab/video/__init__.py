"""The `video.*` tasks, generated from the declarations; do not edit.

Regenerate with `uv run python scripts/generate_task_api.py`.
"""

# ruff: noqa

from typing import TYPE_CHECKING, Any

from senselab._api.namespaces import generated_attribute

__all__ = [
    "Embeddings",
    "FaceLandmarks",
    "FacialAffect",
    "Gaze",
    "LocalizeEvents",
    "Standardize",
    "Tiles",
    "embeddings",
    "face_landmarks",
    "facial_affect",
    "gaze",
    "localize_events",
    "standardize",
    "tiles",
]

if TYPE_CHECKING:
    from senselab._api.generated import video as _namespace

    Embeddings = _namespace.Embeddings
    FaceLandmarks = _namespace.FaceLandmarks
    FacialAffect = _namespace.FacialAffect
    Gaze = _namespace.Gaze
    LocalizeEvents = _namespace.LocalizeEvents
    Standardize = _namespace.Standardize
    Tiles = _namespace.Tiles
    embeddings = _namespace.embeddings
    face_landmarks = _namespace.face_landmarks
    facial_affect = _namespace.facial_affect
    gaze = _namespace.gaze
    localize_events = _namespace.localize_events
    standardize = _namespace.standardize
    tiles = _namespace.tiles


def __getattr__(name: str) -> Any:
    """Return the generated task class or function `name` of `video`."""
    return generated_attribute("video", name)


def __dir__() -> list[str]:
    """Return the module's names and its tasks."""
    return sorted({*globals(), *__all__})
