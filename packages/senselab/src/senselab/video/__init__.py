"""The `video.*` tasks, generated from the declarations; do not edit.

Regenerate with `uv run python scripts/generate_task_api.py`.
"""

# ruff: noqa

from typing import TYPE_CHECKING, Any

from senselab._api.namespaces import generated_attribute

__all__ = [
    "DescribeScene",
    "Embeddings",
    "FaceBoxes",
    "FaceEmbeddings",
    "FaceLandmarks",
    "FacialAffect",
    "FrameMetrics",
    "Gaze",
    "LocalizeEvents",
    "SampleFrames",
    "Standardize",
    "Tiles",
    "Track",
    "TrackPeople",
    "describe_scene",
    "embeddings",
    "face_boxes",
    "face_embeddings",
    "face_landmarks",
    "facial_affect",
    "frame_metrics",
    "gaze",
    "localize_events",
    "sample_frames",
    "standardize",
    "tiles",
    "track",
    "track_people",
]

if TYPE_CHECKING:
    from senselab._api.generated import video as _namespace

    DescribeScene = _namespace.DescribeScene
    Embeddings = _namespace.Embeddings
    FaceBoxes = _namespace.FaceBoxes
    FaceEmbeddings = _namespace.FaceEmbeddings
    FaceLandmarks = _namespace.FaceLandmarks
    FacialAffect = _namespace.FacialAffect
    FrameMetrics = _namespace.FrameMetrics
    Gaze = _namespace.Gaze
    LocalizeEvents = _namespace.LocalizeEvents
    SampleFrames = _namespace.SampleFrames
    Standardize = _namespace.Standardize
    Tiles = _namespace.Tiles
    Track = _namespace.Track
    TrackPeople = _namespace.TrackPeople
    describe_scene = _namespace.describe_scene
    embeddings = _namespace.embeddings
    face_boxes = _namespace.face_boxes
    face_embeddings = _namespace.face_embeddings
    face_landmarks = _namespace.face_landmarks
    facial_affect = _namespace.facial_affect
    frame_metrics = _namespace.frame_metrics
    gaze = _namespace.gaze
    localize_events = _namespace.localize_events
    sample_frames = _namespace.sample_frames
    standardize = _namespace.standardize
    tiles = _namespace.tiles
    track = _namespace.track
    track_people = _namespace.track_people


def __getattr__(name: str) -> Any:
    """Return the generated task class or function `name` of `video`."""
    return generated_attribute("video", name)


def __dir__() -> list[str]:
    """Return the module's names and its tasks."""
    return sorted({*globals(), *__all__})
