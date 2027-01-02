"""The `video.*` tasks, generated from the declarations; do not edit.

Regenerate with `uv run python scripts/generate_task_api.py`.
"""

# ruff: noqa

from typing import TYPE_CHECKING, Any

from senselab._api.namespaces import generated_attribute

__all__ = [
    "ActiveSpeaker",
    "BodyPose",
    "DescribeScene",
    "Embeddings",
    "FaceBoxes",
    "FaceEmbeddings",
    "FaceLandmarks",
    "FacialAffect",
    "FrameMetrics",
    "Gaze",
    "Kinematics",
    "LocalizeEvents",
    "MatchBoxes",
    "SampleFrames",
    "Standardize",
    "Tiles",
    "Track",
    "TrackPeople",
    "active_speaker",
    "body_pose",
    "describe_scene",
    "embeddings",
    "face_boxes",
    "face_embeddings",
    "face_landmarks",
    "facial_affect",
    "frame_metrics",
    "gaze",
    "kinematics",
    "localize_events",
    "match_boxes",
    "sample_frames",
    "standardize",
    "tiles",
    "track",
    "track_people",
]

if TYPE_CHECKING:
    from senselab._api.generated import video as _namespace
    from senselab._api.generated import _video_active_speaker as active_speaker
    from senselab._api.generated import _video_body_pose as body_pose
    from senselab._api.generated import _video_describe_scene as describe_scene
    from senselab._api.generated import _video_embeddings as embeddings
    from senselab._api.generated import _video_face_boxes as face_boxes
    from senselab._api.generated import _video_face_embeddings as face_embeddings
    from senselab._api.generated import _video_face_landmarks as face_landmarks
    from senselab._api.generated import _video_facial_affect as facial_affect
    from senselab._api.generated import _video_frame_metrics as frame_metrics
    from senselab._api.generated import _video_gaze as gaze
    from senselab._api.generated import _video_kinematics as kinematics
    from senselab._api.generated import _video_localize_events as localize_events
    from senselab._api.generated import _video_match_boxes as match_boxes
    from senselab._api.generated import _video_sample_frames as sample_frames
    from senselab._api.generated import _video_standardize as standardize
    from senselab._api.generated import _video_tiles as tiles
    from senselab._api.generated import _video_track as track
    from senselab._api.generated import _video_track_people as track_people

    ActiveSpeaker = _namespace.ActiveSpeaker
    BodyPose = _namespace.BodyPose
    DescribeScene = _namespace.DescribeScene
    Embeddings = _namespace.Embeddings
    FaceBoxes = _namespace.FaceBoxes
    FaceEmbeddings = _namespace.FaceEmbeddings
    FaceLandmarks = _namespace.FaceLandmarks
    FacialAffect = _namespace.FacialAffect
    FrameMetrics = _namespace.FrameMetrics
    Gaze = _namespace.Gaze
    Kinematics = _namespace.Kinematics
    LocalizeEvents = _namespace.LocalizeEvents
    MatchBoxes = _namespace.MatchBoxes
    SampleFrames = _namespace.SampleFrames
    Standardize = _namespace.Standardize
    Tiles = _namespace.Tiles
    Track = _namespace.Track
    TrackPeople = _namespace.TrackPeople


def __getattr__(name: str) -> Any:
    """Return the generated task class or function `name` of `video`."""
    return generated_attribute("video", name)


def __dir__() -> list[str]:
    """Return the module's names and its tasks."""
    return sorted({*globals(), *__all__})
