"""The `video.*` tasks, generated from the declarations; do not edit.

Regenerate with `uv run python scripts/generate_task_api.py`.
"""

# ruff: noqa

from typing import TYPE_CHECKING, Any

from senselab._api.namespaces import generated_attribute

__all__ = [
    "DescribeScene",
    "Embeddings",
    "FrameMetrics",
    "LocalizeEvents",
    "SampleFrames",
    "Standardize",
    "describe_scene",
    "embeddings",
    "frame_metrics",
    "localize_events",
    "sample_frames",
    "standardize",
]

if TYPE_CHECKING:
    from senselab._api.generated import video as _namespace

    DescribeScene = _namespace.DescribeScene
    Embeddings = _namespace.Embeddings
    FrameMetrics = _namespace.FrameMetrics
    LocalizeEvents = _namespace.LocalizeEvents
    SampleFrames = _namespace.SampleFrames
    Standardize = _namespace.Standardize
    describe_scene = _namespace.describe_scene
    embeddings = _namespace.embeddings
    frame_metrics = _namespace.frame_metrics
    localize_events = _namespace.localize_events
    sample_frames = _namespace.sample_frames
    standardize = _namespace.standardize


def __getattr__(name: str) -> Any:
    """Return the generated task class or function `name` of `video`."""
    return generated_attribute("video", name)


def __dir__() -> list[str]:
    """Return the module's names and its tasks."""
    return sorted({*globals(), *__all__})
