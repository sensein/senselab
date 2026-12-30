"""The `metrics.*` tasks, generated from the declarations; do not edit.

Regenerate with `uv run python scripts/generate_task_api.py`.
"""

# ruff: noqa

from typing import TYPE_CHECKING, Any

from senselab._api.namespaces import generated_attribute

__all__ = [
    "AsrAgreement",
    "BoxDetection",
    "Cca",
    "Cer",
    "Cka",
    "Der",
    "Eer",
    "EventDetection",
    "ExpectedWords",
    "IntervalDetection",
    "Mer",
    "PoseSimilarity",
    "ResampleError",
    "SpanF1",
    "Tracking",
    "Wer",
    "Wil",
    "Wip",
    "asr_agreement",
    "box_detection",
    "cca",
    "cer",
    "cka",
    "der",
    "eer",
    "event_detection",
    "expected_words",
    "interval_detection",
    "mer",
    "pose_similarity",
    "resample_error",
    "span_f1",
    "tracking",
    "wer",
    "wil",
    "wip",
]

if TYPE_CHECKING:
    from senselab._api.generated import metrics as _namespace

    AsrAgreement = _namespace.AsrAgreement
    BoxDetection = _namespace.BoxDetection
    Cca = _namespace.Cca
    Cer = _namespace.Cer
    Cka = _namespace.Cka
    Der = _namespace.Der
    Eer = _namespace.Eer
    EventDetection = _namespace.EventDetection
    ExpectedWords = _namespace.ExpectedWords
    IntervalDetection = _namespace.IntervalDetection
    Mer = _namespace.Mer
    PoseSimilarity = _namespace.PoseSimilarity
    ResampleError = _namespace.ResampleError
    SpanF1 = _namespace.SpanF1
    Tracking = _namespace.Tracking
    Wer = _namespace.Wer
    Wil = _namespace.Wil
    Wip = _namespace.Wip
    asr_agreement = _namespace.asr_agreement
    box_detection = _namespace.box_detection
    cca = _namespace.cca
    cer = _namespace.cer
    cka = _namespace.cka
    der = _namespace.der
    eer = _namespace.eer
    event_detection = _namespace.event_detection
    expected_words = _namespace.expected_words
    interval_detection = _namespace.interval_detection
    mer = _namespace.mer
    pose_similarity = _namespace.pose_similarity
    resample_error = _namespace.resample_error
    span_f1 = _namespace.span_f1
    tracking = _namespace.tracking
    wer = _namespace.wer
    wil = _namespace.wil
    wip = _namespace.wip


def __getattr__(name: str) -> Any:
    """Return the generated task class or function `name` of `metrics`."""
    return generated_attribute("metrics", name)


def __dir__() -> list[str]:
    """Return the module's names and its tasks."""
    return sorted({*globals(), *__all__})
