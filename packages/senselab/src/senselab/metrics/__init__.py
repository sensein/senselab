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
    from senselab._api.generated import _metrics_asr_agreement as asr_agreement
    from senselab._api.generated import _metrics_box_detection as box_detection
    from senselab._api.generated import _metrics_cca as cca
    from senselab._api.generated import _metrics_cer as cer
    from senselab._api.generated import _metrics_cka as cka
    from senselab._api.generated import _metrics_der as der
    from senselab._api.generated import _metrics_eer as eer
    from senselab._api.generated import _metrics_event_detection as event_detection
    from senselab._api.generated import _metrics_expected_words as expected_words
    from senselab._api.generated import _metrics_interval_detection as interval_detection
    from senselab._api.generated import _metrics_mer as mer
    from senselab._api.generated import _metrics_pose_similarity as pose_similarity
    from senselab._api.generated import _metrics_resample_error as resample_error
    from senselab._api.generated import _metrics_span_f1 as span_f1
    from senselab._api.generated import _metrics_tracking as tracking
    from senselab._api.generated import _metrics_wer as wer
    from senselab._api.generated import _metrics_wil as wil
    from senselab._api.generated import _metrics_wip as wip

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


def __getattr__(name: str) -> Any:
    """Return the generated task class or function `name` of `metrics`."""
    return generated_attribute("metrics", name)


def __dir__() -> list[str]:
    """Return the module's names and its tasks."""
    return sorted({*globals(), *__all__})
