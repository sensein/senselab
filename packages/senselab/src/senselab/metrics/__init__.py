"""The `metrics.*` tasks, generated from the declarations; do not edit.

Regenerate with `uv run python scripts/generate_task_api.py`.
"""

# ruff: noqa

from typing import TYPE_CHECKING, Any

from senselab._api.namespaces import generated_attribute

__all__ = [
    "AsrAccuracyEstimate",
    "AsrAccuracyEstimateSpans",
    "Der",
    "Eer",
    "EventDetection",
    "IntervalDetection",
    "ResampleError",
    "SpanF1",
    "Wer",
    "asr_accuracy_estimate",
    "asr_accuracy_estimate_spans",
    "der",
    "eer",
    "event_detection",
    "interval_detection",
    "resample_error",
    "span_f1",
    "wer",
]

if TYPE_CHECKING:
    from senselab._api.generated import metrics as _namespace

    AsrAccuracyEstimate = _namespace.AsrAccuracyEstimate
    AsrAccuracyEstimateSpans = _namespace.AsrAccuracyEstimateSpans
    Der = _namespace.Der
    Eer = _namespace.Eer
    EventDetection = _namespace.EventDetection
    IntervalDetection = _namespace.IntervalDetection
    ResampleError = _namespace.ResampleError
    SpanF1 = _namespace.SpanF1
    Wer = _namespace.Wer
    asr_accuracy_estimate = _namespace.asr_accuracy_estimate
    asr_accuracy_estimate_spans = _namespace.asr_accuracy_estimate_spans
    der = _namespace.der
    eer = _namespace.eer
    event_detection = _namespace.event_detection
    interval_detection = _namespace.interval_detection
    resample_error = _namespace.resample_error
    span_f1 = _namespace.span_f1
    wer = _namespace.wer


def __getattr__(name: str) -> Any:
    """Return the generated task class or function `name` of `metrics`."""
    return generated_attribute("metrics", name)


def __dir__() -> list[str]:
    """Return the module's names and its tasks."""
    return sorted({*globals(), *__all__})
