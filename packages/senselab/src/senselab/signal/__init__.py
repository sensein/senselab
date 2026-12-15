"""The `signal.*` tasks, generated from the declarations; do not edit.

Regenerate with `uv run python scripts/generate_task_api.py`.
"""

# ruff: noqa

from typing import TYPE_CHECKING, Any

from senselab._api.namespaces import generated_attribute

__all__ = [
    "Activity",
    "Channels",
    "Crop",
    "Envelope",
    "Filter",
    "Place",
    "Qc",
    "Resample",
    "Rescale",
    "Spans",
    "Spectrum",
    "Summarize",
    "Windows",
    "activity",
    "channels",
    "crop",
    "envelope",
    "filter",
    "place",
    "qc",
    "resample",
    "rescale",
    "spans",
    "spectrum",
    "summarize",
    "windows",
]

if TYPE_CHECKING:
    from senselab._api.generated import signal as _namespace

    Activity = _namespace.Activity
    Channels = _namespace.Channels
    Crop = _namespace.Crop
    Envelope = _namespace.Envelope
    Filter = _namespace.Filter
    Place = _namespace.Place
    Qc = _namespace.Qc
    Resample = _namespace.Resample
    Rescale = _namespace.Rescale
    Spans = _namespace.Spans
    Spectrum = _namespace.Spectrum
    Summarize = _namespace.Summarize
    Windows = _namespace.Windows
    activity = _namespace.activity
    channels = _namespace.channels
    crop = _namespace.crop
    envelope = _namespace.envelope
    filter = _namespace.filter
    place = _namespace.place
    qc = _namespace.qc
    resample = _namespace.resample
    rescale = _namespace.rescale
    spans = _namespace.spans
    spectrum = _namespace.spectrum
    summarize = _namespace.summarize
    windows = _namespace.windows


def __getattr__(name: str) -> Any:
    """Return the generated task class or function `name` of `signal`."""
    return generated_attribute("signal", name)


def __dir__() -> list[str]:
    """Return the module's names and its tasks."""
    return sorted({*globals(), *__all__})
