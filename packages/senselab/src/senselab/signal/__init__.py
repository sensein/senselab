"""The `signal.*` tasks, generated from the declarations; do not edit.

Regenerate with `uv run python scripts/generate_task_api.py`.
"""

# ruff: noqa

from typing import TYPE_CHECKING, Any

from senselab._api.namespaces import generated_attribute

__all__ = [
    "Channels",
    "Crop",
    "Envelope",
    "Filter",
    "Place",
    "Resample",
    "Rescale",
    "channels",
    "crop",
    "envelope",
    "filter",
    "place",
    "resample",
    "rescale",
]

if TYPE_CHECKING:
    from senselab._api.generated import signal as _namespace

    Channels = _namespace.Channels
    Crop = _namespace.Crop
    Envelope = _namespace.Envelope
    Filter = _namespace.Filter
    Place = _namespace.Place
    Resample = _namespace.Resample
    Rescale = _namespace.Rescale
    channels = _namespace.channels
    crop = _namespace.crop
    envelope = _namespace.envelope
    filter = _namespace.filter
    place = _namespace.place
    resample = _namespace.resample
    rescale = _namespace.rescale


def __getattr__(name: str) -> Any:
    """Return the generated task class or function `name` of `signal`."""
    return generated_attribute("signal", name)


def __dir__() -> list[str]:
    """Return the module's names and its tasks."""
    return sorted({*globals(), *__all__})
