"""The `signal.*` tasks, generated from the declarations; do not edit.

Regenerate with `uv run python scripts/generate_task_api.py`.
"""

# ruff: noqa

from typing import TYPE_CHECKING, Any

from senselab._api.namespaces import generated_attribute

__all__ = [
    "Resample",
    "resample",
]

if TYPE_CHECKING:
    from senselab._api.generated import signal as _namespace

    Resample = _namespace.Resample
    resample = _namespace.resample


def __getattr__(name: str) -> Any:
    """Return the generated task class or function `name` of `signal`."""
    return generated_attribute("signal", name)


def __dir__() -> list[str]:
    """Return the module's names and its tasks."""
    return sorted({*globals(), *__all__})
