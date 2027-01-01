"""The `multimodal.*` tasks, generated from the declarations; do not edit.

Regenerate with `uv run python scripts/generate_task_api.py`.
"""

# ruff: noqa

from typing import TYPE_CHECKING, Any

from senselab._api.namespaces import generated_attribute

__all__ = [
    "Demux",
    "demux",
]

if TYPE_CHECKING:
    from senselab._api.generated import multimodal as _namespace
    from senselab._api.generated import _multimodal_demux as demux

    Demux = _namespace.Demux


def __getattr__(name: str) -> Any:
    """Return the generated task class or function `name` of `multimodal`."""
    return generated_attribute("multimodal", name)


def __dir__() -> list[str]:
    """Return the module's names and its tasks."""
    return sorted({*globals(), *__all__})
