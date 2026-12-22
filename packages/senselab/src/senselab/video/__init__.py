"""The `video.*` tasks, generated from the declarations; do not edit.

Regenerate with `uv run python scripts/generate_task_api.py`.
"""

# ruff: noqa

from typing import TYPE_CHECKING, Any

from senselab._api.namespaces import generated_attribute

__all__ = [
    "Embeddings",
    "Standardize",
    "embeddings",
    "standardize",
]

if TYPE_CHECKING:
    from senselab._api.generated import video as _namespace

    Embeddings = _namespace.Embeddings
    Standardize = _namespace.Standardize
    embeddings = _namespace.embeddings
    standardize = _namespace.standardize


def __getattr__(name: str) -> Any:
    """Return the generated task class or function `name` of `video`."""
    return generated_attribute("video", name)


def __dir__() -> list[str]:
    """Return the module's names and its tasks."""
    return sorted({*globals(), *__all__})
