"""The `labels.*` tasks, generated from the declarations; do not edit.

Regenerate with `uv run python scripts/generate_task_api.py`.
"""

# ruff: noqa

from typing import TYPE_CHECKING, Any

from senselab._api.namespaces import generated_attribute

__all__ = [
    "Membership",
    "membership",
]

if TYPE_CHECKING:
    from senselab._api.generated import labels as _namespace

    Membership = _namespace.Membership
    membership = _namespace.membership


def __getattr__(name: str) -> Any:
    """Return the generated task class or function `name` of `labels`."""
    return generated_attribute("labels", name)


def __dir__() -> list[str]:
    """Return the module's names and its tasks."""
    return sorted({*globals(), *__all__})
