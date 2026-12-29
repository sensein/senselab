"""The `labels.*` tasks, generated from the declarations; do not edit.

Regenerate with `uv run python scripts/generate_task_api.py`.
"""

# ruff: noqa

from typing import TYPE_CHECKING, Any

from senselab._api.namespaces import generated_attribute

__all__ = [
    "CheckRules",
    "Entrainment",
    "FloorTransfers",
    "Membership",
    "Overlaps",
    "check_rules",
    "entrainment",
    "floor_transfers",
    "membership",
    "overlaps",
]

if TYPE_CHECKING:
    from senselab._api.generated import labels as _namespace

    CheckRules = _namespace.CheckRules
    Entrainment = _namespace.Entrainment
    FloorTransfers = _namespace.FloorTransfers
    Membership = _namespace.Membership
    Overlaps = _namespace.Overlaps
    check_rules = _namespace.check_rules
    entrainment = _namespace.entrainment
    floor_transfers = _namespace.floor_transfers
    membership = _namespace.membership
    overlaps = _namespace.overlaps


def __getattr__(name: str) -> Any:
    """Return the generated task class or function `name` of `labels`."""
    return generated_attribute("labels", name)


def __dir__() -> list[str]:
    """Return the module's names and its tasks."""
    return sorted({*globals(), *__all__})
