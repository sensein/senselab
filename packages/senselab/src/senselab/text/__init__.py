"""The `text.*` tasks, generated from the declarations; do not edit.

Regenerate with `uv run python scripts/generate_task_api.py`.
"""

# ruff: noqa

from typing import TYPE_CHECKING, Any

from senselab._api.namespaces import generated_attribute

__all__ = [
    "Classify",
    "PiiSpans",
    "Valence",
    "classify",
    "pii_spans",
    "valence",
]

if TYPE_CHECKING:
    from senselab._api.generated import text as _namespace

    Classify = _namespace.Classify
    PiiSpans = _namespace.PiiSpans
    Valence = _namespace.Valence
    classify = _namespace.classify
    pii_spans = _namespace.pii_spans
    valence = _namespace.valence


def __getattr__(name: str) -> Any:
    """Return the generated task class or function `name` of `text`."""
    return generated_attribute("text", name)


def __dir__() -> list[str]:
    """Return the module's names and its tasks."""
    return sorted({*globals(), *__all__})
