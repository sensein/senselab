"""The `text.*` tasks, generated from the declarations; do not edit.

Regenerate with `uv run python scripts/generate_task_api.py`.
"""

# ruff: noqa

from typing import TYPE_CHECKING, Any

from senselab._api.namespaces import generated_attribute

__all__ = [
    "Classify",
    "Decide",
    "DialogueActs",
    "Disfluencies",
    "JudgeMasking",
    "PiiSpans",
    "TurnMarkers",
    "Turns",
    "Valence",
    "classify",
    "decide",
    "dialogue_acts",
    "disfluencies",
    "judge_masking",
    "pii_spans",
    "turn_markers",
    "turns",
    "valence",
]

if TYPE_CHECKING:
    from senselab._api.generated import text as _namespace

    Classify = _namespace.Classify
    Decide = _namespace.Decide
    DialogueActs = _namespace.DialogueActs
    Disfluencies = _namespace.Disfluencies
    JudgeMasking = _namespace.JudgeMasking
    PiiSpans = _namespace.PiiSpans
    TurnMarkers = _namespace.TurnMarkers
    Turns = _namespace.Turns
    Valence = _namespace.Valence
    classify = _namespace.classify
    decide = _namespace.decide
    dialogue_acts = _namespace.dialogue_acts
    disfluencies = _namespace.disfluencies
    judge_masking = _namespace.judge_masking
    pii_spans = _namespace.pii_spans
    turn_markers = _namespace.turn_markers
    turns = _namespace.turns
    valence = _namespace.valence


def __getattr__(name: str) -> Any:
    """Return the generated task class or function `name` of `text`."""
    return generated_attribute("text", name)


def __dir__() -> list[str]:
    """Return the module's names and its tasks."""
    return sorted({*globals(), *__all__})
