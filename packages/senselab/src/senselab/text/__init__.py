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
    "Embeddings",
    "JudgeMasking",
    "PiiPatterns",
    "PiiSpans",
    "Syntax",
    "TurnMarkers",
    "Turns",
    "Valence",
    "classify",
    "decide",
    "dialogue_acts",
    "disfluencies",
    "embeddings",
    "judge_masking",
    "pii_patterns",
    "pii_spans",
    "syntax",
    "turn_markers",
    "turns",
    "valence",
]

if TYPE_CHECKING:
    from senselab._api.generated import text as _namespace
    from senselab._api.generated import _text_classify as classify
    from senselab._api.generated import _text_decide as decide
    from senselab._api.generated import _text_dialogue_acts as dialogue_acts
    from senselab._api.generated import _text_disfluencies as disfluencies
    from senselab._api.generated import _text_embeddings as embeddings
    from senselab._api.generated import _text_judge_masking as judge_masking
    from senselab._api.generated import _text_pii_patterns as pii_patterns
    from senselab._api.generated import _text_pii_spans as pii_spans
    from senselab._api.generated import _text_syntax as syntax
    from senselab._api.generated import _text_turn_markers as turn_markers
    from senselab._api.generated import _text_turns as turns
    from senselab._api.generated import _text_valence as valence

    Classify = _namespace.Classify
    Decide = _namespace.Decide
    DialogueActs = _namespace.DialogueActs
    Disfluencies = _namespace.Disfluencies
    Embeddings = _namespace.Embeddings
    JudgeMasking = _namespace.JudgeMasking
    PiiPatterns = _namespace.PiiPatterns
    PiiSpans = _namespace.PiiSpans
    Syntax = _namespace.Syntax
    TurnMarkers = _namespace.TurnMarkers
    Turns = _namespace.Turns
    Valence = _namespace.Valence


def __getattr__(name: str) -> Any:
    """Return the generated task class or function `name` of `text`."""
    return generated_attribute("text", name)


def __dir__() -> list[str]:
    """Return the module's names and its tasks."""
    return sorted({*globals(), *__all__})
