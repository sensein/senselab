"""The `audio.*` tasks, generated from the declarations; do not edit.

Regenerate with `uv run python scripts/generate_task_api.py`.
"""

# ruff: noqa

from typing import TYPE_CHECKING, Any

from senselab._api.namespaces import generated_attribute

__all__ = [
    "Classify",
    "Diarize",
    "Embeddings",
    "SpeechToText",
    "classify",
    "diarize",
    "embeddings",
    "speech_to_text",
]

if TYPE_CHECKING:
    from senselab._api.generated import audio as _namespace

    Classify = _namespace.Classify
    Diarize = _namespace.Diarize
    Embeddings = _namespace.Embeddings
    SpeechToText = _namespace.SpeechToText
    classify = _namespace.classify
    diarize = _namespace.diarize
    embeddings = _namespace.embeddings
    speech_to_text = _namespace.speech_to_text


def __getattr__(name: str) -> Any:
    """Return the generated task class or function `name` of `audio`."""
    return generated_attribute("audio", name)


def __dir__() -> list[str]:
    """Return the module's names and its tasks."""
    return sorted({*globals(), *__all__})
