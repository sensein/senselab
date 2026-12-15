"""The `audio.*` tasks, generated from the declarations; do not edit.

Regenerate with `uv run python scripts/generate_task_api.py`.
"""

# ruff: noqa

from typing import TYPE_CHECKING, Any

from senselab._api.namespaces import generated_attribute

__all__ = [
    "Diarize",
    "Embeddings",
    "SpeechToText",
    "VoiceFeatures",
    "diarize",
    "embeddings",
    "speech_to_text",
    "voice_features",
]

if TYPE_CHECKING:
    from senselab._api.generated import audio as _namespace

    Diarize = _namespace.Diarize
    Embeddings = _namespace.Embeddings
    SpeechToText = _namespace.SpeechToText
    VoiceFeatures = _namespace.VoiceFeatures
    diarize = _namespace.diarize
    embeddings = _namespace.embeddings
    speech_to_text = _namespace.speech_to_text
    voice_features = _namespace.voice_features


def __getattr__(name: str) -> Any:
    """Return the generated task class or function `name` of `audio`."""
    return generated_attribute("audio", name)


def __dir__() -> list[str]:
    """Return the module's names and its tasks."""
    return sorted({*globals(), *__all__})
