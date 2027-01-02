"""The `audio.*` tasks, generated from the declarations; do not edit.

Regenerate with `uv run python scripts/generate_task_api.py`.
"""

# ruff: noqa

from typing import TYPE_CHECKING, Any

from senselab._api.namespaces import generated_attribute

__all__ = [
    "Align",
    "Augment",
    "Backchannels",
    "Classify",
    "Diarize",
    "EmbeddingCentre",
    "EmbeddingMean",
    "Embeddings",
    "Enhance",
    "MaskSpans",
    "NormalizeLoudness",
    "Redact",
    "Reverberate",
    "SceneQuality",
    "SpeakerEnrollment",
    "SpeakerRoles",
    "SpeakerSimilarity",
    "SpeechProbability",
    "SpeechToText",
    "TurnTaking",
    "TurnTakingEvents",
    "UnwrittenSpeech",
    "VocalAffect",
    "VoiceFeatures",
    "WordConsensus",
    "align",
    "augment",
    "backchannels",
    "classify",
    "diarize",
    "embedding_centre",
    "embedding_mean",
    "embeddings",
    "enhance",
    "mask_spans",
    "normalize_loudness",
    "redact",
    "reverberate",
    "scene_quality",
    "speaker_enrollment",
    "speaker_roles",
    "speaker_similarity",
    "speech_probability",
    "speech_to_text",
    "turn_taking",
    "turn_taking_events",
    "unwritten_speech",
    "vocal_affect",
    "voice_features",
    "word_consensus",
]

if TYPE_CHECKING:
    from senselab._api.generated import audio as _namespace

    Align = _namespace.Align
    Augment = _namespace.Augment
    Backchannels = _namespace.Backchannels
    Classify = _namespace.Classify
    Diarize = _namespace.Diarize
    EmbeddingCentre = _namespace.EmbeddingCentre
    EmbeddingMean = _namespace.EmbeddingMean
    Embeddings = _namespace.Embeddings
    Enhance = _namespace.Enhance
    MaskSpans = _namespace.MaskSpans
    NormalizeLoudness = _namespace.NormalizeLoudness
    Redact = _namespace.Redact
    Reverberate = _namespace.Reverberate
    SceneQuality = _namespace.SceneQuality
    SpeakerEnrollment = _namespace.SpeakerEnrollment
    SpeakerRoles = _namespace.SpeakerRoles
    SpeakerSimilarity = _namespace.SpeakerSimilarity
    SpeechProbability = _namespace.SpeechProbability
    SpeechToText = _namespace.SpeechToText
    TurnTaking = _namespace.TurnTaking
    TurnTakingEvents = _namespace.TurnTakingEvents
    UnwrittenSpeech = _namespace.UnwrittenSpeech
    VocalAffect = _namespace.VocalAffect
    VoiceFeatures = _namespace.VoiceFeatures
    WordConsensus = _namespace.WordConsensus
    align = _namespace.align
    augment = _namespace.augment
    backchannels = _namespace.backchannels
    classify = _namespace.classify
    diarize = _namespace.diarize
    embedding_centre = _namespace.embedding_centre
    embedding_mean = _namespace.embedding_mean
    embeddings = _namespace.embeddings
    enhance = _namespace.enhance
    mask_spans = _namespace.mask_spans
    normalize_loudness = _namespace.normalize_loudness
    redact = _namespace.redact
    reverberate = _namespace.reverberate
    scene_quality = _namespace.scene_quality
    speaker_enrollment = _namespace.speaker_enrollment
    speaker_roles = _namespace.speaker_roles
    speaker_similarity = _namespace.speaker_similarity
    speech_probability = _namespace.speech_probability
    speech_to_text = _namespace.speech_to_text
    turn_taking = _namespace.turn_taking
    turn_taking_events = _namespace.turn_taking_events
    unwritten_speech = _namespace.unwritten_speech
    vocal_affect = _namespace.vocal_affect
    voice_features = _namespace.voice_features
    word_consensus = _namespace.word_consensus


def __getattr__(name: str) -> Any:
    """Return the generated task class or function `name` of `audio`."""
    return generated_attribute("audio", name)


def __dir__() -> list[str]:
    """Return the module's names and its tasks."""
    return sorted({*globals(), *__all__})
