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
    "ConvertVoice",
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
    "Separate",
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
    "convert_voice",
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
    "separate",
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
    from senselab._api.generated import _audio_align as align
    from senselab._api.generated import _audio_augment as augment
    from senselab._api.generated import _audio_backchannels as backchannels
    from senselab._api.generated import _audio_classify as classify
    from senselab._api.generated import _audio_convert_voice as convert_voice
    from senselab._api.generated import _audio_diarize as diarize
    from senselab._api.generated import _audio_embedding_centre as embedding_centre
    from senselab._api.generated import _audio_embedding_mean as embedding_mean
    from senselab._api.generated import _audio_embeddings as embeddings
    from senselab._api.generated import _audio_enhance as enhance
    from senselab._api.generated import _audio_mask_spans as mask_spans
    from senselab._api.generated import _audio_normalize_loudness as normalize_loudness
    from senselab._api.generated import _audio_redact as redact
    from senselab._api.generated import _audio_reverberate as reverberate
    from senselab._api.generated import _audio_scene_quality as scene_quality
    from senselab._api.generated import _audio_separate as separate
    from senselab._api.generated import _audio_speaker_enrollment as speaker_enrollment
    from senselab._api.generated import _audio_speaker_roles as speaker_roles
    from senselab._api.generated import _audio_speaker_similarity as speaker_similarity
    from senselab._api.generated import _audio_speech_probability as speech_probability
    from senselab._api.generated import _audio_speech_to_text as speech_to_text
    from senselab._api.generated import _audio_turn_taking as turn_taking
    from senselab._api.generated import _audio_turn_taking_events as turn_taking_events
    from senselab._api.generated import _audio_unwritten_speech as unwritten_speech
    from senselab._api.generated import _audio_vocal_affect as vocal_affect
    from senselab._api.generated import _audio_voice_features as voice_features
    from senselab._api.generated import _audio_word_consensus as word_consensus

    Align = _namespace.Align
    Augment = _namespace.Augment
    Backchannels = _namespace.Backchannels
    Classify = _namespace.Classify
    ConvertVoice = _namespace.ConvertVoice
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
    Separate = _namespace.Separate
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


def __getattr__(name: str) -> Any:
    """Return the generated task class or function `name` of `audio`."""
    return generated_attribute("audio", name)


def __dir__() -> list[str]:
    """Return the module's names and its tasks."""
    return sorted({*globals(), *__all__})
