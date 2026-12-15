"""The tasks shared by their backends, and the modules whose import declares the tasks and backends of the API."""

from typing import Literal

from pydantic import Field
from senselab_core.kernel.declare import ParamsOrdered, TaskParams, task
from senselab_core.kernel.results import Embedding, Intervals, TextSpans, Transcript
from senselab_core.kernel.signals import Audio, Text

from senselab.text.tasks.pii_spans.profile import SLICE_SOURCE, PiiProfile, packaged_profile

DECLARATION_MODULES: tuple[str, ...] = (
    "senselab._api.declarations",
    "senselab.signal.tasks.resample",
    "senselab.signal.tasks.channels",
    "senselab.signal.tasks.filter",
    "senselab.signal.tasks.rescale",
    "senselab.signal.tasks.crop",
    "senselab.signal.tasks.place",
    "senselab.signal.tasks.envelope",
    "senselab.signal.tasks.windows",
    "senselab.signal.tasks.spectrum",
    "senselab.signal.tasks.activity",
    "senselab.signal.tasks.spans",
    "senselab.signal.tasks.qc",
    "senselab.signal.tasks.summarize",
    "senselab.signal.tasks.synchronize",
    "senselab.signal.tasks.impute",
    "senselab.signal.tasks.regularize",
    "senselab.signal.tasks.peaks",
    "senselab.metrics.tasks.wer",
    "senselab.metrics.tasks.der",
    "senselab.metrics.tasks.eer",
    "senselab.metrics.tasks.span_f1",
    "senselab.metrics.tasks.resample_error",
    "senselab.audio.tasks.speech_to_text.huggingface",
    "senselab.audio.tasks.speech_to_text.crisperwhisper_backend",
    "senselab.audio.tasks.speaker_diarization.pyannote_backend",
    "senselab.audio.tasks.embeddings.speechbrain_backend",
    "senselab.audio.tasks.voice_features.declaration",
    "senselab.audio.tasks.voice_features.praat_backend",
    "senselab.audio.tasks.voice_features.opensmile_backend",
    "senselab.text.tasks.pii_spans.transformers_backend",
    "senselab.text.tasks.pii_spans.vllm_backend",
)
"""Importable modules whose classes are decorated as tasks and backends, in declaration order."""

_PROFILE = (SLICE_SOURCE,)
"""The packaged file every task declared here reads: importing this module imports the pii_spans profile."""


class SpeechToTextParams(TaskParams):
    """Params of `audio.speech_to_text`: `language` an ISO 639-1 code (None: detect), `timestamps` the finest level."""

    language: str | None = None
    timestamps: Literal["word", "segment", "none"] = "word"


@task(name="audio.speech_to_text", version="1", kind="transform", replaces=("speech_to_text",), data_sources=_PROFILE)
class SpeechToText:
    """Transcribe mono speech to a `Transcript`: segments, each dividing into words when `timestamps` is `word`."""

    inputs = {"audio": Audio}
    outputs = {"transcript": Transcript}
    Params = SpeechToTextParams


class DiarizeParams(TaskParams):
    """Params of `audio.diarize`: the speaker count when known (`num_speakers`) or its bounds, each at least 1."""

    num_speakers: int | None = Field(default=None, ge=1)
    min_speakers: int | None = Field(default=None, ge=1)
    max_speakers: int | None = Field(default=None, ge=1)


@task(
    name="audio.diarize",
    version="2",
    kind="transform",
    replaces=("diarize",),
    data_sources=_PROFILE,
    constraints=(ParamsOrdered(low="min_speakers", high="max_speakers"),),
)
class Diarize:
    """Find who speaks when in mono speech: speaker turns as `Intervals`, labelled by speaker, ordered by start."""

    inputs = {"audio": Audio}
    outputs = {"turns": Intervals}
    Params = DiarizeParams


class EmbeddingsParams(TaskParams):
    """Params of `audio.embeddings`: the model's `output` layer, `mean`-pooled into one vector."""

    layers: Literal["output"] = "output"
    pool: Literal["mean"] = "mean"


@task(name="audio.embeddings", version="1", kind="transform", replaces=("speaker_embeddings",), data_sources=_PROFILE)
class Embeddings:
    """Embed mono speech as one `Embedding`, in the space of the model that produced it."""

    inputs = {"audio": Audio}
    outputs = {"embedding": Embedding}
    Params = EmbeddingsParams


class PiiSpansParams(TaskParams):
    """Params of `text.pii_spans`: the `profile` slice the prompt is built from, the `family` selecting guidance."""

    profile: PiiProfile = Field(
        default_factory=packaged_profile,
        description=(
            "The slice the prompt is built from: an `instruction`, the `categories` a span may carry (each a "
            "`name` in capitals and a `description`) and optional `families` of guidance. Omitted, the packaged one."
        ),
        examples=[
            {
                "instruction": "Mark every span of personally identifying information in the text.",
                "categories": [
                    {"name": "PERSON", "description": "A person's name."},
                    {"name": "EMAIL", "description": "An email address."},
                ],
            }
        ],
    )
    family: str | None = Field(default=None, description="The task family selecting guidance from the profile.")


@task(name="text.pii_spans", version="1", kind="transform", replaces=("pii_spans",), data_sources=_PROFILE)
class PiiSpans:
    """Find the spans of a text that identify a person: `TextSpans` labelled by category, each with a score."""

    inputs = {"text": Text}
    outputs = {"spans": TextSpans}
    Params = PiiSpansParams
