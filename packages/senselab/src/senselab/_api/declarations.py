"""The tasks shared by their backends, and the modules whose import declares the tasks and backends of the API."""

from typing import Annotated, Literal

from pydantic import AfterValidator, Field, model_validator
from senselab_core.kernel.declare import WHOLE_KEY, InputsAgree, ParamsOrdered, TaskParams, task
from senselab_core.kernel.languages import short_code
from senselab_core.kernel.results import Annotation, Embedding, Intervals, LayerEmbeddings, TextSpans, Transcript
from senselab_core.kernel.signals import Audio, Text

from senselab.text.tasks.pii_spans.profile import SLICE_SOURCE, PiiProfile, packaged_profile

DECLARATION_MODULES: tuple[str, ...] = (
    "senselab._api.declarations",
    "senselab.signal.tasks.resample",
    "senselab.signal.tasks.channels",
    "senselab.signal.tasks.mask_by_label",
    "senselab.signal.tasks.filter",
    "senselab.signal.tasks.group_embeddings",
    "senselab.signal.tasks.rescale",
    "senselab.signal.tasks.crop",
    "senselab.signal.tasks.crop_pyav_backend",
    "senselab.signal.tasks.place",
    "senselab.signal.tasks.merge_windows",
    "senselab.signal.tasks.envelope",
    "senselab.signal.tasks.windows",
    "senselab.signal.tasks.windows_pyav_backend",
    "senselab.signal.tasks.spectrum",
    "senselab.signal.tasks.activity",
    "senselab.signal.tasks.background_level",
    "senselab.signal.tasks.spans",
    "senselab.signal.tasks.qc",
    "senselab.signal.tasks.summarize",
    "senselab.signal.tasks.changes",
    "senselab.signal.tasks.synchronize",
    "senselab.signal.tasks.impute",
    "senselab.signal.tasks.regularize",
    "senselab.signal.tasks.peaks",
    "senselab.metrics.tasks.wer",
    "senselab.metrics.tasks.der",
    "senselab.metrics.tasks.eer",
    "senselab.metrics.tasks.span_f1",
    "senselab.metrics.tasks.interval_detection",
    "senselab.metrics.tasks.event_detection",
    "senselab.metrics.tasks.resample_error",
    "senselab.metrics.tasks.asr_agreement",
    "senselab.metrics.tasks.expected_words",
    "senselab.audio.tasks.speech_to_text.huggingface",
    "senselab.audio.tasks.speech_to_text.crisperwhisper_backend",
    "senselab.audio.tasks.speech_to_text.qwen_asr_backend",
    "senselab.audio.tasks.forced_alignment.qwen_aligner_backend",
    "senselab.audio.tasks.forced_alignment.mms_backend",
    "senselab.audio.tasks.forced_alignment.pasketti_phonetic_backend",
    "senselab.audio.tasks.speech_to_text.canary_qwen_backend",
    "senselab.audio.tasks.speaker_diarization.pyannote_backend",
    "senselab.audio.tasks.speaker_diarization.sortformer_backend",
    "senselab.audio.tasks.embeddings.speechbrain_backend",
    "senselab.audio.tasks.voice_features.declaration",
    "senselab.audio.tasks.voice_features.praat_backend",
    "senselab.audio.tasks.voice_features.opensmile_backend",
    "senselab.audio.tasks.embeddings.transformers_backend",
    "senselab.audio.tasks.classify.transformers_backend",
    "senselab.audio.tasks.classify.yamnet_backend",
    "senselab.audio.tasks.enhancement.speechbrain_backend",
    "senselab.audio.tasks.scene_quality.brouhaha_backend",
    "senselab.audio.tasks.word_consensus.consensus",
    "senselab.audio.tasks.redact.mask",
    "senselab.audio.tasks.turn_taking.backchannels",
    "senselab.audio.tasks.turn_taking.maai_backend",
    "senselab.audio.tasks.turn_taking.events",
    "senselab.multimodal.tasks.demux.declaration",
    "senselab.multimodal.tasks.demux.pyav_backend",
    "senselab.video.tasks.standardize.api",
    "senselab.video.tasks.standardize.ffmpeg_backend",
    "senselab.video.tasks.embeddings.api",
    "senselab.video.tasks.embeddings.transformers_backend",
    "senselab.video.tasks.localize_events.api",
    "senselab.video.tasks.localize_events.vllm_backend",
    "senselab.video.tasks.localize_events.glimmer_backend",
    "senselab.video.tasks.sample_frames.api",
    "senselab.video.tasks.sample_frames.pyav_backend",
    "senselab.video.tasks.frame_metrics.api",
    "senselab.video.tasks.frame_metrics.pyav_backend",
    "senselab.video.tasks.describe_scene.api",
    "senselab.video.tasks.describe_scene.transformers_backend",
    "senselab.video.tasks.describe_scene.vllm_backend",
    "senselab.video.tasks.tiles.api",
    "senselab.video.tasks.tiles.opencv_backend",
    "senselab.video.tasks.face_landmarks.api",
    "senselab.video.tasks.face_landmarks.mediapipe_backend",
    "senselab.video.tasks.gaze",
    "senselab.video.tasks.face_embeddings.api",
    "senselab.video.tasks.face_embeddings.sface_backend",
    "senselab.video.tasks.facial_affect.api",
    "senselab.video.tasks.facial_affect.pyfeat_backend",
    "senselab.labels.tasks.membership",
    "senselab.labels.tasks.floor_transfers",
    "senselab.labels.tasks.overlaps",
    "senselab.labels.tasks.entrainment",
    "senselab.labels.tasks.check_rules",
    "senselab.audio.tasks.speaker_enrollment.centroid",
    "senselab.audio.tasks.speaker_similarity.similarity",
    "senselab.audio.tasks.embedding_centring.mean",
    "senselab.audio.tasks.embedding_centring.centre",
    "senselab.text.tasks.pii_spans.vllm_backend",
    "senselab.text.tasks.pii_spans.transformers_backend",
    "senselab.text.tasks.conversation.turns",
    "senselab.text.tasks.conversation.dialogue_acts",
    "senselab.text.tasks.conversation.dialogue_acts_rules",
    "senselab.text.tasks.conversation.dialogue_acts_vllm_backend",
    "senselab.text.tasks.conversation.disfluencies",
    "senselab.text.tasks.conversation.turn_markers",
    "senselab.text.tasks.classify.api",
    "senselab.text.tasks.classify.transformers_backend",
    "senselab.text.tasks.valence",
)
"""Importable modules whose classes are decorated as tasks and backends, in declaration order."""

_PROFILE = (SLICE_SOURCE,)
"""The packaged file every task declared here reads: importing this module imports the pii_spans profile."""


class SpeechToTextParams(TaskParams):
    """Params of `audio.speech_to_text`: `language` an ISO 639-1 code (None: detect), `timestamps` the finest level.

    The transcript holds the language, given or detected, or `und` when it could not be told or parts of the recording
    are in different ones.
    A model that cannot detect one leaves it out.
    """

    language: Annotated[str, AfterValidator(short_code)] | None = None
    timestamps: Literal["word", "segment", "none"] = "word"


@task(name="audio.speech_to_text", version="1", kind="transform", replaces=("speech_to_text",), data_sources=_PROFILE)
class SpeechToText:
    """Transcribe mono speech to a `Transcript`: segments, each dividing into words when `timestamps` is `word`."""

    inputs = {"audio": Audio}
    outputs = {"transcript": Transcript}
    Params = SpeechToTextParams


class AlignParams(TaskParams):
    """Params of `audio.align`: `language`, an ISO 639-1 code; none is the transcript's.

    When neither names one, English is assumed, which the run says. A transcript with words that is in another language
    than the one given, undetermined, or in one the backend does not take, is refused.
    """

    language: Annotated[str, AfterValidator(short_code)] | None = None


@task(
    name="audio.align",
    version="1",
    kind="transform",
    data_sources=_PROFILE,
    constraints=(InputsAgree(ports=("audio", "transcript"), property="clock_id"),),
)
class Align:
    """Place the words of a `Transcript` on its audio: each segment divides into words with spans on the model's grid.

    A segment is placed within its own span, read as time from the start of the audio and clipped to it, or within all
    the audio when it has none; the output is on the audio's clock. A transcript without words gives an empty one and a
    note. `pasketti-phonetic` listens inside segments, so with no segment it hears nothing, even when there is speech.
    """

    inputs = {"audio": Audio, "transcript": Transcript}
    outputs = {"transcript": Transcript}
    Params = AlignParams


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
    """Find who speaks when in mono speech: speaker turns as `Intervals`, labeled by speaker, ordered by start."""

    inputs = {"audio": Audio}
    outputs = {"turns": Intervals}
    Params = DiarizeParams


class EmbeddingsParams(TaskParams):
    """Params of `audio.embeddings`: the model's `output` layer or `all` its hidden layers, `mean`-pooled or not."""

    layers: Literal["output", "all"] = Field(
        default="output",
        description="`output`: the model's output layer; `all`: every hidden layer, the embedding layer first.",
        examples=["all"],
    )
    pool: Literal["mean", "none"] = Field(
        default="mean",
        description="`mean`: one frame, the mean over the item's frames; `none`: a vector per frame of the model.",
        examples=["none"],
    )


@task(name="audio.embeddings", version="2", kind="transform", replaces=("speaker_embeddings",), data_sources=_PROFILE)
class Embeddings:
    """Embed mono speech in the space of the model that produced it.

    The output layer mean-pooled is one `Embedding`, and `layer_embeddings` is `Absent` (`not-requested`). Any other
    choice of `layers` and `pool` is one `LayerEmbeddings`, a stack of layers by frames, and `embedding` is `Absent`.
    A backend that does not give a choice refuses it at plan time. `layers="all"` runs the model with every hidden
    layer held, so its items are limited in length (a content fault names the limit).

    With the default model, the result's provenance has the count `shorter_than_training` under `senselab:validation`:
    1 for audio shorter than the 3.0 s pieces the model was trained on, else 0. A vector of a shorter piece may tell
    speakers apart less well; how much less was not measured here.
    """

    inputs = {"audio": Audio}
    outputs = {"embedding": Embedding, "layer_embeddings": LayerEmbeddings}
    Params = EmbeddingsParams


class ClassifyParams(TaskParams):
    """Params of `audio.classify`: windows of `win_length_s` every `hop_length_s`; none scores the whole audio."""

    win_length_s: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Window length in seconds, at most the model's maximum input (10.255 s for the default AST model). "
            "None: windows of the model's maximum input, tiling the audio, or the whole audio as one window for a "
            "model with no limit."
        ),
        examples=[1.0],
    )
    hop_length_s: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Seconds between window starts; None is half of `win_length_s`.",
        examples=[0.5],
    )

    @model_validator(mode="after")
    def _hop_needs_a_window(self) -> "ClassifyParams":
        if self.hop_length_s is not None and self.win_length_s is None:
            raise ValueError("hop_length_s needs win_length_s; whole-audio scoring has no hop")
        return self


@task(
    name="audio.classify",
    version="1",
    kind="transform",
    data_sources=_PROFILE,
    bounded_by_input=("win_length_s",),
)
class Classify:
    """Score mono speech against a model's labels: one `Intervals` row per window, a column per label."""

    inputs = {"audio": Audio}
    outputs = {"scores": Intervals}
    Params = ClassifyParams


class MembershipParams(TaskParams):
    """Params of `labels.membership`: `top_k`, the labels kept per window."""

    top_k: int = Field(default=1, ge=1, description="Labels kept per window, best first.", examples=[3])


@task(name="labels.membership", version="1", kind="transform", data_sources=_PROFILE)
class Membership:
    """Pick the labels with the largest scores in each window of `Intervals` scores: one row per kept label."""

    inputs = {"scores": Intervals}
    outputs = {"labels": Intervals}
    Params = MembershipParams


class SpeakerEnrollmentParams(TaskParams):
    """Params of `audio.speaker_enrollment`: the `aggregate` of the recordings' directions, and its `trim_fraction`."""

    aggregate: Literal["spherical_mean", "trimmed_mean", "medoid"] = Field(
        default="spherical_mean",
        description=(
            "`spherical_mean`: the mean direction of the unit-length embeddings. `trimmed_mean`: the same after "
            "dropping the `trim_fraction` of embeddings least aligned with the rest. `medoid`: the embedding "
            "nearest all the others by angle."
        ),
        examples=["trimmed_mean"],
    )
    trim_fraction: float = Field(
        default=0.1,
        ge=0,
        lt=0.5,
        allow_inf_nan=False,
        description="The share of embeddings `trimmed_mean` drops, rounded down; no other aggregate takes it.",
        examples=[0.25],
    )

    reject_contamination: bool = Field(
        default=False,
        description="Keep only the largest group of the embeddings, found by clustering on angle, before pooling them.",
        examples=[True],
    )

    @model_validator(mode="after")
    def _trim_fraction_belongs_to_the_trimmed_mean(self) -> "SpeakerEnrollmentParams":
        if self.aggregate != "trimmed_mean" and self.trim_fraction != type(self).model_fields["trim_fraction"].default:
            raise ValueError(f"trim_fraction applies to aggregate trimmed_mean, not {self.aggregate}")
        return self


@task(name="audio.speaker_enrollment", version="1", kind="transform", data_sources=_PROFILE)
class SpeakerEnrollment:
    """Pool the embeddings of one speaker's recordings into one enrollment `Embedding` in their space.

    The embeddings are unit-normalized on entry, so a recording counts by its direction and not its loudness; one with
    no direction is set aside, and at least two are needed. With `reject_contamination` the embeddings are first
    clustered by angle and only the largest group is kept. Run it over a grouping key to enroll each participant.
    """

    inputs = {"embeddings": list[Embedding]}
    outputs = {"embedding": Embedding}
    Params = SpeakerEnrollmentParams


@task(name="audio.speaker_similarity", version="1", kind="transform", data_sources=_PROFILE)
class SpeakerSimilarity:
    """Score how alike two embeddings of one space are: an `Annotation` labeled `cosine`, scored by their cosine.

    The score is a measurement; whether it means the same speaker is the caller's threshold to apply. To compare
    embeddings about a mean, give it the outputs of `audio.embedding_centre`.
    """

    inputs = {"left": Embedding, "right": Embedding}
    outputs = {"similarity": Annotation}


@task(name="audio.embedding_mean", version="1", kind="transform", data_sources=_PROFILE)
class EmbeddingMean:
    """Average embeddings of one space, as given and not normalized: the `mean`, at least two of them."""

    inputs = {"embeddings": list[Embedding]}
    outputs = {"mean": Embedding}


@task(name="audio.embedding_centre", version="1", kind="transform", data_sources=_PROFILE)
class EmbeddingCentre:
    """Subtract a `centre` of an embedding's space from it: the `centred` embedding, in a space of its own.

    The space names the center, so a centered embedding is compared only with others centered on the same one, never
    with one that was not centered.
    """

    inputs = {"embedding": Embedding, "centre": Embedding}
    outputs = {"centred": Embedding}


@task(name="audio.enhance", version="1", kind="transform", data_sources=_PROFILE)
class Enhance:
    """Suppress the noise in mono speech: the `enhanced` `Audio` has the input's rate, length and clock."""

    inputs = {"audio": Audio}
    outputs = {"enhanced": Audio}


@task(name="audio.scene_quality", version="1", kind="transform", data_sources=_PROFILE)
class SceneQuality:
    """Estimate the speech activity, signal-to-noise ratio and room clarity of mono audio, frame by frame.

    The `frames` are `Intervals`, a row per model frame and the columns `vad` (probability), `snr` (dB) and `c50` (dB).
    """

    inputs = {"audio": Audio}
    outputs = {"frames": Intervals}


class PiiSpansParams(TaskParams):
    """Params of `text.pii_spans`: the `profile` slice the prompt is built from, the `family` selecting guidance."""

    profile: PiiProfile = Field(
        default_factory=packaged_profile,
        description=(
            "The slice the prompt is built from: an `instruction`, the `categories` a span may carry (each a "
            "`name` in capitals and a `description`) and optional `families` of guidance (none if left out). It is "
            "given whole; omitted, the packaged one."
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
        json_schema_extra={WHOLE_KEY: True},
    )
    family: str | None = Field(default=None, description="The task family selecting guidance from the profile.")


@task(name="text.pii_spans", version="1", kind="transform", replaces=("pii_spans",), data_sources=_PROFILE)
class PiiSpans:
    """Find the spans of a text that identify a person: `TextSpans` labeled by category, each with a score."""

    inputs = {"text": Text}
    outputs = {"spans": TextSpans}
    Params = PiiSpansParams
