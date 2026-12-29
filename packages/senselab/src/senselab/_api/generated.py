"""Task classes and functions generated from the task declarations; do not edit.

Regenerate with `uv run python scripts/generate_task_api.py`.
"""

# ruff: noqa

import senselab._api.declarations
import senselab.signal.tasks.resample
import senselab.signal.tasks.channels
import senselab.signal.tasks.mask_by_label
import senselab.signal.tasks.filter
import senselab.signal.tasks.group_embeddings
import senselab.signal.tasks.rescale
import senselab.signal.tasks.crop
import senselab.signal.tasks.crop_pyav_backend
import senselab.signal.tasks.place
import senselab.signal.tasks.merge_windows
import senselab.signal.tasks.envelope
import senselab.signal.tasks.windows
import senselab.signal.tasks.windows_pyav_backend
import senselab.signal.tasks.spectrum
import senselab.signal.tasks.above_background
import senselab.signal.tasks.activity
import senselab.signal.tasks.background_level
import senselab.signal.tasks.track_movement
import senselab.signal.tasks.select_rows
import senselab.signal.tasks.spans
import senselab.signal.tasks.qc
import senselab.signal.tasks.summarize
import senselab.signal.tasks.changes
import senselab.signal.tasks.synchronize
import senselab.signal.tasks.impute
import senselab.signal.tasks.regularize
import senselab.signal.tasks.peaks
import senselab.metrics.tasks.wer
import senselab.metrics.tasks.der
import senselab.metrics.tasks.eer
import senselab.metrics.tasks.span_f1
import senselab.metrics.tasks.interval_detection
import senselab.metrics.tasks.event_detection
import senselab.metrics.tasks.resample_error
import senselab.metrics.tasks.asr_agreement
import senselab.metrics.tasks.expected_words
import senselab.audio.tasks.speech_to_text.huggingface
import senselab.audio.tasks.speech_to_text.crisperwhisper_backend
import senselab.audio.tasks.speech_to_text.qwen_asr_backend
import senselab.audio.tasks.forced_alignment.qwen_aligner_backend
import senselab.audio.tasks.forced_alignment.mms_backend
import senselab.audio.tasks.forced_alignment.pasketti_phonetic_backend
import senselab.audio.tasks.speech_to_text.canary_qwen_backend
import senselab.audio.tasks.speaker_diarization.pyannote_backend
import senselab.audio.tasks.speaker_diarization.sortformer_backend
import senselab.audio.tasks.embeddings.speechbrain_backend
import senselab.audio.tasks.voice_features.declaration
import senselab.audio.tasks.voice_features.praat_backend
import senselab.audio.tasks.voice_features.opensmile_backend
import senselab.audio.tasks.embeddings.transformers_backend
import senselab.audio.tasks.classify.transformers_backend
import senselab.audio.tasks.classify.yamnet_backend
import senselab.audio.tasks.enhancement.speechbrain_backend
import senselab.audio.tasks.scene_quality.brouhaha_backend
import senselab.audio.tasks.word_consensus.consensus
import senselab.audio.tasks.redact.mask
import senselab.audio.tasks.turn_taking.backchannels
import senselab.audio.tasks.turn_taking.maai_backend
import senselab.audio.tasks.turn_taking.events
import senselab.multimodal.tasks.demux.declaration
import senselab.multimodal.tasks.demux.pyav_backend
import senselab.video.tasks.standardize.api
import senselab.video.tasks.standardize.ffmpeg_backend
import senselab.video.tasks.embeddings.api
import senselab.video.tasks.embeddings.transformers_backend
import senselab.video.tasks.localize_events.api
import senselab.video.tasks.localize_events.vllm_backend
import senselab.video.tasks.localize_events.glimmer_backend
import senselab.video.tasks.sample_frames.api
import senselab.video.tasks.sample_frames.pyav_backend
import senselab.video.tasks.frame_metrics.api
import senselab.video.tasks.frame_metrics.pyav_backend
import senselab.video.tasks.describe_scene.api
import senselab.video.tasks.describe_scene.transformers_backend
import senselab.video.tasks.describe_scene.vllm_backend
import senselab.video.tasks.tiles.api
import senselab.video.tasks.tiles.opencv_backend
import senselab.video.tasks.face_landmarks.api
import senselab.video.tasks.face_landmarks.mediapipe_backend
import senselab.video.tasks.gaze
import senselab.video.tasks.track
import senselab.video.tasks.face_embeddings.api
import senselab.video.tasks.face_embeddings.sface_backend
import senselab.video.tasks.face_boxes.api
import senselab.video.tasks.face_boxes.yunet_backend
import senselab.video.tasks.facial_affect.api
import senselab.video.tasks.facial_affect.pyfeat_backend
import senselab.labels.tasks.membership
import senselab.labels.tasks.floor_transfers
import senselab.labels.tasks.overlaps
import senselab.labels.tasks.entrainment
import senselab.labels.tasks.check_rules
import senselab.audio.tasks.speaker_enrollment.centroid
import senselab.audio.tasks.speaker_similarity.similarity
import senselab.audio.tasks.embedding_centring.mean
import senselab.audio.tasks.embedding_centring.centre
import senselab.text.tasks.pii_spans.vllm_backend
import senselab.text.tasks.pii_spans.transformers_backend
import senselab.text.tasks.conversation.turns
import senselab.text.tasks.conversation.dialogue_acts
import senselab.text.tasks.conversation.dialogue_acts_rules
import senselab.text.tasks.conversation.dialogue_acts_vllm_backend
import senselab.text.tasks.conversation.disfluencies
import senselab.text.tasks.conversation.turn_markers
import senselab.text.tasks.classify.api
import senselab.text.tasks.classify.transformers_backend
import senselab.text.tasks.valence

from collections.abc import Mapping
from os import PathLike
from senselab._api.call import ConfiguredTask, UNSET, checked
from senselab.labels.tasks.check_rules import Rule
from senselab.signal.tasks.qc import QcMeasure
from senselab.signal.tasks.spectrum import Measure
from senselab.signal.tasks.summarize import Stat
from senselab.text.tasks.pii_spans.profile import PiiProfile
from senselab.video.tasks.describe_scene.api import ScenePrompt
from senselab.video.tasks.frame_metrics.api import Bars, CameraOff, NearBlack
from senselab.video.tasks.localize_events.api import Label, PromptTemplate
from senselab.video.tasks.sample_frames.api import Comparison
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Dataset
from senselab_core.kernel.identity import ModelRef
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Embedding, EmbeddingRows, Events, Intervals, TextSpans, Transcript, Trials
from senselab_core.kernel.signals import Audio, Recording, RegularSeries, Sequenced, Text
from senselab_core.runtime.call import Result, TaskCall
from senselab_core.runtime.execution.results import ResultSet
from typing import Any, Literal

__all__ = [
    "audio",
    "labels",
    "metrics",
    "multimodal",
    "signal",
    "text",
    "video",
]


class audio:
    """The `audio.*` tasks."""

    class SpeechToText(ConfiguredTask):
        """The configured, immutable task audio.speech_to_text v1 (transform): audio -> transcript."""

        name = "audio.speech_to_text"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            language: str | None = None,
            timestamps: Literal["word", "segment", "none"] = "word",
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "language": language,
                    "timestamps": timestamps,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            language: str | None = UNSET,
            timestamps: Literal["word", "segment", "none"] = UNSET,
        ) -> "audio.SpeechToText":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "language": language,
                    "timestamps": timestamps,
                },
            )

        def call(
            self,
            audio: Audio | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "audio": audio,
                },
            )

        def __call__(
            self,
            audio: Audio | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "audio": audio,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("audio.speech_to_text")
    def speech_to_text(
        audio: Audio | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        language: str | None = None,
        timestamps: Literal["word", "segment", "none"] = "word",
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `audio.SpeechToText` on the inputs: exactly `audio.SpeechToText(model, **params)(...)`.

        Transcribe mono speech to a `Transcript`: segments, each dividing into words when `timestamps` is `word`.
        """
        return _audio_SpeechToText(
            model,
            language=language,
            timestamps=timestamps,
            backend_params=backend_params,
        )(audio)

    class Align(ConfiguredTask):
        """The configured, immutable task audio.align v1 (transform): audio, transcript -> transcript."""

        name = "audio.align"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            language: str | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "language": language,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            language: str | None = UNSET,
        ) -> "audio.Align":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "language": language,
                },
            )

        def call(
            self,
            audio: Audio | str | PathLike[str],
            transcript: Transcript | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "audio": audio,
                    "transcript": transcript,
                },
            )

        def __call__(
            self,
            audio: Audio | str | PathLike[str],
            transcript: Transcript | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "audio": audio,
                    "transcript": transcript,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("audio.align")
    def align(
        audio: Audio | str | PathLike[str],
        transcript: Transcript | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        language: str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `audio.Align` on the inputs: exactly `audio.Align(model, **params)(...)`.

        Place the words of a `Transcript` on its audio: each segment divides into words with spans on the model's grid.
        """
        return _audio_Align(
            model,
            language=language,
            backend_params=backend_params,
        )(audio, transcript)

    class Diarize(ConfiguredTask):
        """The configured, immutable task audio.diarize v2 (transform): audio -> turns."""

        name = "audio.diarize"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            num_speakers: int | None = None,
            min_speakers: int | None = None,
            max_speakers: int | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "num_speakers": num_speakers,
                    "min_speakers": min_speakers,
                    "max_speakers": max_speakers,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            num_speakers: int | None = UNSET,
            min_speakers: int | None = UNSET,
            max_speakers: int | None = UNSET,
        ) -> "audio.Diarize":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "num_speakers": num_speakers,
                    "min_speakers": min_speakers,
                    "max_speakers": max_speakers,
                },
            )

        def call(
            self,
            audio: Audio | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "audio": audio,
                },
            )

        def __call__(
            self,
            audio: Audio | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "audio": audio,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("audio.diarize")
    def diarize(
        audio: Audio | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        num_speakers: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `audio.Diarize` on the inputs: exactly `audio.Diarize(model, **params)(...)`.

        Find who speaks when in mono speech: speaker turns as `Intervals`, labeled by speaker, ordered by start.
        """
        return _audio_Diarize(
            model,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            backend_params=backend_params,
        )(audio)

    class Embeddings(ConfiguredTask):
        """The configured, immutable task audio.embeddings v2 (transform): audio -> embedding, layer_embeddings."""

        name = "audio.embeddings"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            layers: Literal["output", "all"] = "output",
            pool: Literal["mean", "none"] = "mean",
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "layers": layers,
                    "pool": pool,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            layers: Literal["output", "all"] = UNSET,
            pool: Literal["mean", "none"] = UNSET,
        ) -> "audio.Embeddings":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "layers": layers,
                    "pool": pool,
                },
            )

        def call(
            self,
            audio: Audio | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "audio": audio,
                },
            )

        def __call__(
            self,
            audio: Audio | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "audio": audio,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("audio.embeddings")
    def embeddings(
        audio: Audio | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        layers: Literal["output", "all"] = "output",
        pool: Literal["mean", "none"] = "mean",
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `audio.Embeddings` on the inputs: exactly `audio.Embeddings(model, **params)(...)`.

        Embed mono speech in the space of the model that produced it.
        """
        return _audio_Embeddings(
            model,
            layers=layers,
            pool=pool,
            backend_params=backend_params,
        )(audio)

    class Classify(ConfiguredTask):
        """The configured, immutable task audio.classify v1 (transform): audio -> scores."""

        name = "audio.classify"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            win_length_s: float | None = None,
            hop_length_s: float | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "win_length_s": win_length_s,
                    "hop_length_s": hop_length_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            win_length_s: float | None = UNSET,
            hop_length_s: float | None = UNSET,
        ) -> "audio.Classify":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "win_length_s": win_length_s,
                    "hop_length_s": hop_length_s,
                },
            )

        def call(
            self,
            audio: Audio | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "audio": audio,
                },
            )

        def __call__(
            self,
            audio: Audio | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "audio": audio,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("audio.classify")
    def classify(
        audio: Audio | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        win_length_s: float | None = None,
        hop_length_s: float | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `audio.Classify` on the inputs: exactly `audio.Classify(model, **params)(...)`.

        Score mono speech against a model's labels: one `Intervals` row per window, a column per label.
        """
        return _audio_Classify(
            model,
            win_length_s=win_length_s,
            hop_length_s=hop_length_s,
            backend_params=backend_params,
        )(audio)

    class SpeakerEnrollment(ConfiguredTask):
        """The configured, immutable task audio.speaker_enrollment v1 (transform): embeddings -> embedding."""

        name = "audio.speaker_enrollment"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            aggregate: Literal["spherical_mean", "trimmed_mean", "medoid"] = "spherical_mean",
            trim_fraction: float = 0.1,
            reject_contamination: bool = False,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "aggregate": aggregate,
                    "trim_fraction": trim_fraction,
                    "reject_contamination": reject_contamination,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            aggregate: Literal["spherical_mean", "trimmed_mean", "medoid"] = UNSET,
            trim_fraction: float = UNSET,
            reject_contamination: bool = UNSET,
        ) -> "audio.SpeakerEnrollment":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "aggregate": aggregate,
                    "trim_fraction": trim_fraction,
                    "reject_contamination": reject_contamination,
                },
            )

        def call(
            self,
            embeddings: object,
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "embeddings": embeddings,
                },
            )

        def __call__(
            self,
            embeddings: object,
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "embeddings": embeddings,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("audio.speaker_enrollment")
    def speaker_enrollment(
        embeddings: object,
        *,
        model: ModelRef | str | None = None,
        aggregate: Literal["spherical_mean", "trimmed_mean", "medoid"] = "spherical_mean",
        trim_fraction: float = 0.1,
        reject_contamination: bool = False,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `audio.SpeakerEnrollment` on the inputs: exactly `audio.SpeakerEnrollment(model, **params)(...)`.

        Pool the embeddings of one speaker's recordings into one enrollment `Embedding` in their space.
        """
        return _audio_SpeakerEnrollment(
            model,
            aggregate=aggregate,
            trim_fraction=trim_fraction,
            reject_contamination=reject_contamination,
            backend_params=backend_params,
        )(embeddings)

    class SpeakerSimilarity(ConfiguredTask):
        """The configured, immutable task audio.speaker_similarity v1 (transform): left, right -> similarity."""

        name = "audio.speaker_similarity"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {},
                backend_params,
            )

        def with_params(
            self,
        ) -> "audio.SpeakerSimilarity":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {},
            )

        def call(
            self,
            left: Embedding | str | PathLike[str],
            right: Embedding | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "left": left,
                    "right": right,
                },
            )

        def __call__(
            self,
            left: Embedding | str | PathLike[str],
            right: Embedding | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "left": left,
                    "right": right,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("audio.speaker_similarity")
    def speaker_similarity(
        left: Embedding | str | PathLike[str],
        right: Embedding | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `audio.SpeakerSimilarity` on the inputs: exactly `audio.SpeakerSimilarity(model, **params)(...)`.

        Score how alike two embeddings of one space are: an `Annotation` labeled `cosine`, scored by their cosine.
        """
        return _audio_SpeakerSimilarity(
            model,
            backend_params=backend_params,
        )(left, right)

    class EmbeddingMean(ConfiguredTask):
        """The configured, immutable task audio.embedding_mean v1 (transform): embeddings -> mean."""

        name = "audio.embedding_mean"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {},
                backend_params,
            )

        def with_params(
            self,
        ) -> "audio.EmbeddingMean":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {},
            )

        def call(
            self,
            embeddings: object,
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "embeddings": embeddings,
                },
            )

        def __call__(
            self,
            embeddings: object,
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "embeddings": embeddings,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("audio.embedding_mean")
    def embedding_mean(
        embeddings: object,
        *,
        model: ModelRef | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `audio.EmbeddingMean` on the inputs: exactly `audio.EmbeddingMean(model, **params)(...)`.

        Average embeddings of one space, as given and not normalized: the `mean`, at least two of them.
        """
        return _audio_EmbeddingMean(
            model,
            backend_params=backend_params,
        )(embeddings)

    class EmbeddingCentre(ConfiguredTask):
        """The configured, immutable task audio.embedding_centre v1 (transform): embedding, centre -> centred."""

        name = "audio.embedding_centre"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {},
                backend_params,
            )

        def with_params(
            self,
        ) -> "audio.EmbeddingCentre":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {},
            )

        def call(
            self,
            embedding: Embedding | str | PathLike[str],
            centre: Embedding | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "embedding": embedding,
                    "centre": centre,
                },
            )

        def __call__(
            self,
            embedding: Embedding | str | PathLike[str],
            centre: Embedding | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "embedding": embedding,
                    "centre": centre,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("audio.embedding_centre")
    def embedding_centre(
        embedding: Embedding | str | PathLike[str],
        centre: Embedding | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `audio.EmbeddingCentre` on the inputs: exactly `audio.EmbeddingCentre(model, **params)(...)`.

        Subtract a `centre` of an embedding's space from it: the `centred` embedding, in a space of its own.
        """
        return _audio_EmbeddingCentre(
            model,
            backend_params=backend_params,
        )(embedding, centre)

    class Enhance(ConfiguredTask):
        """The configured, immutable task audio.enhance v1 (transform): audio -> enhanced."""

        name = "audio.enhance"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {},
                backend_params,
            )

        def with_params(
            self,
        ) -> "audio.Enhance":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {},
            )

        def call(
            self,
            audio: Audio | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "audio": audio,
                },
            )

        def __call__(
            self,
            audio: Audio | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "audio": audio,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("audio.enhance")
    def enhance(
        audio: Audio | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `audio.Enhance` on the inputs: exactly `audio.Enhance(model, **params)(...)`.

        Suppress the noise in mono speech: the `enhanced` `Audio` has the input's rate, length and clock.
        """
        return _audio_Enhance(
            model,
            backend_params=backend_params,
        )(audio)

    class SceneQuality(ConfiguredTask):
        """The configured, immutable task audio.scene_quality v1 (transform): audio -> frames."""

        name = "audio.scene_quality"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {},
                backend_params,
            )

        def with_params(
            self,
        ) -> "audio.SceneQuality":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {},
            )

        def call(
            self,
            audio: Audio | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "audio": audio,
                },
            )

        def __call__(
            self,
            audio: Audio | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "audio": audio,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("audio.scene_quality")
    def scene_quality(
        audio: Audio | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `audio.SceneQuality` on the inputs: exactly `audio.SceneQuality(model, **params)(...)`.

        Estimate the speech activity, signal-to-noise ratio and room clarity of mono audio, frame by frame.
        """
        return _audio_SceneQuality(
            model,
            backend_params=backend_params,
        )(audio)

    class VoiceFeatures(ConfiguredTask):
        """The configured, immutable task audio.voice_features v1 (transform): audio -> features, tracks."""

        name = "audio.voice_features"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            features: tuple[str, ...] | None = None,
            output: Literal["summary", "track"] = "summary",
            f0_range_hz: tuple[float, float] | None = None,
            win_length_s: float | None = None,
            hop_length_s: float | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "features": features,
                    "output": output,
                    "f0_range_hz": f0_range_hz,
                    "win_length_s": win_length_s,
                    "hop_length_s": hop_length_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            features: tuple[str, ...] | None = UNSET,
            output: Literal["summary", "track"] = UNSET,
            f0_range_hz: tuple[float, float] | None = UNSET,
            win_length_s: float | None = UNSET,
            hop_length_s: float | None = UNSET,
        ) -> "audio.VoiceFeatures":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "features": features,
                    "output": output,
                    "f0_range_hz": f0_range_hz,
                    "win_length_s": win_length_s,
                    "hop_length_s": hop_length_s,
                },
            )

        def call(
            self,
            audio: Audio | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "audio": audio,
                },
            )

        def __call__(
            self,
            audio: Audio | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "audio": audio,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("audio.voice_features")
    def voice_features(
        audio: Audio | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        features: tuple[str, ...] | None = None,
        output: Literal["summary", "track"] = "summary",
        f0_range_hz: tuple[float, float] | None = None,
        win_length_s: float | None = None,
        hop_length_s: float | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `audio.VoiceFeatures` on the inputs: exactly `audio.VoiceFeatures(model, **params)(...)`.

        Voice features of mono speech: `features` is one `Intervals` row, the recording, with a named column of each.
        """
        return _audio_VoiceFeatures(
            model,
            features=features,
            output=output,
            f0_range_hz=f0_range_hz,
            win_length_s=win_length_s,
            hop_length_s=hop_length_s,
            backend_params=backend_params,
        )(audio)

    class WordConsensus(ConfiguredTask):
        """The configured, immutable task audio.word_consensus v1 (transform): transcripts -> transcript, agreement."""

        name = "audio.word_consensus"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            point_width_s: float = 0.0,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "point_width_s": point_width_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            point_width_s: float = UNSET,
        ) -> "audio.WordConsensus":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "point_width_s": point_width_s,
                },
            )

        def call(
            self,
            transcripts: object | Absent,
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "transcripts": transcripts,
                },
            )

        def __call__(
            self,
            transcripts: object | Absent,
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "transcripts": transcripts,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("audio.word_consensus")
    def word_consensus(
        transcripts: object | Absent,
        *,
        model: ModelRef | str | None = None,
        point_width_s: float = 0.0,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `audio.WordConsensus` on the inputs: exactly `audio.WordConsensus(model, **params)(...)`.

        Make one transcript of several recognizers' `transcripts` of one recording, and say how far they agree.
        """
        return _audio_WordConsensus(
            model,
            point_width_s=point_width_s,
            backend_params=backend_params,
        )(transcripts)

    class Redact(ConfiguredTask):
        """The configured, immutable task audio.redact v3 (transform): audio, spans, transcript -> audio, masked."""

        name = "audio.redact"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            pad_s: float,
            fill: Literal["silence", "bleep"],
            bleep_hz: float | None = None,
            expand_to_neighbors: bool = False,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "pad_s": pad_s,
                    "fill": fill,
                    "bleep_hz": bleep_hz,
                    "expand_to_neighbors": expand_to_neighbors,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            pad_s: float = UNSET,
            fill: Literal["silence", "bleep"] = UNSET,
            bleep_hz: float | None = UNSET,
            expand_to_neighbors: bool = UNSET,
        ) -> "audio.Redact":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "pad_s": pad_s,
                    "fill": fill,
                    "bleep_hz": bleep_hz,
                    "expand_to_neighbors": expand_to_neighbors,
                },
            )

        def call(
            self,
            audio: Audio | str | PathLike[str],
            spans: TextSpans | str | PathLike[str],
            transcript: Transcript | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "audio": audio,
                    "spans": spans,
                    "transcript": transcript,
                },
            )

        def __call__(
            self,
            audio: Audio | str | PathLike[str],
            spans: TextSpans | str | PathLike[str],
            transcript: Transcript | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "audio": audio,
                    "spans": spans,
                    "transcript": transcript,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("audio.redact")
    def redact(
        audio: Audio | str | PathLike[str],
        spans: TextSpans | str | PathLike[str],
        transcript: Transcript | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        pad_s: float,
        fill: Literal["silence", "bleep"],
        bleep_hz: float | None = None,
        expand_to_neighbors: bool = False,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `audio.Redact` on the inputs: exactly `audio.Redact(model, **params)(...)`.

        Mask the audio where the words that `spans` touch are spoken, and return where.
        """
        return _audio_Redact(
            model,
            pad_s=pad_s,
            fill=fill,
            bleep_hz=bleep_hz,
            expand_to_neighbors=expand_to_neighbors,
            backend_params=backend_params,
        )(audio, spans, transcript)

    class Backchannels(ConfiguredTask):
        """The configured, immutable task audio.backchannels v1 (transform): ipus, turns -> backchannels."""

        name = "audio.backchannels"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            max_s: float = 1.0,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "max_s": max_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            max_s: float = UNSET,
        ) -> "audio.Backchannels":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "max_s": max_s,
                },
            )

        def call(
            self,
            ipus: Intervals | str | PathLike[str],
            turns: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "ipus": ipus,
                    "turns": turns,
                },
            )

        def __call__(
            self,
            ipus: Intervals | str | PathLike[str],
            turns: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "ipus": ipus,
                    "turns": turns,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("audio.backchannels")
    def backchannels(
        ipus: Intervals | str | PathLike[str],
        turns: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        max_s: float = 1.0,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `audio.Backchannels` on the inputs: exactly `audio.Backchannels(model, **params)(...)`.

        Pick the interpausal units of at most `max_s` whose midpoint is in a turn of another speaker, ordered by start.
        """
        return _audio_Backchannels(
            model,
            max_s=max_s,
            backend_params=backend_params,
        )(ipus, turns)

    class TurnTaking(ConfiguredTask):
        """The configured, immutable task audio.turn_taking v1 (transform): audio -> frames."""

        name = "audio.turn_taking"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            backchannel: bool = True,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "backchannel": backchannel,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            backchannel: bool = UNSET,
        ) -> "audio.TurnTaking":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "backchannel": backchannel,
                },
            )

        def call(
            self,
            audio: Audio | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "audio": audio,
                },
            )

        def __call__(
            self,
            audio: Audio | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "audio": audio,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("audio.turn_taking")
    def turn_taking(
        audio: Audio | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        backchannel: bool = True,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `audio.TurnTaking` on the inputs: exactly `audio.TurnTaking(model, **params)(...)`.

        Project who holds the floor next from two speakers' audio, one speaker per channel, named by its channel.
        """
        return _audio_TurnTaking(
            model,
            backchannel=backchannel,
            backend_params=backend_params,
        )(audio)

    class TurnTakingEvents(ConfiguredTask):
        """The configured, immutable task audio.turn_taking_events v1 (transform): frames, turns, ipus, backchannels -> shifts, pauses, opportunities, backchannels, speakers, dyad."""

        name = "audio.turn_taking_events"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            projection_window_s: float = 0.5,
            pause_offset_s: float = 0.05,
            pause_read_s: float = 0.2,
            min_pause_s: float = 0.25,
            shift_threshold: float = 0.5,
            opportunity_threshold: float = 0.5,
            opportunity_separation_s: float = 1.0,
            response_early_s: float = 0.5,
            response_late_s: float = 1.0,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "projection_window_s": projection_window_s,
                    "pause_offset_s": pause_offset_s,
                    "pause_read_s": pause_read_s,
                    "min_pause_s": min_pause_s,
                    "shift_threshold": shift_threshold,
                    "opportunity_threshold": opportunity_threshold,
                    "opportunity_separation_s": opportunity_separation_s,
                    "response_early_s": response_early_s,
                    "response_late_s": response_late_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            projection_window_s: float = UNSET,
            pause_offset_s: float = UNSET,
            pause_read_s: float = UNSET,
            min_pause_s: float = UNSET,
            shift_threshold: float = UNSET,
            opportunity_threshold: float = UNSET,
            opportunity_separation_s: float = UNSET,
            response_early_s: float = UNSET,
            response_late_s: float = UNSET,
        ) -> "audio.TurnTakingEvents":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "projection_window_s": projection_window_s,
                    "pause_offset_s": pause_offset_s,
                    "pause_read_s": pause_read_s,
                    "min_pause_s": min_pause_s,
                    "shift_threshold": shift_threshold,
                    "opportunity_threshold": opportunity_threshold,
                    "opportunity_separation_s": opportunity_separation_s,
                    "response_early_s": response_early_s,
                    "response_late_s": response_late_s,
                },
            )

        def call(
            self,
            frames: Intervals | str | PathLike[str],
            turns: Intervals | str | PathLike[str],
            ipus: Intervals | str | PathLike[str],
            backchannels: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "frames": frames,
                    "turns": turns,
                    "ipus": ipus,
                    "backchannels": backchannels,
                },
            )

        def __call__(
            self,
            frames: Intervals | str | PathLike[str],
            turns: Intervals | str | PathLike[str],
            ipus: Intervals | str | PathLike[str],
            backchannels: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "frames": frames,
                    "turns": turns,
                    "ipus": ipus,
                    "backchannels": backchannels,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("audio.turn_taking_events")
    def turn_taking_events(
        frames: Intervals | str | PathLike[str],
        turns: Intervals | str | PathLike[str],
        ipus: Intervals | str | PathLike[str],
        backchannels: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        projection_window_s: float = 0.5,
        pause_offset_s: float = 0.05,
        pause_read_s: float = 0.2,
        min_pause_s: float = 0.25,
        shift_threshold: float = 0.5,
        opportunity_threshold: float = 0.5,
        opportunity_separation_s: float = 1.0,
        response_early_s: float = 0.5,
        response_late_s: float = 1.0,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `audio.TurnTakingEvents` on the inputs: exactly `audio.TurnTakingEvents(model, **params)(...)`.

        Read the frames of `audio.turn_taking` where a dyad's turns, interpausal units and backchannels say to.
        """
        return _audio_TurnTakingEvents(
            model,
            projection_window_s=projection_window_s,
            pause_offset_s=pause_offset_s,
            pause_read_s=pause_read_s,
            min_pause_s=min_pause_s,
            shift_threshold=shift_threshold,
            opportunity_threshold=opportunity_threshold,
            opportunity_separation_s=opportunity_separation_s,
            response_early_s=response_early_s,
            response_late_s=response_late_s,
            backend_params=backend_params,
        )(frames, turns, ipus, backchannels)


class labels:
    """The `labels.*` tasks."""

    class Membership(ConfiguredTask):
        """The configured, immutable task labels.membership v1 (transform): scores -> labels."""

        name = "labels.membership"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            top_k: int = 1,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "top_k": top_k,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            top_k: int = UNSET,
        ) -> "labels.Membership":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "top_k": top_k,
                },
            )

        def call(
            self,
            scores: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "scores": scores,
                },
            )

        def __call__(
            self,
            scores: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "scores": scores,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("labels.membership")
    def membership(
        scores: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        top_k: int = 1,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `labels.Membership` on the inputs: exactly `labels.Membership(model, **params)(...)`.

        Pick the labels with the largest scores in each window of `Intervals` scores: one row per kept label.
        """
        return _labels_Membership(
            model,
            top_k=top_k,
            backend_params=backend_params,
        )(scores)

    class FloorTransfers(ConfiguredTask):
        """The configured, immutable task labels.floor_transfers v1 (transform): turns -> transfers, by_speaker."""

        name = "labels.floor_transfers"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            no_gap_no_overlap_s: float = 0.05,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "no_gap_no_overlap_s": no_gap_no_overlap_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            no_gap_no_overlap_s: float = UNSET,
        ) -> "labels.FloorTransfers":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "no_gap_no_overlap_s": no_gap_no_overlap_s,
                },
            )

        def call(
            self,
            turns: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "turns": turns,
                },
            )

        def __call__(
            self,
            turns: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "turns": turns,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("labels.floor_transfers")
    def floor_transfers(
        turns: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        no_gap_no_overlap_s: float = 0.05,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `labels.FloorTransfers` on the inputs: exactly `labels.FloorTransfers(model, **params)(...)`.

        Measure the gap or overlap at every change of speaker between consecutive turns.
        """
        return _labels_FloorTransfers(
            model,
            no_gap_no_overlap_s=no_gap_no_overlap_s,
            backend_params=backend_params,
        )(turns)

    class Overlaps(ConfiguredTask):
        """The configured, immutable task labels.overlaps v1 (transform): spans -> overlaps, by_speaker."""

        name = "labels.overlaps"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            terminal_window_s: float = 0.5,
            yield_window_s: float = 2.0,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "terminal_window_s": terminal_window_s,
                    "yield_window_s": yield_window_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            terminal_window_s: float = UNSET,
            yield_window_s: float = UNSET,
        ) -> "labels.Overlaps":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "terminal_window_s": terminal_window_s,
                    "yield_window_s": yield_window_s,
                },
            )

        def call(
            self,
            spans: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "spans": spans,
                },
            )

        def __call__(
            self,
            spans: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "spans": spans,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("labels.overlaps")
    def overlaps(
        spans: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        terminal_window_s: float = 0.5,
        yield_window_s: float = 2.0,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `labels.Overlaps` on the inputs: exactly `labels.Overlaps(model, **params)(...)`.

        Find and classify the overlaps between spans of different speakers, such as inter-pausal units.
        """
        return _labels_Overlaps(
            model,
            terminal_window_s=terminal_window_s,
            yield_window_s=yield_window_s,
            backend_params=backend_params,
        )(spans)

    class Entrainment(ConfiguredTask):
        """The configured, immutable task labels.entrainment v1 (transform): turns -> entrainment."""

        name = "labels.entrainment"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            features: tuple[str, ...] | None = None,
            n_surrogates: int = 1000,
            seed: int = 0,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "features": features,
                    "n_surrogates": n_surrogates,
                    "seed": seed,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            features: tuple[str, ...] | None = UNSET,
            n_surrogates: int = UNSET,
            seed: int = UNSET,
        ) -> "labels.Entrainment":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "features": features,
                    "n_surrogates": n_surrogates,
                    "seed": seed,
                },
            )

        def call(
            self,
            turns: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "turns": turns,
                },
            )

        def __call__(
            self,
            turns: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "turns": turns,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("labels.entrainment")
    def entrainment(
        turns: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        features: tuple[str, ...] | None = None,
        n_surrogates: int = 1000,
        seed: int = 0,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `labels.Entrainment` on the inputs: exactly `labels.Entrainment(model, **params)(...)`.

        Compare each turn's measurements with those of the turn by another speaker just before it.
        """
        return _labels_Entrainment(
            model,
            features=features,
            n_surrogates=n_surrogates,
            seed=seed,
            backend_params=backend_params,
        )(turns)

    class CheckRules(ConfiguredTask):
        """The configured, immutable task labels.check_rules v2 (transform): measures -> answer, evidence."""

        name = "labels.check_rules"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            names: tuple[str, ...],
            rules: tuple[Rule, ...],
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "names": names,
                    "rules": rules,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            names: tuple[str, ...] = UNSET,
            rules: tuple[Rule, ...] = UNSET,
        ) -> "labels.CheckRules":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "names": names,
                    "rules": rules,
                },
            )

        def call(
            self,
            measures: object | Absent,
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "measures": measures,
                },
            )

        def __call__(
            self,
            measures: object | Absent,
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "measures": measures,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("labels.check_rules")
    def check_rules(
        measures: object | Absent,
        *,
        model: ModelRef | str | None = None,
        names: tuple[str, ...],
        rules: tuple[Rule, ...],
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `labels.CheckRules` on the inputs: exactly `labels.CheckRules(model, **params)(...)`.

        Apply written rules to measures and answer yes or no, with the evidence for each rule.
        """
        return _labels_CheckRules(
            model,
            names=names,
            rules=rules,
            backend_params=backend_params,
        )(measures)


class metrics:
    """The `metrics.*` tasks."""

    class Wer(ConfiguredTask):
        """The configured, immutable task metrics.wer v1 (transform): reference, hypothesis -> metric."""

        name = "metrics.wer"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            normalise: Literal["open_asr", "none"] = "open_asr",
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "normalise": normalise,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            normalise: Literal["open_asr", "none"] = UNSET,
        ) -> "metrics.Wer":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "normalise": normalise,
                },
            )

        def call(
            self,
            reference: Transcript | str | PathLike[str],
            hypothesis: Transcript | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "reference": reference,
                    "hypothesis": hypothesis,
                },
            )

        def __call__(
            self,
            reference: Transcript | str | PathLike[str],
            hypothesis: Transcript | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "reference": reference,
                    "hypothesis": hypothesis,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("metrics.wer")
    def wer(
        reference: Transcript | str | PathLike[str],
        hypothesis: Transcript | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        normalise: Literal["open_asr", "none"] = "open_asr",
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `metrics.Wer` on the inputs: exactly `metrics.Wer(model, **params)(...)`.

        Score a hypothesis transcript against a reference: the word error rate, over the reference's words.
        """
        return _metrics_Wer(
            model,
            normalise=normalise,
            backend_params=backend_params,
        )(reference, hypothesis)

    class Der(ConfiguredTask):
        """The configured, immutable task metrics.der v1 (transform): reference, hypothesis -> metric."""

        name = "metrics.der"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            collar: float = 0.0,
            skip_overlap: bool = False,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "collar": collar,
                    "skip_overlap": skip_overlap,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            collar: float = UNSET,
            skip_overlap: bool = UNSET,
        ) -> "metrics.Der":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "collar": collar,
                    "skip_overlap": skip_overlap,
                },
            )

        def call(
            self,
            reference: Intervals | str | PathLike[str],
            hypothesis: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "reference": reference,
                    "hypothesis": hypothesis,
                },
            )

        def __call__(
            self,
            reference: Intervals | str | PathLike[str],
            hypothesis: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "reference": reference,
                    "hypothesis": hypothesis,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("metrics.der")
    def der(
        reference: Intervals | str | PathLike[str],
        hypothesis: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        collar: float = 0.0,
        skip_overlap: bool = False,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `metrics.Der` on the inputs: exactly `metrics.Der(model, **params)(...)`.

        Score hypothesis speaker turns against reference turns: the diarization error rate.
        """
        return _metrics_Der(
            model,
            collar=collar,
            skip_overlap=skip_overlap,
            backend_params=backend_params,
        )(reference, hypothesis)

    class Eer(ConfiguredTask):
        """The configured, immutable task metrics.eer v1 (transform): trials -> metric."""

        name = "metrics.eer"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {},
                backend_params,
            )

        def with_params(
            self,
        ) -> "metrics.Eer":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {},
            )

        def call(
            self,
            trials: Trials | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "trials": trials,
                },
            )

        def __call__(
            self,
            trials: Trials | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "trials": trials,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("metrics.eer")
    def eer(
        trials: Trials | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `metrics.Eer` on the inputs: exactly `metrics.Eer(model, **params)(...)`.

        Score speaker-verification trials: the equal error rate of the cosine similarity of each pair.
        """
        return _metrics_Eer(
            model,
            backend_params=backend_params,
        )(trials)

    class SpanF1(ConfiguredTask):
        """The configured, immutable task metrics.span_f1 v1 (transform): reference, hypothesis -> metric."""

        name = "metrics.span_f1"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {},
                backend_params,
            )

        def with_params(
            self,
        ) -> "metrics.SpanF1":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {},
            )

        def call(
            self,
            reference: TextSpans | str | PathLike[str],
            hypothesis: TextSpans | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "reference": reference,
                    "hypothesis": hypothesis,
                },
            )

        def __call__(
            self,
            reference: TextSpans | str | PathLike[str],
            hypothesis: TextSpans | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "reference": reference,
                    "hypothesis": hypothesis,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("metrics.span_f1")
    def span_f1(
        reference: TextSpans | str | PathLike[str],
        hypothesis: TextSpans | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `metrics.SpanF1` on the inputs: exactly `metrics.SpanF1(model, **params)(...)`.

        Score hypothesis text spans against reference spans: exact-match micro F1.
        """
        return _metrics_SpanF1(
            model,
            backend_params=backend_params,
        )(reference, hypothesis)

    class IntervalDetection(ConfiguredTask):
        """The configured, immutable task metrics.interval_detection v1 (transform): reference, hypothesis -> metric."""

        name = "metrics.interval_detection"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            measure: Literal["precision", "recall", "f1", "ap"],
            tiou: float | None = None,
            label: str | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "measure": measure,
                    "tiou": tiou,
                    "label": label,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            measure: Literal["precision", "recall", "f1", "ap"] = UNSET,
            tiou: float | None = UNSET,
            label: str | None = UNSET,
        ) -> "metrics.IntervalDetection":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "measure": measure,
                    "tiou": tiou,
                    "label": label,
                },
            )

        def call(
            self,
            reference: Intervals | str | PathLike[str],
            hypothesis: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "reference": reference,
                    "hypothesis": hypothesis,
                },
            )

        def __call__(
            self,
            reference: Intervals | str | PathLike[str],
            hypothesis: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "reference": reference,
                    "hypothesis": hypothesis,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("metrics.interval_detection")
    def interval_detection(
        reference: Intervals | str | PathLike[str],
        hypothesis: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        measure: Literal["precision", "recall", "f1", "ap"],
        tiou: float | None = None,
        label: str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `metrics.IntervalDetection` on the inputs: exactly `metrics.IntervalDetection(model, **params)(...)`.

        Score hypothesis intervals against reference intervals by temporal IoU.
        """
        return _metrics_IntervalDetection(
            model,
            measure=measure,
            tiou=tiou,
            label=label,
            backend_params=backend_params,
        )(reference, hypothesis)

    class EventDetection(ConfiguredTask):
        """The configured, immutable task metrics.event_detection v1 (transform): reference, hypothesis -> metric."""

        name = "metrics.event_detection"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            measure: Literal["precision", "recall", "f1"],
            tolerance_frames: int = 1,
            label: str | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "measure": measure,
                    "tolerance_frames": tolerance_frames,
                    "label": label,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            measure: Literal["precision", "recall", "f1"] = UNSET,
            tolerance_frames: int = UNSET,
            label: str | None = UNSET,
        ) -> "metrics.EventDetection":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "measure": measure,
                    "tolerance_frames": tolerance_frames,
                    "label": label,
                },
            )

        def call(
            self,
            reference: Events | str | PathLike[str],
            hypothesis: Events | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "reference": reference,
                    "hypothesis": hypothesis,
                },
            )

        def __call__(
            self,
            reference: Events | str | PathLike[str],
            hypothesis: Events | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "reference": reference,
                    "hypothesis": hypothesis,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("metrics.event_detection")
    def event_detection(
        reference: Events | str | PathLike[str],
        hypothesis: Events | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        measure: Literal["precision", "recall", "f1"],
        tolerance_frames: int = 1,
        label: str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `metrics.EventDetection` on the inputs: exactly `metrics.EventDetection(model, **params)(...)`.

        Score hypothesis events against reference events by time, within a tolerance of frames.
        """
        return _metrics_EventDetection(
            model,
            measure=measure,
            tolerance_frames=tolerance_frames,
            label=label,
            backend_params=backend_params,
        )(reference, hypothesis)

    class ResampleError(ConfiguredTask):
        """The configured, immutable task metrics.resample_error v1 (transform): reference, hypothesis -> metric."""

        name = "metrics.resample_error"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {},
                backend_params,
            )

        def with_params(
            self,
        ) -> "metrics.ResampleError":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {},
            )

        def call(
            self,
            reference: RegularSeries | str | PathLike[str],
            hypothesis: RegularSeries | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "reference": reference,
                    "hypothesis": hypothesis,
                },
            )

        def __call__(
            self,
            reference: RegularSeries | str | PathLike[str],
            hypothesis: RegularSeries | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "reference": reference,
                    "hypothesis": hypothesis,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("metrics.resample_error")
    def resample_error(
        reference: RegularSeries | str | PathLike[str],
        hypothesis: RegularSeries | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `metrics.ResampleError` on the inputs: exactly `metrics.ResampleError(model, **params)(...)`.

        Score a resampled series against its reference: the relative RMS error.
        """
        return _metrics_ResampleError(
            model,
            backend_params=backend_params,
        )(reference, hypothesis)

    class AsrAgreement(ConfiguredTask):
        """The configured, immutable task metrics.asr_agreement v2 (transform): primary, secondary, spans -> recording, by_span."""

        name = "metrics.asr_agreement"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            resolution: Literal["recording", "spans"] = "recording",
            filler_words: tuple[str, ...] = UNSET,
            low_confidence_threshold: float = UNSET,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "resolution": resolution,
                    "filler_words": filler_words,
                    "low_confidence_threshold": low_confidence_threshold,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            resolution: Literal["recording", "spans"] = UNSET,
            filler_words: tuple[str, ...] = UNSET,
            low_confidence_threshold: float = UNSET,
        ) -> "metrics.AsrAgreement":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "resolution": resolution,
                    "filler_words": filler_words,
                    "low_confidence_threshold": low_confidence_threshold,
                },
            )

        def call(
            self,
            primary: Transcript | str | PathLike[str],
            secondary: Transcript | str | PathLike[str],
            spans: Intervals | Absent | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "primary": primary,
                    "secondary": secondary,
                    "spans": spans,
                },
            )

        def __call__(
            self,
            primary: Transcript | str | PathLike[str],
            secondary: Transcript | str | PathLike[str],
            spans: Intervals | Absent | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "primary": primary,
                    "secondary": secondary,
                    "spans": spans,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("metrics.asr_agreement")
    def asr_agreement(
        primary: Transcript | str | PathLike[str],
        secondary: Transcript | str | PathLike[str],
        spans: Intervals | Absent | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        resolution: Literal["recording", "spans"] = "recording",
        filler_words: tuple[str, ...] = UNSET,
        low_confidence_threshold: float = UNSET,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `metrics.AsrAgreement` on the inputs: exactly `metrics.AsrAgreement(model, **params)(...)`.

        Measure how far a `secondary` recognizer's transcript agrees with the `primary` one, without a reference.
        """
        return _metrics_AsrAgreement(
            model,
            resolution=resolution,
            filler_words=filler_words,
            low_confidence_threshold=low_confidence_threshold,
            backend_params=backend_params,
        )(primary, secondary, spans)

    class ExpectedWords(ConfiguredTask):
        """The configured, immutable task metrics.expected_words v1 (transform): said, expected -> words."""

        name = "metrics.expected_words"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {},
                backend_params,
            )

        def with_params(
            self,
        ) -> "metrics.ExpectedWords":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {},
            )

        def call(
            self,
            said: Transcript | str | PathLike[str],
            expected: Text | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "said": said,
                    "expected": expected,
                },
            )

        def __call__(
            self,
            said: Transcript | str | PathLike[str],
            expected: Text | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "said": said,
                    "expected": expected,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("metrics.expected_words")
    def expected_words(
        said: Transcript | str | PathLike[str],
        expected: Text | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `metrics.ExpectedWords` on the inputs: exactly `metrics.ExpectedWords(model, **params)(...)`.

        Compare a `said` transcript with an `expected` text, word by word.
        """
        return _metrics_ExpectedWords(
            model,
            backend_params=backend_params,
        )(said, expected)


class multimodal:
    """The `multimodal.*` tasks."""

    class Demux(ConfiguredTask):
        """The configured, immutable task multimodal.demux v2 (transform): video -> audio."""

        name = "multimodal.demux"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            stream: int | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "stream": stream,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            stream: int | None = UNSET,
        ) -> "multimodal.Demux":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "stream": stream,
                },
            )

        def call(
            self,
            video: Video | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "video": video,
                },
            )

        def __call__(
            self,
            video: Video | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "video": video,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("multimodal.demux")
    def demux(
        video: Video | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        stream: int | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `multimodal.Demux` on the inputs: exactly `multimodal.Demux(model, **params)(...)`.

        The audio of a video, on the video's clock.
        """
        return _multimodal_Demux(
            model,
            stream=stream,
            backend_params=backend_params,
        )(video)


class signal:
    """The `signal.*` tasks."""

    class Resample(ConfiguredTask):
        """The configured, immutable task signal.resample v5 (transform): series -> series."""

        name = "signal.resample"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            target_rate: int,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "target_rate": target_rate,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            target_rate: int = UNSET,
        ) -> "signal.Resample":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "target_rate": target_rate,
                },
            )

        def call(
            self,
            series: RegularSeries | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "series": series,
                },
            )

        def __call__(
            self,
            series: RegularSeries | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "series": series,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.resample")
    def resample(
        series: RegularSeries | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        target_rate: int,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.Resample` on the inputs: exactly `signal.Resample(model, **params)(...)`.

        Resample a regularly sampled series to `target_rate`, keeping its channels and gain.
        """
        return _signal_Resample(
            model,
            target_rate=target_rate,
            backend_params=backend_params,
        )(series)

    class Channels(ConfiguredTask):
        """The configured, immutable task signal.channels v2 (transform): series -> channels."""

        name = "signal.channels"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            op: Literal["select", "vector_magnitude", "mean", "rereference"],
            channels: tuple[str, ...] = (),
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "op": op,
                    "channels": channels,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            op: Literal["select", "vector_magnitude", "mean", "rereference"] = UNSET,
            channels: tuple[str, ...] = UNSET,
        ) -> "signal.Channels":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "op": op,
                    "channels": channels,
                },
            )

        def call(
            self,
            series: RegularSeries | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "series": series,
                },
            )

        def __call__(
            self,
            series: RegularSeries | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "series": series,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.channels")
    def channels(
        series: RegularSeries | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        op: Literal["select", "vector_magnitude", "mean", "rereference"],
        channels: tuple[str, ...] = (),
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.Channels` on the inputs: exactly `signal.Channels(model, **params)(...)`.

        Apply a channel operation to a regularly sampled series, keeping its rate and class.
        """
        return _signal_Channels(
            model,
            op=op,
            channels=channels,
            backend_params=backend_params,
        )(series)

    class MaskByLabel(ConfiguredTask):
        """The configured, immutable task signal.mask_by_label v1 (transform): series, spans -> masked."""

        name = "signal.mask_by_label"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            labels: tuple[str, ...] | None = None,
            top_k: int | None = None,
            ramp_s: float = 0.05,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "labels": labels,
                    "top_k": top_k,
                    "ramp_s": ramp_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            labels: tuple[str, ...] | None = UNSET,
            top_k: int | None = UNSET,
            ramp_s: float = UNSET,
        ) -> "signal.MaskByLabel":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "labels": labels,
                    "top_k": top_k,
                    "ramp_s": ramp_s,
                },
            )

        def call(
            self,
            series: RegularSeries | str | PathLike[str],
            spans: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "series": series,
                    "spans": spans,
                },
            )

        def __call__(
            self,
            series: RegularSeries | str | PathLike[str],
            spans: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "series": series,
                    "spans": spans,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.mask_by_label")
    def mask_by_label(
        series: RegularSeries | str | PathLike[str],
        spans: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        labels: tuple[str, ...] | None = None,
        top_k: int | None = None,
        ramp_s: float = 0.05,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.MaskByLabel` on the inputs: exactly `signal.MaskByLabel(model, **params)(...)`.

        Give each label of `spans` a channel of a one-channel series: the series inside its spans, silence outside.
        """
        return _signal_MaskByLabel(
            model,
            labels=labels,
            top_k=top_k,
            ramp_s=ramp_s,
            backend_params=backend_params,
        )(series, spans)

    class Filter(ConfiguredTask):
        """The configured, immutable task signal.filter v1 (transform): series -> filtered."""

        name = "signal.filter"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            kind: Literal["lowpass", "highpass", "bandpass", "bandstop", "notch", "detrend"],
            cutoff_hz: tuple[float, ...],
            order: int | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "kind": kind,
                    "cutoff_hz": cutoff_hz,
                    "order": order,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            kind: Literal["lowpass", "highpass", "bandpass", "bandstop", "notch", "detrend"] = UNSET,
            cutoff_hz: tuple[float, ...] = UNSET,
            order: int | None = UNSET,
        ) -> "signal.Filter":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "kind": kind,
                    "cutoff_hz": cutoff_hz,
                    "order": order,
                },
            )

        def call(
            self,
            series: RegularSeries | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "series": series,
                },
            )

        def __call__(
            self,
            series: RegularSeries | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "series": series,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.filter")
    def filter(
        series: RegularSeries | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        kind: Literal["lowpass", "highpass", "bandpass", "bandstop", "notch", "detrend"],
        cutoff_hz: tuple[float, ...],
        order: int | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.Filter` on the inputs: exactly `signal.Filter(model, **params)(...)`.

        Filter each channel of a regularly sampled series, in zero phase, keeping its rate and class.
        """
        return _signal_Filter(
            model,
            kind=kind,
            cutoff_hz=cutoff_hz,
            order=order,
            backend_params=backend_params,
        )(series)

    class GroupEmbeddings(ConfiguredTask):
        """The configured, immutable task signal.group_embeddings v2 (transform): embeddings -> groups."""

        name = "signal.group_embeddings"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            band: tuple[float, float] | None = None,
            min_group_fraction: float = 0.05,
            max_clustered: int = 2000,
            max_pairs: int = 100,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "band": band,
                    "min_group_fraction": min_group_fraction,
                    "max_clustered": max_clustered,
                    "max_pairs": max_pairs,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            band: tuple[float, float] | None = UNSET,
            min_group_fraction: float = UNSET,
            max_clustered: int = UNSET,
            max_pairs: int = UNSET,
        ) -> "signal.GroupEmbeddings":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "band": band,
                    "min_group_fraction": min_group_fraction,
                    "max_clustered": max_clustered,
                    "max_pairs": max_pairs,
                },
            )

        def call(
            self,
            embeddings: object | Absent,
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "embeddings": embeddings,
                },
            )

        def __call__(
            self,
            embeddings: object | Absent,
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "embeddings": embeddings,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.group_embeddings")
    def group_embeddings(
        embeddings: object | Absent,
        *,
        model: ModelRef | str | None = None,
        band: tuple[float, float] | None = None,
        min_group_fraction: float = 0.05,
        max_clustered: int = 2000,
        max_pairs: int = 100,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.GroupEmbeddings` on the inputs: exactly `signal.GroupEmbeddings(model, **params)(...)`.

        Group `embeddings` by the `band` you give: cosines under its first number are unlike, from its second on alike.
        """
        return _signal_GroupEmbeddings(
            model,
            band=band,
            min_group_fraction=min_group_fraction,
            max_clustered=max_clustered,
            max_pairs=max_pairs,
            backend_params=backend_params,
        )(embeddings)

    class Rescale(ConfiguredTask):
        """The configured, immutable task signal.rescale v1 (transform): series -> rescaled."""

        name = "signal.rescale"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            to_units: str,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "to_units": to_units,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            to_units: str = UNSET,
        ) -> "signal.Rescale":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "to_units": to_units,
                },
            )

        def call(
            self,
            series: RegularSeries | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "series": series,
                },
            )

        def __call__(
            self,
            series: RegularSeries | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "series": series,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.rescale")
    def rescale(
        series: RegularSeries | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        to_units: str,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.Rescale` on the inputs: exactly `signal.Rescale(model, **params)(...)`.

        Convert every channel of a regularly sampled series to `to_units`, keeping its rate and class.
        """
        return _signal_Rescale(
            model,
            to_units=to_units,
            backend_params=backend_params,
        )(series)

    class Crop(ConfiguredTask):
        """The configured, immutable task signal.crop v4 (transform): series, spans -> clips, extents."""

        name = "signal.crop"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            pad_s: float = 0.0,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "pad_s": pad_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            pad_s: float = UNSET,
        ) -> "signal.Crop":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "pad_s": pad_s,
                },
            )

        def call(
            self,
            series: Sequenced | str | PathLike[str],
            spans: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "series": series,
                    "spans": spans,
                },
            )

        def __call__(
            self,
            series: Sequenced | str | PathLike[str],
            spans: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "series": series,
                    "spans": spans,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.crop")
    def crop(
        series: Sequenced | str | PathLike[str],
        spans: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        pad_s: float = 0.0,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.Crop` on the inputs: exactly `signal.Crop(model, **params)(...)`.

        Cut a series or a video at `spans`: one element per interval, in interval order, of the input's class.
        """
        return _signal_Crop(
            model,
            pad_s=pad_s,
            backend_params=backend_params,
        )(series, spans)

    class Place(ConfiguredTask):
        """The configured, immutable task signal.place v3 (transform): elements, spans -> placed, absent."""

        name = "signal.place"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {},
                backend_params,
            )

        def with_params(
            self,
        ) -> "signal.Place":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {},
            )

        def call(
            self,
            elements: object | Absent,
            spans: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "elements": elements,
                    "spans": spans,
                },
            )

        def __call__(
            self,
            elements: object | Absent,
            spans: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "elements": elements,
                    "spans": spans,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.place")
    def place(
        elements: object | Absent,
        spans: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.Place` on the inputs: exactly `signal.Place(model, **params)(...)`.

        Join timed results, one per span of `spans`, with each result's times moved by its span's start.
        """
        return _signal_Place(
            model,
            backend_params=backend_params,
        )(elements, spans)

    class MergeWindows(ConfiguredTask):
        """The configured, immutable task signal.merge_windows v2 (transform): elements, windows -> merged, absent."""

        name = "signal.merge_windows"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            gap_s: float,
            min_duration_s: float = 0.0,
            score: Literal["agreement", "max", "mean"] | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "gap_s": gap_s,
                    "min_duration_s": min_duration_s,
                    "score": score,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            gap_s: float = UNSET,
            min_duration_s: float = UNSET,
            score: Literal["agreement", "max", "mean"] | None = UNSET,
        ) -> "signal.MergeWindows":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "gap_s": gap_s,
                    "min_duration_s": min_duration_s,
                    "score": score,
                },
            )

        def call(
            self,
            elements: object | Absent,
            windows: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "elements": elements,
                    "windows": windows,
                },
            )

        def __call__(
            self,
            elements: object | Absent,
            windows: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "elements": elements,
                    "windows": windows,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.merge_windows")
    def merge_windows(
        elements: object | Absent,
        windows: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        gap_s: float,
        min_duration_s: float = 0.0,
        score: Literal["agreement", "max", "mean"] | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.MergeWindows` on the inputs: exactly `signal.MergeWindows(model, **params)(...)`.

        Join the intervals or the events found in overlapping windows into one result on the windows' clock.
        """
        return _signal_MergeWindows(
            model,
            gap_s=gap_s,
            min_duration_s=min_duration_s,
            score=score,
            backend_params=backend_params,
        )(elements, windows)

    class Envelope(ConfiguredTask):
        """The configured, immutable task signal.envelope v4 (transform): series -> envelope."""

        name = "signal.envelope"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            method: Literal["hilbert", "rms"] = "hilbert",
            smooth_s: float | None = None,
            units: Literal["linear", "dbfs"] = "linear",
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "method": method,
                    "smooth_s": smooth_s,
                    "units": units,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            method: Literal["hilbert", "rms"] = UNSET,
            smooth_s: float | None = UNSET,
            units: Literal["linear", "dbfs"] = UNSET,
        ) -> "signal.Envelope":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "method": method,
                    "smooth_s": smooth_s,
                    "units": units,
                },
            )

        def call(
            self,
            series: RegularSeries | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "series": series,
                },
            )

        def __call__(
            self,
            series: RegularSeries | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "series": series,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.envelope")
    def envelope(
        series: RegularSeries | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        method: Literal["hilbert", "rms"] = "hilbert",
        smooth_s: float | None = None,
        units: Literal["linear", "dbfs"] = "linear",
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.Envelope` on the inputs: exactly `signal.Envelope(model, **params)(...)`.

        The amplitude envelope of every channel of a regularly sampled series, at its rate and on its clock.
        """
        return _signal_Envelope(
            model,
            method=method,
            smooth_s=smooth_s,
            units=units,
            backend_params=backend_params,
        )(series)

    class Windows(ConfiguredTask):
        """The configured, immutable task signal.windows v2 (transform): series -> windows."""

        name = "signal.windows"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            length_s: float,
            hop_s: float | None = None,
            tail: Literal["pin", "fold", "drop"] = "pin",
            min_tail_s: float = 0.0,
            align: Literal["time", "frames"] = "time",
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "length_s": length_s,
                    "hop_s": hop_s,
                    "tail": tail,
                    "min_tail_s": min_tail_s,
                    "align": align,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            length_s: float = UNSET,
            hop_s: float | None = UNSET,
            tail: Literal["pin", "fold", "drop"] = UNSET,
            min_tail_s: float = UNSET,
            align: Literal["time", "frames"] = UNSET,
        ) -> "signal.Windows":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "length_s": length_s,
                    "hop_s": hop_s,
                    "tail": tail,
                    "min_tail_s": min_tail_s,
                    "align": align,
                },
            )

        def call(
            self,
            series: Sequenced | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "series": series,
                },
            )

        def __call__(
            self,
            series: Sequenced | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "series": series,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.windows")
    def windows(
        series: Sequenced | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        length_s: float,
        hop_s: float | None = None,
        tail: Literal["pin", "fold", "drop"] = "pin",
        min_tail_s: float = 0.0,
        align: Literal["time", "frames"] = "time",
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.Windows` on the inputs: exactly `signal.Windows(model, **params)(...)`.

        Windows of `length_s` every `hop_s` from the start of a series or a video, as intervals on its clock.
        """
        return _signal_Windows(
            model,
            length_s=length_s,
            hop_s=hop_s,
            tail=tail,
            min_tail_s=min_tail_s,
            align=align,
            backend_params=backend_params,
        )(series)

    class Spectrum(ConfiguredTask):
        """The configured, immutable task signal.spectrum v3 (transform): series, spans -> measures."""

        name = "signal.spectrum"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            representation: Literal["welch", "ltas", "gammatone"] = "welch",
            measures: tuple[Measure, ...] = (Measure.BAND_POWER,),
            bands: Mapping[str, tuple[float, float]] | None = None,
            frame_s: float | None = None,
            hop_s: float | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "representation": representation,
                    "measures": measures,
                    "bands": bands,
                    "frame_s": frame_s,
                    "hop_s": hop_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            representation: Literal["welch", "ltas", "gammatone"] = UNSET,
            measures: tuple[Measure, ...] = UNSET,
            bands: Mapping[str, tuple[float, float]] | None = UNSET,
            frame_s: float | None = UNSET,
            hop_s: float | None = UNSET,
        ) -> "signal.Spectrum":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "representation": representation,
                    "measures": measures,
                    "bands": bands,
                    "frame_s": frame_s,
                    "hop_s": hop_s,
                },
            )

        def call(
            self,
            series: RegularSeries | str | PathLike[str],
            spans: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "series": series,
                    "spans": spans,
                },
            )

        def __call__(
            self,
            series: RegularSeries | str | PathLike[str],
            spans: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "series": series,
                    "spans": spans,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.spectrum")
    def spectrum(
        series: RegularSeries | str | PathLike[str],
        spans: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        representation: Literal["welch", "ltas", "gammatone"] = "welch",
        measures: tuple[Measure, ...] = (Measure.BAND_POWER,),
        bands: Mapping[str, tuple[float, float]] | None = None,
        frame_s: float | None = None,
        hop_s: float | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.Spectrum` on the inputs: exactly `signal.Spectrum(model, **params)(...)`.

        Spectral measures of each window of a regularly sampled series, as value columns of the windows.
        """
        return _signal_Spectrum(
            model,
            representation=representation,
            measures=measures,
            bands=bands,
            frame_s=frame_s,
            hop_s=hop_s,
            backend_params=backend_params,
        )(series, spans)

    class AboveBackground(ConfiguredTask):
        """The configured, immutable task signal.above_background v1 (transform): series, within -> above."""

        name = "signal.above_background"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            window_s: float,
            percentile: float,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "window_s": window_s,
                    "percentile": percentile,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            window_s: float = UNSET,
            percentile: float = UNSET,
        ) -> "signal.AboveBackground":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "window_s": window_s,
                    "percentile": percentile,
                },
            )

        def call(
            self,
            series: RegularSeries | str | PathLike[str],
            within: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "series": series,
                    "within": within,
                },
            )

        def __call__(
            self,
            series: RegularSeries | str | PathLike[str],
            within: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "series": series,
                    "within": within,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.above_background")
    def above_background(
        series: RegularSeries | str | PathLike[str],
        within: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        window_s: float,
        percentile: float,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.AboveBackground` on the inputs: exactly `signal.AboveBackground(model, **params)(...)`.

        A track less its own running background: at each sample, the `percentile` of the track in the window around it.
        """
        return _signal_AboveBackground(
            model,
            window_s=window_s,
            percentile=percentile,
            backend_params=backend_params,
        )(series, within)

    class Activity(ConfiguredTask):
        """The configured, immutable task signal.activity v4 (transform): series -> spans."""

        name = "signal.activity"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            on_level: float,
            off_level: float | None = None,
            relative: bool = False,
            floor_percentile: float | None = None,
            min_duration_s: float = 0.0,
            min_gap_s: float = 0.0,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "on_level": on_level,
                    "off_level": off_level,
                    "relative": relative,
                    "floor_percentile": floor_percentile,
                    "min_duration_s": min_duration_s,
                    "min_gap_s": min_gap_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            on_level: float = UNSET,
            off_level: float | None = UNSET,
            relative: bool = UNSET,
            floor_percentile: float | None = UNSET,
            min_duration_s: float = UNSET,
            min_gap_s: float = UNSET,
        ) -> "signal.Activity":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "on_level": on_level,
                    "off_level": off_level,
                    "relative": relative,
                    "floor_percentile": floor_percentile,
                    "min_duration_s": min_duration_s,
                    "min_gap_s": min_gap_s,
                },
            )

        def call(
            self,
            series: RegularSeries | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "series": series,
                },
            )

        def __call__(
            self,
            series: RegularSeries | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "series": series,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.activity")
    def activity(
        series: RegularSeries | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        on_level: float,
        off_level: float | None = None,
        relative: bool = False,
        floor_percentile: float | None = None,
        min_duration_s: float = 0.0,
        min_gap_s: float = 0.0,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.Activity` on the inputs: exactly `signal.Activity(model, **params)(...)`.

        The spans where a one-channel regularly sampled track is up, with hysteresis.
        """
        return _signal_Activity(
            model,
            on_level=on_level,
            off_level=off_level,
            relative=relative,
            floor_percentile=floor_percentile,
            min_duration_s=min_duration_s,
            min_gap_s=min_gap_s,
            backend_params=backend_params,
        )(series)

    class BackgroundLevel(ConfiguredTask):
        """The configured, immutable task signal.background_level v1 (transform): series -> background."""

        name = "signal.background_level"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            window_s: float,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "window_s": window_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            window_s: float = UNSET,
        ) -> "signal.BackgroundLevel":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "window_s": window_s,
                },
            )

        def call(
            self,
            series: RegularSeries | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "series": series,
                },
            )

        def __call__(
            self,
            series: RegularSeries | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "series": series,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.background_level")
    def background_level(
        series: RegularSeries | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        window_s: float,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.BackgroundLevel` on the inputs: exactly `signal.BackgroundLevel(model, **params)(...)`.

        How loud a recording is when nothing happens: the quietest stretch of `window_s` in each channel of its level.
        """
        return _signal_BackgroundLevel(
            model,
            window_s=window_s,
            backend_params=backend_params,
        )(series)

    class TrackMovement(ConfiguredTask):
        """The configured, immutable task signal.track_movement v1 (transform): track, spans -> movement, readings."""

        name = "signal.track_movement"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            channel: str | None = None,
            scale: Literal["linear", "semitones"] = "linear",
            smooth_s: float | None = None,
            max_step: float | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "channel": channel,
                    "scale": scale,
                    "smooth_s": smooth_s,
                    "max_step": max_step,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            channel: str | None = UNSET,
            scale: Literal["linear", "semitones"] = UNSET,
            smooth_s: float | None = UNSET,
            max_step: float | None = UNSET,
        ) -> "signal.TrackMovement":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "channel": channel,
                    "scale": scale,
                    "smooth_s": smooth_s,
                    "max_step": max_step,
                },
            )

        def call(
            self,
            track: Recording | str | PathLike[str],
            spans: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "track": track,
                    "spans": spans,
                },
            )

        def __call__(
            self,
            track: Recording | str | PathLike[str],
            spans: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "track": track,
                    "spans": spans,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.track_movement")
    def track_movement(
        track: Recording | str | PathLike[str],
        spans: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        channel: str | None = None,
        scale: Literal["linear", "semitones"] = "linear",
        smooth_s: float | None = None,
        max_step: float | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.TrackMovement` on the inputs: exactly `signal.TrackMovement(model, **params)(...)`.

        How far one channel of a track moves up and down within each span, and between which values.
        """
        return _signal_TrackMovement(
            model,
            channel=channel,
            scale=scale,
            smooth_s=smooth_s,
            max_step=max_step,
            backend_params=backend_params,
        )(track, spans)

    class SelectRows(ConfiguredTask):
        """The configured, immutable task signal.select_rows v1 (transform): rows -> rows."""

        name = "signal.select_rows"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            labels: tuple[str, ...] | None = None,
            column: str | None = None,
            op: Literal[">", ">=", "<", "<=", "=="] | None = None,
            value: float | None = None,
            unit: str | None = None,
            if_missing: bool = False,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "labels": labels,
                    "column": column,
                    "op": op,
                    "value": value,
                    "unit": unit,
                    "if_missing": if_missing,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            labels: tuple[str, ...] | None = UNSET,
            column: str | None = UNSET,
            op: Literal[">", ">=", "<", "<=", "=="] | None = UNSET,
            value: float | None = UNSET,
            unit: str | None = UNSET,
            if_missing: bool = UNSET,
        ) -> "signal.SelectRows":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "labels": labels,
                    "column": column,
                    "op": op,
                    "value": value,
                    "unit": unit,
                    "if_missing": if_missing,
                },
            )

        def call(
            self,
            rows: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "rows": rows,
                },
            )

        def __call__(
            self,
            rows: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "rows": rows,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.select_rows")
    def select_rows(
        rows: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        labels: tuple[str, ...] | None = None,
        column: str | None = None,
        op: Literal[">", ">=", "<", "<=", "=="] | None = None,
        value: float | None = None,
        unit: str | None = None,
        if_missing: bool = False,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.SelectRows` on the inputs: exactly `signal.SelectRows(model, **params)(...)`.

        The rows that fulfill one rule, whole and in their order: `labels`, or a comparison of a `column` with a `value`.
        """
        return _signal_SelectRows(
            model,
            labels=labels,
            column=column,
            op=op,
            value=value,
            unit=unit,
            if_missing=if_missing,
            backend_params=backend_params,
        )(rows)

    class SelectEmbeddings(ConfiguredTask):
        """The configured, immutable task signal.select_embeddings v1 (transform): rows, embeddings -> rows, embeddings."""

        name = "signal.select_embeddings"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            labels: tuple[str, ...] | None = None,
            column: str | None = None,
            op: Literal[">", ">=", "<", "<=", "=="] | None = None,
            value: float | None = None,
            unit: str | None = None,
            if_missing: bool = False,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "labels": labels,
                    "column": column,
                    "op": op,
                    "value": value,
                    "unit": unit,
                    "if_missing": if_missing,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            labels: tuple[str, ...] | None = UNSET,
            column: str | None = UNSET,
            op: Literal[">", ">=", "<", "<=", "=="] | None = UNSET,
            value: float | None = UNSET,
            unit: str | None = UNSET,
            if_missing: bool = UNSET,
        ) -> "signal.SelectEmbeddings":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "labels": labels,
                    "column": column,
                    "op": op,
                    "value": value,
                    "unit": unit,
                    "if_missing": if_missing,
                },
            )

        def call(
            self,
            rows: Intervals | str | PathLike[str],
            embeddings: EmbeddingRows | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "rows": rows,
                    "embeddings": embeddings,
                },
            )

        def __call__(
            self,
            rows: Intervals | str | PathLike[str],
            embeddings: EmbeddingRows | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "rows": rows,
                    "embeddings": embeddings,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.select_embeddings")
    def select_embeddings(
        rows: Intervals | str | PathLike[str],
        embeddings: EmbeddingRows | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        labels: tuple[str, ...] | None = None,
        column: str | None = None,
        op: Literal[">", ">=", "<", "<=", "=="] | None = None,
        value: float | None = None,
        unit: str | None = None,
        if_missing: bool = False,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.SelectEmbeddings` on the inputs: exactly `signal.SelectEmbeddings(model, **params)(...)`.

        The rows that fulfill one rule, as `signal.select_rows` finds them, and their embeddings.
        """
        return _signal_SelectEmbeddings(
            model,
            labels=labels,
            column=column,
            op=op,
            value=value,
            unit=unit,
            if_missing=if_missing,
            backend_params=backend_params,
        )(rows, embeddings)

    class Spans(ConfiguredTask):
        """The configured, immutable task signal.spans v2 (transform): spans -> spans."""

        name = "signal.spans"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            op: Literal["union", "intersect", "subtract", "merge_gaps", "min_duration"],
            gap_s: float | None = None,
            duration_s: float | None = None,
            label: str | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "op": op,
                    "gap_s": gap_s,
                    "duration_s": duration_s,
                    "label": label,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            op: Literal["union", "intersect", "subtract", "merge_gaps", "min_duration"] = UNSET,
            gap_s: float | None = UNSET,
            duration_s: float | None = UNSET,
            label: str | None = UNSET,
        ) -> "signal.Spans":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "op": op,
                    "gap_s": gap_s,
                    "duration_s": duration_s,
                    "label": label,
                },
            )

        def call(
            self,
            spans: object,
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "spans": spans,
                },
            )

        def __call__(
            self,
            spans: object,
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "spans": spans,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.spans")
    def spans(
        spans: object,
        *,
        model: ModelRef | str | None = None,
        op: Literal["union", "intersect", "subtract", "merge_gaps", "min_duration"],
        gap_s: float | None = None,
        duration_s: float | None = None,
        label: str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.Spans` on the inputs: exactly `signal.Spans(model, **params)(...)`.

        Combine, join or filter intervals on one clock, in integer nanoseconds.
        """
        return _signal_Spans(
            model,
            op=op,
            gap_s=gap_s,
            duration_s=duration_s,
            label=label,
            backend_params=backend_params,
        )(spans)

    class Qc(ConfiguredTask):
        """The configured, immutable task signal.qc v1 (transform): series -> clipping, gaps, flatline, discontinuities, measures."""

        name = "signal.qc"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            measures: tuple[QcMeasure, ...] = (QcMeasure.OUT_OF_RANGE_FRACTION, QcMeasure.AT_RANGE_FRACTION),
            window_s: float | None = None,
            line_hz: float | None = None,
            valid_range: tuple[float, float] | None = None,
            gap_min_s: float | None = None,
            flatline_min_s: float | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "measures": measures,
                    "window_s": window_s,
                    "line_hz": line_hz,
                    "valid_range": valid_range,
                    "gap_min_s": gap_min_s,
                    "flatline_min_s": flatline_min_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            measures: tuple[QcMeasure, ...] = UNSET,
            window_s: float | None = UNSET,
            line_hz: float | None = UNSET,
            valid_range: tuple[float, float] | None = UNSET,
            gap_min_s: float | None = UNSET,
            flatline_min_s: float | None = UNSET,
        ) -> "signal.Qc":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "measures": measures,
                    "window_s": window_s,
                    "line_hz": line_hz,
                    "valid_range": valid_range,
                    "gap_min_s": gap_min_s,
                    "flatline_min_s": flatline_min_s,
                },
            )

        def call(
            self,
            series: RegularSeries | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "series": series,
                },
            )

        def __call__(
            self,
            series: RegularSeries | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "series": series,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.qc")
    def qc(
        series: RegularSeries | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        measures: tuple[QcMeasure, ...] = (QcMeasure.OUT_OF_RANGE_FRACTION, QcMeasure.AT_RANGE_FRACTION),
        window_s: float | None = None,
        line_hz: float | None = None,
        valid_range: tuple[float, float] | None = None,
        gap_min_s: float | None = None,
        flatline_min_s: float | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.Qc` on the inputs: exactly `signal.Qc(model, **params)(...)`.

        Where each channel of a regularly sampled series is broken, and per window how much it is, with no verdict.
        """
        return _signal_Qc(
            model,
            measures=measures,
            window_s=window_s,
            line_hz=line_hz,
            valid_range=valid_range,
            gap_min_s=gap_min_s,
            flatline_min_s=flatline_min_s,
            backend_params=backend_params,
        )(series)

    class Summarize(ConfiguredTask):
        """The configured, immutable task signal.summarize v4 (transform): measures -> summary, counts."""

        name = "signal.summarize"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            stats: tuple[Stat, ...],
            over: Literal["label"] | None = None,
            over_column: str | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "stats": stats,
                    "over": over,
                    "over_column": over_column,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            stats: tuple[Stat, ...] = UNSET,
            over: Literal["label"] | None = UNSET,
            over_column: str | None = UNSET,
        ) -> "signal.Summarize":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "stats": stats,
                    "over": over,
                    "over_column": over_column,
                },
            )

        def call(
            self,
            measures: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "measures": measures,
                },
            )

        def __call__(
            self,
            measures: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "measures": measures,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.summarize")
    def summarize(
        measures: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        stats: tuple[Stat, ...],
        over: Literal["label"] | None = None,
        over_column: str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.Summarize` on the inputs: exactly `signal.Summarize(model, **params)(...)`.

        Statistics of each value column of intervals, over all rows or those of each label or of each value of a column.
        """
        return _signal_Summarize(
            model,
            stats=stats,
            over=over,
            over_column=over_column,
            backend_params=backend_params,
        )(measures)

    class Changes(ConfiguredTask):
        """The configured, immutable task signal.changes v1 (transform): measures -> changes."""

        name = "signal.changes"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            columns: tuple[str, ...] | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "columns": columns,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            columns: tuple[str, ...] | None = UNSET,
        ) -> "signal.Changes":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "columns": columns,
                },
            )

        def call(
            self,
            measures: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "measures": measures,
                },
            )

        def __call__(
            self,
            measures: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "measures": measures,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.changes")
    def changes(
        measures: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        columns: tuple[str, ...] | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.Changes` on the inputs: exactly `signal.Changes(model, **params)(...)`.

        Find where a value column of intervals changes from one row to the next.
        """
        return _signal_Changes(
            model,
            columns=columns,
            backend_params=backend_params,
        )(measures)

    class Synchronize(ConfiguredTask):
        """The configured, immutable task signal.synchronize v1 (transform): reference, other -> timemap."""

        name = "signal.synchronize"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            window_s: float,
            max_offset_s: float,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "window_s": window_s,
                    "max_offset_s": max_offset_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            window_s: float = UNSET,
            max_offset_s: float = UNSET,
        ) -> "signal.Synchronize":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "window_s": window_s,
                    "max_offset_s": max_offset_s,
                },
            )

        def call(
            self,
            reference: RegularSeries | str | PathLike[str],
            other: RegularSeries | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "reference": reference,
                    "other": other,
                },
            )

        def __call__(
            self,
            reference: RegularSeries | str | PathLike[str],
            other: RegularSeries | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "reference": reference,
                    "other": other,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.synchronize")
    def synchronize(
        reference: RegularSeries | str | PathLike[str],
        other: RegularSeries | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        window_s: float,
        max_offset_s: float,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.Synchronize` on the inputs: exactly `signal.Synchronize(model, **params)(...)`.

        The `TimeMap` from the clock of `other` to the clock of `reference`, with its uncertainty.
        """
        return _signal_Synchronize(
            model,
            window_s=window_s,
            max_offset_s=max_offset_s,
            backend_params=backend_params,
        )(reference, other)

    class Impute(ConfiguredTask):
        """The configured, immutable task signal.impute v1 (transform): series, gaps -> imputed, filled."""

        name = "signal.impute"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            method: Literal["linear", "hold"],
            max_gap_s: float,
            by_channel: bool = False,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "method": method,
                    "max_gap_s": max_gap_s,
                    "by_channel": by_channel,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            method: Literal["linear", "hold"] = UNSET,
            max_gap_s: float = UNSET,
            by_channel: bool = UNSET,
        ) -> "signal.Impute":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "method": method,
                    "max_gap_s": max_gap_s,
                    "by_channel": by_channel,
                },
            )

        def call(
            self,
            series: RegularSeries | str | PathLike[str],
            gaps: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "series": series,
                    "gaps": gaps,
                },
            )

        def __call__(
            self,
            series: RegularSeries | str | PathLike[str],
            gaps: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "series": series,
                    "gaps": gaps,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.impute")
    def impute(
        series: RegularSeries | str | PathLike[str],
        gaps: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        method: Literal["linear", "hold"],
        max_gap_s: float,
        by_channel: bool = False,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.Impute` on the inputs: exactly `signal.Impute(model, **params)(...)`.

        A series with its samples inside `gaps` filled, and an `Intervals` of the gaps that were.
        """
        return _signal_Impute(
            model,
            method=method,
            max_gap_s=max_gap_s,
            by_channel=by_channel,
            backend_params=backend_params,
        )(series, gaps)

    class Regularize(ConfiguredTask):
        """The configured, immutable task signal.regularize v2 (transform): recording -> regular, gaps, timemap."""

        name = "signal.regularize"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            rate: float,
            max_gap_s: float,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "rate": rate,
                    "max_gap_s": max_gap_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            rate: float = UNSET,
            max_gap_s: float = UNSET,
        ) -> "signal.Regularize":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "rate": rate,
                    "max_gap_s": max_gap_s,
                },
            )

        def call(
            self,
            recording: Recording | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "recording": recording,
                },
            )

        def __call__(
            self,
            recording: Recording | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "recording": recording,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.regularize")
    def regularize(
        recording: Recording | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        rate: float,
        max_gap_s: float,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.Regularize` on the inputs: exactly `signal.Regularize(model, **params)(...)`.

        The one irregular group of a recording, linearly interpolated onto a grid at `rate` from its first timestamp.
        """
        return _signal_Regularize(
            model,
            rate=rate,
            max_gap_s=max_gap_s,
            backend_params=backend_params,
        )(recording)

    class DetectPeaks(ConfiguredTask):
        """The configured, immutable task signal.detect_peaks v1 (transform): series -> peaks, prominences."""

        name = "signal.detect_peaks"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            profile: str = "ecg_rpeak",
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "profile": profile,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            profile: str = UNSET,
        ) -> "signal.DetectPeaks":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "profile": profile,
                },
            )

        def call(
            self,
            series: RegularSeries | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "series": series,
                },
            )

        def __call__(
            self,
            series: RegularSeries | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "series": series,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("signal.detect_peaks")
    def detect_peaks(
        series: RegularSeries | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        profile: str = "ecg_rpeak",
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `signal.DetectPeaks` on the inputs: exactly `signal.DetectPeaks(model, **params)(...)`.

        The peaks of a one-channel series, with their amplitude and prominence, as two `Events` at the same times.
        """
        return _signal_DetectPeaks(
            model,
            profile=profile,
            backend_params=backend_params,
        )(series)


class text:
    """The `text.*` tasks."""

    class PiiSpans(ConfiguredTask):
        """The configured, immutable task text.pii_spans v1 (transform): text -> spans."""

        name = "text.pii_spans"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            profile: PiiProfile = UNSET,
            family: str | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "profile": profile,
                    "family": family,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            profile: PiiProfile = UNSET,
            family: str | None = UNSET,
        ) -> "text.PiiSpans":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "profile": profile,
                    "family": family,
                },
            )

        def call(
            self,
            text: Text | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "text": text,
                },
            )

        def __call__(
            self,
            text: Text | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "text": text,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("text.pii_spans")
    def pii_spans(
        text: Text | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        profile: PiiProfile = UNSET,
        family: str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `text.PiiSpans` on the inputs: exactly `text.PiiSpans(model, **params)(...)`.

        Find the spans of a text that identify a person: `TextSpans` labeled by category, each with a score.
        """
        return _text_PiiSpans(
            model,
            profile=profile,
            family=family,
            backend_params=backend_params,
        )(text)

    class Turns(ConfiguredTask):
        """The configured, immutable task text.turns v1 (transform): transcript, speakers -> transcript, turns, units, by_speaker."""

        name = "text.turns"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            lexicon: dict[str, tuple[str, ...]] = UNSET,
            pause_s: float = 0.2,
            backchannel_max_s: float = 1.0,
            backchannel_max_words: int = 3,
            backchannel_window_s: float = 1.0,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "lexicon": lexicon,
                    "pause_s": pause_s,
                    "backchannel_max_s": backchannel_max_s,
                    "backchannel_max_words": backchannel_max_words,
                    "backchannel_window_s": backchannel_window_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            lexicon: dict[str, tuple[str, ...]] = UNSET,
            pause_s: float = UNSET,
            backchannel_max_s: float = UNSET,
            backchannel_max_words: int = UNSET,
            backchannel_window_s: float = UNSET,
        ) -> "text.Turns":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "lexicon": lexicon,
                    "pause_s": pause_s,
                    "backchannel_max_s": backchannel_max_s,
                    "backchannel_max_words": backchannel_max_words,
                    "backchannel_window_s": backchannel_window_s,
                },
            )

        def call(
            self,
            transcript: Transcript | str | PathLike[str],
            speakers: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "transcript": transcript,
                    "speakers": speakers,
                },
            )

        def __call__(
            self,
            transcript: Transcript | str | PathLike[str],
            speakers: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "transcript": transcript,
                    "speakers": speakers,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("text.turns")
    def turns(
        transcript: Transcript | str | PathLike[str],
        speakers: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        lexicon: dict[str, tuple[str, ...]] = UNSET,
        pause_s: float = 0.2,
        backchannel_max_s: float = 1.0,
        backchannel_max_words: int = 3,
        backchannel_window_s: float = 1.0,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `text.Turns` on the inputs: exactly `text.Turns(model, **params)(...)`.

        Divide a transcript of timed words into the turns and backchannels of its speakers.
        """
        return _text_Turns(
            model,
            lexicon=lexicon,
            pause_s=pause_s,
            backchannel_max_s=backchannel_max_s,
            backchannel_max_words=backchannel_max_words,
            backchannel_window_s=backchannel_window_s,
            backend_params=backend_params,
        )(transcript, speakers)

    class DialogueActs(ConfiguredTask):
        """The configured, immutable task text.dialogue_acts v1 (transform): transcript, speakers -> acts, turn_acts, turns, by_speaker."""

        name = "text.dialogue_acts"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            lexicon: dict[str, tuple[str, ...]] = UNSET,
            substantive_min_words: int = 2,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "lexicon": lexicon,
                    "substantive_min_words": substantive_min_words,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            lexicon: dict[str, tuple[str, ...]] = UNSET,
            substantive_min_words: int = UNSET,
        ) -> "text.DialogueActs":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "lexicon": lexicon,
                    "substantive_min_words": substantive_min_words,
                },
            )

        def call(
            self,
            transcript: Transcript | str | PathLike[str],
            speakers: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "transcript": transcript,
                    "speakers": speakers,
                },
            )

        def __call__(
            self,
            transcript: Transcript | str | PathLike[str],
            speakers: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "transcript": transcript,
                    "speakers": speakers,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("text.dialogue_acts")
    def dialogue_acts(
        transcript: Transcript | str | PathLike[str],
        speakers: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        lexicon: dict[str, tuple[str, ...]] = UNSET,
        substantive_min_words: int = 2,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `text.DialogueActs` on the inputs: exactly `text.DialogueActs(model, **params)(...)`.

        Label what each utterance of a conversation does: ask, state, direct, agree, thank and so on.
        """
        return _text_DialogueActs(
            model,
            lexicon=lexicon,
            substantive_min_words=substantive_min_words,
            backend_params=backend_params,
        )(transcript, speakers)

    class Disfluencies(ConfiguredTask):
        """The configured, immutable task text.disfluencies v1 (transform): transcript, speakers -> disfluencies, by_speaker."""

        name = "text.disfluencies"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            lexicon: dict[str, tuple[str, ...]] = UNSET,
            repetition_max_words: int = 3,
            prolongation_z: float = 2.0,
            prolongation_min_words: int = 10,
            silent_pause_s: float = 0.2,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "lexicon": lexicon,
                    "repetition_max_words": repetition_max_words,
                    "prolongation_z": prolongation_z,
                    "prolongation_min_words": prolongation_min_words,
                    "silent_pause_s": silent_pause_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            lexicon: dict[str, tuple[str, ...]] = UNSET,
            repetition_max_words: int = UNSET,
            prolongation_z: float = UNSET,
            prolongation_min_words: int = UNSET,
            silent_pause_s: float = UNSET,
        ) -> "text.Disfluencies":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "lexicon": lexicon,
                    "repetition_max_words": repetition_max_words,
                    "prolongation_z": prolongation_z,
                    "prolongation_min_words": prolongation_min_words,
                    "silent_pause_s": silent_pause_s,
                },
            )

        def call(
            self,
            transcript: Transcript | str | PathLike[str],
            speakers: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "transcript": transcript,
                    "speakers": speakers,
                },
            )

        def __call__(
            self,
            transcript: Transcript | str | PathLike[str],
            speakers: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "transcript": transcript,
                    "speakers": speakers,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("text.disfluencies")
    def disfluencies(
        transcript: Transcript | str | PathLike[str],
        speakers: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        lexicon: dict[str, tuple[str, ...]] = UNSET,
        repetition_max_words: int = 3,
        prolongation_z: float = 2.0,
        prolongation_min_words: int = 10,
        silent_pause_s: float = 0.2,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `text.Disfluencies` on the inputs: exactly `text.Disfluencies(model, **params)(...)`.

        Find the disfluencies in what each speaker said, over the times of their words.
        """
        return _text_Disfluencies(
            model,
            lexicon=lexicon,
            repetition_max_words=repetition_max_words,
            prolongation_z=prolongation_z,
            prolongation_min_words=prolongation_min_words,
            silent_pause_s=silent_pause_s,
            backend_params=backend_params,
        )(transcript, speakers)

    class TurnMarkers(ConfiguredTask):
        """The configured, immutable task text.turn_markers v1 (transform): transcript, speakers -> markers, by_speaker."""

        name = "text.turn_markers"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            lexicon: dict[str, tuple[str, ...]] = UNSET,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "lexicon": lexicon,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            lexicon: dict[str, tuple[str, ...]] = UNSET,
        ) -> "text.TurnMarkers":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "lexicon": lexicon,
                },
            )

        def call(
            self,
            transcript: Transcript | str | PathLike[str],
            speakers: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "transcript": transcript,
                    "speakers": speakers,
                },
            )

        def __call__(
            self,
            transcript: Transcript | str | PathLike[str],
            speakers: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "transcript": transcript,
                    "speakers": speakers,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("text.turn_markers")
    def turn_markers(
        transcript: Transcript | str | PathLike[str],
        speakers: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        lexicon: dict[str, tuple[str, ...]] = UNSET,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `text.TurnMarkers` on the inputs: exactly `text.TurnMarkers(model, **params)(...)`.

        Count the words of each turn that manage the conversation, and those taken up from the other speaker.
        """
        return _text_TurnMarkers(
            model,
            lexicon=lexicon,
            backend_params=backend_params,
        )(transcript, speakers)

    class Classify(ConfiguredTask):
        """The configured, immutable task text.classify v1 (transform): text -> scores, windows."""

        name = "text.classify"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            long_text: Literal["window", "truncate"] = "window",
            overlap_tokens: int | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "long_text": long_text,
                    "overlap_tokens": overlap_tokens,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            long_text: Literal["window", "truncate"] = UNSET,
            overlap_tokens: int | None = UNSET,
        ) -> "text.Classify":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "long_text": long_text,
                    "overlap_tokens": overlap_tokens,
                },
            )

        def call(
            self,
            text: Text | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "text": text,
                },
            )

        def __call__(
            self,
            text: Text | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "text": text,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("text.classify")
    def classify(
        text: Text | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        long_text: Literal["window", "truncate"] = "window",
        overlap_tokens: int | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `text.Classify` on the inputs: exactly `text.Classify(model, **params)(...)`.

        Score a text against a model's labels (sentiment or emotion): a probability per label, summing to one.
        """
        return _text_Classify(
            model,
            long_text=long_text,
            overlap_tokens=overlap_tokens,
            backend_params=backend_params,
        )(text)

    class Valence(ConfiguredTask):
        """The configured, immutable task text.valence v1 (transform): scores -> valence."""

        name = "text.valence"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            positive: str = "positive",
            negative: str = "negative",
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "positive": positive,
                    "negative": negative,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            positive: str = UNSET,
            negative: str = UNSET,
        ) -> "text.Valence":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "positive": positive,
                    "negative": negative,
                },
            )

        def call(
            self,
            scores: TextSpans | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "scores": scores,
                },
            )

        def __call__(
            self,
            scores: TextSpans | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "scores": scores,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("text.valence")
    def valence(
        scores: TextSpans | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        positive: str = "positive",
        negative: str = "negative",
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `text.Valence` on the inputs: exactly `text.Valence(model, **params)(...)`.

        Reduce each scored span of a text to one signed number: its positive less its negative score, in [-1, 1].
        """
        return _text_Valence(
            model,
            positive=positive,
            negative=negative,
            backend_params=backend_params,
        )(scores)


class video:
    """The `video.*` tasks."""

    class Standardize(ConfiguredTask):
        """The configured, immutable task video.standardize v2 (transform): video -> video."""

        name = "video.standardize"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            profile: Literal["archival", "transient"],
            resolution: int | tuple[int, int] | None = None,
            resolution_mode: Literal["fit", "pad", "crop", "stretch"] = "fit",
            resolution_multiple: int | None = None,
            fps: float | None = None,
            audio_rate: int | None = None,
            audio_channels: int | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "profile": profile,
                    "resolution": resolution,
                    "resolution_mode": resolution_mode,
                    "resolution_multiple": resolution_multiple,
                    "fps": fps,
                    "audio_rate": audio_rate,
                    "audio_channels": audio_channels,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            profile: Literal["archival", "transient"] = UNSET,
            resolution: int | tuple[int, int] | None = UNSET,
            resolution_mode: Literal["fit", "pad", "crop", "stretch"] = UNSET,
            resolution_multiple: int | None = UNSET,
            fps: float | None = UNSET,
            audio_rate: int | None = UNSET,
            audio_channels: int | None = UNSET,
        ) -> "video.Standardize":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "profile": profile,
                    "resolution": resolution,
                    "resolution_mode": resolution_mode,
                    "resolution_multiple": resolution_multiple,
                    "fps": fps,
                    "audio_rate": audio_rate,
                    "audio_channels": audio_channels,
                },
            )

        def call(
            self,
            video: Video | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "video": video,
                },
            )

        def __call__(
            self,
            video: Video | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "video": video,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("video.standardize")
    def standardize(
        video: Video | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        profile: Literal["archival", "transient"],
        resolution: int | tuple[int, int] | None = None,
        resolution_mode: Literal["fit", "pad", "crop", "stretch"] = "fit",
        resolution_multiple: int | None = None,
        fps: float | None = None,
        audio_rate: int | None = None,
        audio_channels: int | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `video.Standardize` on the inputs: exactly `video.Standardize(model, **params)(...)`.

        Re-encode a video to one seek-friendly H.264 and AAC MP4, keeping its native timestamps.
        """
        return _video_Standardize(
            model,
            profile=profile,
            resolution=resolution,
            resolution_mode=resolution_mode,
            resolution_multiple=resolution_multiple,
            fps=fps,
            audio_rate=audio_rate,
            audio_channels=audio_channels,
            backend_params=backend_params,
        )(video)

    class Embeddings(ConfiguredTask):
        """The configured, immutable task video.embeddings v1 (transform): video -> embedding."""

        name = "video.embeddings"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            fps: int | float | str | None = None,
            frames_per_clip: int | None = None,
            layers: Literal["output"] = "output",
            pool: Literal["mean"] = "mean",
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "fps": fps,
                    "frames_per_clip": frames_per_clip,
                    "layers": layers,
                    "pool": pool,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            fps: int | float | str | None = UNSET,
            frames_per_clip: int | None = UNSET,
            layers: Literal["output"] = UNSET,
            pool: Literal["mean"] = UNSET,
        ) -> "video.Embeddings":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "fps": fps,
                    "frames_per_clip": frames_per_clip,
                    "layers": layers,
                    "pool": pool,
                },
            )

        def call(
            self,
            video: Video | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "video": video,
                },
            )

        def __call__(
            self,
            video: Video | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "video": video,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("video.embeddings")
    def embeddings(
        video: Video | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        fps: int | float | str | None = None,
        frames_per_clip: int | None = None,
        layers: Literal["output"] = "output",
        pool: Literal["mean"] = "mean",
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `video.Embeddings` on the inputs: exactly `video.Embeddings(model, **params)(...)`.

        Embed one clip of a video in the space of the model that produced it.
        """
        return _video_Embeddings(
            model,
            fps=fps,
            frames_per_clip=frames_per_clip,
            layers=layers,
            pool=pool,
            backend_params=backend_params,
        )(video)

    class LocalizeEvents(ConfiguredTask):
        """The configured, immutable task video.localize_events v1 (transform): video, audio -> segments, points."""

        name = "video.localize_events"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            instruction: str,
            labels: tuple[Label, ...],
            point_labels: tuple[str, ...] = (),
            strict: bool = False,
            fps: int | float | str | None = UNSET,
            prompt: PromptTemplate = UNSET,
            reply_resolution_s: float = UNSET,
            min_window_s: float = UNSET,
            max_new_tokens: int = UNSET,
            audio_tolerance_s: float = UNSET,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "instruction": instruction,
                    "labels": labels,
                    "point_labels": point_labels,
                    "strict": strict,
                    "fps": fps,
                    "prompt": prompt,
                    "reply_resolution_s": reply_resolution_s,
                    "min_window_s": min_window_s,
                    "max_new_tokens": max_new_tokens,
                    "audio_tolerance_s": audio_tolerance_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            instruction: str = UNSET,
            labels: tuple[Label, ...] = UNSET,
            point_labels: tuple[str, ...] = UNSET,
            strict: bool = UNSET,
            fps: int | float | str | None = UNSET,
            prompt: PromptTemplate = UNSET,
            reply_resolution_s: float = UNSET,
            min_window_s: float = UNSET,
            max_new_tokens: int = UNSET,
            audio_tolerance_s: float = UNSET,
        ) -> "video.LocalizeEvents":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "instruction": instruction,
                    "labels": labels,
                    "point_labels": point_labels,
                    "strict": strict,
                    "fps": fps,
                    "prompt": prompt,
                    "reply_resolution_s": reply_resolution_s,
                    "min_window_s": min_window_s,
                    "max_new_tokens": max_new_tokens,
                    "audio_tolerance_s": audio_tolerance_s,
                },
            )

        def call(
            self,
            video: Video | str | PathLike[str],
            audio: Audio | Absent | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "video": video,
                    "audio": audio,
                },
            )

        def __call__(
            self,
            video: Video | str | PathLike[str],
            audio: Audio | Absent | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "video": video,
                    "audio": audio,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("video.localize_events")
    def localize_events(
        video: Video | str | PathLike[str],
        audio: Audio | Absent | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        instruction: str,
        labels: tuple[Label, ...],
        point_labels: tuple[str, ...] = (),
        strict: bool = False,
        fps: int | float | str | None = UNSET,
        prompt: PromptTemplate = UNSET,
        reply_resolution_s: float = UNSET,
        min_window_s: float = UNSET,
        max_new_tokens: int = UNSET,
        audio_tolerance_s: float = UNSET,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `video.LocalizeEvents` on the inputs: exactly `video.LocalizeEvents(model, **params)(...)`.

        Experimental, not for event times: a video-language model's list of the labeled events it finds in one clip.
        """
        return _video_LocalizeEvents(
            model,
            instruction=instruction,
            labels=labels,
            point_labels=point_labels,
            strict=strict,
            fps=fps,
            prompt=prompt,
            reply_resolution_s=reply_resolution_s,
            min_window_s=min_window_s,
            max_new_tokens=max_new_tokens,
            audio_tolerance_s=audio_tolerance_s,
            backend_params=backend_params,
        )(video, audio)

    class SampleFrames(ConfiguredTask):
        """The configured, immutable task video.sample_frames v1 (transform): video -> frames."""

        name = "video.sample_frames"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            interval_s: float = UNSET,
            scene_threshold: float = UNSET,
            max_frames: int | None = None,
            analysis_fps: float = UNSET,
            min_scene_gap_s: float = UNSET,
            comparison: Comparison = UNSET,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "interval_s": interval_s,
                    "scene_threshold": scene_threshold,
                    "max_frames": max_frames,
                    "analysis_fps": analysis_fps,
                    "min_scene_gap_s": min_scene_gap_s,
                    "comparison": comparison,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            interval_s: float = UNSET,
            scene_threshold: float = UNSET,
            max_frames: int | None = UNSET,
            analysis_fps: float = UNSET,
            min_scene_gap_s: float = UNSET,
            comparison: Comparison = UNSET,
        ) -> "video.SampleFrames":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "interval_s": interval_s,
                    "scene_threshold": scene_threshold,
                    "max_frames": max_frames,
                    "analysis_fps": analysis_fps,
                    "min_scene_gap_s": min_scene_gap_s,
                    "comparison": comparison,
                },
            )

        def call(
            self,
            video: Video | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "video": video,
                },
            )

        def __call__(
            self,
            video: Video | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "video": video,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("video.sample_frames")
    def sample_frames(
        video: Video | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        interval_s: float = UNSET,
        scene_threshold: float = UNSET,
        max_frames: int | None = None,
        analysis_fps: float = UNSET,
        min_scene_gap_s: float = UNSET,
        comparison: Comparison = UNSET,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `video.SampleFrames` on the inputs: exactly `video.SampleFrames(model, **params)(...)`.

        Choose still frames of a video by content: one at each scene cut, and one per interval between them.
        """
        return _video_SampleFrames(
            model,
            interval_s=interval_s,
            scene_threshold=scene_threshold,
            max_frames=max_frames,
            analysis_fps=analysis_fps,
            min_scene_gap_s=min_scene_gap_s,
            comparison=comparison,
            backend_params=backend_params,
        )(video)

    class FrameMetrics(ConfiguredTask):
        """The configured, immutable task video.frame_metrics v1 (transform): video -> measures, tiles."""

        name = "video.frame_metrics"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            fps: int | float | str | None = None,
            long_side_px: int = UNSET,
            tiles: tuple[tuple[int, int, int, int], ...] = (),
            near_black: NearBlack = UNSET,
            bars: Bars = UNSET,
            camera_off: CameraOff = UNSET,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "fps": fps,
                    "long_side_px": long_side_px,
                    "tiles": tiles,
                    "near_black": near_black,
                    "bars": bars,
                    "camera_off": camera_off,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            fps: int | float | str | None = UNSET,
            long_side_px: int = UNSET,
            tiles: tuple[tuple[int, int, int, int], ...] = UNSET,
            near_black: NearBlack = UNSET,
            bars: Bars = UNSET,
            camera_off: CameraOff = UNSET,
        ) -> "video.FrameMetrics":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "fps": fps,
                    "long_side_px": long_side_px,
                    "tiles": tiles,
                    "near_black": near_black,
                    "bars": bars,
                    "camera_off": camera_off,
                },
            )

        def call(
            self,
            video: Video | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "video": video,
                },
            )

        def __call__(
            self,
            video: Video | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "video": video,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("video.frame_metrics")
    def frame_metrics(
        video: Video | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        fps: int | float | str | None = None,
        long_side_px: int = UNSET,
        tiles: tuple[tuple[int, int, int, int], ...] = (),
        near_black: NearBlack = UNSET,
        bars: Bars = UNSET,
        camera_off: CameraOff = UNSET,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `video.FrameMetrics` on the inputs: exactly `video.FrameMetrics(model, **params)(...)`.

        Measure the light, sharpness, color and dark area of frames of a video; no model.
        """
        return _video_FrameMetrics(
            model,
            fps=fps,
            long_side_px=long_side_px,
            tiles=tiles,
            near_black=near_black,
            bars=bars,
            camera_off=camera_off,
            backend_params=backend_params,
        )(video)

    class DescribeScene(ConfiguredTask):
        """The configured, immutable task video.describe_scene v1 (transform): video -> scene, tiles, notes."""

        name = "video.describe_scene"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            notes: bool = True,
            long_side_px: int = UNSET,
            max_new_tokens: int = UNSET,
            max_tiles: int = UNSET,
            max_notes_chars: int = UNSET,
            prompt: ScenePrompt = UNSET,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "notes": notes,
                    "long_side_px": long_side_px,
                    "max_new_tokens": max_new_tokens,
                    "max_tiles": max_tiles,
                    "max_notes_chars": max_notes_chars,
                    "prompt": prompt,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            notes: bool = UNSET,
            long_side_px: int = UNSET,
            max_new_tokens: int = UNSET,
            max_tiles: int = UNSET,
            max_notes_chars: int = UNSET,
            prompt: ScenePrompt = UNSET,
        ) -> "video.DescribeScene":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "notes": notes,
                    "long_side_px": long_side_px,
                    "max_new_tokens": max_new_tokens,
                    "max_tiles": max_tiles,
                    "max_notes_chars": max_notes_chars,
                    "prompt": prompt,
                },
            )

        def call(
            self,
            video: Video | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "video": video,
                },
            )

        def __call__(
            self,
            video: Video | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "video": video,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("video.describe_scene")
    def describe_scene(
        video: Video | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        notes: bool = True,
        long_side_px: int = UNSET,
        max_new_tokens: int = UNSET,
        max_tiles: int = UNSET,
        max_notes_chars: int = UNSET,
        prompt: ScenePrompt = UNSET,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `video.DescribeScene` on the inputs: exactly `video.DescribeScene(model, **params)(...)`.

        Describe the visible environment of a recorded call in one frame, as a vision-language model answers.
        """
        return _video_DescribeScene(
            model,
            notes=notes,
            long_side_px=long_side_px,
            max_new_tokens=max_new_tokens,
            max_tiles=max_tiles,
            max_notes_chars=max_notes_chars,
            prompt=prompt,
            backend_params=backend_params,
        )(video)

    class Tiles(ConfiguredTask):
        """The configured, immutable task video.tiles v1 (transform): video -> tiles, layout."""

        name = "video.tiles"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {},
                backend_params,
            )

        def with_params(
            self,
        ) -> "video.Tiles":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {},
            )

        def call(
            self,
            video: Video | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "video": video,
                },
            )

        def __call__(
            self,
            video: Video | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "video": video,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("video.tiles")
    def tiles(
        video: Video | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `video.Tiles` on the inputs: exactly `video.Tiles(model, **params)(...)`.

        Find the fixed participant tiles of a video call recorded in gallery view, and when the layout differs.
        """
        return _video_Tiles(
            model,
            backend_params=backend_params,
        )(video)

    class FaceLandmarks(ConfiguredTask):
        """The configured, immutable task video.face_landmarks v3 (transform): video, tiles -> faces."""

        name = "video.face_landmarks"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            fps: int | float | str | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "fps": fps,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            fps: int | float | str | None = UNSET,
        ) -> "video.FaceLandmarks":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "fps": fps,
                },
            )

        def call(
            self,
            video: Video | str | PathLike[str],
            tiles: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "video": video,
                    "tiles": tiles,
                },
            )

        def __call__(
            self,
            video: Video | str | PathLike[str],
            tiles: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "video": video,
                    "tiles": tiles,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("video.face_landmarks")
    def face_landmarks(
        video: Video | str | PathLike[str],
        tiles: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        fps: int | float | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `video.FaceLandmarks` on the inputs: exactly `video.FaceLandmarks(model, **params)(...)`.

        Measure each face in each tile of a video: head pose, eyes, mouth and expression, frame by frame.
        """
        return _video_FaceLandmarks(
            model,
            fps=fps,
            backend_params=backend_params,
        )(video, tiles)

    class Gaze(ConfiguredTask):
        """The configured, immutable task video.gaze v2 (transform): faces -> gaze."""

        name = "video.gaze"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            eye_gain_deg: float | None = None,
            eye_vertical_neutral: float | None = None,
            sigma_deg: float | None = None,
            target_pitch_deg: float | None = None,
            target_yaw_deg: float | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "eye_gain_deg": eye_gain_deg,
                    "eye_vertical_neutral": eye_vertical_neutral,
                    "sigma_deg": sigma_deg,
                    "target_pitch_deg": target_pitch_deg,
                    "target_yaw_deg": target_yaw_deg,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            eye_gain_deg: float | None = UNSET,
            eye_vertical_neutral: float | None = UNSET,
            sigma_deg: float | None = UNSET,
            target_pitch_deg: float | None = UNSET,
            target_yaw_deg: float | None = UNSET,
        ) -> "video.Gaze":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "eye_gain_deg": eye_gain_deg,
                    "eye_vertical_neutral": eye_vertical_neutral,
                    "sigma_deg": sigma_deg,
                    "target_pitch_deg": target_pitch_deg,
                    "target_yaw_deg": target_yaw_deg,
                },
            )

        def call(
            self,
            faces: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "faces": faces,
                },
            )

        def __call__(
            self,
            faces: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "faces": faces,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("video.gaze")
    def gaze(
        faces: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        eye_gain_deg: float | None = None,
        eye_vertical_neutral: float | None = None,
        sigma_deg: float | None = None,
        target_pitch_deg: float | None = None,
        target_yaw_deg: float | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `video.Gaze` on the inputs: exactly `video.Gaze(model, **params)(...)`.

        Estimate where each face looks, from head pose and iris offset, and score how near that is to the camera.
        """
        return _video_Gaze(
            model,
            eye_gain_deg=eye_gain_deg,
            eye_vertical_neutral=eye_vertical_neutral,
            sigma_deg=sigma_deg,
            target_pitch_deg=target_pitch_deg,
            target_yaw_deg=target_yaw_deg,
            backend_params=backend_params,
        )(faces)

    class Track(ConfiguredTask):
        """The configured, immutable task video.track v2 (transform): boxes -> boxes, tracks."""

        name = "video.track"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            box: str | None = None,
            min_score: float | None = None,
            lost_s: float | None = None,
            margin: float | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "box": box,
                    "min_score": min_score,
                    "lost_s": lost_s,
                    "margin": margin,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            box: str | None = UNSET,
            min_score: float | None = UNSET,
            lost_s: float | None = UNSET,
            margin: float | None = UNSET,
        ) -> "video.Track":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "box": box,
                    "min_score": min_score,
                    "lost_s": lost_s,
                    "margin": margin,
                },
            )

        def call(
            self,
            boxes: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "boxes": boxes,
                },
            )

        def __call__(
            self,
            boxes: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "boxes": boxes,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("video.track")
    def track(
        boxes: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        box: str | None = None,
        min_score: float | None = None,
        lost_s: float | None = None,
        margin: float | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `video.Track` on the inputs: exactly `video.Track(model, **params)(...)`.

        Give each box a number, the same for the boxes of one person as long as that is clear, by their places alone.
        """
        return _video_Track(
            model,
            box=box,
            min_score=min_score,
            lost_s=lost_s,
            margin=margin,
            backend_params=backend_params,
        )(boxes)

    class FaceEmbeddings(ConfiguredTask):
        """The configured, immutable task video.face_embeddings v3 (transform): video, tiles -> faces, embeddings."""

        name = "video.face_embeddings"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            fps: int | float | str | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "fps": fps,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            fps: int | float | str | None = UNSET,
        ) -> "video.FaceEmbeddings":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "fps": fps,
                },
            )

        def call(
            self,
            video: Video | str | PathLike[str],
            tiles: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "video": video,
                    "tiles": tiles,
                },
            )

        def __call__(
            self,
            video: Video | str | PathLike[str],
            tiles: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "video": video,
                    "tiles": tiles,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("video.face_embeddings")
    def face_embeddings(
        video: Video | str | PathLike[str],
        tiles: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        fps: int | float | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `video.FaceEmbeddings` on the inputs: exactly `video.FaceEmbeddings(model, **params)(...)`.

        Find the faces in each tile of a video, frame by frame, and give for each a vector made to tell people apart.
        """
        return _video_FaceEmbeddings(
            model,
            fps=fps,
            backend_params=backend_params,
        )(video, tiles)

    class FaceBoxes(ConfiguredTask):
        """The configured, immutable task video.face_boxes v1 (transform): video, tiles -> faces."""

        name = "video.face_boxes"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            fps: int | float | str | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "fps": fps,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            fps: int | float | str | None = UNSET,
        ) -> "video.FaceBoxes":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "fps": fps,
                },
            )

        def call(
            self,
            video: Video | str | PathLike[str],
            tiles: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "video": video,
                    "tiles": tiles,
                },
            )

        def __call__(
            self,
            video: Video | str | PathLike[str],
            tiles: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "video": video,
                    "tiles": tiles,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("video.face_boxes")
    def face_boxes(
        video: Video | str | PathLike[str],
        tiles: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        fps: int | float | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `video.FaceBoxes` on the inputs: exactly `video.FaceBoxes(model, **params)(...)`.

        Find every face in each tile of a video, frame by frame: how many there are, where, and the detector's score.
        """
        return _video_FaceBoxes(
            model,
            fps=fps,
            backend_params=backend_params,
        )(video, tiles)

    class FacialAffect(ConfiguredTask):
        """The configured, immutable task video.facial_affect v3 (transform): video, tiles -> affect."""

        name = "video.facial_affect"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            fps: int | float | str | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "fps": fps,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            fps: int | float | str | None = UNSET,
        ) -> "video.FacialAffect":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "fps": fps,
                },
            )

        def call(
            self,
            video: Video | str | PathLike[str],
            tiles: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "video": video,
                    "tiles": tiles,
                },
            )

        def __call__(
            self,
            video: Video | str | PathLike[str],
            tiles: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "video": video,
                    "tiles": tiles,
                },
            )

        def map(
            self,
            dataset: Dataset,
            *,
            bind: Mapping[str, str] | None = None,
        ) -> ResultSet:
            """Run this task on every record of the dataset and return its `ResultSet`.

            A port reads `bind[port]`, else the record input of its name; the one port with neither reads the
            records' single input when no other port reads it. Kernel values in the records stay in memory, so such a
            run cannot be resumed by another process.
            """
            return self._map(dataset, bind)

    @staticmethod
    @checked("video.facial_affect")
    def facial_affect(
        video: Video | str | PathLike[str],
        tiles: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        fps: int | float | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run `video.FacialAffect` on the inputs: exactly `video.FacialAffect(model, **params)(...)`.

        Score the expression of each face in each tile of a video: emotions, valence, arousal, action units.
        """
        return _video_FacialAffect(
            model,
            fps=fps,
            backend_params=backend_params,
        )(video, tiles)


_audio_Align = audio.Align
_audio_Backchannels = audio.Backchannels
_audio_Classify = audio.Classify
_audio_Diarize = audio.Diarize
_audio_EmbeddingCentre = audio.EmbeddingCentre
_audio_EmbeddingMean = audio.EmbeddingMean
_audio_Embeddings = audio.Embeddings
_audio_Enhance = audio.Enhance
_audio_Redact = audio.Redact
_audio_SceneQuality = audio.SceneQuality
_audio_SpeakerEnrollment = audio.SpeakerEnrollment
_audio_SpeakerSimilarity = audio.SpeakerSimilarity
_audio_SpeechToText = audio.SpeechToText
_audio_TurnTaking = audio.TurnTaking
_audio_TurnTakingEvents = audio.TurnTakingEvents
_audio_VoiceFeatures = audio.VoiceFeatures
_audio_WordConsensus = audio.WordConsensus
_labels_CheckRules = labels.CheckRules
_labels_Entrainment = labels.Entrainment
_labels_FloorTransfers = labels.FloorTransfers
_labels_Membership = labels.Membership
_labels_Overlaps = labels.Overlaps
_metrics_AsrAgreement = metrics.AsrAgreement
_metrics_Der = metrics.Der
_metrics_Eer = metrics.Eer
_metrics_EventDetection = metrics.EventDetection
_metrics_ExpectedWords = metrics.ExpectedWords
_metrics_IntervalDetection = metrics.IntervalDetection
_metrics_ResampleError = metrics.ResampleError
_metrics_SpanF1 = metrics.SpanF1
_metrics_Wer = metrics.Wer
_multimodal_Demux = multimodal.Demux
_signal_AboveBackground = signal.AboveBackground
_signal_Activity = signal.Activity
_signal_BackgroundLevel = signal.BackgroundLevel
_signal_Changes = signal.Changes
_signal_Channels = signal.Channels
_signal_Crop = signal.Crop
_signal_DetectPeaks = signal.DetectPeaks
_signal_Envelope = signal.Envelope
_signal_Filter = signal.Filter
_signal_GroupEmbeddings = signal.GroupEmbeddings
_signal_Impute = signal.Impute
_signal_MaskByLabel = signal.MaskByLabel
_signal_MergeWindows = signal.MergeWindows
_signal_Place = signal.Place
_signal_Qc = signal.Qc
_signal_Regularize = signal.Regularize
_signal_Resample = signal.Resample
_signal_Rescale = signal.Rescale
_signal_SelectEmbeddings = signal.SelectEmbeddings
_signal_SelectRows = signal.SelectRows
_signal_Spans = signal.Spans
_signal_Spectrum = signal.Spectrum
_signal_Summarize = signal.Summarize
_signal_Synchronize = signal.Synchronize
_signal_TrackMovement = signal.TrackMovement
_signal_Windows = signal.Windows
_text_Classify = text.Classify
_text_DialogueActs = text.DialogueActs
_text_Disfluencies = text.Disfluencies
_text_PiiSpans = text.PiiSpans
_text_TurnMarkers = text.TurnMarkers
_text_Turns = text.Turns
_text_Valence = text.Valence
_video_DescribeScene = video.DescribeScene
_video_Embeddings = video.Embeddings
_video_FaceBoxes = video.FaceBoxes
_video_FaceEmbeddings = video.FaceEmbeddings
_video_FaceLandmarks = video.FaceLandmarks
_video_FacialAffect = video.FacialAffect
_video_FrameMetrics = video.FrameMetrics
_video_Gaze = video.Gaze
_video_LocalizeEvents = video.LocalizeEvents
_video_SampleFrames = video.SampleFrames
_video_Standardize = video.Standardize
_video_Tiles = video.Tiles
_video_Track = video.Track
