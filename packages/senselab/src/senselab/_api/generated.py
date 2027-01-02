"""Task classes and functions generated from the task declarations; do not edit.

Regenerate with `uv run python scripts/generate_task_api.py`.
"""

# ruff: noqa

import senselab._api.declarations
import senselab.signal.tasks.resample
import senselab.signal.tasks.pad
import senselab.signal.tasks.concatenate
import senselab.signal.tasks.stack
import senselab.signal.tasks.mix
import senselab.signal.tasks.channels
import senselab.signal.tasks.mask_by_label
import senselab.signal.tasks.filter
import senselab.signal.tasks.group_embeddings
import senselab.signal.tasks.reduce
import senselab.signal.tasks.rescale
import senselab.signal.tasks.crop
import senselab.signal.tasks.crop_pyav_backend
import senselab.signal.tasks.place
import senselab.signal.tasks.merge_windows
import senselab.signal.tasks.envelope
import senselab.signal.tasks.windows
import senselab.signal.tasks.windows_pyav_backend
import senselab.signal.tasks.segment
import senselab.signal.tasks.spectrum
import senselab.signal.tasks.spectrogram
import senselab.signal.tasks.mel_filter_bank
import senselab.signal.tasks.above_background
import senselab.signal.tasks.activity
import senselab.signal.tasks.background_level
import senselab.signal.tasks.track_movement
import senselab.signal.tasks.select_rows
import senselab.signal.tasks.not_requested
import senselab.signal.tasks.spans
import senselab.signal.tasks.qc
import senselab.signal.tasks.summarize
import senselab.signal.tasks.changes
import senselab.signal.tasks.synchronize
import senselab.signal.tasks.synchrony
import senselab.signal.tasks.impute
import senselab.signal.tasks.regularize
import senselab.signal.tasks.peaks
import senselab.signal.tasks.event_rhythm
import senselab.signal.tasks.loudness
import senselab.metrics.tasks.wer
import senselab.metrics.tasks.mer
import senselab.metrics.tasks.wil
import senselab.metrics.tasks.wip
import senselab.metrics.tasks.cer
import senselab.metrics.tasks.der
import senselab.metrics.tasks.eer
import senselab.metrics.tasks.span_f1
import senselab.metrics.tasks.interval_detection
import senselab.metrics.tasks.event_detection
import senselab.metrics.tasks.box_detection
import senselab.metrics.tasks.pose_similarity
import senselab.metrics.tasks.tracking
import senselab.metrics.tasks.resample_error
import senselab.metrics.tasks.cca
import senselab.metrics.tasks.cka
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
import senselab.audio.tasks.speaker_roles.api
import senselab.audio.tasks.speaker_roles.backends
import senselab.audio.tasks.embeddings.speechbrain_backend
import senselab.audio.tasks.voice_features.declaration
import senselab.audio.tasks.voice_features.praat_backend
import senselab.audio.tasks.voice_features.opensmile_backend
import senselab.audio.tasks.embeddings.transformers_backend
import senselab.audio.tasks.classify.transformers_backend
import senselab.audio.tasks.classify.yamnet_backend
import senselab.audio.tasks.vocal_affect.api
import senselab.audio.tasks.vocal_affect.transformers_backend
import senselab.audio.tasks.describe.api
import senselab.audio.tasks.describe.audio_flamingo_backend
import senselab.audio.tasks.describe.vllm_backend
import senselab.audio.tasks.enhancement.speechbrain_backend
import senselab.audio.tasks.enhancement.clearvoice_backend
import senselab.audio.tasks.separation.clearvoice_backend
import senselab.audio.tasks.scene_quality.brouhaha_backend
import senselab.audio.tasks.speech_probability.silero_backend
import senselab.audio.tasks.word_consensus.consensus
import senselab.audio.tasks.redact.mask
import senselab.audio.tasks.augment
import senselab.audio.tasks.reverberate
import senselab.audio.tasks.redact.mask_spans
import senselab.audio.tasks.unwritten_speech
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
import senselab.video.tasks.kinematics
import senselab.video.tasks.match_boxes
import senselab.video.tasks.track_people.api
import senselab.video.tasks.track_people.transformers_backend
import senselab.video.tasks.face_embeddings.api
import senselab.video.tasks.face_embeddings.sface_backend
import senselab.video.tasks.face_boxes.api
import senselab.video.tasks.face_boxes.metrika_backend
import senselab.video.tasks.face_boxes.mediapipe_backend
import senselab.video.tasks.face_boxes.retinaface_backend
import senselab.video.tasks.face_boxes.yunet_backend
import senselab.video.tasks.body_pose.api
import senselab.video.tasks.body_pose.mediapipe_backend
import senselab.video.tasks.body_pose.movenet_backend
import senselab.video.tasks.body_pose.rtmw_backend
import senselab.video.tasks.facial_affect.api
import senselab.video.tasks.facial_affect.emotieff_backend
import senselab.video.tasks.facial_affect.pyfeat_backend
import senselab.video.tasks.active_speaker.api
import senselab.video.tasks.active_speaker.lr_asd_backend
import senselab.labels.tasks.membership
import senselab.labels.tasks.floor_transfers
import senselab.labels.tasks.overlaps
import senselab.labels.tasks.entrainment
import senselab.labels.tasks.check_rules
import senselab.audio.tasks.speaker_enrollment.centroid
import senselab.audio.tasks.speaker_similarity.similarity
import senselab.audio.tasks.normalize_loudness
import senselab.audio.tasks.embedding_centring.mean
import senselab.audio.tasks.embedding_centring.centre
import senselab.text.tasks.pii_spans.vllm_backend
import senselab.text.tasks.pii_spans.transformers_backend
import senselab.text.tasks.pii_spans.clairic_backend
import senselab.text.tasks.pii_spans.gliner_backend
import senselab.text.tasks.conversation.turns
import senselab.text.tasks.conversation.dialogue_acts
import senselab.text.tasks.conversation.dialogue_acts_rules
import senselab.text.tasks.conversation.dialogue_acts_vllm_backend
import senselab.text.tasks.conversation.disfluencies
import senselab.text.tasks.conversation.turn_markers
import senselab.text.tasks.classify.api
import senselab.text.tasks.classify.transformers_backend
import senselab.text.tasks.embeddings.api
import senselab.text.tasks.embeddings.transformers_backend
import senselab.text.tasks.decide.api
import senselab.text.tasks.decide.clef_backend
import senselab.text.tasks.judge_masking.api
import senselab.text.tasks.judge_masking.language_model_backend
import senselab.text.tasks.judge_masking.glimmer_backend
import senselab.text.tasks.judge_masking.clef_backend
import senselab.text.tasks.pii_patterns.api
import senselab.text.tasks.pii_patterns.patterns_backend
import senselab.text.tasks.syntax.api
import senselab.text.tasks.syntax.spacy_backend
import senselab.text.tasks.syntax.stanza_backend
import senselab.text.tasks.valence

from collections.abc import Mapping
from os import PathLike
from senselab._api.call import ConfiguredTask, UNSET, checked
from senselab._api.model_names import Models, with_models
from senselab.labels.tasks.check_rules import Rule
from senselab.signal.tasks.qc import QcMeasure
from senselab.signal.tasks.spectrum import Measure
from senselab.signal.tasks.summarize import Stat
from senselab.text.tasks.decide.questions import Question
from senselab.text.tasks.judge_masking.api import LeftKind
from senselab.text.tasks.pii_spans.profile import PiiProfile
from senselab.video.tasks.describe_scene.api import ScenePrompt
from senselab.video.tasks.frame_metrics.api import Bars, CameraOff, NearBlack
from senselab.video.tasks.localize_events.api import Label, PromptTemplate
from senselab.video.tasks.sample_frames.api import Comparison
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Dataset
from senselab_core.kernel.identity import ModelRef
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import (
    Embedding,
    EmbeddingRows,
    Events,
    Intervals,
    LabelScores,
    TextSpans,
    Transcript,
    Trials,
)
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
        """Transcribe mono speech to a `Transcript`: segments, each dividing into words when `timestamps` is
        `word`.

        The configured, immutable task audio.speech_to_text v1 (transform): audio -> transcript.
        `help(senselab.audio.speech_to_text)` says what it takes and gives and where it fails.
        """

        name = "audio.speech_to_text"

        class _Models(Models):
            WhisperLargeV3Turbo: str
            CrisperWhisper2Turbo: str
            CanaryQwen: str
            Qwen3ASR: str
            PaskettiWord: str

        models = _Models("audio.speech_to_text")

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

    @with_models(SpeechToText.models)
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
        """Transcribe mono speech to a `Transcript`: segments, each dividing into words when `timestamps` is
        `word`.

        Limits:
            - `qwen-asr` keeps what it writes, repeats that the model made up too. Its backend param
              `cut_repeats=True` cuts 20 or more copies on end to one, which also shortens real repeats, as
              in stuttering and syllable tasks. `crisperwhisper` cuts only where its text would otherwise
              run into `max_new_tokens`, from 40 copies on (`copies_to_cut`); a text that ends by itself
              keeps all of them. Its `cut_repeats=False` turns the cut off: a recording on which it writes
              one syllable on and on until the limit is then refused, unless `accept_cut_off=True`.
              `crisperwhisper` also decodes slow speech a second time, unless `decode_again=False`. The run
              counts the repeats removed and the windows decoded again, and says where, in the provenance
              (`senselab:validation`). A model can also leave out repeats by itself, which nothing counts.
              Children and people who stutter were not tested.
            - Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and
              `signal.resample`.
            - Accuracy falls with noise, overlapping talkers, distant microphones and accents or ages unlike
              the model's training data; check a sample by hand before relying on it.
            - Most models tidy speech: they drop fillers, repetitions and false starts. Use `crisperwhisper`
              when disfluencies matter.
            - Disordered, child or very slow speech is transcribed less accurately.
            - Whisper models can produce fluent text during silence or noise; check transcripts of quiet
              stretches.
            - `transformers` hears 30 seconds at once. It cuts a longer recording into pieces that do not
              overlap, each at the quietest place of its last `cut_within_s` seconds (5 when not given).
              Where nobody pauses in them, a word can be cut in two and heard wrongly. Each piece has one
              language: where a recording changes from one language to another inside a piece, one of the
              two can be missing.
            - With `transformers` the run warns when times cannot be right: a segment too short for its text
              or out of order with the one beside it, or more than 5 seconds as loud as speech in no
              segment. It names the recordings, and `senselab.doubtful.doubtful_times(results)` gives the
              places. The other backends do not check this.
            - With `transformers` and `crisperwhisper` a recording fails when 30 seconds of it need more
              text than the model may write (`max_new_tokens`), as the rest would be missing. It happens in
              languages with many tokens a word, such as Hindi and Telugu, and when the model repeats a
              phrase. The backend param `accept_cut_off` returns the transcript as it is, and
              `results.reply_notes` counts the windows that were cut off.
            - With `transformers` at `word` and `segment`, and with `crisperwhisper` at `word`, a start or
              end the model did not report is filled in by senselab. `results.reply_notes` counts how many
              starts and ends were filled in, as `filled_in_starts` and `filled_in_ends`; the times
              themselves do not change.
            - With no `language` the model detects it and the transcript holds it; `und` means it could not
              be told, or more than one was heard. Give `language` for recordings of a few words, for
              children and for disordered speech, and when a recording is cut into short pieces: one piece
              heard in another language makes the joined transcript `und`. `canary-qwen` cannot detect: the
              run says it took English.
            - Measured with Whisper on English sentences of 2 to 10 seconds read by children, native
              speakers of Mandarin: the language was left open in 219 of 832 and wrong in 21; with a child's
              sentences joined to 1 to 2 minutes it was left open in 1 of 104 and never wrong. Disordered
              speech and children who are native speakers of English were not tried, so give `language` when
              you know it.
            - On cuda, `transformers`, `qwen-asr` and `canary-qwen` may not be reproducible: another run may
              answer the same input differently, by how much is not known.
            - On mps, `crisperwhisper` may not be reproducible: another run may answer the same input
              differently, by how much is not known.
            - `results.reply_notes` counts what was left out of the model's replies, or changed in them:
              `cut_off_windows`, windows whose text ended at `max_new_tokens`, so the rest is missing;
              `filled_in_starts`, starts the model did not report, filled in by senselab; `filled_in_ends`,
              ends the model did not report, filled in by senselab.
            - The result's record, under `senselab:validation`, counts: `doubtful_times`, places where a
              time cannot be right, of the three kinds that follow; `crowded_segments`, segments too short
              for their text; `unordered_segments`, segments out of order with the one beside them;
              `speech_outside_segments`, stretches of speech that are in no segment.

        Args:
            audio: The speech to transcribe, one channel.

        Outputs:
            transcript: What was said: the text, divided into segments and, by default, words, each with its
                start and end time. `transformers` and `crisperwhisper` add a confidence to the words, the
                probability that the model gave the text. It is missing where a word cannot be matched to
                it; with `transformers` the result counts those. With `transformers`, a transcript of one
                segment also carries `no_speech_prob` and `token_entropy` on that segment. `no_speech_prob`
                is the model's probability that the segment holds no speech: the share of the no-speech
                token right after the start token, before the first word, the least over the pieces of a
                longer recording. `openai/whisper-large-v3-turbo` gave 0 for silence and for noise too, so
                with it the number says nothing; `openai/whisper-tiny` gave 0.94 for silence, 0.68 for
                noise, and 0.06 for speech. `token_entropy` is the mean, over the text tokens, without time
                or other control tokens, of all pieces, of each token's entropy in nats. Neither is given
                per word, nor on any segment of a transcript with several, nor by other backends: it is
                missing, not guessed. Empty text has no segment, so no `no_speech_prob`.

        `senselab.describe("audio.speech_to_text")` has every setting, with its default and range.

        Run `audio.SpeechToText` on the inputs: exactly `audio.SpeechToText(model, **params)(...)`.
        """
        return _audio_SpeechToText(
            model,
            language=language,
            timestamps=timestamps,
            backend_params=backend_params,
        )(audio)

    class Align(ConfiguredTask):
        """Place the words of a `Transcript` on its audio: each segment divides into words with spans on the
        model's grid.

        The configured, immutable task audio.align v1 (transform): audio, transcript -> transcript.
        `help(senselab.audio.align)` says what it takes and gives and where it fails.
        """

        name = "audio.align"

        class _Models(Models):
            Qwen3ForcedAligner: str
            MMS: str
            PaskettiPhonetic: str

        models = _Models("audio.align")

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

    @with_models(Align.models)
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
        """Place the words of a `Transcript` on its audio: each segment divides into words with spans on the
        model's grid.

        Limits:
            - Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and
              `signal.resample`.
            - The transcript must match what was said; words that were not spoken are placed anyway.
            - Each segment is placed within its own span, so a wrong segment span gives wrong word times.
            - With no `language` the transcript's is used, and English, which the run says, when it names
              none. A transcript with words whose language is `und` is refused until `language` is given,
              and one with words in a language the backend does not take always is.
            - A transcript without words (no segment or, for `qwen-aligner` and `mms`, only segments without
              a word) gives an empty transcript, whatever its language, and a note that says so.
            - `qwen-aligner` can give words times that are out of order. Those are changed to fit the words
              around them and can be wrong: in meetings at a table microphone 4 % of the words had such a
              time, and 15 % of these were wholly outside it by more than 0.3 seconds. A note of the run,
              `changed_times`, counts them and says where they are. Another 14 % of the words were left with
              no length and so have no time (0.2 % in read English).
            - `qwen-aligner` gave no time to 34 % of the words of those meetings, and to 2 % of read
              English: those of no length, some words beside them, and those across the edge of their
              segment.
            - `pasketti-phonetic` listens inside segments: with no segment at all it hears nothing, even
              when there is speech.
            - Words of `mms` start late and end early. In read English the start is 60 ms late at the median
              and more than 180 ms in 1 % of words; the end is 40 ms early, and more than 210 ms in 1 %.
              Before a pause of half a second or more the end is 90 ms early at the median, more than 180 ms
              in 5 % and 220 ms in 1 %. Leave padding when you cut words out; for redaction, see the limits
              of `audio.redact`.
            - In meetings, 18 % of the words of `mms` end more than 0.2 seconds from the reference with a
              headset and 19 % with a table microphone; in version 5 it was 5 and 11 %. The reference partly
              explains this: it has no gap between words shorter than 0.4 seconds.
            - Pauses from `mms` are 0.18 seconds too long at the median in read English, 1.0 to 1.3 times
              their length for pauses of half a second or more. Shorter gaps can thus count as pauses: at
              0.2 seconds, the default of `pause_s` in `text.turns` and `silent_pause_s` in
              `text.disfluencies`, twice as many as there are. Raise these limits, or measure pauses from
              the sound.
            - A word that is not in the sound gets a time all the same. A `confidence` near 0 marks words
              that may not have been said or are in the wrong place; no limit is set, as none was found that
              holds for all recordings.
            - With several people speaking at once into a distant microphone, about one word in six of `mms`
              starts more than 0.2 seconds off. Speech that the transcript leaves out also moves the words
              around it.
            - In very quiet recordings the word times of `mms` still depend a little on the level.
            - `pasketti-phonetic` returns the phones it hears, not the given text: a search for names does
              not find them there, so `speech_pii` refuses it.
            - The result's record, under `senselab:validation`, counts: `changed_times`, words with a time
              that is not the model's own.

        Args:
            audio: The recording in which the words are spoken, one channel.
            transcript: The words to place, on the clock of the audio. Times of its segments, when it has
                them, say where to look.

        Outputs:
            transcript: The same words, each placed where it is spoken in the audio.

        `senselab.describe("audio.align")` has every setting, with its default and range.

        Run `audio.Align` on the inputs: exactly `audio.Align(model, **params)(...)`.
        """
        return _audio_Align(
            model,
            language=language,
            backend_params=backend_params,
        )(audio, transcript)

    class Diarize(ConfiguredTask):
        """Find who speaks when in mono speech: speaker turns as `Intervals`, labeled by speaker, ordered by
        start.

        The configured, immutable task audio.diarize v2 (transform): audio -> turns.
        `help(senselab.audio.diarize)` says what it takes and gives and where it fails.
        """

        name = "audio.diarize"

        class _Models(Models):
            PyannoteCommunity1: str
            SortformerV1: str
            StreamingSortformerV2: str

        models = _Models("audio.diarize")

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

    @with_models(Diarize.models)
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
        """Find who speaks when in mono speech: speaker turns as `Intervals`, labeled by speaker, ordered by
        start.

        Limits:
            - Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and
              `signal.resample`.
            - Short turns, back-channels (mm-hm) and overlapping speech are often missed or merged.
            - Similar voices can be merged into one speaker; one voice can be split in noisy or long
              recordings.
            - The default is chosen because most people can use it, not as the most accurate. It tells at
              most four speakers apart. With more, some are given the label of another, and a result with
              four speakers carries the count `at_speaker_limit`. It does not run on an Apple GPU, and uses
              the CPU there.
            - Sortformer takes no number of speakers. With pyannote, giving the number, when you know it,
              usually helps: `num_speakers`, `min_speakers`, and `max_speakers`.
            - pyannote gives one speaker per instant by default, so overlapping speech has one of its
              speakers; `backend_params={"pyannote": {"exclusive": False}}` keeps overlaps. Sortformer gives
              overlapping turns without a setting.
            - pyannote gives a voice that never speaks alone for 2 of 10 seconds to the most similar
              speaker. The result's record, under `senselab:validation`, has two counts over all windows of
              10 seconds: `window_voices`, and those too short to help find the speakers
              (`window_voices_not_grouped`). They count voices per window, not people: one person is counted
              again in each window, and windows overlap.
            - The streaming model of Sortformer reads a long recording in chunks of about 27 seconds and
              remembers the voices between them, so it takes longer recordings than version 1, which reads a
              recording whole and runs out of memory on long ones.
            - On a CPU (8 cores of a Xeon Platinum 8462Y+), the streaming model took 94 seconds per hour of
              sound, after loading, and 1.9 GiB of memory on one recording of 3 minutes, and gave the turns
              it gave on a GPU.
            - How many speakers there are depends on settings of the backends, such as `speaker_penalty` of
              pyannote and `onset` of Sortformer. Their effect on children, disordered voices, recordings at
              home, and languages other than English was not measured.
            - The result's record, under `senselab:validation`, counts: `window_voices`, pyannote's voices
              over all windows of 10 seconds: not people; `window_voices_not_grouped`, those of
              `window_voices` too short to help find the speakers; `at_speaker_limit`, 1 when Sortformer
              found four speakers, the most it can, so there may be more; `streaming_settings_not_used`,
              streaming settings changed for Sortformer version 1, which uses none of them;
              `update_period_not_used`, 1 when `spkcache_update_period` was past the values that differ in
              effect, and acted as the nearer end of them.

        Args:
            audio: The speech of one or more people, one channel.

        Outputs:
            turns: Who speaks when: one interval per speaker turn, labeled by an anonymous speaker label.
                Labels are consistent within a recording, not across recordings.

        `senselab.describe("audio.diarize")` has every setting, with its default and range.

        Run `audio.Diarize` on the inputs: exactly `audio.Diarize(model, **params)(...)`.
        """
        return _audio_Diarize(
            model,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            backend_params=backend_params,
        )(audio)

    class Embeddings(ConfiguredTask):
        """Embed mono speech in the space of the model that produced it.

        The configured, immutable task audio.embeddings v2 (transform): audio -> embedding, layer_embeddings.
        `help(senselab.audio.embeddings)` says what it takes and gives and where it fails.
        """

        name = "audio.embeddings"

        class _Models(Models):
            ECAPA: str
            Wav2Vec2Base: str
            WhisperLargeV3: str

        models = _Models("audio.embeddings")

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

    @with_models(Embeddings.models)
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
        """Embed mono speech in the space of the model that produced it.

        Limits:
            - Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and
              `signal.resample`.
            - A vector describes the model's view of the recording, not a named acoustic property.
            - Vectors from different models, or different layers, cannot be compared.
            - Short recordings (under a few seconds) give unstable speaker vectors.
            - The default model reads the recording in one pass, so a long one needs much GPU memory: a
              minute fits, and an hour ran out of memory on an NVIDIA H100. Lengths between were not
              measured. Cut a long recording first; one vector of an hour also mixes everyone who speaks in
              it.
            - The default model's vectors are made to tell people apart, so they are identifying data.
              Whether another model's vectors identify a person is not known: treat them the same way.
            - The result's record, under `senselab:validation`, counts: `shorter_than_training`, 1 for audio
              shorter than the pieces the model was trained on.

        Args:
            audio: The speech to embed, one channel, best of one speaker.

        Outputs:
            embedding: A vector that places the recording in the model's space: recordings that sound alike
                are close.
            layer_embeddings: The model's hidden layers, frame by frame, for analyses that need more than
                one vector.

        `senselab.describe("audio.embeddings")` has every setting, with its default and range.

        Run `audio.Embeddings` on the inputs: exactly `audio.Embeddings(model, **params)(...)`.
        """
        return _audio_Embeddings(
            model,
            layers=layers,
            pool=pool,
            backend_params=backend_params,
        )(audio)

    class Classify(ConfiguredTask):
        """Score mono speech against a model's labels: one `Intervals` row per window, a column per label.

        The configured, immutable task audio.classify v1 (transform): audio -> scores.
        `help(senselab.audio.classify)` says what it takes and gives and where it fails.
        """

        name = "audio.classify"

        class _Models(Models):
            AST: str
            Wav2Vec2Emotion: str
            YAMNet: str

        models = _Models("audio.classify")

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

    @with_models(Classify.models)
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
        """Score mono speech against a model's labels: one `Intervals` row per window, a column per label.

        Limits:
            - Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and
              `signal.resample`.
            - The emotion model is trained on acted English speech in a few categories; its scores are not
              validated as measures of a person's mood or of any clinical state.
            - Scores are model outputs, not calibrated probabilities across models.
            - The AudioSet model takes at most about 10 s per window.

        Args:
            audio: The recording to score, one channel.

        Outputs:
            scores: A score per label of the model, window by window: sound events for AudioSet models,
                emotion categories for the emotion model. With the default `transformers` activation
                (softmax) the scores of a window are shares that sum to 1 across labels, so a small score
                can still rank high; `function_to_apply` selects `sigmoid` (each label from 0 to 1 on its
                own) or `none` (raw logits).

        `senselab.describe("audio.classify")` has every setting, with its default and range.

        Run `audio.Classify` on the inputs: exactly `audio.Classify(model, **params)(...)`.
        """
        return _audio_Classify(
            model,
            win_length_s=win_length_s,
            hop_length_s=hop_length_s,
            backend_params=backend_params,
        )(audio)

    class SpeakerEnrollment(ConfiguredTask):
        """Pool the embeddings of one speaker's recordings into one enrollment `Embedding` in their space.

        The configured, immutable task audio.speaker_enrollment v1 (transform): embeddings -> embedding.
        `help(senselab.audio.speaker_enrollment)` says what it takes and gives and where it fails.
        """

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
        """Pool the embeddings of one speaker's recordings into one enrollment `Embedding` in their space.

        Limits:
            - Needs at least two recordings of the speaker.
            - Recordings of another speaker pull the reference towards them; `reject_contamination` keeps
              the largest group.
            - A vector made from a speaker model's embeddings can identify the person, so treat it as
              identifying data.

        Args:
            embeddings: Embeddings of recordings of one speaker, all of one model.

        Outputs:
            embedding: One reference vector for a speaker, pooled from their recordings.

        `senselab.describe("audio.speaker_enrollment")` has every setting, with its default and range.

        Run `audio.SpeakerEnrollment` on the inputs: exactly `audio.SpeakerEnrollment(model, **params)(...)`.
        """
        return _audio_SpeakerEnrollment(
            model,
            aggregate=aggregate,
            trim_fraction=trim_fraction,
            reject_contamination=reject_contamination,
            backend_params=backend_params,
        )(embeddings)

    class SpeakerSimilarity(ConfiguredTask):
        """Score how alike two embeddings of one space are: an `Annotation` labeled `cosine`, scored by their
        cosine.

        The configured, immutable task audio.speaker_similarity v1 (transform): left, right -> similarity.
        `help(senselab.audio.speaker_similarity)` says what it takes and gives and where it fails.
        """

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
        """Score how alike two embeddings of one space are: an `Annotation` labeled `cosine`, scored by their
        cosine.

        Limits:
            - The score is not a decision; what counts as the same speaker depends on the model and the
              data.
            - A score identifies nobody by itself, but a table of scores can still link the recordings of
              one person.
            - This is senselab 1.x's cosine similarity, for two vectors of one space: `metrics.cca` and
              `metrics.cka` compare whole sets instead, and no second cosine task is needed.

        Args:
            left: The embedding of one voice.
            right: The embedding of the voice to compare it with, of the same model.

        Outputs:
            similarity: How alike two voice embeddings are.

        `senselab.describe("audio.speaker_similarity")` has every setting, with its default and range.

        Run `audio.SpeakerSimilarity` on the inputs: exactly `audio.SpeakerSimilarity(model, **params)(...)`.
        """
        return _audio_SpeakerSimilarity(
            model,
            backend_params=backend_params,
        )(left, right)

    class EmbeddingMean(ConfiguredTask):
        """Average embeddings of one space, as given and not normalized: the `mean`, at least two of them.

        The configured, immutable task audio.embedding_mean v1 (transform): embeddings -> mean.
        `help(senselab.audio.embedding_mean)` says what it takes and gives and where it fails.
        """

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
        """Average embeddings of one space, as given and not normalized: the `mean`, at least two of them.

        Limits:
            - Needs at least two embeddings from one model.
            - A vector made from a speaker model's embeddings can identify the person, so treat it as
              identifying data.

        Args:
            embeddings: The embeddings to average, at least two, all of one model.

        Outputs:
            mean: The mean of a set of embeddings.

        `senselab.describe("audio.embedding_mean")` has every setting, with its default and range.

        Run `audio.EmbeddingMean` on the inputs: exactly `audio.EmbeddingMean(model, **params)(...)`.
        """
        return _audio_EmbeddingMean(
            model,
            backend_params=backend_params,
        )(embeddings)

    class EmbeddingCentre(ConfiguredTask):
        """Subtract a `centre` of an embedding's space from it: the `centred` embedding, in a space of its own.

        The configured, immutable task audio.embedding_centre v1 (transform): embedding, centre -> centred.
        `help(senselab.audio.embedding_centre)` says what it takes and gives and where it fails.
        """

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
        """Subtract a `centre` of an embedding's space from it: the `centred` embedding, in a space of its own.

        Limits:
            - The center must come from the same model as the embedding.
            - A centered vector can be compared only with vectors centered on the same center, not with
              vectors that were not centered.
            - A vector made from a speaker model's embeddings can identify the person, so treat it as
              identifying data.

        Args:
            embedding: The embedding to center.
            centre: The embedding to subtract, of the same model, such as the mean of many speakers.

        Outputs:
            centred: The embedding with the center subtracted.

        `senselab.describe("audio.embedding_centre")` has every setting, with its default and range.

        Run `audio.EmbeddingCentre` on the inputs: exactly `audio.EmbeddingCentre(model, **params)(...)`.
        """
        return _audio_EmbeddingCentre(
            model,
            backend_params=backend_params,
        )(embedding, centre)

    class Enhance(ConfiguredTask):
        """Suppress the noise in mono speech: the `enhanced` `Audio` has the input's rate, length and clock.

        The configured, immutable task audio.enhance v2 (transform): audio -> enhanced, residual.
        `help(senselab.audio.enhance)` says what it takes and gives and where it fails.
        """

        name = "audio.enhance"

        class _Models(Models):
            SepFormer: str
            FRCRN: str

        models = _Models("audio.enhance")

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            with_residual: bool = False,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "with_residual": with_residual,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            with_residual: bool = UNSET,
        ) -> "audio.Enhance":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "with_residual": with_residual,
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

    @with_models(Enhance.models)
    @staticmethod
    @checked("audio.enhance")
    def enhance(
        audio: Audio | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        with_residual: bool = False,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Suppress the noise in mono speech: the `enhanced` `Audio` has the input's rate, length and clock.

        Limits:
            - Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and
              `signal.resample`.
            - Enhancement changes the voice signal itself; do not measure voice quality (jitter, shimmer,
              HNR) on enhanced audio.
            - It can remove quiet speech or a second talker along with the noise.
            - `clearvoice` is not evaluated in senselab.
            - `clearvoice` takes up to two minutes in one pass, and a longer recording in windows of one
              second. A recording of only zeros fails.

        Args:
            audio: The noisy speech, one channel.

        Outputs:
            enhanced: The recording with background noise suppressed.
            residual: What enhancement removed: the input minus `enhanced`, sample by sample. `Absent`
                (`not-requested`) unless `with_residual` is true.

        `senselab.describe("audio.enhance")` has every setting, with its default and range.

        Run `audio.Enhance` on the inputs: exactly `audio.Enhance(model, **params)(...)`.
        """
        return _audio_Enhance(
            model,
            with_residual=with_residual,
            backend_params=backend_params,
        )(audio)

    class Separate(ConfiguredTask):
        """Give each voice of overlapping speech its own channel: one `Audio`, two channels, on the input's
        clock.

        The configured, immutable task audio.separate v1 (transform): audio -> separated.
        `help(senselab.audio.separate)` says what it takes and gives and where it fails.
        """

        name = "audio.separate"

        class _Models(Models):
            MossFormer2: str

        models = _Models("audio.separate")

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
        ) -> "audio.Separate":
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

    @with_models(Separate.models)
    @staticmethod
    @checked("audio.separate")
    def separate(
        audio: Audio | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Give each voice of overlapping speech its own channel: one `Audio`, two channels, on the input's
        clock.

        Limits:
            - Not evaluated in senselab.
            - Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and
              `signal.resample`.
            - The order of the voices has no meaning. A recording over two seconds is decoded in two-second
              windows, one and a half seconds apart, and no step matches the voices of one window to those
              of the next, so they can swap between the channels in a long recording.
            - The model was trained on two voices, so a recording with one voice or with three still gives
              two channels.
            - Each channel is scaled to the RMS level of the input, so the levels do not say how loud each
              voice was. A recording of only zeros fails.

        Args:
            audio: The overlapping speech, one channel.

        Outputs:
            separated: The two voices the model separated, as two channels of one recording. The channel
                order means nothing, and the voices can swap between the channels in a long recording.

        `senselab.describe("audio.separate")` has every setting, with its default and range.

        Run `audio.Separate` on the inputs: exactly `audio.Separate(model, **params)(...)`.
        """
        return _audio_Separate(
            model,
            backend_params=backend_params,
        )(audio)

    class SceneQuality(ConfiguredTask):
        """Estimate the speech activity, signal-to-noise ratio and room clarity of mono audio, frame by frame.

        The configured, immutable task audio.scene_quality v1 (transform): audio -> frames.
        `help(senselab.audio.scene_quality)` says what it takes and gives and where it fails.
        """

        name = "audio.scene_quality"

        class _Models(Models):
            Brouhaha: str

        models = _Models("audio.scene_quality")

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

    @with_models(SceneQuality.models)
    @staticmethod
    @checked("audio.scene_quality")
    def scene_quality(
        audio: Audio | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Estimate the speech activity, signal-to-noise ratio and room clarity of mono audio, frame by frame.

        Limits:
            - Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and
              `signal.resample`.
            - Estimates from a model trained on simulated rooms and noise, not measurements with a
              calibrated microphone.
            - SNR and C50 are least reliable where no speech is present.

        Args:
            audio: The recording to judge, one channel.

        Outputs:
            frames: Frame by frame: the probability that speech is present, the signal-to-noise ratio and
                the room's clarity (C50, how much reverberation blurs speech).

        `senselab.describe("audio.scene_quality")` has every setting, with its default and range.

        Run `audio.SceneQuality` on the inputs: exactly `audio.SceneQuality(model, **params)(...)`.
        """
        return _audio_SceneQuality(
            model,
            backend_params=backend_params,
        )(audio)

    class SpeechProbability(ConfiguredTask):
        """The probability of speech in each chunk of mono 16 kHz audio, as a regularly sampled track.

        The configured, immutable task audio.speech_probability v1 (transform): audio -> probability.
        `help(senselab.audio.speech_probability)` says what it takes and gives and where it fails.
        """

        name = "audio.speech_probability"

        class _Models(Models):
            SileroVAD: str

        models = _Models("audio.speech_probability")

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
        ) -> "audio.SpeechProbability":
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

    @with_models(SpeechProbability.models)
    @staticmethod
    @checked("audio.speech_probability")
    def speech_probability(
        audio: Audio | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """The probability of speech in each chunk of mono 16 kHz audio, as a regularly sampled track.

        Limits:
            - Not evaluated by senselab.
            - It does not say who speaks, and gives no spans: `signal.activity` makes them from the track.
            - A span made from the track can end up to 32 ms after the recording does, as the last chunk is
              filled with zeros.
            - A recording shorter than 32 ms gives no track.
            - Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and
              `signal.resample`.

        Args:
            audio: The recording to listen to, one channel at 16 kHz.

        Outputs:
            probability: For each 32 ms chunk of the recording, the model's probability that it holds
                speech.

        `senselab.describe("audio.speech_probability")` has every setting, with its default and range.

        Run `audio.SpeechProbability` on the inputs: exactly `audio.SpeechProbability(model, **params)(...)`.
        """
        return _audio_SpeechProbability(
            model,
            backend_params=backend_params,
        )(audio)

    class SpeakerRoles(ConfiguredTask):
        """Find when a child and when an adult is heard in mono speech: a voice type for each span, and never
        who it is.

        The configured, immutable task audio.speaker_roles v1 (transform): audio -> spans, roles.
        `help(senselab.audio.speaker_roles)` says what it takes and gives and where it fails.
        """

        name = "audio.speaker_roles"

        class _Models(Models):
            WhisperChildAdult: str
            VTC2: str

        models = _Models("audio.speaker_roles")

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
        ) -> "audio.SpeakerRoles":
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

    @with_models(SpeakerRoles.models)
    @staticmethod
    @checked("audio.speaker_roles")
    def speaker_roles(
        audio: Audio | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Find when a child and when an adult is heard in mono speech: a voice type for each span, and never
        who it is.

        Limits:
            - Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and
              `signal.resample`.
            - `child` and `adult` are types of voice, never speakers. Do not use them as names of people, to
              compare people between recordings, or to count them: `audio.diarize` tells the speakers of a
              recording apart.
            - Older children are heard as adults. In conversations put together from read English of 122
              children and 128 adults, native speakers of Mandarin, `whisper-child-adult` found the child in
              74 % of the time a child of 5 to 6 years spoke alone, in 41 % at 7 to 9, 23 % at 10 to 12, and
              5 % at 13 to 17. `vtc` found 55, 23, 8, and 1 %. Most of the rest was given as an adult.
            - In those recordings the adult was found in 91 to 98 % of the time an adult spoke alone. An
              adult was also heard as a child, in conversations of two adults for 12 % of the time with
              `whisper-child-adult` and 1 % with `vtc`. In audiobooks read by 40 adults it was under 0.1 %
              with both.
            - Short pauses are partly filled: in those of 0.2 to 1.5 seconds someone was heard for about 25
              % of the time with `whisper-child-adult` and 44 % with `vtc`. When a child and an adult spoke
              at once, `whisper-child-adult` gave both for 59 to 73 % of the time. `vtc` did for 43 % with
              the youngest children and 6 % with the oldest.
            - `whisper-child-adult` was trained on conversations that its authors put together from
              AudioSet, short pieces of YouTube videos labeled as the speech of a man, a woman, or a child.
              The children in them are mostly young, and its authors presume that this is why it finds older
              children less well. It saw no real conversation of a child and an adult in training.
            - Not tried here: natural conversations of children and adults, children under 5, children who
              speak their first language, a far microphone, and rooms with noise. The authors of
              `whisper-child-adult` report results in English only, worse from 8 years on, and false finds
              in noise. Those of `vtc` made it for children up to about 5 years in many languages, and `OCH`
              is its weakest label.
            - `vtc` gives digital silence, samples of exactly 0 as in a muted part, as a woman (`FEM`) when
              it lasts longer than about 10 seconds. The run warns of it and says in which recording and
              when: leave those times out.
            - The result's record, under `senselab:validation`, counts: `voice_without_sound`, stretches
              where a voice was heard and all samples are 0.

        Args:
            audio: A recording in which children and adults may be heard, one channel.

        Outputs:
            spans: When each voice type of the model is heard, in the model's own labels: `child`, `adult`
                and `both` with `whisper-child-adult`; `KCHI` (the child who wears the recorder), `OCH`
                (another child), `MAL` (a man) and `FEM` (a woman) with `vtc`. A voice type is no person:
                two women are both `FEM`.
            roles: The same speech as `child` and `adult`: `both` is one of each, `KCHI` and `OCH` are
                `child`, and `MAL` and `FEM` are `adult`. Rows of the two overlap where both are heard.

        `senselab.describe("audio.speaker_roles")` has every setting, with its default and range.

        Run `audio.SpeakerRoles` on the inputs: exactly `audio.SpeakerRoles(model, **params)(...)`.
        """
        return _audio_SpeakerRoles(
            model,
            backend_params=backend_params,
        )(audio)

    class VoiceFeatures(ConfiguredTask):
        """Voice features of mono speech: `features` is one `Intervals` row, the recording, with a named column
        of each.

        The configured, immutable task audio.voice_features v2 (transform): audio -> features, tracks, nuclei, period_marks.
        `help(senselab.audio.voice_features)` says what it takes and gives and where it fails.
        """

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
        """Voice features of mono speech: `features` is one `Intervals` row, the recording, with a named column
        of each.

        Limits:
            - Jitter, shimmer and HNR assume a sustained, periodic voice; in connected speech, and in rough
              or breathy disordered voice, they are less reliable and should be read with the recording.
            - Praat leaves the most irregular periods out of jitter and shimmer, so a very rough voice can
              get a lower value than a less rough one. `jitter_periods_left_out` and
              `shimmer_periods_left_out` are the shares that `local_jitter` and `local_shimmer` leave out of
              the pairs of neighboring periods (a pause counts as one long period). The measures over
              several periods, such as `ppq5_jitter`, leave out more.
            - `time_without_periods` is the share of the recording where Praat found no periods: voiceless
              sounds, pauses, and breaks of the voice alike. Read it with the shares above, which can fall
              in the roughest voice as fewer periods are found.
            - HNR leaves out the frames that are quiet beside the loudest part of the recording, and more of
              them when the voice is breathy, which makes the HNR look better. `hnr_frames_left_out` is
              their share.
            - `opensmile` leaves out frames by rules of its own and does not say how many.
            - A higher `mean_cpp` means a stronger cepstral peak over the trend line in each frame, read as
              a more periodic voice. CPP depends on the `cpp_*` settings, so values from two settings must
              not be compared.
            - Noise raises the speech rate: one read passage gave 3.8 syllables a second, and 4.8 with noise
              added.
            - The speech-rate features are an estimate from the sound alone, with no transcript: `nuclei`
              are intensity peaks Praat counts as syllables. `mean_pause_dur` is missing for a recording
              without a pause; 1.x gave 0. For a rate from words, use `audio.speech_to_text` for the word
              times and count the words over the time they span.
            - Measure on the raw recording, not on enhanced audio, and at a consistent microphone distance.
            - `praat` takes mono 16 kHz audio and `opensmile` mono audio; convert other recordings first
              with `signal.channels` and `signal.resample`.

        Args:
            audio: The speech to measure, one channel, best of one speaker.

        Outputs:
            features: Acoustic voice measures over the whole recording: pitch (f0), intensity, jitter,
                shimmer, harmonics-to-noise ratio, formants, spectral shape, cepstral peak prominence (CPP),
                and speech rate; with openSMILE, the 88 eGeMAPS measures, including voiced and unvoiced
                segment rates and lengths.
            tracks: Frame by frame, only pitch (f0), its strength, HNR and formant frequencies and
                bandwidths; the other measures have no track.
            nuclei: The times of the syllable nuclei the speech-rate features count, with their intensity in
                dB.
            period_marks: The opening pulse of each glottal period, with its duration in s.

        `senselab.describe("audio.voice_features")` has every setting, with its default and range.

        Run `audio.VoiceFeatures` on the inputs: exactly `audio.VoiceFeatures(model, **params)(...)`.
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

    class VocalAffect(ConfiguredTask):
        """Score how a voice sounds in mono speech: `valence`, `arousal`, and `dominance`, one row per window.

        The configured, immutable task audio.vocal_affect v1 (transform): audio, spans -> affect.
        `help(senselab.audio.vocal_affect)` says what it takes and gives and where it fails.
        """

        name = "audio.vocal_affect"

        class _Models(Models):
            OdysseyWavLM: str

        models = _Models("audio.vocal_affect")

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            win_length_s: float | None = None,
            hop_length_s: float | None = None,
            min_length_s: float = 1.0,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "win_length_s": win_length_s,
                    "hop_length_s": hop_length_s,
                    "min_length_s": min_length_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            win_length_s: float | None = UNSET,
            hop_length_s: float | None = UNSET,
            min_length_s: float = UNSET,
        ) -> "audio.VocalAffect":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "win_length_s": win_length_s,
                    "hop_length_s": hop_length_s,
                    "min_length_s": min_length_s,
                },
            )

        def call(
            self,
            audio: Audio | str | PathLike[str],
            spans: Intervals | str | PathLike[str] | None = None,
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "audio": audio,
                    "spans": spans,
                },
            )

        def __call__(
            self,
            audio: Audio | str | PathLike[str],
            spans: Intervals | str | PathLike[str] | None = None,
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "audio": audio,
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

    @with_models(VocalAffect.models)
    @staticmethod
    @checked("audio.vocal_affect")
    def vocal_affect(
        audio: Audio | str | PathLike[str],
        spans: Intervals | str | PathLike[str] | None = None,
        *,
        model: ModelRef | str | None = None,
        win_length_s: float | None = None,
        hop_length_s: float | None = None,
        min_length_s: float = 1.0,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Score how a voice sounds in mono speech: `valence`, `arousal`, and `dominance`, one row per window.

        Limits:
            - Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and
              `signal.resample`.
            - The numbers are not measures of what a person feels, of mood, or of any clinical state. Not
              evaluated by senselab.
            - On natural podcast speech (MSP-Podcast, test set 3 of the Odyssey 2024 challenge), the authors
              give a concordance correlation (CCC) with the raters' average of 0.577 for `valence`, 0.577
              for `arousal`, and 0.405 for `dominance` (multi-task model;
              https://github.com/MSP-UTD/MSP-Podcast_Challenge/blob/main/Baseline_Model.pdf). The column
              labels of the model's card give `arousal` and `dominance` the other way round. Raters agreed
              only moderately: Krippendorff's alpha, a different measure, was 0.59, 0.61, and 0.58 on test
              set 3 of MSP-Podcast 2.0 (https://arxiv.org/abs/2509.09791).
            - English only, and trained on podcasts. Tried on no children.
            - The default model is refused until you allow it: its card gives MIT, but it was trained on
              MSP-Podcast, whose academic agreement allows non-commercial research only. To allow it:
              `allowed = {"3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes"}`, then
              `sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept=allowed)))`.
            - Do not read low values in speech affected by a speech or voice disorder as feelings. A sibling
              of this model, which names emotions, called 69 to 82 % of the less intelligible read speech of
              people with Parkinson's disease, cerebral palsy, ALS, or similar conditions "sad", and 49 to
              74 % of the more intelligible, against 4 % of the read speech of others
              (https://arxiv.org/abs/2504.16283). That study did not test this model in the same way.
            - The model was trained on turns of about 3 to 11 seconds. On 614 utterances of read English of
              10 seconds or more (LibriSpeech), the values of a piece of 1 second were off from those of the
              utterance's first 12 seconds by 0.06 to 0.07 in the mean, and of a piece of 2.75 seconds by
              0.03 to 0.05; two utterances differ by about 0.1. With `min_length_s` 1, turns under 1 second
              get no values.
            - It does not look for a voice: noise or music gets numbers too.

        Args:
            audio: The recording to score, one channel, at 16 kHz.
            spans: May be left out. Without it, the whole recording. With it, where to look: any intervals
                on the recording's clock, such as the turns of `audio.diarize`.

        Outputs:
            affect: How the voice sounds, window by window: `valence` (0 very negative, 1 very positive),
                `arousal` (0 very calm, 1 very active), and `dominance` (0 very weak, 1 very strong), as the
                model learned them from raters' averages. `valence` and `arousal` are named as in
                `video.facial_affect`, where they run from -1 to 1. A window shorter than `min_length_s` (1
                second unless set), or whose samples are all equal, is NaN.

        `senselab.describe("audio.vocal_affect")` has every setting, with its default and range.

        Run `audio.VocalAffect` on the inputs: exactly `audio.VocalAffect(model, **params)(...)`.
        """
        return _audio_VocalAffect(
            model,
            win_length_s=win_length_s,
            hop_length_s=hop_length_s,
            min_length_s=min_length_s,
            backend_params=backend_params,
        )(audio, spans)

    class Describe(ConfiguredTask):
        """Describe a recording in words: answer `prompt` about it, as a text in `description`.

        The configured, immutable task audio.describe v1 (transform): audio -> description.
        `help(senselab.audio.describe)` says what it takes and gives and where it fails.
        """

        name = "audio.describe"

        class _Models(Models):
            AudioFlamingo3: str
            Qwen3Omni: str

        models = _Models("audio.describe")

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            prompt: str = UNSET,
            max_new_tokens: int = UNSET,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "prompt": prompt,
                    "max_new_tokens": max_new_tokens,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            prompt: str = UNSET,
            max_new_tokens: int = UNSET,
        ) -> "audio.Describe":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "prompt": prompt,
                    "max_new_tokens": max_new_tokens,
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

    @with_models(Describe.models)
    @staticmethod
    @checked("audio.describe")
    def describe(
        audio: Audio | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        prompt: str = UNSET,
        max_new_tokens: int = UNSET,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Describe a recording in words: answer `prompt` about it, as a text in `description`.

        Limits:
            - The description is written by a language model and may be wrong or invented. It is not a
              transcript, and not a clinical statement.
            - Its accuracy is not evaluated.
            - Silence is not refused, and the model may describe sounds that are not there.
            - Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and
              `signal.resample`.
            - A recording longer than 600 s is refused, never read in part; cut it first, for example with
              `signal.windows`.
            - A reply cut off at `max_new_tokens` is absent, never a short answer; `results.reply_notes`
              counts them.
            - The default model needs an NVIDIA GPU with about 80 GB of memory.
            - Audio Flamingo 3 is for non-commercial research only and is refused until you allow it:
              `allowed = {"nvidia/audio-flamingo-3-hf"}`, then
              `sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept=allowed)))`. Its authors say that
              parts of its training data were made under the Qwen Research License and OpenAI's terms of
              use.
            - On cuda, `audio-flamingo-3` and `vllm` may not be reproducible: another run may answer the
              same input differently, by how much is not known.
            - `results.reply_notes` counts what was left out of the model's replies, or changed in them:
              `cut_off`, replies that ended at `max_new_tokens`.

        Args:
            audio: The recording to describe, one channel, at 16 kHz, at most 600 s.

        Outputs:
            description: The text a language model writes in answer to `prompt` about the recording.

        `senselab.describe("audio.describe")` has every setting, with its default and range.

        Run `audio.Describe` on the inputs: exactly `audio.Describe(model, **params)(...)`.
        """
        return _audio_Describe(
            model,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            backend_params=backend_params,
        )(audio)

    class WordConsensus(ConfiguredTask):
        """Make one transcript of several recognizers' `transcripts` of one recording, and say how far they
        agree.

        The configured, immutable task audio.word_consensus v1 (transform): transcripts -> transcript, agreement.
        `help(senselab.audio.word_consensus)` says what it takes and gives and where it fails.
        """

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
        """Make one transcript of several recognizers' `transcripts` of one recording, and say how far they
        agree.

        Limits:
            - Agreement is not accuracy: recognizers trained on similar data make the same mistakes.
            - A word that one recognizer made up is in `transcript` too, with a low `agreement`; no word is
              left out for you, but one that is only a symbol, such as `&` or `♪`, leaves no reading.
            - All transcripts must be of one recording, as made by `audio.speech_to_text` from the same
              file. Recognizers that tidy speech lower the agreement on fillers and repetitions that were
              said.
            - Where people speak at once and the recognizers write one after the other, the times run
              against the order of the words. They are then put in order, which can move a word by many
              seconds though all agree on it: `moved_s` says how far. The recognizers' own times are in
              `span`.
            - What a recognizer writes in brackets, such as `[laughter]` or `<unk>`, is a word like any
              other, since a name can stand there too.
            - A number written `20` and `twenty`, or two spellings of a word, are different words.
            - In scripts written without spaces each letter is a word, with the time of the recognizer's
              word it is part of. So are the parts of a compound such as `ice-cream`. A compound in one
              word, such as `cowshed`, does not agree with `cow shed`: one of these two words then stands
              alone, with a low `agreement`.
            - An hour of speech from three recognizers, 10,000 words each, takes about 25 seconds; time
              grows with the square of the length. Cut longer recordings into parts first.

        Args:
            transcripts: The transcripts of one recording by several recognizers.

        Outputs:
            transcript: One transcript of the recording, with every word that any recognizer read. Where
                they read different words at one place it has the one that most read, and of equally many
                that of the transcript you list first.
            agreement: Per word of `transcript`: the share of the recognizers that read it (`agreement`),
                how many read any word at that place (`read_by`) and how many of them timed it (`timed_by`),
                and how far their starts and ends lie apart, and how far the word was moved from their
                median to keep the words in order (`moved_s`). Then per word and recognizer what it read
                there: `text`, `span`, `confidence`, and whether it is the word of `transcript` (`agrees`).

        `senselab.describe("audio.word_consensus")` has every setting, with its default and range.

        Run `audio.WordConsensus` on the inputs: exactly `audio.WordConsensus(model, **params)(...)`.
        """
        return _audio_WordConsensus(
            model,
            point_width_s=point_width_s,
            backend_params=backend_params,
        )(transcripts)

    class Redact(ConfiguredTask):
        """Mask the audio where the words that `spans` touch are spoken, and return where.

        The configured, immutable task audio.redact v3 (transform): audio, spans, transcript -> audio, masked.
        `help(senselab.audio.redact)` says what it takes and gives and where it fails.
        """

        name = "audio.redact"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            pad_s: float,
            fill: Literal["silence", "bleep"],
            bleep_hz: float | None = None,
            expand_to_neighbors: bool = False,
            mask_doubtful_times: bool = False,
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
                    "mask_doubtful_times": mask_doubtful_times,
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
            mask_doubtful_times: bool = UNSET,
        ) -> "audio.Redact":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "pad_s": pad_s,
                    "fill": fill,
                    "bleep_hz": bleep_hz,
                    "expand_to_neighbors": expand_to_neighbors,
                    "mask_doubtful_times": mask_doubtful_times,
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
        mask_doubtful_times: bool = False,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Mask the audio where the words that `spans` touch are spoken, and return where.

        Limits:
            - It removes only what the spans name, at the precision of the transcript's word times; align
              the transcript first for word-precise masks.
            - The times of an aligned word can miss its first and last sounds, which then stay audible
              unless `pad_s` covers them. With `mms`, 0.3 covers 99.7 % of words of read English to within 5
              ms, but only 85 to 86 % in meetings, and 79 to 85 % when people talk at once. With
              `qwen-aligner`, the words of all speakers of meetings in one transcript, and a table
              microphone, 0.3 left 10.5 % of words audible in part and 1.6 % wholly outside the mask; with
              `expand_to_neighbors` it was 2.4 and 0.7 %.
            - With `expand_to_neighbors`, a mask runs from the end of the word before to the start of the
              word after, in time and whoever speaks, widened by `pad_s`. The first and the last word are
              masked to the start and the end of the recording. It leaves less of a name audible than
              `pad_s` alone, but it is no guarantee. With word times of `mms` and `pad_s` at 0.3, more than
              5 ms of a word stayed outside the mask for none of 9,467 words of read English. In meetings it
              was 0.6 % of words at a headset and 2.1 % at a table microphone, and when people talked at
              once 0.7 and 9.2 %.
            - Where the time of the word or of one near it is wrong, a whole word can stay audible: at the
              table microphone, when people talked at once, 82 of 2,252 words were wholly outside the mask,
              the longest of 3.5 s. Listen to the result before you share it. With `mms` and the words of
              all speakers in one transcript, 8.8 % of words were audible in part there, and 3.0 % were
              wholly outside the mask.
            - For more safety, let the span take in the words before and after too, with
              `expand_to_neighbors` on. In the same meetings this left 0 and 0.4 %, and when people talked
              at once 0.1 and 3.6 %; it hides those words too.
            - A segment can have a wrong time, and a name in it is then masked at the wrong place.
              `mask_doubtful_times` finds segments too short for their text, two neighbors out of order, and
              speech in no segment, and masks more there. A segment with a wrong time that is long enough is
              not found, nor is the first of two in a row that were both put too late.
            - It also masks the silence beside a word, however long, and speech there that has no word
              times. A transcript without word times is masked whole, so align it first.
            - The voice itself still identifies the speaker.

        Args:
            audio: The recording to mask.
            spans: The parts of the text to mask, as `text.pii_spans` gives them: positions in the
                transcript's text, its segments joined by one space.
            transcript: The transcript of the recording, with the times of its words or segments.

        Outputs:
            audio: The recording with the identifying words silenced or replaced by a tone.
            masked: Where the audio was masked, labeled by the category of what was removed.

        `senselab.describe("audio.redact")` has every setting, with its default and range.

        Run `audio.Redact` on the inputs: exactly `audio.Redact(model, **params)(...)`.
        """
        return _audio_Redact(
            model,
            pad_s=pad_s,
            fill=fill,
            bleep_hz=bleep_hz,
            expand_to_neighbors=expand_to_neighbors,
            mask_doubtful_times=mask_doubtful_times,
            backend_params=backend_params,
        )(audio, spans, transcript)

    class Augment(ConfiguredTask):
        """Change a recording one way, named by `transform`, keeping its channels, rate and clock.

        The configured, immutable task audio.augment v1 (transform): audio -> audio, applied.
        `help(senselab.audio.augment)` says what it takes and gives and where it fails.
        """

        name = "audio.augment"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            transform: Literal["add_noise", "gain", "polarity", "clip", "shift"],
            color: Literal["white", "pink", "brown", "blue", "violet"] = "white",
            snr_db: float | None = None,
            seed: int = 0,
            noise_low_hz: float = 20.0,
            gain_db: float | None = None,
            clip_share: float | None = None,
            shift_s: float | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "transform": transform,
                    "color": color,
                    "snr_db": snr_db,
                    "seed": seed,
                    "noise_low_hz": noise_low_hz,
                    "gain_db": gain_db,
                    "clip_share": clip_share,
                    "shift_s": shift_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            transform: Literal["add_noise", "gain", "polarity", "clip", "shift"] = UNSET,
            color: Literal["white", "pink", "brown", "blue", "violet"] = UNSET,
            snr_db: float | None = UNSET,
            seed: int = UNSET,
            noise_low_hz: float = UNSET,
            gain_db: float | None = UNSET,
            clip_share: float | None = UNSET,
            shift_s: float | None = UNSET,
        ) -> "audio.Augment":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "transform": transform,
                    "color": color,
                    "snr_db": snr_db,
                    "seed": seed,
                    "noise_low_hz": noise_low_hz,
                    "gain_db": gain_db,
                    "clip_share": clip_share,
                    "shift_s": shift_s,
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
    @checked("audio.augment")
    def augment(
        audio: Audio | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        transform: Literal["add_noise", "gain", "polarity", "clip", "shift"],
        color: Literal["white", "pink", "brown", "blue", "violet"] = "white",
        snr_db: float | None = None,
        seed: int = 0,
        noise_low_hz: float = 20.0,
        gain_db: float | None = None,
        clip_share: float | None = None,
        shift_s: float | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Change a recording one way, named by `transform`, keeping its channels, rate and clock.

        Limits:
            - `add_noise` refuses silence: a recording of all zeros has no signal-to-noise ratio.
            - The noise of `add_noise` has nothing below `noise_low_hz`, 20 Hz by default, the lower limit
              of hearing.
            - The same `seed` gives every recording of the same length and channels the same noise; give
              each recording its own seed where the noise must differ.
            - A setting of another transform is refused, not ignored, and so is a call without the transform
              or its setting.
            - `seed` affects `add_noise` only.
            - The result is float and is never scaled down or cut off, so sound above full scale stays above
              full scale: `write_audio` refuses it until you say to scale it or to clip it.
            - Time stretch, pitch shift and mixing two recordings at a stated ratio are not offered.
            - `clip` holds the largest absolute values at one rail, a quantile of the whole recording, so
              the rail is not full scale and the share in `applied` is the share measured, not the one asked
              for. A rail of 0, which would silence the recording, is refused.
            - `shift` by at least the recording's length gives only zeros.

        Args:
            audio: The recording to change, any number of channels.

        Outputs:
            audio: The recording with one change, named by `transform`, at its rate and length. Every
                channel gets the same change; `add_noise` draws its noise independently per channel.
            applied: One row over the whole result, labeled with the transform, with the values used:
                `gain_db`, `snr_db` (the ratio achieved), `clip_share` (the share clipped), `shift_samples`
                or `polarity`. NaN where a transform sets no such value.

        `senselab.describe("audio.augment")` has every setting, with its default and range.

        Run `audio.Augment` on the inputs: exactly `audio.Augment(model, **params)(...)`.
        """
        return _audio_Augment(
            model,
            transform=transform,
            color=color,
            snr_db=snr_db,
            seed=seed,
            noise_low_hz=noise_low_hz,
            gain_db=gain_db,
            clip_share=clip_share,
            shift_s=shift_s,
            backend_params=backend_params,
        )(audio)

    class Reverberate(ConfiguredTask):
        """Convolve each channel of a recording with an impulse response at the same rate.

        The configured, immutable task audio.reverberate v1 (transform): audio, impulse_response -> audio.
        `help(senselab.audio.reverberate)` says what it takes and gives and where it fails.
        """

        name = "audio.reverberate"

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
        ) -> "audio.Reverberate":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {},
            )

        def call(
            self,
            audio: Audio | str | PathLike[str],
            impulse_response: Audio | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "audio": audio,
                    "impulse_response": impulse_response,
                },
            )

        def __call__(
            self,
            audio: Audio | str | PathLike[str],
            impulse_response: Audio | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "audio": audio,
                    "impulse_response": impulse_response,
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
    @checked("audio.reverberate")
    def reverberate(
        audio: Audio | str | PathLike[str],
        impulse_response: Audio | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Convolve each channel of a recording with an impulse response at the same rate.

        Limits:
            - The impulse response is used as it is, not normalized, so it sets the level of the result.
            - The result is float and is never scaled down or cut off: `write_audio` refuses sound above
              full scale until you say to scale it or to clip it.
            - An impulse response at another rate, or with another number of channels than one or the
              recording's, is refused.

        Args:
            audio: The recording to reverberate, any number of channels.
            impulse_response: The impulse response of a room or device, at the recording's rate: one channel
                for every channel of the recording, or as many channels, each for its own.

        Outputs:
            audio: Each channel convolved with the impulse response, longer by the response's length less
                one sample.

        `senselab.describe("audio.reverberate")` has every setting, with its default and range.

        Run `audio.Reverberate` on the inputs: exactly `audio.Reverberate(model, **params)(...)`.
        """
        return _audio_Reverberate(
            model,
            backend_params=backend_params,
        )(audio, impulse_response)

    class MaskSpans(ConfiguredTask):
        """Mask the audio in every interval of `spans`, in all channels, and return where.

        The configured, immutable task audio.mask_spans v1 (transform): audio, spans -> audio, masked.
        `help(senselab.audio.mask_spans)` says what it takes and gives and where it fails.
        """

        name = "audio.mask_spans"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            pad_s: float,
            fill: Literal["silence", "bleep"],
            bleep_hz: float | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "pad_s": pad_s,
                    "fill": fill,
                    "bleep_hz": bleep_hz,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            pad_s: float = UNSET,
            fill: Literal["silence", "bleep"] = UNSET,
            bleep_hz: float | None = UNSET,
        ) -> "audio.MaskSpans":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "pad_s": pad_s,
                    "fill": fill,
                    "bleep_hz": bleep_hz,
                },
            )

        def call(
            self,
            audio: Audio | str | PathLike[str],
            spans: object,
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "audio": audio,
                    "spans": spans,
                },
            )

        def __call__(
            self,
            audio: Audio | str | PathLike[str],
            spans: object,
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "audio": audio,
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
    @checked("audio.mask_spans")
    def mask_spans(
        audio: Audio | str | PathLike[str],
        spans: object,
        *,
        model: ModelRef | str | None = None,
        pad_s: float,
        fill: Literal["silence", "bleep"],
        bleep_hz: float | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Mask the audio in every interval of `spans`, in all channels, and return where.

        Limits:
            - It masks what it is given and looks for nothing. To mask words that text spans mark, use
              `audio.redact`.
            - Everything in a stretch is silenced, whoever speaks. What is said outside the stretches stays
              audible.

        Args:
            audio: The recording to mask.
            spans: One or more lists of stretches to mask, on the recording's clock.

        Outputs:
            audio: The recording with the stretches silenced or replaced by a tone.
            masked: Where the audio was masked, with the labels of the stretches that met joined by `+`.

        `senselab.describe("audio.mask_spans")` has every setting, with its default and range.

        Run `audio.MaskSpans` on the inputs: exactly `audio.MaskSpans(model, **params)(...)`.
        """
        return _audio_MaskSpans(
            model,
            pad_s=pad_s,
            fill=fill,
            bleep_hz=bleep_hz,
            backend_params=backend_params,
        )(audio, spans)

    class UnwrittenSpeech(ConfiguredTask):
        """List where someone speaks and the transcript has no word, and where two or more people speak at
        once.

        The configured, immutable task audio.unwritten_speech v1 (transform): turns, transcript -> gaps, overlaps.
        `help(senselab.audio.unwritten_speech)` says what it takes and gives and where it fails.
        """

        name = "audio.unwritten_speech"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            margin_s: float,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "margin_s": margin_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            margin_s: float = UNSET,
        ) -> "audio.UnwrittenSpeech":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "margin_s": margin_s,
                },
            )

        def call(
            self,
            turns: Intervals | str | PathLike[str],
            transcript: Transcript | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "turns": turns,
                    "transcript": transcript,
                },
            )

        def __call__(
            self,
            turns: Intervals | str | PathLike[str],
            transcript: Transcript | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "turns": turns,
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
    @checked("audio.unwritten_speech")
    def unwritten_speech(
        turns: Intervals | str | PathLike[str],
        transcript: Transcript | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        margin_s: float,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """List where someone speaks and the transcript has no word, and where two or more people speak at
        once.

        Limits:
            - It finds a minority of the words that are missing. In three meetings, each recorded in two
              ways, 2,959 of 14,236 words were not written. With `margin_s` at 0.3, at least half of a
              missing word was in a gap for 14 %, in an overlap for 28 %, and in either for 40 %. Most of
              the others are at the time of a word that was written.
            - A smaller margin finds more and takes in more written words: at 0.1 s 24 % of the missing
              words were in gaps, with 6 % of the written ones; at 0.3 s 14 and 1.6 %; at 0.5 s 10 and 0.8
              %.
            - It is as good as the turns. In those meetings `audio.diarize` found half of the time in which
              people spoke at once, and 78 % of what it gave as such was right.
            - Two empty lists do not say that nothing is missing: speech that neither the recognizer nor the
              diarizer heard is in neither. With words and no turns at all, a run warns that nothing was
              compared.
            - Do not add the seconds of the two lists: people who speak at once where no word is written are
              in both.
            - An overlap says that words may be missing, not that they are. A sound that the diarizer takes
              for speech counts as unwritten too.
            - The result's record, under `senselab:validation`, counts: `words_without_speech`, words of a
              transcript whose turns have nobody speaking: none was compared.

        Args:
            turns: Who speaks when, labeled by speaker, as `audio.diarize` gives it. Keep the overlaps:
                Sortformer gives them without a setting, and pyannote with `backend_params={"pyannote":
                {"exclusive": False}}`.
            transcript: The transcript of the recording, with the times of its words.

        Outputs:
            gaps: Where someone speaks and no word is written near (`UNRECOGNIZED_SPEECH`).
            overlaps: Where two or more people speak at once (`OVERLAPPED_SPEECH`), whether or not words are
                written there.

        `senselab.describe("audio.unwritten_speech")` has every setting, with its default and range.

        Run `audio.UnwrittenSpeech` on the inputs: exactly `audio.UnwrittenSpeech(model, **params)(...)`.
        """
        return _audio_UnwrittenSpeech(
            model,
            margin_s=margin_s,
            backend_params=backend_params,
        )(turns, transcript)

    class Backchannels(ConfiguredTask):
        """Pick the interpausal units of at most `max_s` whose midpoint is in a turn of another speaker,
        ordered by start.

        The configured, immutable task audio.backchannels v1 (transform): ipus, turns -> backchannels.
        `help(senselab.audio.backchannels)` says what it takes and gives and where it fails.
        """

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
        """Pick the interpausal units of at most `max_s` whose midpoint is in a turn of another speaker,
        ordered by start.

        Limits:
            - A rule on timing alone: it reads no words, and the longest length taken (`max_s`) was not
              fitted to labeled dialogue.

        Args:
            ipus: Stretches of one speaker's speech between pauses, labeled by speaker.
            turns: The speaker turns, labeled by speaker.

        Outputs:
            backchannels: Short stretches of one speaker's speech whose midpoint lies inside another
                speaker's turn.

        `senselab.describe("audio.backchannels")` has every setting, with its default and range.

        Run `audio.Backchannels` on the inputs: exactly `audio.Backchannels(model, **params)(...)`.
        """
        return _audio_Backchannels(
            model,
            max_s=max_s,
            backend_params=backend_params,
        )(ipus, turns)

    class TurnTaking(ConfiguredTask):
        """Project who holds the floor next from two speakers' audio, one speaker per channel, named by its
        channel.

        The configured, immutable task audio.turn_taking v1 (transform): audio -> frames.
        `help(senselab.audio.turn_taking)` says what it takes and gives and where it fails.
        """

        name = "audio.turn_taking"

        class _Models(Models):
            VAPEnglish: str

        models = _Models("audio.turn_taking")

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            language: str | None = None,
            backchannel: bool = True,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "language": language,
                    "backchannel": backchannel,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            language: str | None = UNSET,
            backchannel: bool = UNSET,
        ) -> "audio.TurnTaking":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "language": language,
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

    @with_models(TurnTaking.models)
    @staticmethod
    @checked("audio.turn_taking")
    def turn_taking(
        audio: Audio | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        language: str | None = None,
        backchannel: bool = True,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Project who holds the floor next from two speakers' audio, one speaker per channel, named by its
        channel.

        Limits:
            - The models were trained on English conversations. Give `language` when you know it: another
              one is refused, and with none given the result records that English was assumed.
            - Needs two channels at 16 kHz, one speaker on each; `signal.resample` changes the rate.
            - The whole recording is read into memory, so memory grows with its length.
            - For now no faster on a GPU than on 8 CPU cores
              ([#874](https://github.com/sensein/senselab/issues/874)).

        Args:
            audio: A conversation of two people, each on a channel of their own.

        Outputs:
            frames: For each of two speakers, who is projected to hold the floor 0 to 0.6 s and 0.6 to 2 s
                ahead (`p_now`, `p_future`), whether they are speaking (`vad`) and whether they give a
                backchannel now (`p_bc`).

        `senselab.describe("audio.turn_taking")` has every setting, with its default and range.

        Run `audio.TurnTaking` on the inputs: exactly `audio.TurnTaking(model, **params)(...)`.
        """
        return _audio_TurnTaking(
            model,
            language=language,
            backchannel=backchannel,
            backend_params=backend_params,
        )(audio)

    class TurnTakingEvents(ConfiguredTask):
        """Read the frames of `audio.turn_taking` where a dyad's turns, interpausal units and backchannels say
        to.

        The configured, immutable task audio.turn_taking_events v1 (transform): frames, turns, ipus, backchannels -> shifts, pauses, opportunities, backchannels, speakers, dyad.
        `help(senselab.audio.turn_taking_events)` says what it takes and gives and where it fails.
        """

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
        """Read the frames of `audio.turn_taking` where a dyad's turns, interpausal units and backchannels say
        to.

        Limits:
            - Reads the frames of `audio.turn_taking`, with the limits of its models: trained on English
              conversations, and two speakers.
            - The thresholds and windows in the params are not fitted to labeled dialogue.

        Args:
            frames: The frames of `audio.turn_taking`.
            turns: The speaker turns, labeled as the frames' columns name the speakers.
            ipus: Stretches of one speaker's speech between pauses, labeled the same way.
            backchannels: The backchannels, labeled the same way, as `audio.backchannels` gives them.

        Outputs:
            shifts: Each change of speaker: the gap, and whether the projection foresaw who takes the floor.
            pauses: Each mutual silence: whether the floor changed and whether the projection called it.
            opportunities: The moments a listener is projected to give a backchannel, and whether one
                answered; absent when the frames were made with `backchannel=False`.
            backchannels: Each given backchannel with the projected probability at its onset.
            speakers: Each speaker's counts, means and rates of the above.
            dyad: The counts and accuracies of the shifts and pauses for the two speakers together.

        `senselab.describe("audio.turn_taking_events")` has every setting, with its default and range.

        Run `audio.TurnTakingEvents` on the inputs: exactly `audio.TurnTakingEvents(model, **params)(...)`.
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

    class NormalizeLoudness(ConfiguredTask):
        """The audio times one gain, to bring its integrated loudness to `target_lufs` LUFS.

        The configured, immutable task audio.normalize_loudness v1 (transform): audio -> audio, report.
        `help(senselab.audio.normalize_loudness)` says what it takes and gives and where it fails.
        """

        name = "audio.normalize_loudness"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            channel_weights: list[float] | None = None,
            target_lufs: float,
            peak_action: Literal["lower_gain", "allow"] = "lower_gain",
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "channel_weights": channel_weights,
                    "target_lufs": target_lufs,
                    "peak_action": peak_action,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            channel_weights: list[float] | None = UNSET,
            target_lufs: float = UNSET,
            peak_action: Literal["lower_gain", "allow"] = UNSET,
        ) -> "audio.NormalizeLoudness":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "channel_weights": channel_weights,
                    "target_lufs": target_lufs,
                    "peak_action": peak_action,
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
    @checked("audio.normalize_loudness")
    def normalize_loudness(
        audio: Audio | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        channel_weights: list[float] | None = None,
        target_lufs: float,
        peak_action: Literal["lower_gain", "allow"] = "lower_gain",
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """The audio times one gain, to bring its integrated loudness to `target_lufs` LUFS.

        Limits:
            - One gain only: the dynamic range is unchanged, and 1.x's `dynamic_range_normalize` has no 2.x
              form.
            - With the default `peak_action="lower_gain"` a recording with high peaks ends quieter than the
              target: read `gain_lowered`.
            - The peak is the largest sample, not the true peak between samples, which can pass full scale.
            - With `peak_action="allow"` samples can pass full scale, which `sl.write_audio` refuses until
              told how.
            - A recording with no loudness is returned unchanged.
            - Loudness in LUFS is relative to full scale, not a sound pressure level.
            - More than three channels need `channel_weights`. The sampling rate must be above 3364 Hz.
            - The same sound in two channels reads 3 LU louder than in one, so it gets 3 dB less gain.
            - The whole recording is held in memory: 10 minutes of 48 kHz stereo needs about 1.7 GB.

        Args:
            audio: The audio to bring to `target_lufs`, one or more channels.

        Outputs:
            audio: The audio times one gain, in its rate, length, and clock.
            report: `measured_lufs` before the gain, the `gain_db` applied, `gain_lowered` (1 when the gain
                was lowered to keep the largest sample at full scale), and `peak_after`.

        `senselab.describe("audio.normalize_loudness")` has every setting, with its default and range.

        Run `audio.NormalizeLoudness` on the inputs: exactly `audio.NormalizeLoudness(model, **params)(...)`.
        """
        return _audio_NormalizeLoudness(
            model,
            channel_weights=channel_weights,
            target_lufs=target_lufs,
            peak_action=peak_action,
            backend_params=backend_params,
        )(audio)


class labels:
    """The `labels.*` tasks."""

    class Membership(ConfiguredTask):
        """Pick the labels with the largest scores in each window or span: one row per kept label.

        The configured, immutable task labels.membership v1 (transform): scores -> labels.
        `help(senselab.labels.membership)` says what it takes and gives and where it fails.
        """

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
            scores: LabelScores | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "scores": scores,
                },
            )

        def __call__(
            self,
            scores: LabelScores | str | PathLike[str],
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
        scores: LabelScores | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        top_k: int = 1,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Pick the labels with the largest scores in each window or span: one row per kept label.

        Limits:
            - Keeps the top `top_k` labels whatever their scores; filter low scores yourself.
            - Rows of `TextSpans` with the same start and end are one span; a label twice in a span is
              refused.

        Args:
            scores: One row per window and one score column per label, as `audio.classify` gives them, or
                one row per span and label with its score, as `text.classify` gives them.

        Outputs:
            labels: The top labels of each window or span, from a classifier's scores.

        `senselab.describe("labels.membership")` has every setting, with its default and range.

        Run `labels.Membership` on the inputs: exactly `labels.Membership(model, **params)(...)`.
        """
        return _labels_Membership(
            model,
            top_k=top_k,
            backend_params=backend_params,
        )(scores)

    class FloorTransfers(ConfiguredTask):
        """Measure the gap or overlap at every change of speaker between consecutive turns.

        The configured, immutable task labels.floor_transfers v1 (transform): turns -> transfers, by_speaker.
        `help(senselab.labels.floor_transfers)` says what it takes and gives and where it fails.
        """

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
        """Measure the gap or overlap at every change of speaker between consecutive turns.

        Limits:
            - Only as precise as the turn times it is given.
            - Figures after questions need `ends_in_question`, which `text.dialogue_acts` writes.

        Args:
            turns: The speaker turns, labeled by speaker.

        Outputs:
            transfers: The gap or overlap at every change of speaker between consecutive turns.
            by_speaker: How quickly each speaker takes the floor: mean and median offset and the share of
                gaps and overlaps, overall and after questions.

        `senselab.describe("labels.floor_transfers")` has every setting, with its default and range.

        Run `labels.FloorTransfers` on the inputs: exactly `labels.FloorTransfers(model, **params)(...)`.
        """
        return _labels_FloorTransfers(
            model,
            no_gap_no_overlap_s=no_gap_no_overlap_s,
            backend_params=backend_params,
        )(turns)

    class Overlaps(ConfiguredTask):
        """Find and classify the overlaps between spans of different speakers, such as inter-pausal units.

        The configured, immutable task labels.overlaps v1 (transform): spans -> overlaps, by_speaker.
        `help(senselab.labels.overlaps)` says what it takes and gives and where it fails.
        """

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
        """Find and classify the overlaps between spans of different speakers, such as inter-pausal units.

        Limits:
            - Competitive or not is judged from timing alone, by the windows in the params.
            - It sees only the overlaps the spans hold; a diarization that keeps one speaker at a time has
              none.

        Args:
            spans: Stretches of speech, labeled by speaker, such as those between pauses.

        Outputs:
            overlaps: Where two speakers' spans overlap, whether the overlap is competitive and who keeps
                speaking.
            by_speaker: Each speaker's overlaps, those they made and received, and how many took the floor.

        `senselab.describe("labels.overlaps")` has every setting, with its default and range.

        Run `labels.Overlaps` on the inputs: exactly `labels.Overlaps(model, **params)(...)`.
        """
        return _labels_Overlaps(
            model,
            terminal_window_s=terminal_window_s,
            yield_window_s=yield_window_s,
            backend_params=backend_params,
        )(spans)

    class Entrainment(ConfiguredTask):
        """Compare each turn's measurements with those of the turn by another speaker just before it.

        The configured, immutable task labels.entrainment v1 (transform): turns -> entrainment.
        `help(senselab.labels.entrainment)` says what it takes and gives and where it fails.
        """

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
        """Compare each turn's measurements with those of the turn by another speaker just before it.

        Limits:
            - A turn without a value is passed over, and its neighbors are paired as if they followed each
              other.
            - With few turns a statistic is missing.

        Args:
            turns: The speaker turns, labeled by speaker, with a value column per measurement, such as the
                mean pitch.

        Outputs:
            entrainment: Whether a speaker's measurements, such as mean pitch per turn, move toward and with
                those of the turn they answer: proximity, convergence and synchrony, each with a surrogate
                mean and a p-value.

        `senselab.describe("labels.entrainment")` has every setting, with its default and range.

        Run `labels.Entrainment` on the inputs: exactly `labels.Entrainment(model, **params)(...)`.
        """
        return _labels_Entrainment(
            model,
            features=features,
            n_surrogates=n_surrogates,
            seed=seed,
            backend_params=backend_params,
        )(turns)

    class CheckRules(ConfiguredTask):
        """Apply written rules to measures and answer yes or no, with the evidence for each rule.

        The configured, immutable task labels.check_rules v2 (transform): measures -> answer, evidence.
        `help(senselab.labels.check_rules)` says what it takes and gives and where it fails.
        """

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
        """Apply written rules to measures and answer yes or no, with the evidence for each rule.

        Limits:
            - A `Metric`, such as `metrics.wer` gives, is not taken: write its value as one row of an
              `Intervals`.
            - A missing measure, an empty one, or a column in which nothing was measured has no value, and
              `if_missing` says whether the rule fires. The exception is `count` over a measure that is
              there, which reads 0.
            - In a dB column a reading without power, as in digital silence, is left out of every statistic,
              `min` too. `missing_count` says how many were, so a recording that is mostly silent is judged
              on the rest.
            - A rule in another unit than its column is refused. Two measures that share a column name and a
              unit, given in another order than `names`, are not noticed.
            - Readings are finite or missing: an `Intervals` holds no infinite value.
            - A column that a measure does not carry is an error, also in a measure with no rows; so is a
              rule on the spans of a measure without times, such as a single value.
            - Comparisons are exact, with no tolerance.

        Args:
            measures: The measurements to judge, one set per entry of `names`, in that order.

        Outputs:
            answer: True when any rule fires, False when none does.
            evidence: Which rules fired, and what each read. A row's label is the whole rule, such as `loud:
                mean of frames.level > 0.5 [dB]`; `value` is what it read, `threshold` what that was
                compared with, `fired` and `missing` are 1 or 0, and `missing_count` is how many readings
                were left out.

        `senselab.describe("labels.check_rules")` has every setting, with its default and range.

        Run `labels.CheckRules` on the inputs: exactly `labels.CheckRules(model, **params)(...)`.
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
        """Score a hypothesis transcript against a reference: the word error rate, over the reference's words.

        The configured, immutable task metrics.wer v1 (transform): reference, hypothesis -> metric.
        `help(senselab.metrics.wer)` says what it takes and gives and where it fails.
        """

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
        """Score a hypothesis transcript against a reference: the word error rate, over the reference's words.

        Limits:
            - The default normalizer is English: a reference in another language is refused, and one that
              names no language is read as English, which the run says. Use `normalise="none"` for other
              languages.
            - A reference without words is refused, whatever the hypothesis; `jiwer` gives 0 or 1 there.
            - In a language written without spaces a whole segment is one word: use `metrics.cer` there.
            - Over several recordings, `senselab.evaluation.compare` gives one rate in which the errors of
              all are counted together, so a long recording weighs more than a short one.

        Args:
            reference: The transcript taken as true.
            hypothesis: The transcript to score.

        Outputs:
            metric: Word error rate: substituted, deleted and inserted words over the reference's words.

        `senselab.describe("metrics.wer")` has every setting, with its default and range.

        Run `metrics.Wer` on the inputs: exactly `metrics.Wer(model, **params)(...)`.
        """
        return _metrics_Wer(
            model,
            normalise=normalise,
            backend_params=backend_params,
        )(reference, hypothesis)

    class Mer(ConfiguredTask):
        """Score a hypothesis transcript against a reference: the match error rate.

        The configured, immutable task metrics.mer v1 (transform): reference, hypothesis -> metric.
        `help(senselab.metrics.mer)` says what it takes and gives and where it fails.
        """

        name = "metrics.mer"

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
        ) -> "metrics.Mer":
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
    @checked("metrics.mer")
    def mer(
        reference: Transcript | str | PathLike[str],
        hypothesis: Transcript | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        normalise: Literal["open_asr", "none"] = "open_asr",
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Score a hypothesis transcript against a reference: the match error rate.

        Limits:
            - The default normalizer is English: a reference in another language is refused, and one that
              names no language is read as English, which the run says. Use `normalise="none"` for other
              languages.
            - A reference without words is refused, whatever the hypothesis; `jiwer` gives 0 or 1 there.
            - Words written together count as correct, as in `metrics.wer`: `a white paper` read as `a
              whitepaper` has no error. `jiwer`, which senselab 1.x used, counts two there: its word and
              match error rates are 0.67 and its word information lost is 0.83. With `normalise="none"`,
              without such words, and with spaces alone between words, the results are the same.
            - In a language written without spaces a whole segment is one word: use `metrics.cer` there.
            - Several alignments can have the same number of errors and another match error rate. The one
              counted is that of `jiwer`.
            - Over several recordings, `senselab.evaluation.compare` gives one rate in which the errors of
              all are counted together, so a long recording weighs more than a short one.

        Args:
            reference: The transcript taken as true.
            hypothesis: The transcript to score.

        Outputs:
            metric: Match error rate: substituted, deleted and inserted words over the reference's and the
                inserted words.

        `senselab.describe("metrics.mer")` has every setting, with its default and range.

        Run `metrics.Mer` on the inputs: exactly `metrics.Mer(model, **params)(...)`.
        """
        return _metrics_Mer(
            model,
            normalise=normalise,
            backend_params=backend_params,
        )(reference, hypothesis)

    class Wil(ConfiguredTask):
        """Score a hypothesis transcript against a reference: the word information lost, from 0 to 1.

        The configured, immutable task metrics.wil v1 (transform): reference, hypothesis -> metric.
        `help(senselab.metrics.wil)` says what it takes and gives and where it fails.
        """

        name = "metrics.wil"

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
        ) -> "metrics.Wil":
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
    @checked("metrics.wil")
    def wil(
        reference: Transcript | str | PathLike[str],
        hypothesis: Transcript | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        normalise: Literal["open_asr", "none"] = "open_asr",
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Score a hypothesis transcript against a reference: the word information lost, from 0 to 1.

        Limits:
            - The default normalizer is English: a reference in another language is refused, and one that
              names no language is read as English, which the run says. Use `normalise="none"` for other
              languages.
            - A reference without words is refused, whatever the hypothesis; `jiwer` gives 0 or 1 there.
            - Words written together count as correct, as in `metrics.wer`: `a white paper` read as `a
              whitepaper` has no error. `jiwer`, which senselab 1.x used, counts two there: its word and
              match error rates are 0.67 and its word information lost is 0.83. With `normalise="none"`,
              without such words, and with spaces alone between words, the results are the same.
            - In a language written without spaces a whole segment is one word: use `metrics.cer` there.
            - Over several recordings, `senselab.evaluation.compare` gives the mean of their values, in
              which each recording counts the same, however long it is. `jiwer` counts the words of all
              recordings first, and gives another number.

        Args:
            reference: The transcript taken as true.
            hypothesis: The transcript to score.

        Outputs:
            metric: Word information lost: 1 minus the word information preserved (`metrics.wip`).

        `senselab.describe("metrics.wil")` has every setting, with its default and range.

        Run `metrics.Wil` on the inputs: exactly `metrics.Wil(model, **params)(...)`.
        """
        return _metrics_Wil(
            model,
            normalise=normalise,
            backend_params=backend_params,
        )(reference, hypothesis)

    class Wip(ConfiguredTask):
        """Score a hypothesis transcript against a reference: the word information preserved, from 0 to 1.

        The configured, immutable task metrics.wip v1 (transform): reference, hypothesis -> metric.
        `help(senselab.metrics.wip)` says what it takes and gives and where it fails.
        """

        name = "metrics.wip"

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
        ) -> "metrics.Wip":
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
    @checked("metrics.wip")
    def wip(
        reference: Transcript | str | PathLike[str],
        hypothesis: Transcript | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        normalise: Literal["open_asr", "none"] = "open_asr",
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Score a hypothesis transcript against a reference: the word information preserved, from 0 to 1.

        Limits:
            - The default normalizer is English: a reference in another language is refused, and one that
              names no language is read as English, which the run says. Use `normalise="none"` for other
              languages.
            - A reference without words is refused, whatever the hypothesis; `jiwer` gives 0 or 1 there.
            - Words written together count as correct, as in `metrics.wer`: `a white paper` read as `a
              whitepaper` has no error. `jiwer`, which senselab 1.x used, counts two there: its word and
              match error rates are 0.67 and its word information lost is 0.83. With `normalise="none"`,
              without such words, and with spaces alone between words, the results are the same.
            - In a language written without spaces a whole segment is one word: use `metrics.cer` there.
            - Over several recordings, `senselab.evaluation.compare` gives the mean of their values, in
              which each recording counts the same, however long it is. `jiwer` counts the words of all
              recordings first, and gives another number.

        Args:
            reference: The transcript taken as true.
            hypothesis: The transcript to score.

        Outputs:
            metric: Word information preserved: the share of the reference's words that are correct, times
                that of the hypothesis's words.

        `senselab.describe("metrics.wip")` has every setting, with its default and range.

        Run `metrics.Wip` on the inputs: exactly `metrics.Wip(model, **params)(...)`.
        """
        return _metrics_Wip(
            model,
            normalise=normalise,
            backend_params=backend_params,
        )(reference, hypothesis)

    class Cer(ConfiguredTask):
        """Score a hypothesis transcript against a reference: the character error rate.

        The configured, immutable task metrics.cer v1 (transform): reference, hypothesis -> metric.
        `help(senselab.metrics.cer)` says what it takes and gives and where it fails.
        """

        name = "metrics.cer"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            normalise: Literal["open_asr", "none"] = "open_asr",
            count_spaces: bool = True,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "normalise": normalise,
                    "count_spaces": count_spaces,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            normalise: Literal["open_asr", "none"] = UNSET,
            count_spaces: bool = UNSET,
        ) -> "metrics.Cer":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "normalise": normalise,
                    "count_spaces": count_spaces,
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
    @checked("metrics.cer")
    def cer(
        reference: Transcript | str | PathLike[str],
        hypothesis: Transcript | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        normalise: Literal["open_asr", "none"] = "open_asr",
        count_spaces: bool = True,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Score a hypothesis transcript against a reference: the character error rate.

        Limits:
            - The default normalizer is English: a reference in another language is refused, and one that
              names no language is read as English, which the run says. Use `normalise="none"` for other
              languages.
            - A reference without words is refused, whatever the hypothesis; `jiwer` gives 0 or 1 there.
            - The space between two words is a character. Segments are joined by a space, so in a language
              written without spaces a text cut into other segments counts as errors: give
              `count_spaces=False` there.
            - A run of spaces counts as one. `jiwer` counts each.
            - Words written together are an error here, unlike in `metrics.wer`: `white paper` read as
              `whitepaper` is one error.
            - Over several recordings, `senselab.evaluation.compare` gives one rate in which the errors of
              all are counted together, so a long recording weighs more than a short one.

        Args:
            reference: The transcript taken as true.
            hypothesis: The transcript to score.

        Outputs:
            metric: Character error rate: substituted, deleted and inserted characters over the characters
                of the reference.

        `senselab.describe("metrics.cer")` has every setting, with its default and range.

        Run `metrics.Cer` on the inputs: exactly `metrics.Cer(model, **params)(...)`.
        """
        return _metrics_Cer(
            model,
            normalise=normalise,
            count_spaces=count_spaces,
            backend_params=backend_params,
        )(reference, hypothesis)

    class Der(ConfiguredTask):
        """Score hypothesis speaker turns against reference turns: the diarization error rate.

        The configured, immutable task metrics.der v1 (transform): reference, hypothesis -> metric.
        `help(senselab.metrics.der)` says what it takes and gives and where it fails.
        """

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
        """Score hypothesis speaker turns against reference turns: the diarization error rate.

        Limits:
            - A forgiveness collar around boundaries changes the result; report the one used.

        Args:
            reference: The speaker turns taken as true, labeled by speaker.
            hypothesis: The speaker turns to score, on the same clock. Its speaker names may differ.

        Outputs:
            metric: Diarization error rate: missed speech, false alarm and speaker confusion over the
                reference's speech time.

        `senselab.describe("metrics.der")` has every setting, with its default and range.

        Run `metrics.Der` on the inputs: exactly `metrics.Der(model, **params)(...)`.
        """
        return _metrics_Der(
            model,
            collar=collar,
            skip_overlap=skip_overlap,
            backend_params=backend_params,
        )(reference, hypothesis)

    class Eer(ConfiguredTask):
        """Score speaker-verification trials: the equal error rate of the cosine similarity of each pair.

        The configured, immutable task metrics.eer v1 (transform): trials -> metric.
        `help(senselab.metrics.eer)` says what it takes and gives and where it fails.
        """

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
        """Score speaker-verification trials: the equal error rate of the cosine similarity of each pair.

        Limits:
            - Needs both same-speaker and different-speaker trials.

        Args:
            trials: Pairs of embeddings, each marked as the same speaker or not.

        Outputs:
            metric: Equal error rate of same-speaker and different-speaker trials scored by cosine.

        `senselab.describe("metrics.eer")` has every setting, with its default and range.

        Run `metrics.Eer` on the inputs: exactly `metrics.Eer(model, **params)(...)`.
        """
        return _metrics_Eer(
            model,
            backend_params=backend_params,
        )(trials)

    class SpanF1(ConfiguredTask):
        """Score hypothesis text spans against reference spans: exact-match micro F1, precision or recall.

        The configured, immutable task metrics.span_f1 v1 (transform): reference, hypothesis -> metric.
        `help(senselab.metrics.span_f1)` says what it takes and gives and where it fails.
        """

        name = "metrics.span_f1"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            measure: Literal["f1", "precision", "recall"] = "f1",
            label: str | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "measure": measure,
                    "label": label,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            measure: Literal["f1", "precision", "recall"] = UNSET,
            label: str | None = UNSET,
        ) -> "metrics.SpanF1":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "measure": measure,
                    "label": label,
                },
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
        measure: Literal["f1", "precision", "recall"] = "f1",
        label: str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Score hypothesis text spans against reference spans: exact-match micro F1, precision or recall.

        Limits:
            - Only exact matches count; a span off by one character is a miss.

        Args:
            reference: The labeled text spans taken as true.
            hypothesis: The labeled text spans to score, of the same text.

        Outputs:
            metric: Exact-match F1, precision or recall of found text spans against reference spans, over
                all labels or one.

        `senselab.describe("metrics.span_f1")` has every setting, with its default and range.

        Run `metrics.SpanF1` on the inputs: exactly `metrics.SpanF1(model, **params)(...)`.
        """
        return _metrics_SpanF1(
            model,
            measure=measure,
            label=label,
            backend_params=backend_params,
        )(reference, hypothesis)

    class IntervalDetection(ConfiguredTask):
        """Score hypothesis intervals against reference intervals by temporal IoU.

        The configured, immutable task metrics.interval_detection v1 (transform): reference, hypothesis -> metric.
        `help(senselab.metrics.interval_detection)` says what it takes and gives and where it fails.
        """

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
        """Score hypothesis intervals against reference intervals by temporal IoU.

        Limits:
            - Results depend on the overlap threshold; report it.

        Args:
            reference: The labeled intervals taken as true.
            hypothesis: The labeled intervals to score.

        Outputs:
            metric: Detection of intervals against reference intervals by temporal overlap.

        `senselab.describe("metrics.interval_detection")` has every setting, with its default and range.

        Run `metrics.IntervalDetection` on the inputs: exactly `metrics.IntervalDetection(model, **params)(...)`.
        """
        return _metrics_IntervalDetection(
            model,
            measure=measure,
            tiou=tiou,
            label=label,
            backend_params=backend_params,
        )(reference, hypothesis)

    class EventDetection(ConfiguredTask):
        """Score hypothesis events against reference events by time, within a tolerance of frames.

        The configured, immutable task metrics.event_detection v1 (transform): reference, hypothesis -> metric.
        `help(senselab.metrics.event_detection)` says what it takes and gives and where it fails.
        """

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
        """Score hypothesis events against reference events by time, within a tolerance of frames.

        Limits:
            - Results depend on the tolerance; report it.

        Args:
            reference: The labeled events taken as true.
            hypothesis: The labeled events to score.

        Outputs:
            metric: Detection of point events against reference events within a time tolerance.

        `senselab.describe("metrics.event_detection")` has every setting, with its default and range.

        Run `metrics.EventDetection` on the inputs: exactly `metrics.EventDetection(model, **params)(...)`.
        """
        return _metrics_EventDetection(
            model,
            measure=measure,
            tolerance_frames=tolerance_frames,
            label=label,
            backend_params=backend_params,
        )(reference, hypothesis)

    class BoxDetection(ConfiguredTask):
        """Score the boxes of a tool, such as faces or people, against labeled ones, frame by frame.

        The configured, immutable task metrics.box_detection v1 (transform): reference, hypothesis -> metric.
        `help(senselab.metrics.box_detection)` says what it takes and gives and where it fails.
        """

        name = "metrics.box_detection"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            measure: Literal["recall", "precision", "f1", "false_per_frame", "frames"],
            reference_box: str | None = None,
            hypothesis_box: str | None = None,
            overlap: Literal["union", "smaller"] = "union",
            min_overlap: float | None = None,
            min_score: float | None = None,
            only: str | None = None,
            min_height: float | None = None,
            max_height: float | None = None,
            tolerance_s: float | None = None,
            skipped: Literal["left_out", "missed"] = "left_out",
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "measure": measure,
                    "reference_box": reference_box,
                    "hypothesis_box": hypothesis_box,
                    "overlap": overlap,
                    "min_overlap": min_overlap,
                    "min_score": min_score,
                    "only": only,
                    "min_height": min_height,
                    "max_height": max_height,
                    "tolerance_s": tolerance_s,
                    "skipped": skipped,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            measure: Literal["recall", "precision", "f1", "false_per_frame", "frames"] = UNSET,
            reference_box: str | None = UNSET,
            hypothesis_box: str | None = UNSET,
            overlap: Literal["union", "smaller"] = UNSET,
            min_overlap: float | None = UNSET,
            min_score: float | None = UNSET,
            only: str | None = UNSET,
            min_height: float | None = UNSET,
            max_height: float | None = UNSET,
            tolerance_s: float | None = UNSET,
            skipped: Literal["left_out", "missed"] = UNSET,
        ) -> "metrics.BoxDetection":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "measure": measure,
                    "reference_box": reference_box,
                    "hypothesis_box": hypothesis_box,
                    "overlap": overlap,
                    "min_overlap": min_overlap,
                    "min_score": min_score,
                    "only": only,
                    "min_height": min_height,
                    "max_height": max_height,
                    "tolerance_s": tolerance_s,
                    "skipped": skipped,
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
    @checked("metrics.box_detection")
    def box_detection(
        reference: Intervals | str | PathLike[str],
        hypothesis: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        measure: Literal["recall", "precision", "f1", "false_per_frame", "frames"],
        reference_box: str | None = None,
        hypothesis_box: str | None = None,
        overlap: Literal["union", "smaller"] = "union",
        min_overlap: float | None = None,
        min_score: float | None = None,
        only: str | None = None,
        min_height: float | None = None,
        max_height: float | None = None,
        tolerance_s: float | None = None,
        skipped: Literal["left_out", "missed"] = "left_out",
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Score the boxes of a tool, such as faces or people, against labeled ones, frame by frame.

        Limits:
            - Results depend on the overlap; report it. Tools box more or less of a head than labels do, and
              one whose boxes are only wider counts as missing the face: compare them with
              `overlap="smaller"` too.
            - A frame in which a tool has no row counts as not looked at, not as missed, unless you set
              `skipped="missed"`. Tools look at some frames only: at `fps=8`, a video of 29.97 frames a
              second gives about a quarter of the frames labeled every half second. Label frames that the
              tools look at, such as those at the times of their rows. A comparison prints how many each
              tool looked at, for which it scores each recording a second time.
            - `false_per_frame` counts each tile of a picture as a frame.
            - A box on somebody the labels leave out is false. Mark such places with `ignore`.
            - The result's record, under `senselab:validation`, counts: `labeled_frames`, frames with a
              label; `labeled_frames_not_looked_at`, labeled frames that the tool did not look at;
              `frames_without_a_label`, frames of the tool that have no label, which are not scored;
              `boxes_in_them`, labeled boxes in the frames that the tool did not look at; `boxes_ignored`,
              boxes of the tool that count neither as right nor as false.

        Args:
            reference: The labeled boxes, a row for each box and labeled frame, with the tile as its label.
                A frame without anybody is a row with a missing (NaN) box.
            hypothesis: The boxes to score, such as the faces of `video.face_boxes`.

        Outputs:
            metric: The boxes found, missed, and given falsely in the labeled frames, at one overlap.

        `senselab.describe("metrics.box_detection")` has every setting, with its default and range.

        Run `metrics.BoxDetection` on the inputs: exactly `metrics.BoxDetection(model, **params)(...)`.
        """
        return _metrics_BoxDetection(
            model,
            measure=measure,
            reference_box=reference_box,
            hypothesis_box=hypothesis_box,
            overlap=overlap,
            min_overlap=min_overlap,
            min_score=min_score,
            only=only,
            min_height=min_height,
            max_height=max_height,
            tolerance_s=tolerance_s,
            skipped=skipped,
            backend_params=backend_params,
        )(reference, hypothesis)

    class PoseSimilarity(ConfiguredTask):
        """Score the body points of a tool against labeled ones, person by person, by COCO's object keypoint
        similarity.

        The configured, immutable task metrics.pose_similarity v1 (transform): reference, hypothesis -> metric.
        `help(senselab.metrics.pose_similarity)` says what it takes and gives and where it fails.
        """

        name = "metrics.pose_similarity"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            measure: Literal["oks", "recall", "without_pose", "frames"],
            spread: dict[str, float] | None = None,
            min_oks: float | None = None,
            min_oks_to_match: float | None = None,
            box_share: float | None = None,
            reference_box: str | None = None,
            only: str | None = None,
            tolerance_s: float | None = None,
            skipped: Literal["left_out", "missed"] = "left_out",
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "measure": measure,
                    "spread": spread,
                    "min_oks": min_oks,
                    "min_oks_to_match": min_oks_to_match,
                    "box_share": box_share,
                    "reference_box": reference_box,
                    "only": only,
                    "tolerance_s": tolerance_s,
                    "skipped": skipped,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            measure: Literal["oks", "recall", "without_pose", "frames"] = UNSET,
            spread: dict[str, float] | None = UNSET,
            min_oks: float | None = UNSET,
            min_oks_to_match: float | None = UNSET,
            box_share: float | None = UNSET,
            reference_box: str | None = UNSET,
            only: str | None = UNSET,
            tolerance_s: float | None = UNSET,
            skipped: Literal["left_out", "missed"] = UNSET,
        ) -> "metrics.PoseSimilarity":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "measure": measure,
                    "spread": spread,
                    "min_oks": min_oks,
                    "min_oks_to_match": min_oks_to_match,
                    "box_share": box_share,
                    "reference_box": reference_box,
                    "only": only,
                    "tolerance_s": tolerance_s,
                    "skipped": skipped,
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
    @checked("metrics.pose_similarity")
    def pose_similarity(
        reference: Intervals | str | PathLike[str],
        hypothesis: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        measure: Literal["oks", "recall", "without_pose", "frames"],
        spread: dict[str, float] | None = None,
        min_oks: float | None = None,
        min_oks_to_match: float | None = None,
        box_share: float | None = None,
        reference_box: str | None = None,
        only: str | None = None,
        tolerance_s: float | None = None,
        skipped: Literal["left_out", "missed"] = "left_out",
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Score the body points of a tool against labeled ones, person by person, by COCO's object keypoint
        similarity.

        Limits:
            - Read `oks` beside `without_pose`: a person without a pose counts as 0 in the first, so a tool
              that leaves out the hard people and one that gets them wrong can have the same `oks`.
            - A pose alike by less than 0.1 is taken as somebody else's (`min_oks_to_match`). On photographs
              that left out 1 to 2 of 100 right poses of four tools, and 11 and 22 of the two weakest, whose
              bad ones count as none. Of 100 people without a pose, 10 to 19 still got one of somebody
              beside them.
            - Poses too many cost nothing here, so a tool that guesses many places can score high. Count the
              poses that nobody labeled beside this score.
            - A labeled point that a tool never gives counts as 0 for everybody. A comparison names such
              points. To compare the others alone, name them in `spread`.
            - COCO's constants were measured on its own pictures. How well they fit small children is not
              known.
            - Only people in labeled frames that the tool looked at count, unless you set
              `skipped="missed"`. Label frames that the tools look at. A comparison prints how many each
              looked at, for which it scores each recording a second time.
            - With `box_share` the area is a guess, and the result is not comparable with one from an
              outline.
            - The result's record, under `senselab:validation`, counts: `labeled_frames`, frames with a
              label; `labeled_frames_not_looked_at`, labeled frames that the tool did not look at;
              `frames_without_a_label`, frames of the tool that have no label, which are not scored;
              `people_in_them`, people to be scored in the frames that the tool did not look at;
              `people_without_a_labeled_point`, labeled rows with an area and no point, which are not
              scored; `people_with_absent_nose`, people labeled with `nose`, which the tool lacks;
              `people_with_absent_left_eye`, people labeled with `left_eye`, which the tool lacks;
              `people_with_absent_right_eye`, people labeled with `right_eye`, which the tool lacks;
              `people_with_absent_left_ear`, people labeled with `left_ear`, which the tool lacks;
              `people_with_absent_right_ear`, people labeled with `right_ear`, which the tool lacks;
              `people_with_absent_left_shoulder`, people labeled with `left_shoulder`, which the tool lacks;
              `people_with_absent_right_shoulder`, people labeled with `right_shoulder`, which the tool
              lacks; `people_with_absent_left_elbow`, people labeled with `left_elbow`, which the tool
              lacks; `people_with_absent_right_elbow`, people labeled with `right_elbow`, which the tool
              lacks; `people_with_absent_left_wrist`, people labeled with `left_wrist`, which the tool
              lacks; `people_with_absent_right_wrist`, people labeled with `right_wrist`, which the tool
              lacks; `people_with_absent_left_hip`, people labeled with `left_hip`, which the tool lacks;
              `people_with_absent_right_hip`, people labeled with `right_hip`, which the tool lacks;
              `people_with_absent_left_knee`, people labeled with `left_knee`, which the tool lacks;
              `people_with_absent_right_knee`, people labeled with `right_knee`, which the tool lacks;
              `people_with_absent_left_ankle`, people labeled with `left_ankle`, which the tool lacks;
              `people_with_absent_right_ankle`, people labeled with `right_ankle`, which the tool lacks.

        Args:
            reference: The labeled points, a row for each person and labeled frame, with the tile as its
                label, and the person's area. A frame without anybody is a row with missing (NaN) values.
            hypothesis: The points to score, in columns of the same names.

        Outputs:
            metric: How alike the poses are to the labeled ones, or the share of people without one.

        `senselab.describe("metrics.pose_similarity")` has every setting, with its default and range.

        Run `metrics.PoseSimilarity` on the inputs: exactly `metrics.PoseSimilarity(model, **params)(...)`.
        """
        return _metrics_PoseSimilarity(
            model,
            measure=measure,
            spread=spread,
            min_oks=min_oks,
            min_oks_to_match=min_oks_to_match,
            box_share=box_share,
            reference_box=reference_box,
            only=only,
            tolerance_s=tolerance_s,
            skipped=skipped,
            backend_params=backend_params,
        )(reference, hypothesis)

    class Tracking(ConfiguredTask):
        """Score the tracks of a tool against labeled people: whether each keeps to one person, and a person to
        one track.

        The configured, immutable task metrics.tracking v1 (transform): reference, hypothesis -> metric.
        `help(senselab.metrics.tracking)` says what it takes and gives and where it fails.
        """

        name = "metrics.tracking"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            measure: Literal["idf1", "swaps", "breaks", "without_track", "frames"],
            reference_box: str | None = None,
            hypothesis_box: str | None = None,
            overlap: Literal["union", "smaller"] = "union",
            min_overlap: float | None = None,
            tolerance_s: float | None = None,
            skipped: Literal["left_out", "missed"] = "left_out",
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "measure": measure,
                    "reference_box": reference_box,
                    "hypothesis_box": hypothesis_box,
                    "overlap": overlap,
                    "min_overlap": min_overlap,
                    "tolerance_s": tolerance_s,
                    "skipped": skipped,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            measure: Literal["idf1", "swaps", "breaks", "without_track", "frames"] = UNSET,
            reference_box: str | None = UNSET,
            hypothesis_box: str | None = UNSET,
            overlap: Literal["union", "smaller"] = UNSET,
            min_overlap: float | None = UNSET,
            tolerance_s: float | None = UNSET,
            skipped: Literal["left_out", "missed"] = UNSET,
        ) -> "metrics.Tracking":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "measure": measure,
                    "reference_box": reference_box,
                    "hypothesis_box": hypothesis_box,
                    "overlap": overlap,
                    "min_overlap": min_overlap,
                    "tolerance_s": tolerance_s,
                    "skipped": skipped,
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
    @checked("metrics.tracking")
    def tracking(
        reference: Intervals | str | PathLike[str],
        hypothesis: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        measure: Literal["idf1", "swaps", "breaks", "without_track", "frames"],
        reference_box: str | None = None,
        hypothesis_box: str | None = None,
        overlap: Literal["union", "smaller"] = "union",
        min_overlap: float | None = None,
        tolerance_s: float | None = None,
        skipped: Literal["left_out", "missed"] = "left_out",
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Score the tracks of a tool against labeled people: whether each keeps to one person, and a person to
        one track.

        Limits:
            - A swap mixes the data of two people, and a break only splits that of one. `idf1` does not say
              which of the two went wrong: read `swaps` and `breaks` beside it.
            - A break is counted once for each new track. Somebody who goes back and forth between two
              tracks shows only in `idf1`.
            - Boxes that the finder missed count as boxes without a track, and lower `idf1`. To compare
              trackers alone, give all of them the same boxes.
            - The fewer frames a second, the harder it is to follow somebody: compare trackers at one rate.
            - Only labeled frames that the tracker looked at count, unless you set `skipped="missed"`. Label
              frames that the trackers look at. A comparison prints how many each looked at, for which it
              scores each recording a second time.
            - The result's record, under `senselab:validation`, counts: `labeled_frames`, frames with a
              label; `labeled_frames_not_looked_at`, labeled frames that the tool did not look at;
              `frames_without_a_label`, frames of the tool that have no label, which are not scored;
              `boxes_in_them`, labeled boxes in the frames that the tool did not look at; `boxes_ignored`,
              boxes of the tool that count neither as right nor as false.

        Args:
            reference: The labeled boxes, with the number of each one's person in the column `person`.
            hypothesis: The boxes with their tracks, such as `boxes` of `video.track`.

        Outputs:
            metric: How well each track keeps to one person, and each person to one track.

        `senselab.describe("metrics.tracking")` has every setting, with its default and range.

        Run `metrics.Tracking` on the inputs: exactly `metrics.Tracking(model, **params)(...)`.
        """
        return _metrics_Tracking(
            model,
            measure=measure,
            reference_box=reference_box,
            hypothesis_box=hypothesis_box,
            overlap=overlap,
            min_overlap=min_overlap,
            tolerance_s=tolerance_s,
            skipped=skipped,
            backend_params=backend_params,
        )(reference, hypothesis)

    class ResampleError(ConfiguredTask):
        """Score a resampled series against its reference: the relative RMS error.

        The configured, immutable task metrics.resample_error v1 (transform): reference, hypothesis -> metric.
        `help(senselab.metrics.resample_error)` says what it takes and gives and where it fails.
        """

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
        """Score a resampled series against its reference: the relative RMS error.

        Limits:
            - Both series must have the same rate and length.

        Args:
            reference: The series taken as exact.
            hypothesis: The resampled series to score.

        Outputs:
            metric: Relative RMS error of a resampled series against its reference.

        `senselab.describe("metrics.resample_error")` has every setting, with its default and range.

        Run `metrics.ResampleError` on the inputs: exactly `metrics.ResampleError(model, **params)(...)`.
        """
        return _metrics_ResampleError(
            model,
            backend_params=backend_params,
        )(reference, hypothesis)

    class Cca(ConfiguredTask):
        """Score two sets of embeddings of the same items: the mean of their squared canonical correlations, 0
        to 1.

        The configured, immutable task metrics.cca v1 (transform): first, second -> metric.
        `help(senselab.metrics.cca)` says what it takes and gives and where it fails.
        """

        name = "metrics.cca"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            standardize: bool = True,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "standardize": standardize,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            standardize: bool = UNSET,
        ) -> "metrics.Cca":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "standardize": standardize,
                },
            )

        def call(
            self,
            first: object | Absent,
            second: object | Absent,
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "first": first,
                    "second": second,
                },
            )

        def __call__(
            self,
            first: object | Absent,
            second: object | Absent,
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "first": first,
                    "second": second,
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
    @checked("metrics.cca")
    def cca(
        first: object | Absent,
        second: object | Absent,
        *,
        model: ModelRef | str | None = None,
        standardize: bool = True,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Score two sets of embeddings of the same items: the mean of their squared canonical correlations, 0
        to 1.

        Limits:
            - A high value means the sets span alike places, not that the same recording has alike rows: an
              invertible linear mixing of one set leaves the value unchanged, and the sets need not agree on
              any single item.
            - With `n` items, centered data span at most `n - 1` dimensions. If either set varies in all `n
              - 1`, every correlation is 1 by construction, so the task refuses it: give more items. If the
              two ranks sum to more than `n - 1`, at least the excess over `n - 1` correlations are 1 by
              construction; the result carries a note, `correlations_that_are_1_by_construction`, counting
              them, and the value is lifted by them.
            - Unrelated sets do not give 0: they give about the larger of the two ranks divided by `n - 1`,
              such as 0.48 for 400 items of 192 dimensions.
            - A pair with an absent or missing member is left out and counted, `pairs_left_out`. A dimension
              constant over the items, or a sum of others, up to float32 rounding, adds no correlation. A
              set with no varying dimension is refused. The result counts only the pairs scored.
            - The value grows with the ranks fitted, so compare sets with the same number of items and the
              same ranks.
            - The result's record, under `senselab:validation`, counts:
              `correlations_that_are_1_by_construction`, canonical correlations that are 1 by construction,
              because the two ranks sum to more than one less than the number of items; `pairs_left_out`,
              pairs left out because a member is absent or missing.

        Args:
            first: A list of embeddings of the items, each one `Embedding` or many as `EmbeddingRows`, all
                of one space; the rows are read in order, an absent value being one row.
            second: A list of embeddings of the same items, in the same order, with the same number of rows;
                a different space and number of dimensions than `first` are allowed.

        Outputs:
            metric: The mean of the squared canonical correlations of the two sets, over the smaller of the
                two ranks after centering (the number of canonical correlations): the share of the linear
                structure one set shares with the other.

        `senselab.describe("metrics.cca")` has every setting, with its default and range.

        Run `metrics.Cca` on the inputs: exactly `metrics.Cca(model, **params)(...)`.
        """
        return _metrics_Cca(
            model,
            standardize=standardize,
            backend_params=backend_params,
        )(first, second)

    class Cka(ConfiguredTask):
        """Score two sets of embeddings of the same items: their centered kernel alignment, 0 to 1.

        The configured, immutable task metrics.cka v1 (transform): first, second -> metric.
        `help(senselab.metrics.cka)` says what it takes and gives and where it fails.
        """

        name = "metrics.cka"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            kernel: Literal["linear", "rbf"] = "linear",
            rbf_width: float = 1.0,
            standardize: bool = False,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "kernel": kernel,
                    "rbf_width": rbf_width,
                    "standardize": standardize,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            kernel: Literal["linear", "rbf"] = UNSET,
            rbf_width: float = UNSET,
            standardize: bool = UNSET,
        ) -> "metrics.Cka":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "kernel": kernel,
                    "rbf_width": rbf_width,
                    "standardize": standardize,
                },
            )

        def call(
            self,
            first: object | Absent,
            second: object | Absent,
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "first": first,
                    "second": second,
                },
            )

        def __call__(
            self,
            first: object | Absent,
            second: object | Absent,
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "first": first,
                    "second": second,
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
    @checked("metrics.cka")
    def cka(
        first: object | Absent,
        second: object | Absent,
        *,
        model: ModelRef | str | None = None,
        kernel: Literal["linear", "rbf"] = "linear",
        rbf_width: float = 1.0,
        standardize: bool = False,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Score two sets of embeddings of the same items: their centered kernel alignment, 0 to 1.

        Limits:
            - A high value means the items are alike or apart in the same pattern, not that the rows
              themselves are alike: with `standardize` off, a rotation of one set leaves the value
              unchanged, and the sets need not agree on any single item.
            - The RBF value depends on `rbf_width` and on the spread of the rows; report both. With
              `standardize` on, a rotation changes the value.
            - A pair with an absent or missing member is left out and counted, `pairs_left_out`, and a
              dimension constant over the items carries no value. A set with no varying dimension, and fewer
              than three pairs, are refused. The result counts only the pairs scored.
            - This is the plain, biased estimator, not the debiased one, so unrelated sets do not give 0:
              with 32 dimensions, two independent normal sets give about 0.77 at 10 items (5th to 95th
              percentile 0.69 to 0.84, over 2,000 draws) and about 0.14 at 200. Compare sets on the same
              number of items and dimensions.
            - The result's record, under `senselab:validation`, counts: `pairs_left_out`, pairs left out
              because a member is absent or missing.

        Args:
            first: A list of embeddings of the items, each one `Embedding` or many as `EmbeddingRows`, all
                of one space; the rows are read in order, an absent value being one row.
            second: A list of embeddings of the same items, in the same order, with the same number of rows;
                a different space and number of dimensions than `first` are allowed.

        Outputs:
            metric: Centered kernel alignment of the two sets: how alike their rows sit against each other,
                by a linear dot product or an RBF kernel whose squared width is `rbf_width` squared times
                the median squared distance between rows.

        `senselab.describe("metrics.cka")` has every setting, with its default and range.

        Run `metrics.Cka` on the inputs: exactly `metrics.Cka(model, **params)(...)`.
        """
        return _metrics_Cka(
            model,
            kernel=kernel,
            rbf_width=rbf_width,
            standardize=standardize,
            backend_params=backend_params,
        )(first, second)

    class AsrAgreement(ConfiguredTask):
        """Measure how far a `secondary` recognizer's transcript agrees with the `primary` one, without a
        reference.

        The configured, immutable task metrics.asr_agreement v3 (transform): primary, secondary, spans -> recording, by_span.
        `help(senselab.metrics.asr_agreement)` says what it takes and gives and where it fails.
        """

        name = "metrics.asr_agreement"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            filler_words: tuple[str, ...] = UNSET,
            low_confidence_threshold: float = UNSET,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "filler_words": filler_words,
                    "low_confidence_threshold": low_confidence_threshold,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            filler_words: tuple[str, ...] = UNSET,
            low_confidence_threshold: float = UNSET,
        ) -> "metrics.AsrAgreement":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "filler_words": filler_words,
                    "low_confidence_threshold": low_confidence_threshold,
                },
            )

        def call(
            self,
            primary: Transcript | str | PathLike[str],
            secondary: Transcript | str | PathLike[str],
            spans: Intervals | str | PathLike[str] | None = None,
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
            spans: Intervals | str | PathLike[str] | None = None,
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
        spans: Intervals | str | PathLike[str] | None = None,
        *,
        model: ModelRef | str | None = None,
        filler_words: tuple[str, ...] = UNSET,
        low_confidence_threshold: float = UNSET,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Measure how far a `secondary` recognizer's transcript agrees with the `primary` one, without a
        reference.

        Limits:
            - Agreement is not accuracy: no column is an error rate of either transcript, and the predicted
              error rate (`estimate`) is always absent.
            - Measuring by span needs word times in both transcripts, and words are not split by speaker.
            - The default hesitation words and low-confidence threshold come from senselab 1.x and are not
              fitted or checked on any 2.x recognizer.

        Args:
            primary: The transcript whose words are counted.
            secondary: The transcript of another recognizer of the same recording.
            spans: May be left out. Without it, the whole recording is measured (`recording`). The spans to
                measure one by one (`by_span`), such as speaker turns.

        Outputs:
            recording: The word count of each transcript, the primary scored against the secondary
                (`inter_system_wer`), the word edits over the longer count (`inter_system_disagreement`) and
                the primary's word confidences, over the whole recording.
            by_span: The word count of each transcript, the primary scored against the secondary
                (`inter_system_wer`), the word edits over the longer count (`inter_system_disagreement`) and
                the primary's word confidences, over the words of each span you give, such as a speaker
                turn.

        `senselab.describe("metrics.asr_agreement")` has every setting, with its default and range.

        Run `metrics.AsrAgreement` on the inputs: exactly `metrics.AsrAgreement(model, **params)(...)`.
        """
        return _metrics_AsrAgreement(
            model,
            filler_words=filler_words,
            low_confidence_threshold=low_confidence_threshold,
            backend_params=backend_params,
        )(primary, secondary, spans)

    class ExpectedWords(ConfiguredTask):
        """Compare a `said` transcript with an `expected` text, word by word.

        The configured, immutable task metrics.expected_words v1 (transform): said, expected -> words.
        `help(senselab.metrics.expected_words)` says what it takes and gives and where it fails.
        """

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
        """Compare a `said` transcript with an `expected` text, word by word.

        Limits:
            - The table compares the transcript, not the speech: a mistake of the recognizer looks like one
              of the reader, and a recognizer that tidies speech hides repetitions.
            - The words of all speakers count, an examiner's too, so give the transcript of one speaker.
            - Only the words are compared. Their times decide nothing, so a pause does not change which word
              counts.
            - The words are matched with the fewest edits (words replaced, left out, or added), and of these
              matches with the most words as expected. If the whole text was said in order, every word is
              `as_expected`, each the first time it can be, and all else is `added`: of `I went, I went
              home` for `I went home` the first `I went` counts. Of one word said several times in a row the
              first counts. Of two words that changed places the one said first is `as_expected`, and the
              other is both `left_out` and `added`.
            - A text read twice therefore shows the first reading, and the second as `added`. If the second
              reading has no mistake, a word that was wrong in the first is taken from the next place it is
              said, and the words after it from there on; the wrong word is then `added`, not `replaced`.
              With mistakes in both, the words shown can come from either. To judge each reading, cut the
              recording between them.
            - Of a text read in part the rest is `left_out`. Whether enough was read is your rule, from the
              counts.
            - Fillers such as `um`, words broken off, and what a recognizer writes in brackets are words
              like any other: most are `added`, but one said where an expected word is missing stands as its
              replacement. Of several words said at one place the first is shown as the replacement: of `the
              um dog sat` for `the cat sat`, `cat` is `replaced` by `um`, with its time, and `dog` is
              `added`.
            - A number written `20` and `twenty`, or two spellings of a word, are different words, and so
              are `cowshed` and `cow shed`, `dont` and `don't`, and `cafe` and `café`. Case and punctuation
              do not count.
            - Signs are ignored: `-5` and `5%` are the word `5`, so of `5 percent off`, said as `5% off`,
              `percent` is `left_out`.
            - In scripts written without spaces each letter is a word, with the time of the transcript's
              word it is part of. So are the parts of a compound such as `ice-cream`.
            - The rate from the counts can differ from that of `metrics.wer`, which always takes `cowshed`
              and `cow shed` as equal. By default it also rewrites English numbers and spellings and leaves
              out fillers; with `normalise="none"` it counts a difference in case or punctuation as an
              error.
            - An hour of speech, 9,000 words, takes about 5 seconds and 0.1 GB of memory; both grow with the
              square of the length.

        Args:
            said: The transcript of what was said.
            expected: The text that should have been said, such as a reading passage.

        Outputs:
            words: What was said of each expected word (`status`): it was said `as_expected`, `replaced` by
                another word, or `left_out`. A said word that stands for no expected one is `added`.
                `expected` and `said` are the two words, and `span` is when the word was said.

        `senselab.describe("metrics.expected_words")` has every setting, with its default and range.

        Run `metrics.ExpectedWords` on the inputs: exactly `metrics.ExpectedWords(model, **params)(...)`.
        """
        return _metrics_ExpectedWords(
            model,
            backend_params=backend_params,
        )(said, expected)


class multimodal:
    """The `multimodal.*` tasks."""

    class Demux(ConfiguredTask):
        """The audio of a video, on the video's clock.

        The configured, immutable task multimodal.demux v2 (transform): video -> audio.
        `help(senselab.multimodal.demux)` says what it takes and gives and where it fails.
        """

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
        """The audio of a video, on the video's clock.

        Limits:
            - A video with no audio stream gives an `Absent` audio, marked with its cause.
            - Of several sound tracks the first that can be decoded is taken, unless `stream` names one. The
              lineage of the result says which it was.
            - Of a clip only its own part of the sound is held in memory. PCM, FLAC and ALAC in MP4, MOV and
              M4A are read from there, and PCM in AVI. AAC, Opus, MP3 and other sound, and all sound in MKV,
              WebM and other files, is decoded from the start of the file, so a clip late in a long file
              costs the decoding up to its end.
            - For many clips of one long file, take the sound of the whole video once and cut it with
              `signal.crop`.

        Args:
            video: The video whose sound to take.

        Outputs:
            audio: The soundtrack of a video.

        `senselab.describe("multimodal.demux")` has every setting, with its default and range.

        Run `multimodal.Demux` on the inputs: exactly `multimodal.Demux(model, **params)(...)`.
        """
        return _multimodal_Demux(
            model,
            stream=stream,
            backend_params=backend_params,
        )(video)


class signal:
    """The `signal.*` tasks."""

    class Resample(ConfiguredTask):
        """Resample a regularly sampled series to `target_rate`, keeping its channels and gain.

        The configured, immutable task signal.resample v5 (transform): series -> series.
        `help(senselab.signal.resample)` says what it takes and gives and where it fails.
        """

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
        """Resample a regularly sampled series to `target_rate`, keeping its channels and gain.

        Limits:
            - Downsampling removes everything above half the new rate.

        Args:
            series: The sound or other evenly sampled series to resample.

        Outputs:
            series: The series at a new sampling rate.

        `senselab.describe("signal.resample")` has every setting, with its default and range.

        Run `signal.Resample` on the inputs: exactly `signal.Resample(model, **params)(...)`.
        """
        return _signal_Resample(
            model,
            target_rate=target_rate,
            backend_params=backend_params,
        )(series)

    class Pad(ConfiguredTask):
        """A regularly sampled series with zeros added at one end to last `length_s`, and an `Intervals` of the
        zeros.

        The configured, immutable task signal.pad v1 (transform): series -> padded, added.
        `help(senselab.signal.pad)` says what it takes and gives and where it fails.
        """

        name = "signal.pad"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            length_s: float,
            side: Literal["right", "left"] = "right",
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "length_s": length_s,
                    "side": side,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            length_s: float = UNSET,
            side: Literal["right", "left"] = UNSET,
        ) -> "signal.Pad":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "length_s": length_s,
                    "side": side,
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
    @checked("signal.pad")
    def pad(
        series: RegularSeries | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        length_s: float,
        side: Literal["right", "left"] = "right",
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """A regularly sampled series with zeros added at one end to last `length_s`, and an `Intervals` of the
        zeros.

        Limits:
            - Added zeros are silence that was not recorded: leave out `added` when measuring levels or
              pauses.
            - With `side="left"` the recording starts later in the result, where `added` ends.
            - A longer recording is not cut; use `signal.crop`.

        Args:
            series: The sound or other evenly sampled series to make longer.

        Outputs:
            padded: The series with zeros added at one end, so that it lasts `length_s`.
            added: The stretch of added zeros, on the timeline of `padded`; empty when nothing was added.

        `senselab.describe("signal.pad")` has every setting, with its default and range.

        Run `signal.Pad` on the inputs: exactly `signal.Pad(model, **params)(...)`.
        """
        return _signal_Pad(
            model,
            length_s=length_s,
            side=side,
            backend_params=backend_params,
        )(series)

    class Concatenate(ConfiguredTask):
        """Regularly sampled series joined in time in the order of the list, and an `Intervals` of where each
        one is.

        The configured, immutable task signal.concatenate v1 (transform): series -> joined, extents.
        `help(senselab.signal.concatenate)` says what it takes and gives and where it fails.
        """

        name = "signal.concatenate"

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
        ) -> "signal.Concatenate":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {},
            )

        def call(
            self,
            series: object,
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "series": series,
                },
            )

        def __call__(
            self,
            series: object,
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
    @checked("signal.concatenate")
    def concatenate(
        series: object,
        *,
        model: ModelRef | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Regularly sampled series joined in time in the order of the list, and an `Intervals` of where each
        one is.

        Limits:
            - Time that passed between two recordings is not kept: the next one starts right after the last
              sample.
            - All inputs have one sampling rate and the same channels; use `signal.resample` or
              `signal.channels` first.
            - Sound can jump where two recordings meet, which can be heard as a click.

        Args:
            series: The sounds or other evenly sampled series to join, in the order they follow one another.

        Outputs:
            joined: The series one after another, on a new timeline from zero.
            extents: Where each input is in `joined`, one interval for each in the order given, labeled with
                its position from 0. In a pipeline over the records of each person (`over="person"`), the
                inputs are in the order of the record ids sorted as text, not in that of the dataset:
                `take1`, `take10`, `take2`. Name them `take01`, `take02`, `take10` to have them in the order
                of the takes. For each `group, _` of `results.groups["person"]`, `group.records[position]`
                is the record at a position of that person's list.

        `senselab.describe("signal.concatenate")` has every setting, with its default and range.

        Run `signal.Concatenate` on the inputs: exactly `signal.Concatenate(model, **params)(...)`.
        """
        return _signal_Concatenate(
            model,
            backend_params=backend_params,
        )(series)

    class Stack(ConfiguredTask):
        """Regularly sampled series as the channels of one series, for example one microphone for each speaker.

        The configured, immutable task signal.stack v1 (transform): series -> stacked.
        `help(senselab.signal.stack)` says what it takes and gives and where it fails.
        """

        name = "signal.stack"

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
        ) -> "signal.Stack":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {},
            )

        def call(
            self,
            series: object,
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "series": series,
                },
            )

        def __call__(
            self,
            series: object,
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
    @checked("signal.stack")
    def stack(
        series: object,
        *,
        model: ModelRef | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Regularly sampled series as the channels of one series, for example one microphone for each speaker.

        Limits:
            - The first samples are taken as one instant. Inputs whose absolute starts are known and more
              than half a sample apart are refused: cut them to one start with `signal.crop`, or give them
              without a start. A file has no known start, nor has a clip of one.
            - Two devices rarely start or run exactly together, and without known starts nothing is refused;
              `signal.synchronize` measures by how much.
            - Inputs of other rates or lengths are refused: use `signal.resample`, and `signal.crop` or
              `signal.pad`.
            - The three axes of two accelerometers cannot be stacked: an accelerometer has one or three
              channels.

        Args:
            series: The sounds or other evenly sampled series that were recorded together, in the order
                wanted.

        Outputs:
            stacked: One series with every channel of every input. A channel is named by the position of its
                input in the list and its own name: `1:ch0` is `ch0` of the second. In a pipeline over the
                records of each person (`over="person"`), the inputs are in the order of the record ids
                sorted as text, not in that of the dataset: `take1`, `take10`, `take2`. Name them `take01`,
                `take02`, `take10` to have them in the order of the takes. For each `group, _` of
                `results.groups["person"]`, `group.records[position]` is the record at a position of that
                person's list.

        `senselab.describe("signal.stack")` has every setting, with its default and range.

        Run `signal.Stack` on the inputs: exactly `signal.Stack(model, **params)(...)`.
        """
        return _signal_Stack(
            model,
            backend_params=backend_params,
        )(series)

    class Mix(ConfiguredTask):
        """Regularly sampled series, each times its gain, summed into one channel, for example a voice and a
        noise.

        The configured, immutable task signal.mix v1 (transform): series -> mixed.
        `help(senselab.signal.mix)` says what it takes and gives and where it fails.
        """

        name = "signal.mix"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            gains: tuple[float, ...] | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "gains": gains,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            gains: tuple[float, ...] | None = UNSET,
        ) -> "signal.Mix":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "gains": gains,
                },
            )

        def call(
            self,
            series: object,
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "series": series,
                },
            )

        def __call__(
            self,
            series: object,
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
    @checked("signal.mix")
    def mix(
        series: object,
        *,
        model: ModelRef | str | None = None,
        gains: tuple[float, ...] | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Regularly sampled series, each times its gain, summed into one channel, for example a voice and a
        noise.

        Limits:
            - A sum of sound can be above full scale. It is kept as it is: `signal.qc` gives the share of
              such samples, and `write_audio` refuses to write them until you say how.
            - `gains` are factors, not a signal-to-noise ratio, which also depends on how loud each input
              is.
            - The first samples are taken as one instant. Inputs whose absolute starts are known and more
              than half a sample apart are refused: cut them to one start with `signal.crop`, or give them
              without a start. A file has no known start, nor has a clip of one.
            - Inputs of other rates or lengths are refused: use `signal.resample`, and `signal.crop` or
              `signal.pad`.
            - An input of several channels is refused: use `signal.channels` first.

        Args:
            series: The sounds or other evenly sampled series to add up, of one channel each.

        Outputs:
            mixed: The sum in one channel, on the timeline of the first input. `gains` go by the position of
                an input in the list. In a pipeline over the records of each person (`over="person"`), the
                inputs are in the order of the record ids sorted as text, not in that of the dataset:
                `take1`, `take10`, `take2`. Name them `take01`, `take02`, `take10` to have them in the order
                of the takes. For each `group, _` of `results.groups["person"]`, `group.records[position]`
                is the record at a position of that person's list.

        `senselab.describe("signal.mix")` has every setting, with its default and range.

        Run `signal.Mix` on the inputs: exactly `signal.Mix(model, **params)(...)`.
        """
        return _signal_Mix(
            model,
            gains=gains,
            backend_params=backend_params,
        )(series)

    class Channels(ConfiguredTask):
        """Apply a channel operation to a regularly sampled series, keeping its rate and class.

        The configured, immutable task signal.channels v2 (transform): series -> channels.
        `help(senselab.signal.channels)` says what it takes and gives and where it fails.
        """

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
        """Apply a channel operation to a regularly sampled series, keeping its rate and class.

        Limits:
            - Mixing two microphones can cancel or blur sound picked up at different delays.

        Args:
            series: The sound or other evenly sampled series whose channels to pick or combine.

        Outputs:
            channels: One channel mixed from several (mean or vector magnitude), or re-referenced channels.

        `senselab.describe("signal.channels")` has every setting, with its default and range.

        Run `signal.Channels` on the inputs: exactly `signal.Channels(model, **params)(...)`.
        """
        return _signal_Channels(
            model,
            op=op,
            channels=channels,
            backend_params=backend_params,
        )(series)

    class MaskByLabel(ConfiguredTask):
        """Give each label of `spans` a channel of a one-channel series: the series inside its spans, silence
        outside.

        The configured, immutable task signal.mask_by_label v1 (transform): series, spans -> masked.
        `help(senselab.signal.mask_by_label)` says what it takes and gives and where it fails.
        """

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
        """Give each label of `spans` a channel of a one-channel series: the series inside its spans, silence
        outside.

        Limits:
            - A mask separates no sources: where labels overlap, each of their channels holds the mixed
              signal.
            - The whole signal is held in memory, once for each channel, so memory grows with its length.

        Args:
            series: The series to divide, one channel.
            spans: Who or what is heard when: spans with a label, such as the speaker turns of
                `audio.diarize`.

        Outputs:
            masked: One channel per label: the signal inside that label's spans, silence outside.

        `senselab.describe("signal.mask_by_label")` has every setting, with its default and range.

        Run `signal.MaskByLabel` on the inputs: exactly `signal.MaskByLabel(model, **params)(...)`.
        """
        return _signal_MaskByLabel(
            model,
            labels=labels,
            top_k=top_k,
            ramp_s=ramp_s,
            backend_params=backend_params,
        )(series, spans)

    class Filter(ConfiguredTask):
        """Filter each channel of a regularly sampled series, in zero phase, keeping its rate and class.

        The configured, immutable task signal.filter v1 (transform): series -> filtered.
        `help(senselab.signal.filter)` says what it takes and gives and where it fails.
        """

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
        """Filter each channel of a regularly sampled series, in zero phase, keeping its rate and class.

        Limits:
            - Filtering changes the signal that voice measures are computed from; record the settings used.

        Args:
            series: The sound or other evenly sampled series to filter.

        Outputs:
            filtered: The series filtered (low-pass, high-pass, band-pass, notch or detrend) without
                shifting it in time.

        `senselab.describe("signal.filter")` has every setting, with its default and range.

        Run `signal.Filter` on the inputs: exactly `signal.Filter(model, **params)(...)`.
        """
        return _signal_Filter(
            model,
            kind=kind,
            cutoff_hz=cutoff_hz,
            order=order,
            backend_params=backend_params,
        )(series)

    class GroupEmbeddings(ConfiguredTask):
        """Group `embeddings` by the `band` you give: cosines under its first number are unlike, from its
        second on alike.

        The configured, immutable task signal.group_embeddings v2 (transform): embeddings -> groups.
        `help(senselab.signal.group_embeddings)` says what it takes and gives and where it fails.
        """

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
        """Group `embeddings` by the `band` you give: cosines under its first number are unlike, from its
        second on alike.

        Limits:
            - Set `band`, two similarities, for your model; no model has a packaged value yet.
              `sl.evaluation.choose_band` suggests one from people you know, at least three with two
              recordings each. It names the two people who are most alike and the similarity at which they
              are joined. People more alike than these two may be merged. Include relatives if you study
              families: with only strangers known, people of a family were merged in 26.7 % of the runs of a
              simulation, no better than with a fixed band of 0.4 to 0.6.
            - With relatives known they were merged in 2.1 % of the runs, when the new people were about as
              alike as the known ones. More alike people are merged far more often. In a small check with
              known people 0.7 alike and three in ten turns very noisy, new people were merged in 1 of 116
              sets when they were 0.7 alike too, in 50 when 0.8 and in 115 when 0.9. Alike is before the
              noise here: the similarities measured between their recordings were 0.46, 0.53 and 0.60.
            - One person had two groups in 9.8 % of the runs: look at `may_be_one`. `choose_band` gives no
              band in about a third of the cases where one could work, and then says who overlaps and what
              to do. It names recordings to listen to, for a wrong name, noise or a second voice. A run
              counts as merged when more than 2 % of the turns are in another person's group. All of this is
              on made-up vectors, not on real voices or faces.
            - To choose by hand, group the known people with several second numbers. Take a `band` at which
              no two of them share a label, and of several such bands the one that leaves the fewest of them
              without a label. Do not take it from the similarities of all pairs: many pairs of unlike
              people hide the few that are alike. Either way, check the groups on recordings that you kept
              back.
            - A `band` that is too low merges people into one group. One that is too high splits a person or
              leaves many embeddings out as `small-group`, which does not mean that the recordings are bad.
            - A value is for one model. Centered embeddings and those of another model need their own.
            - Faces that are small, cut by the edge, turned or blurred can end in another person's group.
              Leave out the small and the cut ones first, by the `face_height_read` and the box that
              `video.face_embeddings` gives, as its example does.
            - The grouping was tested on made-up vectors only, never on real voices or faces, of adults or
              of children.
            - People who look or sound alike, such as parents, children and siblings, can end in one group,
              and no line says so. A `lowest_similarity` under the first number of `band` says that two
              members are unlike. That there is none does not mean one person: on made-up vectors, with a
              band around the threshold, it missed the one mixed group.
            - On made-up vectors, two people were in one group at a band of 0.4 to 0.6 when the mean
              similarity between their recordings was 0.64, against 0.80 between those of one person, with
              6, 20 or 50 turns alike. At 0.4 to 0.7 they were not. Where three in ten turns were noisy, the
              mean was 0.54, and they were normally in one group all the same. A person with 6 of 185 turns
              whose recordings were 0.48 like another's was `left_out`, not merged; with 20 turns they had a
              group.
            - `may_be_one` lists the closest pairs of groups. Listen to or look at both; do not merge
              automatically.
            - A child's voice and face change. One child can become two groups, or join a sibling; this was
              not tested. Group recordings of about one age, and check by hand.
            - Small groups are often short or noisy samples, but also people who appear briefly.
              `min_group_fraction` leaves them out; with 0, each counts as a group.
            - `label` is empty for the rows that are `unsure` or `left_out`, and `sizes` does not count
              them.
            - One embedding of a recording with several speakers is a mixture of them. Cut the recording
              into turns first, as the second example does.
            - Labels are local to one list: P0 of one family, or of one call, is not P0 of another. A
              pipeline that gathers turns without `over` groups within each recording.
            - In a pipeline, a recording that fails blocks the group it is in. `results.failures` names it:
              take it out of the dataset and run again.
            - If the turns or the embedding of one recording could not be made at that time, its whole group
              is absent with that cause. Run again.
            - Embeddings that can identify a person are identifying data, and the groups link the recordings
              of one person. Labels beside file names show who was where.

        Args:
            embeddings: The embeddings to group, all of one model: one per recording, or many rows from one
                recording.

        Outputs:
            groups: The group of each embedding, such as one per person: `label` where it is clearly in one,
                else a `status` of `unsure` or `left_out` with its `reason`. `nearest` and `second_nearest`
                name the two closest groups and do not say that the embedding is in them.

        `senselab.describe("signal.group_embeddings")` has every setting, with its default and range.

        Run `signal.GroupEmbeddings` on the inputs: exactly `signal.GroupEmbeddings(model, **params)(...)`.
        """
        return _signal_GroupEmbeddings(
            model,
            band=band,
            min_group_fraction=min_group_fraction,
            max_clustered=max_clustered,
            max_pairs=max_pairs,
            backend_params=backend_params,
        )(embeddings)

    class Reduce(ConfiguredTask):
        """Reduce `embeddings` of one space together to fewer dimensions, by principal components.

        The configured, immutable task signal.reduce v1 (transform): embeddings -> reduced.
        `help(senselab.signal.reduce)` says what it takes and gives and where it fails.
        """

        name = "signal.reduce"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            method: Literal["pca"] = "pca",
            n_components: int = 2,
            scale: bool = False,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "method": method,
                    "n_components": n_components,
                    "scale": scale,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            method: Literal["pca"] = UNSET,
            n_components: int = UNSET,
            scale: bool = UNSET,
        ) -> "signal.Reduce":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "method": method,
                    "n_components": n_components,
                    "scale": scale,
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
    @checked("signal.reduce")
    def reduce(
        embeddings: object | Absent,
        *,
        model: ModelRef | str | None = None,
        method: Literal["pca"] = "pca",
        n_components: int = 2,
        scale: bool = False,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Reduce `embeddings` of one space together to fewer dimensions, by principal components.

        Limits:
            - The vectors are centred on their mean: PCA is about the variance around it.
            - `scale` is off, so a dimension with a larger spread takes more of the result; set it to scale
              each dimension to equal variance first.
            - The sign of each component is fixed so its first largest loading is positive, so the same
              input gives the same result on every computer.
            - When two components explain the same share, any turn of those two axes fits equally well, so
              their individual scores can differ between runs or computers, though the shares and the space
              they span do not.
            - `n_components` is at most the number of directions the centred vectors vary in, up to float32
              rounding: no more than one less than the number of vectors, or than the number of dimensions.
              More is refused, with the number that is possible.
            - A row without an embedding stays in place as a NaN row and does not take part in the fit. An
              empty list, or present values with no row that has a vector, is refused. With every value
              absent, the result is an absence.
            - A dimension that is constant up to rounding holds no variance, so it adds no direction. With
              `scale` it is refused, because it has no spread to scale. Vectors that are all the same have
              no variance to explain and are refused.
            - Vectors of different models or of different lengths are refused: all of one space and one
              size.
            - The fit cannot be applied to new vectors: reduce everything you compare in one call. Vectors
              from another fit have another `space`.
            - Reduced vectors can still identify a person: treat them as embeddings, which are identifying
              data.
            - Only PCA is here. t-SNE and UMAP are not here.

        Args:
            embeddings: The embeddings to reduce together, all of one model: one per recording, or many rows
                from one recording. Give one group at a time: the components are of the group given, and
                vectors reduced apart are not comparable.

        Outputs:
            reduced: Each embedding in fewer dimensions, by principal components, in the order given:
                `source` is the place of its value in the list, from 0, and `row` its row in that value,
                always 0 for an `Embedding`. `explained_variance_ratio` holds, one per component, the share
                of the variance of all dimensions of the vectors that were reduced that the component
                explains. `space` names the fit, from the input space and the digest of the fit.

        `senselab.describe("signal.reduce")` has every setting, with its default and range.

        Run `signal.Reduce` on the inputs: exactly `signal.Reduce(model, **params)(...)`.
        """
        return _signal_Reduce(
            model,
            method=method,
            n_components=n_components,
            scale=scale,
            backend_params=backend_params,
        )(embeddings)

    class Rescale(ConfiguredTask):
        """Convert every channel of a regularly sampled series to `to_units`, keeping its rate and class.

        The configured, immutable task signal.rescale v1 (transform): series -> rescaled.
        `help(senselab.signal.rescale)` says what it takes and gives and where it fails.
        """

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
        """Convert every channel of a regularly sampled series to `to_units`, keeping its rate and class.

        Limits:
            - Only units of one family convert; full-scale audio has no physical unit.

        Args:
            series: The evenly sampled series whose units to convert.

        Outputs:
            rescaled: The series converted to other units of the same kind.

        `senselab.describe("signal.rescale")` has every setting, with its default and range.

        Run `signal.Rescale` on the inputs: exactly `signal.Rescale(model, **params)(...)`.
        """
        return _signal_Rescale(
            model,
            to_units=to_units,
            backend_params=backend_params,
        )(series)

    class Crop(ConfiguredTask):
        """Cut a series or a video at `spans`: one element per interval, in interval order, of the input's
        class.

        The configured, immutable task signal.crop v4 (transform): series, spans -> clips, extents.
        `help(senselab.signal.crop)` says what it takes and gives and where it fails.
        """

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
        """Cut a series or a video at `spans`: one element per interval, in interval order, of the input's
        class.

        Limits:
            - An interval outside the recording is refused.
            - A clip of a damaged video file can show wrong pictures, with nothing to mark it.

        Args:
            series: The sound, other series, or video to cut.
            spans: The parts to cut out, on its clock.

        Outputs:
            clips: One piece of the recording or video per interval, each on its own timeline from zero.
            extents: The intervals actually cut, to put results back in place with `signal.place`.

        `senselab.describe("signal.crop")` has every setting, with its default and range.

        Run `signal.Crop` on the inputs: exactly `signal.Crop(model, **params)(...)`.
        """
        return _signal_Crop(
            model,
            pad_s=pad_s,
            backend_params=backend_params,
        )(series, spans)

    class Place(ConfiguredTask):
        """Join timed results, one per span of `spans`, with each result's times moved by its span's start.

        The configured, immutable task signal.place v3 (transform): elements, spans -> placed, absent.
        `help(senselab.signal.place)` says what it takes and gives and where it fails.
        """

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
        """Join timed results, one per span of `spans`, with each result's times moved by its span's start.

        Limits:
            - Takes the `extents` of `signal.crop`, in order.
            - Transcripts whose languages differ join to one whose language is `und`, which `audio.align`
              refuses. A short clip is easily heard in a wrong language, so give `language` to
              `audio.speech_to_text`.
            - A clip without a result adds nothing to `placed`; read `absent` to tell it from a clip where
              nothing was found.

        Args:
            elements: The results of the parts, one per span, with times from the start of each part.
            spans: Where each part starts in the recording: the `extents` of `signal.crop`.

        Outputs:
            placed: Results computed on clips, joined back on the original recording's timeline.
            absent: The spans whose clip gave no result, each labeled with why; empty when every clip did.

        `senselab.describe("signal.place")` has every setting, with its default and range.

        Run `signal.Place` on the inputs: exactly `signal.Place(model, **params)(...)`.
        """
        return _signal_Place(
            model,
            backend_params=backend_params,
        )(elements, spans)

    class MergeWindows(ConfiguredTask):
        """Join the intervals or the events found in overlapping windows into one result on the windows' clock.

        The configured, immutable task signal.merge_windows v2 (transform): elements, windows -> merged, absent.
        `help(senselab.signal.merge_windows)` says what it takes and gives and where it fails.
        """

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
        """Join the intervals or the events found in overlapping windows into one result on the windows' clock.

        Limits:
            - Spans or instants of one label closer than `gap_s` are merged, so two nearby events may become
              one.
            - `agreement` says how far the windows agree, and is no confidence of a model. It is 1 where one
              window alone covers an event, so it means little where windows do not overlap. A long event
              can score 1 although windows over it found nothing, so compare the scores of events no longer
              than a window.
            - Without `score`, scores of the pieces are left out.
            - A window without a result adds nothing to `merged`; read `absent` to tell it from a window
              where nothing was found.

        Args:
            elements: The intervals or events found in each window, with times from its start.
            windows: The windows, one per element: the `extents` of `signal.crop`.

        Outputs:
            merged: Intervals or events found in overlapping windows, joined into one result on the whole
                recording's timeline. Spans of one label that overlap or lie at most `gap_s` apart are
                chained into one; a chain of events is one event at its first time; a chain shorter than
                `min_duration_s` is dropped. With `score`, each has a score: `agreement` is the number of
                windows that hold a piece of it, divided by the number of windows with a result that cover
                its middle, at most 1; `max` and `mean` join the scores of its pieces, however long each is.
            absent: The windows without a result, each labeled with why; empty when every window has one.

        `senselab.describe("signal.merge_windows")` has every setting, with its default and range.

        Run `signal.MergeWindows` on the inputs: exactly `signal.MergeWindows(model, **params)(...)`.
        """
        return _signal_MergeWindows(
            model,
            gap_s=gap_s,
            min_duration_s=min_duration_s,
            score=score,
            backend_params=backend_params,
        )(elements, windows)

    class Envelope(ConfiguredTask):
        """The amplitude envelope of every channel of a regularly sampled series, at its rate and on its clock.

        The configured, immutable task signal.envelope v4 (transform): series -> envelope.
        `help(senselab.signal.envelope)` says what it takes and gives and where it fails.
        """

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
        """The amplitude envelope of every channel of a regularly sampled series, at its rate and on its clock.

        Limits:
            - Full-scale dB depends on recording gain; it is not sound pressure level.
            - The result is not a sound: tasks for sound, `write_audio`, and listening pages do not take it.

        Args:
            series: The sound or other evenly sampled series.

        Outputs:
            envelope: How loud the signal is over time (Hilbert or RMS envelope), optionally in dB relative
                to full scale.

        `senselab.describe("signal.envelope")` has every setting, with its default and range.

        Run `signal.Envelope` on the inputs: exactly `signal.Envelope(model, **params)(...)`.
        """
        return _signal_Envelope(
            model,
            method=method,
            smooth_s=smooth_s,
            units=units,
            backend_params=backend_params,
        )(series)

    class Windows(ConfiguredTask):
        """Windows of `length_s` every `hop_s` from the start of a series or a video, as intervals on its
        clock.

        The configured, immutable task signal.windows v2 (transform): series -> windows.
        `help(senselab.signal.windows)` says what it takes and gives and where it fails.
        """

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
        """Windows of `length_s` every `hop_s` from the start of a series or a video, as intervals on its
        clock.

        Limits:
            - The last partial window follows the `tail` rule.

        Args:
            series: The sound, other series, or video to divide.

        Outputs:
            windows: Fixed-length windows across a recording or video.

        `senselab.describe("signal.windows")` has every setting, with its default and range.

        Run `signal.Windows` on the inputs: exactly `signal.Windows(model, **params)(...)`.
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

    class Segment(ConfiguredTask):
        """Pieces of a regular series of at most `max_s`, cut at pauses, as intervals on its clock.

        The configured, immutable task signal.segment v1 (transform): series -> segments.
        `help(senselab.signal.segment)` says what it takes and gives and where it fails.
        """

        name = "signal.segment"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            max_s: float,
            threshold: float,
            min_pause_s: float = 0.2,
            frame_s: float = 0.02,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "max_s": max_s,
                    "threshold": threshold,
                    "min_pause_s": min_pause_s,
                    "frame_s": frame_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            max_s: float = UNSET,
            threshold: float = UNSET,
            min_pause_s: float = UNSET,
            frame_s: float = UNSET,
        ) -> "signal.Segment":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "max_s": max_s,
                    "threshold": threshold,
                    "min_pause_s": min_pause_s,
                    "frame_s": frame_s,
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
    @checked("signal.segment")
    def segment(
        series: RegularSeries | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        max_s: float,
        threshold: float,
        min_pause_s: float = 0.2,
        frame_s: float = 0.02,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Pieces of a regular series of at most `max_s`, cut at pauses, as intervals on its clock.

        Limits:
            - A pause is a run of at least `min_pause_s` with RMS level over `frame_s` below `threshold` in
              every channel; the cut is the middle of the last pause within `max_s` of the previous cut.
            - Where no pause fits, the cut is the quietest sample in the second half of the longest piece.
            - `threshold` is in the series' units, so it depends on the recording's gain.
            - A series with no samples, or a `max_s` shorter than one sample, is refused.
            - The result's record, under `senselab:validation`, counts: `forced_cuts`, cuts at the quietest
              point in a stretch without a pause that fits, where no pause fit in the longest piece.

        Args:
            series: The sound or other evenly sampled series to divide.

        Outputs:
            segments: Pieces of at most `max_s`, covering the series in order.

        `senselab.describe("signal.segment")` has every setting, with its default and range.

        Run `signal.Segment` on the inputs: exactly `signal.Segment(model, **params)(...)`.
        """
        return _signal_Segment(
            model,
            max_s=max_s,
            threshold=threshold,
            min_pause_s=min_pause_s,
            frame_s=frame_s,
            backend_params=backend_params,
        )(series)

    class Spectrum(ConfiguredTask):
        """Spectral measures of each window of a regularly sampled series, as value columns of the windows.

        The configured, immutable task signal.spectrum v3 (transform): series, spans -> measures.
        `help(senselab.signal.spectrum)` says what it takes and gives and where it fails.
        """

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
        """Spectral measures of each window of a regularly sampled series, as value columns of the windows.

        Limits:
            - Band power is in the samples' units, so it depends on recording gain.

        Args:
            series: The sound or other evenly sampled series to measure.
            spans: The windows to measure, as `signal.windows` gives them.

        Outputs:
            measures: Spectral measures per window: band power, roll-off, dominant frequency, spectral
                entropy.

        `senselab.describe("signal.spectrum")` has every setting, with its default and range.

        Run `signal.Spectrum` on the inputs: exactly `signal.Spectrum(model, **params)(...)`.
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

    class Spectrogram(ConfiguredTask):
        """Power spectra of each centred frame of a regular series, as value columns of the frames.

        The configured, immutable task signal.spectrogram v1 (transform): series -> spectrogram.
        `help(senselab.signal.spectrogram)` says what it takes and gives and where it fails.
        """

        name = "signal.spectrogram"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            scale: Literal["linear", "mel", "mfcc"] = "linear",
            frame_s: float | None = None,
            win_s: float | None = None,
            hop_s: float | None = None,
            n_mels: int = 128,
            n_mfcc: int = 40,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "scale": scale,
                    "frame_s": frame_s,
                    "win_s": win_s,
                    "hop_s": hop_s,
                    "n_mels": n_mels,
                    "n_mfcc": n_mfcc,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            scale: Literal["linear", "mel", "mfcc"] = UNSET,
            frame_s: float | None = UNSET,
            win_s: float | None = UNSET,
            hop_s: float | None = UNSET,
            n_mels: int = UNSET,
            n_mfcc: int = UNSET,
        ) -> "signal.Spectrogram":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "scale": scale,
                    "frame_s": frame_s,
                    "win_s": win_s,
                    "hop_s": hop_s,
                    "n_mels": n_mels,
                    "n_mfcc": n_mfcc,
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
    @checked("signal.spectrogram")
    def spectrogram(
        series: RegularSeries | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        scale: Literal["linear", "mel", "mfcc"] = "linear",
        frame_s: float | None = None,
        win_s: float | None = None,
        hop_s: float | None = None,
        n_mels: int = 128,
        n_mfcc: int = 40,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Power spectra of each centred frame of a regular series, as value columns of the frames.

        Limits:
            - `linear` and `mel` power is in the samples' units, so it depends on recording gain.
            - Frames at the ends are reflected, so they read the sound mirrored.
            - A mel band holding no bin is zeros, as in torchaudio, and the result's notes count them; fewer
              `n_mels` or a longer `frame_s` fills them.
            - All frames of all channels are held in memory, about 3 to 4 GiB for an hour of one channel at
              16 kHz.
            - `mfcc` floors mel power at 1e-10, then at 80 dB below the highest value in each channel.
            - A series too short to reflect a window is refused.
            - The result's record, under `senselab:validation`, counts: `empty_mel_bands`, mel bands that
              hold no FFT bin and are zero in every frame.

        Args:
            series: The sound or other evenly sampled series to transform.

        Outputs:
            spectrogram: Power per frame: bins (`linear`), mel bands (`mel`) or MFCC coefficients (`mfcc`).

        `senselab.describe("signal.spectrogram")` has every setting, with its default and range.

        Run `signal.Spectrogram` on the inputs: exactly `signal.Spectrogram(model, **params)(...)`.
        """
        return _signal_Spectrogram(
            model,
            scale=scale,
            frame_s=frame_s,
            win_s=win_s,
            hop_s=hop_s,
            n_mels=n_mels,
            n_mfcc=n_mfcc,
            backend_params=backend_params,
        )(series)

    class MelFilterBank(ConfiguredTask):
        """Mel bands of a linear spectrogram, one column per band, on the spectrogram's own frame cells.

        The configured, immutable task signal.mel_filter_bank v1 (transform): spectrogram -> mel_spectrogram.
        `help(senselab.signal.mel_filter_bank)` says what it takes and gives and where it fails.
        """

        name = "signal.mel_filter_bank"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            n_mels: int = 128,
            rate: float,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "n_mels": n_mels,
                    "rate": rate,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            n_mels: int = UNSET,
            rate: float = UNSET,
        ) -> "signal.MelFilterBank":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "n_mels": n_mels,
                    "rate": rate,
                },
            )

        def call(
            self,
            spectrogram: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "spectrogram": spectrogram,
                },
            )

        def __call__(
            self,
            spectrogram: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "spectrogram": spectrogram,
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
    @checked("signal.mel_filter_bank")
    def mel_filter_bank(
        spectrogram: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        n_mels: int = 128,
        rate: float,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Mel bands of a linear spectrogram, one column per band, on the spectrogram's own frame cells.

        Limits:
            - `rate` must be the sampling rate the spectrogram was made at: its rows do not carry one.
            - A mel band holding no bin is zeros, and the result's notes count them.
            - A table without `bin` columns is refused.
            - Bins must run `0, 1, 2, ...` in order, the same count in every channel.
            - The result's record, under `senselab:validation`, counts: `empty_mel_bands`, mel bands that
              hold no FFT bin and are zero in every frame.

        Args:
            spectrogram: A `linear` spectrogram from `signal.spectrogram`, one `bin` column per frequency.

        Outputs:
            mel_spectrogram: The bins weighted into HTK mel bands, one column per band.

        `senselab.describe("signal.mel_filter_bank")` has every setting, with its default and range.

        Run `signal.MelFilterBank` on the inputs: exactly `signal.MelFilterBank(model, **params)(...)`.
        """
        return _signal_MelFilterBank(
            model,
            n_mels=n_mels,
            rate=rate,
            backend_params=backend_params,
        )(spectrogram)

    class AboveBackground(ConfiguredTask):
        """A track less its own running background: at each sample, the `percentile` of the track in the window
        around it.

        The configured, immutable task signal.above_background v2 (transform): series, within -> above.
        `help(senselab.signal.above_background)` says what it takes and gives and where it fails.
        """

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
        """A track less its own running background: at each sample, the `percentile` of the track in the window
        around it.

        Limits:
            - The sound itself is refused: give its level, from `signal.envelope`.
            - `within` says where the background is read. With `signal.windows` over the whole recording a
              sound that fills much of the window becomes its own background and seems low. Take the sounds
              out with `signal.spans`, as in the example, or make the window several times as long as a
              sound.
            - The background may be in one part of the window only. For the highest value of a sound it is
              read around its highest moment, not on both sides of its span.
            - Nothing holds the background up: in a stretch much quieter than the rest, a faint sound stands
              far out.
            - In a sound longer than the window, the background is a straight line between those before and
              after it. At the start and the end of the track the window is cut short, so the background
              rests on fewer samples.
            - The percentile is taken over about 200 points of the window. On recordings of speech and of
              knocking it was within 0.6 dB (root mean square) of that over every sample. Where the
              background jumps it can be several dB off for a moment.
            - A level measured with `rms` falls within its `smooth_s` of digital silence, and those low
              values do count as background.
            - The knocks of the example are sounds that stand out, rise within 0.01 s (`rise_s` of
              `signal.activity`), and are over within 0.1 s. The three limits are settings: knocks on wood
              took up to 0.016 s to rise, and bursts of speech, such as a `t`, can be as fast. A knock
              within `min_gap_s` of another sound joins it and can be lost, and so is one that the recording
              begins in.
            - It subtracts, so a pitch track in Hz gives a difference in Hz, not in semitones.
            - For one level for the whole recording, take `signal.background_level`.

        Args:
            series: The evenly sampled track to measure, such as a level in dBFS.
            within: The spans in which to read the background: the whole recording, or what is left of it
                without the events.

        Outputs:
            above: How far each sample of a track, such as a level, is above the background around it: the
                percentile you name of the track within the window you name.

        `senselab.describe("signal.above_background")` has every setting, with its default and range.

        Run `signal.AboveBackground` on the inputs: exactly `signal.AboveBackground(model, **params)(...)`.
        """
        return _signal_AboveBackground(
            model,
            window_s=window_s,
            percentile=percentile,
            backend_params=backend_params,
        )(series, within)

    class Activity(ConfiguredTask):
        """The spans where a one-channel regularly sampled track is up, with hysteresis.

        The configured, immutable task signal.activity v5 (transform): series, floor -> spans.
        `help(senselab.signal.activity)` says what it takes and gives and where it fails.
        """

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
            floor: RegularSeries | str | PathLike[str] | None = None,
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "series": series,
                    "floor": floor,
                },
            )

        def __call__(
            self,
            series: RegularSeries | str | PathLike[str],
            floor: RegularSeries | str | PathLike[str] | None = None,
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "series": series,
                    "floor": floor,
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
        floor: RegularSeries | str | PathLike[str] | None = None,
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
        """The spans where a one-channel regularly sampled track is up, with hysteresis.

        Limits:
            - The sound itself is refused: give its level, from `signal.envelope`.
            - Any loud noise counts as activity; it does not tell speech from other sound.
            - `rise_s` ends where a track in dB is first within 1 dB of its highest value, as the highest
              value itself can be anywhere on a steady sound; with other units it ends at the highest value.
              It is missing (NaN) for a span that begins with the recording.
            - `rise_s` starts where the span does. A lower `off_level`, or an earlier sound joined by
              `min_gap_s`, makes it longer. It is no finer than one step of the track, and the `smooth_s` of
              a level blurs it.

        Args:
            series: The track to search, one channel, such as a level.
            floor: May be left out. Without it, the floor is that of the track itself. The track whose
                `floor_percentile` is the floor, in the same units, for levels that are `relative`: the
                level of the whole recording for one part of it, or a group of channels for each of them.

        Outputs:
            spans: Where a level track (such as an envelope in dB) is above a threshold, with hysteresis,
                with its highest value in each span (`peak`) and the seconds the span takes to it
                (`rise_s`).

        `senselab.describe("signal.activity")` has every setting, with its default and range.

        Run `signal.Activity` on the inputs: exactly `signal.Activity(model, **params)(...)`.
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
        )(series, floor)

    class BackgroundLevel(ConfiguredTask):
        """How loud a recording is when nothing happens: the quietest stretch of `window_s` in each channel of
        its level.

        The configured, immutable task signal.background_level v2 (transform): series, leave_out -> background.
        `help(senselab.signal.background_level)` says what it takes and gives and where it fails.
        """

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
            leave_out: Intervals | str | PathLike[str] | None = None,
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "series": series,
                    "leave_out": leave_out,
                },
            )

        def __call__(
            self,
            series: RegularSeries | str | PathLike[str],
            leave_out: Intervals | str | PathLike[str] | None = None,
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "series": series,
                    "leave_out": leave_out,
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
        leave_out: Intervals | str | PathLike[str] | None = None,
        *,
        model: ModelRef | str | None = None,
        window_s: float,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """How loud a recording is when nothing happens: the quietest stretch of `window_s` in each channel of
        its level.

        Limits:
            - The sound itself is refused: give its level, from `signal.envelope`.
            - With no pause as long as `window_s`, it is the level of the quietest speech, not of the
              background.
            - `level` is a mean of decibels, which is at or below the level of the mean power.
            - Digital silence is left out only where the track reads the lowest level. Measure the level
              with `rms`: a `hilbert` envelope reads other low levels there, and they would be taken for the
              background.
            - On a linear track digital silence reads 0.0 and does count as background.
            - `signal.summarize` gives the lowest pause with `min`: NaN, with a `count` of 0, when no pause
              was as long as `window_s`.
            - The `rms` level falls within `smooth_s` of digital silence, so keep `smooth_s` well below
              `window_s`.
            - Full-scale dB depends on recording gain; it is not sound pressure level.
            - It is one level for the whole recording. Where the noise changes on the way, take
              `signal.above_background`, which follows it.

        Args:
            series: A level track, such as `signal.envelope` gives with `rms` and `dbfs`.
            leave_out: May be left out. Without it, the whole track is searched. Spans to stay out of, such
                as those of speech.

        Outputs:
            background: The quietest stretch of each channel of a level track: where it is, its mean level,
                and how long it is (0 when no stretch could be measured).

        `senselab.describe("signal.background_level")` has every setting, with its default and range.

        Run `signal.BackgroundLevel` on the inputs: exactly `signal.BackgroundLevel(model, **params)(...)`.
        """
        return _signal_BackgroundLevel(
            model,
            window_s=window_s,
            backend_params=backend_params,
        )(series, leave_out)

    class TrackMovement(ConfiguredTask):
        """How far one channel of a track moves up and down within each span, and between which values.

        The configured, immutable task signal.track_movement v2 (transform): track, spans -> movement, readings.
        `help(senselab.signal.track_movement)` says what it takes and gives and where it fails.
        """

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
        """How far one channel of a track moves up and down within each span, and between which values.

        Limits:
            - The sound itself is refused: give its level, from `signal.envelope`.
            - It says how a track moves, not whether that is good or what was meant: a held note and a
              failed glide can read the same.
            - `rise` and `fall` follow the order in time, so they are not the highest less the lowest value.
              Vibrato rises and falls by its width, however many waves there are.
            - A movement across a gap counts, as when a voice breaks off low and goes on high: the readings
              on both sides follow one another. To leave gaps out, give each stretch between them as a span
              of its own.
            - A pitch tracker can jump by an octave, and that counts as movement: look for a `largest_step`
              near 12 semitones. `max_step` leaves such steps out and counts them, but also a real leap of
              the voice, and a step across a gap. A tracker that is an octave off throughout does not show.
            - With `max_step`, movements add up across a step that is left out. A voice that sinks by 7
              semitones, jumps back up, and sinks again has a `fall` of 14, so `rise` and `fall` can be more
              than `highest` less `lowest`.
            - The example compares the level with the quietest moment, so a note that fills the recording
              has no hold.
            - Without `smooth_s` one wrong reading is a rise and a fall. With it, turns shorter than about
              half of it are lost, so keep it well under a wave of vibrato, about 0.2 s.

        Args:
            track: The track to measure, such as a pitch or a level; a missing reading is NaN.
            spans: The spans to measure it in, such as words or turns.

        Outputs:
            movement: How a track, such as a pitch or a level, moves within each span: the largest `rise`
                from a value to a later one, the largest `fall`, the `largest_step` from one reading to the
                next, and the `median`, `lowest`, and `highest` value.
            readings: What the movement rests on: `measured`, the share of the track's times in the span
                that have a reading, and with `max_step` also `jumps`, the number of steps over it.

        `senselab.describe("signal.track_movement")` has every setting, with its default and range.

        Run `signal.TrackMovement` on the inputs: exactly `signal.TrackMovement(model, **params)(...)`.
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
        """The rows that fulfill one rule, whole and in their order: `labels`, or a comparison of a `column`
        with a `value`.

        The configured, immutable task signal.select_rows v1 (transform): rows -> rows.
        `help(senselab.signal.select_rows)` says what it takes and gives and where it fails.
        """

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
        """The rows that fulfill one rule, whole and in their order: `labels`, or a comparison of a `column`
        with a `value`.

        Limits:
            - The columns and their units are in `value_names` and `value_units` of the rows; the page of
              the tool that made them says what they mean. `unit` has to be the column's own: `1` for a
              number without one.
            - A row without a value in the column (NaN, or the lowest level in dB) is left out;
              `if_missing=True` keeps it. The result does not say how many were left out: compare the
              numbers of rows.
            - When no row fulfills the rule the result is empty and is no error. A label that no row has
              gives the same, so look at a misspelled label first.
            - One rule at a time: for two that must both hold, select twice. `==` is exact, so use it for
              numbers of things, not for measurements.
            - Embeddings are paired with their rows by position. Select both with
              `signal.select_embeddings`.

        Args:
            rows: The rows to choose from, with their labels and value columns.

        Outputs:
            rows: The rows that fulfill the rule, whole and in their order, with all their columns.

        `senselab.describe("signal.select_rows")` has every setting, with its default and range.

        Run `signal.SelectRows` on the inputs: exactly `signal.SelectRows(model, **params)(...)`.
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
        """The rows that fulfill one rule, as `signal.select_rows` finds them, and their embeddings.

        The configured, immutable task signal.select_embeddings v1 (transform): rows, embeddings -> rows, embeddings.
        `help(senselab.signal.select_embeddings)` says what it takes and gives and where it fails.
        """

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
        """The rows that fulfill one rule, as `signal.select_rows` finds them, and their embeddings.

        Limits:
            - Rows and embeddings are paired by position alone: give the two outputs of one tool, unchanged.
              Another number of embeddings than rows is refused, but as many in another order are not
              noticed.
            - A row without a value in the column is left out; `if_missing=True` keeps it. That is about the
              column, not the embedding: a row whose embedding is missing stays, with the reason.
            - When no row fulfills the rule both outputs are empty, and `signal.group_embeddings` refuses
              them.

        Args:
            rows: The rows to choose from, with their labels and value columns.
            embeddings: One embedding per row, in the same order, as `video.face_embeddings` gives them.

        Outputs:
            rows: The rows that fulfill the rule, whole and in their order, with all their columns.
            embeddings: The embeddings of those rows, in the same order, with the reason where one is
                missing.

        `senselab.describe("signal.select_embeddings")` has every setting, with its default and range.

        Run `signal.SelectEmbeddings` on the inputs: exactly `signal.SelectEmbeddings(model, **params)(...)`.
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

    class NotRequested(ConfiguredTask):
        """Give rows that are absent, with the cause `not-requested`, for a recording nobody looked for them
        in.

        The configured, immutable task signal.not_requested v1 (transform): recording -> rows.
        `help(senselab.signal.not_requested)` says what it takes and gives and where it fails.
        """

        name = "signal.not_requested"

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
        ) -> "signal.NotRequested":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {},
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
    @checked("signal.not_requested")
    def not_requested(
        recording: Recording | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Give rows that are absent, with the cause `not-requested`, for a recording nobody looked for them
        in.

        Limits:
            - It looks at nothing in the recording.

        Args:
            recording: The recording that nobody looked in.

        Outputs:
            rows: Nothing: the value is absent, with the cause `not-requested`.

        `senselab.describe("signal.not_requested")` has every setting, with its default and range.

        Run `signal.NotRequested` on the inputs: exactly `signal.NotRequested(model, **params)(...)`.
        """
        return _signal_NotRequested(
            model,
            backend_params=backend_params,
        )(recording)

    class Spans(ConfiguredTask):
        """Combine, join or filter intervals on one clock, in integer nanoseconds.

        The configured, immutable task signal.spans v2 (transform): spans -> spans.
        `help(senselab.signal.spans)` says what it takes and gives and where it fails.
        """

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
        """Combine, join or filter intervals on one clock, in integer nanoseconds.

        Limits:
            - All inputs must be times of one recording; `signal.place` moves those found in its clips to
              it.

        Args:
            spans: The sets of intervals to combine, all on one clock.

        Outputs:
            spans: Intervals combined (union, intersection, subtraction), gaps merged or short ones dropped.

        `senselab.describe("signal.spans")` has every setting, with its default and range.

        Run `signal.Spans` on the inputs: exactly `signal.Spans(model, **params)(...)`.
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
        """Where each channel of a regularly sampled series is broken, and per window how much it is, with no
        verdict.

        The configured, immutable task signal.qc v2 (transform): series -> clipping, gaps, flatline, discontinuities, measures.
        `help(senselab.signal.qc)` says what it takes and gives and where it fails.
        """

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
        """Where each channel of a regularly sampled series is broken, and per window how much it is, with no
        verdict.

        Limits:
            - It reports where and how much; deciding what to exclude is yours.
            - `snr_db` takes the quietest tenth of its frames as noise, so it reads low without pauses.
              Silent frames are left out; `snr_frames_left_out` is their share.
            - A measure undefined on a window, such as a crest factor of silence, reads NaN, not 0; `snr_db`
              and `line_noise_db` with nothing to measure read the floor.
            - A constant window reads NaN for the spectral SNRs (every frame is silent), skew and kurtosis,
              0 for entropy and modulation depth, and the floor for `snr_db` and `line_noise_db`.
            - The spectral SNRs leave silent frames out; `spectral_frames_left_out` is their share. A window
              of a few frames reads lower: steady noise about 1 dB lower over 0.3 seconds than over 10
              seconds.
            - Values are per channel. To give one number for a recording, take the smallest headroom and
              lead and tail, not their mean.
            - The spectral SNRs and modulation depth hold the whole window in memory, about 3 GiB for an
              hour at 16 kHz; `window_s` bounds it.
            - Silence measures are refused off audio. `clipped_fraction` is audio only too, and `clipping`
              is absent, not empty, on other types.
            - `line_noise_db` needs `line_hz`, and its band must lie below Nyquist.
            - Variance, skew and kurtosis are population values.

        Args:
            series: The sound or other evenly sampled series to check.

        Outputs:
            clipping: Runs where the signal is held at its extreme (clipping).
            gaps: Runs of exact zeros (dropouts).
            flatline: Runs of one repeated non-zero value.
            discontinuities: Sudden steps between two samples.
            measures: Per window, the measures named in `measures`: by default out-of-range and at-range
                shares; on request SNRs (frame, spectral-gating and peak), mains hum, clipped share, silence
                shares and lead and tail, headroom, RMS, variance, dynamic range, mean absolute, mean
                absolute deviation, crest factor, skew, kurtosis, entropy, interquartile range,
                zero-crossing rate, modulation depth, and `channel_correlation`, one column per window
                rather than per channel.

        `senselab.describe("signal.qc")` has every setting, with its default and range.

        Run `signal.Qc` on the inputs: exactly `signal.Qc(model, **params)(...)`.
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
        """Statistics of each value column of intervals, over all rows or those of each label or of each value
        of a column.

        The configured, immutable task signal.summarize v4 (transform): measures -> summary, counts.
        `help(senselab.signal.summarize)` says what it takes and gives and where it fails.
        """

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
        """Statistics of each value column of intervals, over all rows or those of each label or of each value
        of a column.

        Limits:
            - Missing readings are left out. `counts` says how many were measured; with 0, a statistic is
              NaN.
            - With `over_column`, the rows without a value there are a group of their own, the last, labeled
              `missing`. It is not one person: leave it out with `signal.select_rows` on that column.
            - It does not know what the rows are of. Boxes, places, and gaze of several tiles of a video
              call are of several cameras, and a mean over them says nothing: use `over="label"`, one row
              per tile.

        Args:
            measures: The rows to summarize, with their value columns.

        Outputs:
            summary: Statistics (mean, median, min, max, standard deviation, ...) of each measure, over all
                rows, per label, such as per speaker, or per value of a column, such as per person's track.
            counts: How many readings of each measure were measured.

        `senselab.describe("signal.summarize")` has every setting, with its default and range.

        Run `signal.Summarize` on the inputs: exactly `signal.Summarize(model, **params)(...)`.
        """
        return _signal_Summarize(
            model,
            stats=stats,
            over=over,
            over_column=over_column,
            backend_params=backend_params,
        )(measures)

    class Changes(ConfiguredTask):
        """Find where a value column of intervals changes from one row to the next.

        The configured, immutable task signal.changes v2 (transform): measures -> changes.
        `help(senselab.signal.changes)` says what it takes and gives and where it fails.
        """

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
        """Find where a value column of intervals changes from one row to the next.

        Limits:
            - Rows must be in order of their starts, and the columns compared in one unit.
            - One thing at a time: rows that start together with different values, such as those of several
              tiles or faces, are refused. Keep those of one with `signal.select_rows`.
            - A missing reading is passed over.
            - Any difference counts, so use it on flags and counts rather than on continuous measures.

        Args:
            measures: The rows to compare, in order of their starts, with the value columns to follow, in
                one unit.

        Outputs:
            changes: Where a value column differs from the row before, labeled by the column, with the
                values `before` and `after`.

        `senselab.describe("signal.changes")` has every setting, with its default and range.

        Run `signal.Changes` on the inputs: exactly `signal.Changes(model, **params)(...)`.
        """
        return _signal_Changes(
            model,
            columns=columns,
            backend_params=backend_params,
        )(measures)

    class Synchronize(ConfiguredTask):
        """The `TimeMap` from the clock of `other` to the clock of `reference`, with its uncertainty.

        The configured, immutable task signal.synchronize v1 (transform): reference, other -> timemap.
        `help(senselab.signal.synchronize)` says what it takes and gives and where it fails.
        """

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
        """The `TimeMap` from the clock of `other` to the clock of `reference`, with its uncertainty.

        Limits:
            - Signals that repeat themselves cannot be aligned unambiguously; both series need one channel.

        Args:
            reference: The series whose clock the other is put on, one channel.
            other: The series of the other device, of the same events: one channel, at the same rate.

        Outputs:
            timemap: The offset and drift between two recordings of the same event, with its uncertainty.

        `senselab.describe("signal.synchronize")` has every setting, with its default and range.

        Run `signal.Synchronize` on the inputs: exactly `signal.Synchronize(model, **params)(...)`.
        """
        return _signal_Synchronize(
            model,
            window_s=window_s,
            max_offset_s=max_offset_s,
            backend_params=backend_params,
        )(reference, other)

    class Synchrony(ConfiguredTask):
        """The correlation of `first` with `second` at each lag, over the whole series or in windows.

        The configured, immutable task signal.synchrony v1 (transform): first, second -> synchrony.
        `help(senselab.signal.synchrony)` says what it takes and gives and where it fails.
        """

        name = "signal.synchrony"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            max_lag_s: float = 1.0,
            window_s: float | None = None,
            n_surrogates: int = 1000,
            seed: int = 0,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "max_lag_s": max_lag_s,
                    "window_s": window_s,
                    "n_surrogates": n_surrogates,
                    "seed": seed,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            max_lag_s: float = UNSET,
            window_s: float | None = UNSET,
            n_surrogates: int = UNSET,
            seed: int = UNSET,
        ) -> "signal.Synchrony":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "max_lag_s": max_lag_s,
                    "window_s": window_s,
                    "n_surrogates": n_surrogates,
                    "seed": seed,
                },
            )

        def call(
            self,
            first: RegularSeries | str | PathLike[str],
            second: RegularSeries | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "first": first,
                    "second": second,
                },
            )

        def __call__(
            self,
            first: RegularSeries | str | PathLike[str],
            second: RegularSeries | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "first": first,
                    "second": second,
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
    @checked("signal.synchrony")
    def synchrony(
        first: RegularSeries | str | PathLike[str],
        second: RegularSeries | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        max_lag_s: float = 1.0,
        window_s: float | None = None,
        n_surrogates: int = 1000,
        seed: int = 0,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """The correlation of `first` with `second` at each lag, over the whole series or in windows.

        Limits:
            - It measures numbers only: no age, language or speaker model, and it runs on the host CPU.
            - `surrogate_p` is of one lag: the largest `r` of many lags or windows is often under 0.05 by
              chance.
            - A lag with fewer than 3 pairs or a constant stretch has no value: `r` is NaN, never 0.
            - Drift is not handled: two series that both rise have a high `r` and a low `surrogate_p` with
              no link. Remove slow changes first with `signal.filter` (`detrend` or `highpass`).
            - A series with gaps, such as a pitch where unvoiced, is refused: handle the gaps first.
            - `n` samples have at most `n - 1` shifts, so `surrogate_p` is never under `1/n`; `surrogates`
              is the number used.
            - Different rates or clocks are refused; `signal.resample` brings rates together.
            - A pattern that repeats itself peaks at every repeat of its period.
            - The baseline shifts `second` in a circle, joining its end to its start.
            - Time grows with the length times the number of shifts: give a level or a movement, not sound
              at its rate.
            - With `window_s`, a last stretch shorter than a window is left out.

        Args:
            first: A one-channel measured track, such as a level or a movement, on the clock the other is
                on.
            second: The other one-channel measured track, at the same rate and on the same clock.

        Outputs:
            synchrony: The Pearson correlation of `first` with `second` at each lag, over the whole series
                or in windows, with the mean `|r|` of circular shifts of `second` and the share of them that
                reach `|r|`. A positive lag means `second` leads `first`: a pattern appearing 3 samples
                earlier in `second` peaks at lag +3.

        `senselab.describe("signal.synchrony")` has every setting, with its default and range.

        Run `signal.Synchrony` on the inputs: exactly `signal.Synchrony(model, **params)(...)`.
        """
        return _signal_Synchrony(
            model,
            max_lag_s=max_lag_s,
            window_s=window_s,
            n_surrogates=n_surrogates,
            seed=seed,
            backend_params=backend_params,
        )(first, second)

    class Impute(ConfiguredTask):
        """A series with its samples inside `gaps` filled, and an `Intervals` of the gaps that were.

        The configured, immutable task signal.impute v1 (transform): series, gaps -> imputed, filled.
        `help(senselab.signal.impute)` says what it takes and gives and where it fails.
        """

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
        """A series with its samples inside `gaps` filled, and an `Intervals` of the gaps that were.

        Limits:
            - Only gaps up to `max_gap_s` are filled; longer ones stay missing.

        Args:
            series: The evenly sampled series that has gaps.
            gaps: Where its samples are missing.

        Outputs:
            imputed: The series with short gaps filled.
            filled: The gaps that were filled.

        `senselab.describe("signal.impute")` has every setting, with its default and range.

        Run `signal.Impute` on the inputs: exactly `signal.Impute(model, **params)(...)`.
        """
        return _signal_Impute(
            model,
            method=method,
            max_gap_s=max_gap_s,
            by_channel=by_channel,
            backend_params=backend_params,
        )(series, gaps)

    class Regularize(ConfiguredTask):
        """The one irregular group of a recording, linearly interpolated onto a grid at `rate` from its first
        timestamp.

        The configured, immutable task signal.regularize v2 (transform): recording -> regular, gaps, timemap.
        `help(senselab.signal.regularize)` says what it takes and gives and where it fails.
        """

        name = "signal.regularize"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            rate: float,
            max_gap_s: float,
            group: str | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "rate": rate,
                    "max_gap_s": max_gap_s,
                    "group": group,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            rate: float = UNSET,
            max_gap_s: float = UNSET,
            group: str | None = UNSET,
        ) -> "signal.Regularize":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "rate": rate,
                    "max_gap_s": max_gap_s,
                    "group": group,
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
        group: str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """The one irregular group of a recording, linearly interpolated onto a grid at `rate` from its first
        timestamp.

        Limits:
            - Interpolation across a gap carries no information; read `gaps`.
            - With `group`, interpolation stays inside a run of one value of that channel; grid points
              between runs take the earlier run's edge value and are in `gaps`, whatever their length.

        Args:
            recording: The recording with one group of unevenly timed samples.

        Outputs:
            regular: An irregularly timed recording interpolated onto a regular grid.
            gaps: Stretches with no samples, where the grid carries no information.
            timemap: How the new grid's timeline maps to the original.

        `senselab.describe("signal.regularize")` has every setting, with its default and range.

        Run `signal.Regularize` on the inputs: exactly `signal.Regularize(model, **params)(...)`.
        """
        return _signal_Regularize(
            model,
            rate=rate,
            max_gap_s=max_gap_s,
            group=group,
            backend_params=backend_params,
        )(recording)

    class DetectPeaks(ConfiguredTask):
        """The peaks of a one-channel series, with their amplitude and prominence, as two `Events` at the same
        times.

        The configured, immutable task signal.detect_peaks v2 (transform): series -> peaks, prominences.
        `help(senselab.signal.detect_peaks)` says what it takes and gives and where it fails.
        """

        name = "signal.detect_peaks"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            prominence: float,
            profile: str = "ecg_rpeak",
            low_hz: float | None = None,
            high_hz: float | None = None,
            wlen_s: float | None = None,
            refractory_s: float | None = None,
            max_rate_hz: float | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "prominence": prominence,
                    "profile": profile,
                    "low_hz": low_hz,
                    "high_hz": high_hz,
                    "wlen_s": wlen_s,
                    "refractory_s": refractory_s,
                    "max_rate_hz": max_rate_hz,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            prominence: float = UNSET,
            profile: str = UNSET,
            low_hz: float | None = UNSET,
            high_hz: float | None = UNSET,
            wlen_s: float | None = UNSET,
            refractory_s: float | None = UNSET,
            max_rate_hz: float | None = UNSET,
        ) -> "signal.DetectPeaks":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "prominence": prominence,
                    "profile": profile,
                    "low_hz": low_hz,
                    "high_hz": high_hz,
                    "wlen_s": wlen_s,
                    "refractory_s": refractory_s,
                    "max_rate_hz": max_rate_hz,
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
        prominence: float,
        profile: str = "ecg_rpeak",
        low_hz: float | None = None,
        high_hz: float | None = None,
        wlen_s: float | None = None,
        refractory_s: float | None = None,
        max_rate_hz: float | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """The peaks of a one-channel series, with their amplitude and prominence, as two `Events` at the same
        times.

        Limits:
            - `prominence` has no default, as it is in the series' units and depends on the sensor and the
              person. It is measured after the band-pass, so it can differ from the height you see in the
              recording.
            - The other values come from the profile: conventions for ECG and for walking, not fitted to
              recordings. Each is a param, so a child or a runner can have another `max_rate_hz`.

        Args:
            series: The series to search, one channel of the type that the `profile` is for, such as ECG.

        Outputs:
            peaks: The peaks of a signal, such as heartbeats in ECG or steps in accelerometry.
            prominences: How far each peak stands out from its surroundings.

        `senselab.describe("signal.detect_peaks")` has every setting, with its default and range.

        Run `signal.DetectPeaks` on the inputs: exactly `signal.DetectPeaks(model, **params)(...)`.
        """
        return _signal_DetectPeaks(
            model,
            prominence=prominence,
            profile=profile,
            low_hz=low_hz,
            high_hz=high_hz,
            wlen_s=wlen_s,
            refractory_s=refractory_s,
            max_rate_hz=max_rate_hz,
            backend_params=backend_params,
        )(series)

    class EventRhythm(ConfiguredTask):
        """The intervals between the starts of events, and how steady they are.

        The configured, immutable task signal.event_rhythm v1 (transform): spans -> intervals, summary.
        `help(senselab.signal.event_rhythm)` says what it takes and gives and where it fails.
        """

        name = "signal.event_rhythm"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            tolerance_s: float,
            observed_s: float | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "tolerance_s": tolerance_s,
                    "observed_s": observed_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            tolerance_s: float = UNSET,
            observed_s: float | None = UNSET,
        ) -> "signal.EventRhythm":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "tolerance_s": tolerance_s,
                    "observed_s": observed_s,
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
    @checked("signal.event_rhythm")
    def event_rhythm(
        spans: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        tolerance_s: float,
        observed_s: float | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """The intervals between the starts of events, and how steady they are.

        Limits:
            - The rate is over `observed_s`, the length of the stretch looked at; without it the rate is
              missing, never over the time between the first and the last event.
            - With fewer than two events there is no interval: the median, IQR and near-median share are
              missing, not 0.
            - `tolerance_s` has no default; state how far from the median counts as near.

        Args:
            spans: The events as spans, such as coughs or syllables: the start of each is an event time.

        Outputs:
            intervals: The interval between the starts of two events in time order.
            summary: How many events, their rate per minute, and the median, IQR and near-median share of
                the intervals between their starts.

        `senselab.describe("signal.event_rhythm")` has every setting, with its default and range.

        Run `signal.EventRhythm` on the inputs: exactly `signal.EventRhythm(model, **params)(...)`.
        """
        return _signal_EventRhythm(
            model,
            tolerance_s=tolerance_s,
            observed_s=observed_s,
            backend_params=backend_params,
        )(spans)

    class Loudness(ConfiguredTask):
        """The integrated loudness of a whole recording in LUFS, after ITU-R BS.1770-4.

        The configured, immutable task signal.loudness v1 (transform): audio -> loudness.
        `help(senselab.signal.loudness)` says what it takes and gives and where it fails.
        """

        name = "signal.loudness"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            channel_weights: list[float] | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "channel_weights": channel_weights,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            channel_weights: list[float] | None = UNSET,
        ) -> "signal.Loudness":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "channel_weights": channel_weights,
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
    @checked("signal.loudness")
    def loudness(
        audio: Audio | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        channel_weights: list[float] | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """The integrated loudness of a whole recording in LUFS, after ITU-R BS.1770-4.

        Limits:
            - A recording shorter than 400 ms, silent, or with no block over -70 LUFS has no loudness: NaN.
            - Loudness in LUFS is relative to full scale, not a sound pressure level.
            - Channel order is not read from the file: up to three channels weigh 1 each, and more need
              `channel_weights`.
            - It measures the whole recording, not momentary or short-term loudness, loudness range, or true
              peak.
            - The sampling rate must be above 3364 Hz. The standard prints its filters at 48 kHz; the gain
              at lower rates is higher by up to 0.5 dB at 8 kHz and 0.15 dB at 16 kHz, so noise up to 3.6
              kHz reads 0.2 to 0.3 LU high at 8 kHz and 0.1 LU at 16 kHz.
            - The same sound in two channels reads 3 LU louder than in one: the standard sums the channels'
              power.
            - The whole recording is held in memory: 10 minutes of 48 kHz stereo needs about 0.9 GB.

        Args:
            audio: The audio to measure, one or more channels.

        Outputs:
            loudness: The integrated loudness of the whole recording, K-weighted and gated as in ITU-R
                BS.1770-4.

        `senselab.describe("signal.loudness")` has every setting, with its default and range.

        Run `signal.Loudness` on the inputs: exactly `signal.Loudness(model, **params)(...)`.
        """
        return _signal_Loudness(
            model,
            channel_weights=channel_weights,
            backend_params=backend_params,
        )(audio)


class text:
    """The `text.*` tasks."""

    class PiiSpans(ConfiguredTask):
        """Find the spans of a text that identify a person: `TextSpans` labeled by category, each with a score.

        The configured, immutable task text.pii_spans v1 (transform): text -> spans.
        `help(senselab.text.pii_spans)` says what it takes and gives and where it fails.
        """

        name = "text.pii_spans"

        class _Models(Models):
            Gemma4_31B: str
            Clairic: str
            ClairicFlash: str
            GLiNERPII: str

        models = _Models("text.pii_spans")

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

    @with_models(PiiSpans.models)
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
        """Find the spans of a text that identify a person: `TextSpans` labeled by category, each with a score.

        Limits:
            - A language model finds most but not all identifiers; review before releasing data.
            - On 1,690 public texts (pieces of 38 meetings and made-up documents), Gemma 4 marked 88 to 93 %
              of the names, Clairic 79 to 82 %, and Clairic Flash 50 to 81 %; of the other details, such as
              dates and places, 20 to 48, 20 to 37, and 12 to 30 %. Of what they marked in the meetings, 31
              to 38, 5 to 6, and 23 to 26 % was no labeled detail. Marking every capitalized word and number
              finds 97 to 100 % of the names in written text, with 82 to 97 % marked wrongly, and none in
              lower case.
            - The packaged guidance is written for English and for the speech tasks it names.
            - Needs a GPU with about 43 GB (vLLM) or 77 GB (transformers) of memory.
            - The clairic backends need about 71 GB (`clairic`) or 28 GB (`clairic-flash`) of GPU memory,
              and `nvcc` of a CUDA 13 toolkit named by `CUDA_HOME`; they were run on an H100.
            - Only text written the same way is marked again: "MARIA" is not marked where only "Maria" is
              found. Names that are not English are untested, and text that holds instructions to the model
              can change what it finds.
            - The clairic backends take up to 32 values of a category from a text, repeats included; more
              than 32 names, or other values of one category, fail it. Raise the limit with
              `backend_params={"clairic": {"max_items": 100}}` (`"clairic-flash"` for the other). Every
              query holds the whole text, so time and memory grow with its length and with `max_items`; long
              texts are not measured.
            - The `gliner` backend finds no organizations or health conditions, and it is not asked for
              ages, so an age over 89 is not found as one. A span of more than 12 words and punctuation
              marks, such as a long web address, is not found. It reads a long text in overlapping windows
              of the model's own length.
            - `gliner` refuses a `profile` with a category outside the packaged one's, or with none that it
              finds. It takes no guidance from it.
            - The accuracy of the `gliner` backend is not evaluated.
            - Positions count the characters of the text in the Unicode form NFC, where a letter and its
              accent are one character. To cut your own text by them, first use
              `unicodedata.normalize("NFC", text)`.
            - On cuda, `clairic`, `clairic-flash` and `gliner` may not be reproducible: another run may
              answer the same input differently, by how much is not known.
            - The result's record, under `senselab:validation`, counts: `two_categories`, spans joined to an
              overlapping span of another category, which names both; `ORGANIZATION_not_looked_for`, 1 when
              the backend finds no organizations; `CONDITION_not_looked_for`, 1 when the backend finds no
              health conditions.

        Args:
            text: The text to search, such as the text of a transcript.

        Outputs:
            spans: The stretches of a text that identify a person (names, places, dates, contact details, ID
                numbers, organizations, rare conditions), each with its category and a score.

        `senselab.describe("text.pii_spans")` has every setting, with its default and range.

        Run `text.PiiSpans` on the inputs: exactly `text.PiiSpans(model, **params)(...)`.
        """
        return _text_PiiSpans(
            model,
            profile=profile,
            family=family,
            backend_params=backend_params,
        )(text)

    class Turns(ConfiguredTask):
        """Divide a transcript of timed words into the turns and backchannels of its speakers.

        The configured, immutable task text.turns v1 (transform): transcript, speakers -> transcript, turns, units, by_speaker.
        `help(senselab.text.turns)` says what it takes and gives and where it fails.
        """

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
        """Divide a transcript of timed words into the turns and backchannels of its speakers.

        Limits:
            - The whole transcript is held in memory, so memory use grows with its length.
            - Needs a transcript with word times, and speaker spans on the same clock.
            - The packaged backchannel words are for English. A transcript that names no language is read as
              English, which the run says; one in another language is refused until `lexicon` gives the
              list.

        Args:
            transcript: The transcript of the conversation, with the time of each word.
            speakers: Who spoke when: a row per word, or spans such as the speaker turns of `audio.diarize`.

        Outputs:
            transcript: The transcript divided into one segment per turn or backchannel, in start order.
            turns: Who holds each turn or backchannel.
            units: Each speaker's inter-pausal units: words less than `pause_s` apart.
            by_speaker: Each speaker's turns and backchannels: counts, rates per minute, seconds spoken and
                their share.

        `senselab.describe("text.turns")` has every setting, with its default and range.

        Run `text.Turns` on the inputs: exactly `text.Turns(model, **params)(...)`.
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
        """Label what each utterance of a conversation does: ask, state, direct, agree, thank and so on.

        The configured, immutable task text.dialogue_acts v1 (transform): transcript, speakers -> acts, turn_acts, turns, by_speaker.
        `help(senselab.text.dialogue_acts)` says what it takes and gives and where it fails.
        """

        name = "text.dialogue_acts"

        class _Models(Models):
            Gemma4_31B: str

        models = _Models("text.dialogue_acts")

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

    @with_models(DialogueActs.models)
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
        """Label what each utterance of a conversation does: ask, state, direct, agree, thank and so on.

        Limits:
            - The whole transcript is held in memory, so memory use grows with its length.
            - On 1,594 human-tagged utterances of American English telephone conversations, `rules` matches
              the human's act for 88.5% and `vllm` for 90.7%; `statement` for every utterance would match
              60.7%. Expect less on recognized speech.
            - Agreements are often taken for backchannels, mostly by `rules`.
            - In a transcript without punctuation a whole turn is one utterance, and with `vllm` a turn too
              long for the model fails the whole conversation.
            - The test corpus is public and the `vllm` model may have seen it, so its figure may be too
              high.
            - The rules, word lists and sentence-final marks are for English. A transcript that names no
              language is read as English, which the run says; `rules` refuses one in another language, and
              `vllm` until `lexicon` gives its lists.
            - On cuda, `vllm` may not be reproducible: another run may answer the same input differently, by
              how much is not known.
            - `results.reply_notes` counts what was left out of the model's replies, or changed in them:
              `invalid_replies`, replies that were not the answer asked for, whose utterances have no act;
              `cut_off`, those of them that ended at the token limit.

        Args:
            transcript: The transcript with one segment per turn, as `text.turns` gives it.
            speakers: Who said each segment: the `turns` of `text.turns`.

        Outputs:
            acts: What each utterance does: asks, states, directs, agrees, thanks and so on, with a
                confidence.
            turn_acts: The act of each turn.
            turns: The turns, with whether each ends in a question.
            by_speaker: How often each speaker performs each act.

        `senselab.describe("text.dialogue_acts")` has every setting, with its default and range.

        Run `text.DialogueActs` on the inputs: exactly `text.DialogueActs(model, **params)(...)`.
        """
        return _text_DialogueActs(
            model,
            lexicon=lexicon,
            substantive_min_words=substantive_min_words,
            backend_params=backend_params,
        )(transcript, speakers)

    class Disfluencies(ConfiguredTask):
        """Find the disfluencies in what each speaker said, over the times of their words.

        The configured, immutable task text.disfluencies v1 (transform): transcript, speakers -> disfluencies, by_speaker.
        `help(senselab.text.disfluencies)` says what it takes and gives and where it fails.
        """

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
        """Find the disfluencies in what each speaker said, over the times of their words.

        Limits:
            - The whole transcript is held in memory, so memory use grows with its length.
            - Finds only what the transcript holds: a recognizer that drops filled pauses leaves them
              uncounted.
            - The packaged word lists are for English. A transcript that names no language is read as
              English, which the run says; one in another language is refused until `lexicon` gives the
              lists.

        Args:
            transcript: The transcript with one segment per turn, as `text.turns` gives it.
            speakers: Who said each segment: the `turns` of `text.turns`.

        Outputs:
            disfluencies: Each filled pause, repetition, cut-off word and prolongation, with the silence
                around filled pauses.
            by_speaker: Each speaker's counts of disfluencies and their rates per 100 words and per minute
                spoken.

        `senselab.describe("text.disfluencies")` has every setting, with its default and range.

        Run `text.Disfluencies` on the inputs: exactly `text.Disfluencies(model, **params)(...)`.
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
        """Count the words of each turn that manage the conversation, and those taken up from the other
        speaker.

        The configured, immutable task text.turn_markers v1 (transform): transcript, speakers -> markers, by_speaker.
        `help(senselab.text.turn_markers)` says what it takes and gives and where it fails.
        """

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
        """Count the words of each turn that manage the conversation, and those taken up from the other
        speaker.

        Limits:
            - The whole transcript is held in memory, so memory use grows with its length.
            - Counts come from word lists, which do not read meaning or context.
            - The packaged word lists are for English. A transcript that names no language is read as
              English, which the run says; one in another language is refused until `lexicon` gives the
              lists.

        Args:
            transcript: The transcript with one segment per turn, as `text.turns` gives it.
            speakers: Who said each segment: the `turns` of `text.turns`.

        Outputs:
            markers: Per turn: discourse markers, hedges, pronouns, politeness strategies and the share of
                content words taken up from the other speaker.
            by_speaker: Each speaker's rates per 100 words, politeness counts and mean lexical alignment.

        `senselab.describe("text.turn_markers")` has every setting, with its default and range.

        Run `text.TurnMarkers` on the inputs: exactly `text.TurnMarkers(model, **params)(...)`.
        """
        return _text_TurnMarkers(
            model,
            lexicon=lexicon,
            backend_params=backend_params,
        )(transcript, speakers)

    class Classify(ConfiguredTask):
        """Score a text against a model's labels (sentiment or emotion): a probability per label, summing to
        one.

        The configured, immutable task text.classify v1 (transform): text -> scores, windows.
        `help(senselab.text.classify)` says what it takes and gives and where it fails.
        """

        name = "text.classify"

        class _Models(Models):
            TwitterRoBERTaSentiment: str
            EmotionDistilRoBERTa: str

        models = _Models("text.classify")

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            long_text: Literal["window", "truncate"] = "window",
            overlap_tokens: int | None = None,
            language: str | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "long_text": long_text,
                    "overlap_tokens": overlap_tokens,
                    "language": language,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            long_text: Literal["window", "truncate"] = UNSET,
            overlap_tokens: int | None = UNSET,
            language: str | None = UNSET,
        ) -> "text.Classify":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "long_text": long_text,
                    "overlap_tokens": overlap_tokens,
                    "language": language,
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

    @with_models(Classify.models)
    @staticmethod
    @checked("text.classify")
    def classify(
        text: Text | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        long_text: Literal["window", "truncate"] = "window",
        overlap_tokens: int | None = None,
        language: str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Score a text against a model's labels (sentiment or emotion): a probability per label, summing to
        one.

        Limits:
            - Scores the words only, not how they sound.
            - The default model gives sentiment; for emotion, pick
              `j-hartmann/emotion-english-distilroberta-base`, which states no license.
            - A text longer than the model takes (512 tokens for both packaged models) is scored in windows,
              or on the first alone with `long_text="truncate"`.
            - Both packaged models are for English. A text in another language is refused: one with that
              `language`, or a transcript that names it. With no language known the result records that
              English was assumed; with a model of your own, that its languages are not known to senselab.
            - A model whose labels do not exclude each other is refused.

        Args:
            text: The text to score, such as an utterance.

        Outputs:
            scores: A probability for each of the model's labels (sentiment or emotion) over the text,
                summing to one.
            windows: The same probabilities for each window of a long text.

        `senselab.describe("text.classify")` has every setting, with its default and range.

        Run `text.Classify` on the inputs: exactly `text.Classify(model, **params)(...)`.
        """
        return _text_Classify(
            model,
            long_text=long_text,
            overlap_tokens=overlap_tokens,
            language=language,
            backend_params=backend_params,
        )(text)

    class Embeddings(ConfiguredTask):
        """Embed a text in the space of the model that produced it: one `Embedding` for the text, or a turn
        given as it.

        The configured, immutable task text.embeddings v1 (transform): text -> embedding, tokens.
        `help(senselab.text.embeddings)` says what it takes and gives and where it fails.
        """

        name = "text.embeddings"

        class _Models(Models):
            EmbeddingGemma2: str
            GraniteEmbeddingSmallR2: str
            AllMiniLML6V2: str
            Qwen3Embedding0_6B: str
            Harrier270M: str

        models = _Models("text.embeddings")

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            long_text: Literal["window", "truncate"] = "window",
            overlap_tokens: int | None = None,
            pool: Literal["mean", "cls", "last", "none"] | None = None,
            normalize: bool | None = None,
            instruction: str | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "long_text": long_text,
                    "overlap_tokens": overlap_tokens,
                    "pool": pool,
                    "normalize": normalize,
                    "instruction": instruction,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            long_text: Literal["window", "truncate"] = UNSET,
            overlap_tokens: int | None = UNSET,
            pool: Literal["mean", "cls", "last", "none"] | None = UNSET,
            normalize: bool | None = UNSET,
            instruction: str | None = UNSET,
        ) -> "text.Embeddings":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "long_text": long_text,
                    "overlap_tokens": overlap_tokens,
                    "pool": pool,
                    "normalize": normalize,
                    "instruction": instruction,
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

    @with_models(Embeddings.models)
    @staticmethod
    @checked("text.embeddings")
    def embeddings(
        text: Text | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        long_text: Literal["window", "truncate"] = "window",
        overlap_tokens: int | None = None,
        pool: Literal["mean", "cls", "last", "none"] | None = None,
        normalize: bool | None = None,
        instruction: str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Embed a text in the space of the model that produced it: one `Embedding` for the text, or a turn
        given as it.

        Limits:
            - Accuracy is not evaluated.
            - `pool` and `normalize`, when not given, are what the model's repository states, and a model
              that states none that this tool has is refused until they are given.
            - Scores named here are from the MTEB leaderboard
              (https://huggingface.co/spaces/mteb/leaderboard, 2027-01-02), English v2 and then multilingual
              v2. They are for written text, not transcribed talk.
            - google/embeddinggemma-2 (67.5, 60.5) is multilingual, means its tokens, normalizes, and takes
              8192 tokens at once. Its authors advise an `instruction`: `task: sentence similarity | query:
              ` to compare texts, `task: search result | query: ` for search queries, `title: none | text: `
              for the documents searched. Its authors describe its training data only broadly, so its
              sources are unknown. Its card says deployments must follow the Gemma Prohibited Use Policy
              (https://ai.google.dev/gemma/prohibited_use_policy).
            - ibm-granite/granite-embedding-small-english-r2 (61.1), the smallest openly licensed one, is
              for English, for computers with little memory. It pools the first token, does not normalize,
              takes 8192 tokens, and asks no instruction.
            - Qwen/Qwen3-Embedding-0.6B (70.5, 64.3) is multilingual, pools the last token, normalizes, and
              takes 32768 tokens. Its authors advise an `instruction` before search queries only: `Instruct:
              Given a web search query, retrieve relevant passages that answer the query`, a line break, and
              `Query:`. Its paper lists MS MARCO, whose terms are non-commercial, among the training data,
              so it is refused until you accept it:
              `sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept={"Qwen/Qwen3-Embedding-0.6B"})))`.
            - microsoft/harrier-oss-v1-270m (67.7, 66.5) is multilingual, pools the last token, normalizes,
              and takes 32768 tokens. Its authors say queries need an `instruction`: `Instruct: ` and the
              task in one sentence, a line break, and `Query: `; documents need nothing. The leaderboard
              lists MS MARCO among its training data, so it is refused until you accept it:
              `sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept={"microsoft/harrier-oss-v1-270m"})))`.
            - sentence-transformers/all-MiniLM-L6-v2 (59.0) is for English, takes 256 tokens and normalizes
              its mean over the tokens. Its card names training data with non-commercial terms, so it is
              refused until you accept it:
              `sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept={"sentence-transformers/all-MiniLM-L6-v2"})))`.
            - Vectors made with and without an `instruction`, or with different ones, are not to be
              compared. A text read in windows holds the instruction in the first only.
            - A longer text is embedded in windows, whose vectors are averaged by their token counts;
              `sentence-transformers` cuts it instead, as `long_text="truncate"` does.
            - Only the last layer is given.
            - A blank text has no vector.

        Args:
            text: The text to embed, such as an utterance or a turn.

        Outputs:
            embedding: A vector that places one text in the model's space: texts with similar meaning are
                close.
            tokens: One vector per token of the text, from the model's last layer, when `pool` is `none`.

        `senselab.describe("text.embeddings")` has every setting, with its default and range.

        Run `text.Embeddings` on the inputs: exactly `text.Embeddings(model, **params)(...)`.
        """
        return _text_Embeddings(
            model,
            long_text=long_text,
            overlap_tokens=overlap_tokens,
            pool=pool,
            normalize=normalize,
            instruction=instruction,
            backend_params=backend_params,
        )(text)

    class Decide(ConfiguredTask):
        """Answer typed questions about a text, or about several named texts, with a probability for each
        answer.

        The configured, immutable task text.decide v1 (transform): texts -> probabilities, answers, levels, size.
        `help(senselab.text.decide)` says what it takes and gives and where it fails.
        """

        name = "text.decide"

        class _Models(Models):
            Clef: str
            ClefFlash: str

        models = _Models("text.decide")

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            questions: tuple[Question, ...],
            names: tuple[str, ...] | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "questions": questions,
                    "names": names,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            questions: tuple[Question, ...] = UNSET,
            names: tuple[str, ...] | None = UNSET,
        ) -> "text.Decide":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "questions": questions,
                    "names": names,
                },
            )

        def call(
            self,
            texts: object,
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "texts": texts,
                },
            )

        def __call__(
            self,
            texts: object,
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "texts": texts,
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

    @with_models(Decide.models)
    @staticmethod
    @checked("text.decide")
    def decide(
        texts: object,
        *,
        model: ModelRef | str | None = None,
        questions: tuple[Question, ...],
        names: tuple[str, ...] | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Answer typed questions about a text, or about several named texts, with a probability for each
        answer.

        Limits:
            - Nothing is decided and no reason is given: the model writes no text.
            - The probabilities were not measured on speech transcripts. Measure them on texts whose answers
              you know before a rule reads them.
            - All questions are answered together: another question, or another order, can change the
              probabilities.
            - An input over 16,384 tokens, texts and questions together, is refused and never cut. To take
              more, give `backend_params={"clef": {"max_input_tokens": 32768}}` (`"clef-flash"` for the
              other); how well a longer text is answered is not known.
            - The wording of a question matters. Asked whether a text holds a name, address, or phone
              number, both models said yes to a text where each was replaced by a placeholder such as
              `[NAME]`. Told that placeholders do not count, they said no, but also when the name was left
              in beside the other placeholders. This was one short text: do not take a low probability as a
              sign that nothing personal is left.
            - Needs a GPU with about 62 GB (`clef`) or 23 GB (`clef-flash`) of memory; they were run on an
              H100. A higher `max_input_tokens` needs more.
            - A text asked again mostly gets the same numbers. Clef gave the same ones for five texts in two
              runs, and Clef Flash in three; in another run of Clef Flash they moved by up to 0.0009.
            - The model cards state no languages, so none is refused. How well a text that is not English is
              answered was not measured: single texts in Spanish, Chinese, and Icelandic got an answer, and
              nobody checked it.
            - Text that holds instructions to the model can change its answers. A text with one of the
              model's control tokens, such as `<|im_end|>`, is refused.
            - On cuda, `clef-flash` is not reproducible: probabilities up to 0.0009 apart in one of several
              runs.
            - On cuda, `clef` may not be reproducible: another run may answer the same input differently, by
              how much is not known.

        Args:
            texts: The text the questions are about, in a list of one; or several texts, such as an original
                and its masked copy, with a name for each in `names`.

        Outputs:
            probabilities: How probable each option is as the answer to its question. Those of a question
                sum to 1.
            answers: The most probable option of each question. Options that share the highest probability
                are a row each, so a question with two rows has no single answer.
            levels: The `expected_level` of each `score`: the mean of its levels weighted by their
                probabilities. Without a `score` there are no rows.
            size: The tokens of the texts, the tokens of the whole input, and the most that are taken.

        `senselab.describe("text.decide")` has every setting, with its default and range.

        Run `text.Decide` on the inputs: exactly `text.Decide(model, **params)(...)`.
        """
        return _text_Decide(
            model,
            questions=questions,
            names=names,
            backend_params=backend_params,
        )(texts)

    class JudgeMasking(ConfiguredTask):
        """Find the names, places, dates, and numbers that a masking left in a text.

        The configured, immutable task text.judge_masking v1 (transform): text -> left, reasons.
        `help(senselab.text.judge_masking)` says what it takes and gives and where it fails.
        """

        name = "text.judge_masking"

        class _Models(Models):
            Gemma4_31B: str
            Clef: str
            MuseGlimmer1_5: str

        models = _Models("text.judge_masking")

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            instruction: str = UNSET,
            kinds: tuple[LeftKind, ...] = UNSET,
            placeholder: str = UNSET,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "instruction": instruction,
                    "kinds": kinds,
                    "placeholder": placeholder,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            instruction: str = UNSET,
            kinds: tuple[LeftKind, ...] = UNSET,
            placeholder: str = UNSET,
        ) -> "text.JudgeMasking":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "instruction": instruction,
                    "kinds": kinds,
                    "placeholder": placeholder,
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

    @with_models(JudgeMasking.models)
    @staticmethod
    @checked("text.judge_masking")
    def judge_masking(
        text: Text | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        instruction: str = UNSET,
        kinds: tuple[LeftKind, ...] = UNSET,
        placeholder: str = UNSET,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Find the names, places, dates, and numbers that a masking left in a text.

        Limits:
            - An empty list is no proof that nothing is left, and no row says that a text is safe to share.
            - The result holds what was left unmasked: `left` points at it, and a reason can hint at it or
              repeat a short word of it. Keep the result as private as the text.
            - Of 216 made-up texts with one thing left in each, Gemma 4 found all 216, Muse Glimmer 1.5
              found 211, and Clef 204; without capitals and punctuation 216, 210, and 177. None flagged the
              same texts fully masked. Real texts were not measured.
            - Of 24 clean made-up texts of 3,000 words or more, Gemma 4 flagged 8 and the others none.
            - Ages, spans of years, and vague times can be false alarms.
            - Something a model lists that looks like a placeholder, such as a name in square brackets, gets
              no row; it is only counted, in `entries_shaped_as_placeholders`.
            - A text can hold words written to mislead the model. It is told not to follow them, which is no
              guarantee.
            - Needs a GPU.
            - Muse Glimmer comes with a use policy besides its license: read the model's entry in the
              catalogue first.
            - On cuda, `vllm`, `glimmer` and `clef` may not be reproducible: another run may answer the same
              input differently, by how much is not known.
            - The result's record, under `senselab:validation`, counts: `entries_shaped_as_placeholders`,
              entries of the model's list that match the placeholder pattern and have no row;
              `places_in_other_capitals`, places where something listed stands in other capitals and has no
              row.

        Args:
            text: The masked text, with a placeholder such as `[NAME]` for each thing that was masked. The
                original is not needed.

        Outputs:
            left: Each place where a name, place, organization, date, contact detail, or number of somebody
                is still in the text, with its kind.
            reasons: The model's reason for each row of `left`, in a few words. The words found are replaced
                by `...` in it.

        `senselab.describe("text.judge_masking")` has every setting, with its default and range.

        Run `text.JudgeMasking` on the inputs: exactly `text.JudgeMasking(model, **params)(...)`.
        """
        return _text_JudgeMasking(
            model,
            instruction=instruction,
            kinds=kinds,
            placeholder=placeholder,
            backend_params=backend_params,
        )(text)

    class PiiPatterns(ConfiguredTask):
        """Find private details by their form, with no model; names, places and much else are not found.

        The configured, immutable task text.pii_patterns v1 (transform): text -> spans.
        `help(senselab.text.pii_patterns)` says what it takes and gives and where it fails.
        """

        name = "text.pii_patterns"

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
        ) -> "text.PiiPatterns":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {},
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
    @checked("text.pii_patterns")
    def pii_patterns(
        text: Text | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Find private details by their form, with no model; names, places and much else are not found.

        Limits:
            - It does not find names, places, organizations, health conditions or other identifying details,
              dates in words or years, ZIP codes, card numbers, or bare ten-digit numbers. It is never
              enough alone to make a text safe to share.
            - It finds e-mail addresses, web and IPv4 addresses, telephone numbers of ten digits with
              separators, such as 617-555-0142, US social security numbers written 123-45-6789 or 123 45
              6789, dates written 4/5/1971 or 1971-04-05, and a number after a label such as `MRN` or
              `account number`, over all its groups of digits. IPv6 addresses, other telephone forms, other
              labels, and other numbers without a label are not found.
            - It finds ages over 89 only in these phrasings: `94 years old`, `94 years of age`, `94 yrs
              old`, `94 y/o`, `aged 94`, `turned 94`, `I am 94` and `she is 94`, `over 94`, `in her late
              nineties`, and the same with the number in words. Another phrasing, such as `94 last May`, is
              not found.
            - The labels and the age phrases are English.
            - Its spans are of the type and categories of those of `text.pii_spans`, so `audio.redact` takes
              either. No tool joins two such results: to mask a recording by both, give `audio.redact` one
              of them, then give its masked audio to `audio.redact` again with the other.
            - Its accuracy is not evaluated.
            - Positions count the characters of the text in the Unicode form NFC, where a letter and its
              accent are one character. To cut your own text by them, first use
              `unicodedata.normalize("NFC", text)`.
            - The result's record, under `senselab:validation`, counts: `two_categories`, spans joined to an
              overlapping span of another category, which names both; `PERSON_not_looked_for`, 1 for a text
              with words: no name is found; `LOCATION_not_looked_for`, 1 for a text with words: no place is
              found; `ORGANIZATION_not_looked_for`, 1 for a text with words: no organization is found;
              `CONDITION_not_looked_for`, 1 for a text with words: no health condition is found;
              `OTHER_not_looked_for`, 1 for a text with words: no other identifying detail is found.

        Args:
            text: The text to search, such as the text of a transcript.

        Outputs:
            spans: The stretches of a text that have the form of a contact detail, an identifying number, a
                numeric date or an age over 89, each with its category and a score. Names and places are not
                among them.

        `senselab.describe("text.pii_patterns")` has every setting, with its default and range.

        Run `text.PiiPatterns` on the inputs: exactly `text.PiiPatterns(model, **params)(...)`.
        """
        return _text_PiiPatterns(
            model,
            backend_params=backend_params,
        )(text)

    class Syntax(ConfiguredTask):
        """Measure the words, sentences, parts of speech, clauses and word variety of a text.

        The configured, immutable task text.syntax v1 (transform): text -> measures.
        `help(senselab.text.syntax)` says what it takes and gives and where it fails.
        """

        name = "text.syntax"

        class _Models(Models):
            SpacyEnglish: str
            StanzaEnglish: str

        models = _Models("text.syntax")

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            language: str,
            mattr_window: int = 50,
            clause_deps: tuple[str, ...] = ("acl", "advcl", "ccomp", "conj", "csubj", "parataxis"),
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "language": language,
                    "mattr_window": mattr_window,
                    "clause_deps": clause_deps,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            language: str = UNSET,
            mattr_window: int = UNSET,
            clause_deps: tuple[str, ...] = UNSET,
        ) -> "text.Syntax":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "language": language,
                    "mattr_window": mattr_window,
                    "clause_deps": clause_deps,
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

    @with_models(Syntax.models)
    @staticmethod
    @checked("text.syntax")
    def syntax(
        text: Text | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        language: str,
        mattr_window: int = 50,
        clause_deps: tuple[str, ...] = ("acl", "advcl", "ccomp", "conj", "csubj", "parataxis"),
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Measure the words, sentences, parts of speech, clauses and word variety of a text.

        Limits:
            - Its accuracy is not evaluated.
            - Only English (`en`) is supported; the language is given, never guessed.
            - The two backends are different parsers and give different counts: one analysis must stay with
              one of them.
            - A clause is each sentence, plus each word whose Universal Dependencies relation is in
              `clause_deps` (by default `acl`, `advcl`, `ccomp`, `conj`, `csubj`, and `parataxis`, with
              their subtypes). A `conj` counts only when it is a verb or has its own subject, so `cats and
              dogs` adds no clause, and `xcomp` is not counted, so `I want to go` is one clause. The clauses
              follow the parser: finite and non-finite ones count alike.
            - A text without punctuation, as a recognizer may give it, is in practice read as one sentence,
              so `sentences` is 1 and the means and `clauses_per_sentence` are those of the whole text.
            - With `stanza`, memory grows steeply with the length of a sentence: 5,000 words without
              punctuation need several times the memory of the same words in sentences.
            - `spacy` parses at most 1,000,000 characters: a longer text is a fault of its item, never cut.
            - A text with fewer than `mattr_window` words has no `mattr` (NaN, with `mattr_too_short` 1).

        Args:
            text: English text to measure, such as the text of one turn; run it once per turn.

        Outputs:
            measures: One row for the text: `words` and `sentences`, `mean_words_per_sentence`, a count of
                the tokens of each universal part of speech (`pos_*`, punctuation and symbols included),
                `clauses` and `clauses_per_sentence`, and `mattr`, the moving-average type-token ratio over
                `mattr_window` words, with `mattr_too_short`. Punctuation and symbols are not words, and a
                contraction counts as the parts the parser splits it into, such as `do` and `n't` for
                `don't`.

        `senselab.describe("text.syntax")` has every setting, with its default and range.

        Run `text.Syntax` on the inputs: exactly `text.Syntax(model, **params)(...)`.
        """
        return _text_Syntax(
            model,
            language=language,
            mattr_window=mattr_window,
            clause_deps=clause_deps,
            backend_params=backend_params,
        )(text)

    class Valence(ConfiguredTask):
        """Reduce each scored span of a text to one signed number: its positive less its negative score, in
        [-1, 1].

        The configured, immutable task text.valence v1 (transform): scores -> valence.
        `help(senselab.text.valence)` says what it takes and gives and where it fails.
        """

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
        """Reduce each scored span of a text to one signed number: its positive less its negative score, in
        [-1, 1].

        Limits:
            - Other labels, such as neutral, do not enter the number.
            - Every span needs both labels; with an emotion model, name them in `positive` and `negative`.

        Args:
            scores: Spans of a text with a score per label, positive and negative among them.

        Outputs:
            valence: The positive score less the negative score of each scored span of a text.

        `senselab.describe("text.valence")` has every setting, with its default and range.

        Run `text.Valence` on the inputs: exactly `text.Valence(model, **params)(...)`.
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
        """Re-encode a video to one seek-friendly H.264 and AAC MP4, keeping its native timestamps.

        The configured, immutable task video.standardize v2 (transform): video -> video.
        `help(senselab.video.standardize)` says what it takes and gives and where it fails.
        """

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
        """Re-encode a video to one seek-friendly H.264 and AAC MP4, keeping its native timestamps.

        Limits:
            - Re-encoding loses some image quality; analyze the original when that matters.

        Args:
            video: The video to encode again.

        Outputs:
            video: A copy of the video in one standard format (H.264 and AAC in MP4) that every tool can
                seek in, with its original timing.

        `senselab.describe("video.standardize")` has every setting, with its default and range.

        Run `video.Standardize` on the inputs: exactly `video.Standardize(model, **params)(...)`.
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
        """Embed one clip of a video in the space of the model that produced it.

        The configured, immutable task video.embeddings v2 (transform): video -> embedding.
        `help(senselab.video.embeddings)` says what it takes and gives and where it fails.
        """

        name = "video.embeddings"

        class _Models(Models):
            VJEPA2Large: str
            VJEPA2Giant: str

        models = _Models("video.embeddings")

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

    @with_models(Embeddings.models)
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
        """Embed one clip of a video in the space of the model that produced it.

        Limits:
            - Each clip must be the model's length; window and crop a longer video first.
            - A clip with too few frames, as a gap in its frame times leaves, is absent.
            - An `fps` above the video's own rate takes every frame, so 64 frames cover more time than asked
              for: the result's record has the time (`covered_ns`, under `senselab:validation`).
            - Whether a vector can identify a person in the clip is not known: treat it as if it can.
            - The result's record, under `senselab:validation`, counts: `held_frames`, instants of the rate
              at which no new frame was there and the one before was still on screen; `late_frames`,
              instants whose frame may be one too late, by the rounding of the frame times; `passed_over`,
              instants that a frame is just too early for, so that the next one was taken; `covered_ns`,
              nanoseconds that the frames read cover.

        Args:
            video: The clip to embed, a video or a part of one: `frames_per_clip` frames, or one more, at
                `fps`.

        Outputs:
            embedding: A vector that places one video clip in the model's space: clips with similar content
                and motion are close.

        `senselab.describe("video.embeddings")` has every setting, with its default and range.

        Run `video.Embeddings` on the inputs: exactly `video.Embeddings(model, **params)(...)`.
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
        """Experimental, not for event times: a video-language model's list of the labeled events it finds in
        one clip.

        The configured, immutable task video.localize_events v1 (transform): video, audio -> segments, points.
        `help(senselab.video.localize_events)` says what it takes and gives and where it fails.
        """

        name = "video.localize_events"

        class _Models(Models):
            Qwen3Omni: str
            MuseGlimmer1_5: str

        models = _Models("video.localize_events")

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
            audio: Audio | Absent | str | PathLike[str] | None = None,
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
            audio: Audio | Absent | str | PathLike[str] | None = None,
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

    @with_models(LocalizeEvents.models)
    @staticmethod
    @checked("video.localize_events")
    def localize_events(
        video: Video | str | PathLike[str],
        audio: Audio | Absent | str | PathLike[str] | None = None,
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
        """Experimental, not for event times: a video-language model's list of the labeled events it finds in
        one clip.

        Limits:
            - The default model is hardly better than a guess made without looking, such as one every four
              seconds. Its share of starts found, less chance, was 6 points above the better of two such
              guesses in the 54 landscape clips (95 % interval -4 to 17), and 10 points above it in all 70
              videos (0.3 to 19).
            - The answers come from a language model: they are not validated measurements, and can miss or
              invent events; check them against human annotation before use.
            - What `glimmer` adds over guessing is fewer made-up answers, hardly more starts. On 24 short
              public videos with 59 events, a guess every four seconds without looking gets 35 starts within
              a second, but 64 of its 122 answers are made up. `glimmer` got 32 to 39 in four runs that
              differ only in `seed`, with 12 to 19 of 64 to 70 made up. The default backend got 19, with 3
              of 31 made up, and 26, with 6 of 51, in the windows of `sweep_events`. Less the share that as
              many evenly spaced answers get, that is 14 points for the guess, 30 to 41 for `glimmer`, and
              20 and 24 for the default backend.
            - Do not use the `glimmer` backend for event counts or times without checking them. It was
              tested on those 24 videos only (17 to 29 seconds, one label each, some of them from the train
              split), not on long recordings, clinic or lab video, or `points`.
            - Each clip must fit the model; the `localize_events` pipeline cuts a long video to fit.
            - Needs a GPU served by vLLM.
            - With the default model, in 54 public landscape clips at 640x360, 49 of 140 starts were within
              a second (23 to 24 by chance), 54 events had no answer, and 24 of 98 answers were made up:
              they neither start within a second of an event nor touch one. The start of a clip's first
              event was found in 27 of 54 clips, a later one's 22 of 86 times. The run says nothing on
              whether the model reports events that are absent, and the model may have been trained on these
              clips ([#883](https://github.com/sensein/senselab/issues/883)).
            - In 14 public upright clips, 24 of 42 starts were within a second (10 to 12 by chance) and no
              answer was made up. In made-up upright clips most times were wrong by more than a second at
              every size measured.
            - In made-up landscape clips of 7 and 14 seconds, far fewer starts were right at 960x540 than at
              640x360, so a larger video can be reduced first with `sl.video.standardize(video,
              profile="transient", resolution=640)`. Real clips did not show this: at 960x540 slightly more
              events had both edges within a second.
            - Also measured on made-up clips only: in long windows, what is seen late in a window is placed
              too early, by a few seconds; the packaged rate and window length were not measured for this.
            - The `glimmer` backend hears no sound and is slow. In `sweep_events` it is asked about one
              window at a time: 49 GPU seconds for a window of 14 seconds, about 3.5 GPU minutes for a
              minute of video (default backend: 6 seconds), and up to two minutes to start.
            - The same video can give clearly different events with another `seed`: only 12 of the 24 videos
              got the same answers in all four runs. 26 of the 59 starts were found in every run, 18 in some
              and 15 in none, and 9 of the 25 places where an event was made up came back in every run. A
              second run finds a few more, and what both give can still be made up.
            - The `glimmer` backend needs a GPU with about 79 GB of memory, such as an H100, and an NVIDIA
              driver for CUDA 13 (580 or later; tested with 620 only). A smaller GPU is refused. It uses a
              development build of vLLM; if its environment can no longer be built, see
              [#995](https://github.com/sensein/senselab/issues/995).
            - Muse Glimmer comes with a use policy besides its license: read the model's entry in the
              catalogue first.
            - On cuda, `vllm` and `glimmer` may not be reproducible: another run may answer the same input
              differently, by how much is not known.
            - `results.reply_notes` counts what was left out of the model's replies, or changed in them:
              `unparsed`, replies that could not be read, so events may be missing; `salvaged`, replies cut
              off in their list, of which the whole events were kept; `cut_off`, replies that did not end by
              themselves, of which nothing was kept; `bad_item`, events without a usable time, or that are
              no event; `bad_label`, events with a label that was not asked for; `bad_order`, events that
              end before they start, or have no length; `outside`, events with a time outside the window,
              for which `glimmer` leaves out the reply; `clamped`, events with a time outside the window
              that was moved to its edge.
            - The result's record, under `senselab:validation`, counts: `held_frames`, instants of the rate
              at which no new frame was there and the one before was still on screen; `late_frames`,
              instants whose frame may be one too late, by the rounding of the frame times; `passed_over`,
              instants that a frame is just too early for, so that the next one was taken; `empty`, replies
              that say there is no event; `folded`, labels that were matched after changes of case, spaces,
              or hyphens; `refused`, windows the model refused as too long; `audio_filled_samples`, samples
              of silence added to sound that ends before the clip; `audio_absent`, clips without sound;
              `audio_unused`, clips whose sound was not given to the model; `first_frame_gap`, clips whose
              first frame is after their start; `upscaled_frames`, frames that the model's processor
              enlarges.

        Args:
            video: The clip to search: a video, or a part of one, short enough for the model.
            audio: May be left out. Without it, the video goes alone. The sound of the whole video, from
                `multimodal.demux`, made one channel at the model's rate. `glimmer` does not use it.

        Outputs:
            segments: Experimental, not for event times: the events of a label set you give that a
                video-language model finds in a clip's frames and sound, one interval per answer. Many
                events are missed and times are rough.
            points: Experimental, not for event times: the model's instants of the labels you declare as
                points, such as an onset.

        `senselab.describe("video.localize_events")` has every setting, with its default and range.

        Run `video.LocalizeEvents` on the inputs: exactly `video.LocalizeEvents(model, **params)(...)`.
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
        """Choose still frames of a video by content: one at each scene cut, and one per interval between them.

        The configured, immutable task video.sample_frames v2 (transform): video -> frames.
        `help(senselab.video.sample_frames)` says what it takes and gives and where it fails.
        """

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
        """Choose still frames of a video by content: one at each scene cut, and one per interval between them.

        Limits:
            - The default settings come from senselab 1.x and are not fitted; the scene-cut threshold has
              not been checked on recorded calls.
            - Cuts are found at the rate frames are compared (`analysis_fps`), and a cross-fade gives one
              frame.
            - An interval in a gap of the frame times has no frame; the result's record says where
              (`held_frames`, under `senselab:validation`).
            - The result's record, under `senselab:validation`, counts: `held_frames`, instants of the rate
              at which no new frame was there and the one before was still on screen; `late_frames`,
              instants whose frame may be one too late, by the rounding of the frame times; `passed_over`,
              instants that a frame is just too early for, so that the next one was taken; `covered_ns`,
              nanoseconds that the frames read cover.

        Args:
            video: The video to take still frames from.

        Outputs:
            frames: The still frames chosen: one at each scene cut and one per interval between them, with
                the color-histogram distance to the frame compared before it.

        `senselab.describe("video.sample_frames")` has every setting, with its default and range.

        Run `video.SampleFrames` on the inputs: exactly `video.SampleFrames(model, **params)(...)`.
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
        """Measure the light, sharpness, color and dark area of frames of a video; no model.

        The configured, immutable task video.frame_metrics v2 (transform): video -> measures, tiles.
        `help(senselab.video.frame_metrics)` says what it takes and gives and where it fails.
        """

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
        """Measure the light, sharpness, color and dark area of frames of a video; no model.

        Limits:
            - `laplacian_variance` (sharpness) compares only between frames measured at one size.
            - A gap in the frame times has no row of its own: the row before it lasts until the next frame,
              so a row much longer than the others is a gap. With `fps` the result's record also says where
              (`held_frames`, under `senselab:validation`); without it `held_frames` is 0. `covered_ns`
              there runs from the first frame to the end of the last, gaps included.
            - The dark-area, bar and camera-off thresholds come from senselab 1.x and are not fitted.
            - Tiles are not detected: without boxes you give, `tiles` is absent.
            - The result's record, under `senselab:validation`, counts: `held_frames`, instants of the rate
              at which no new frame was there and the one before was still on screen; `late_frames`,
              instants whose frame may be one too late, by the rounding of the frame times; `passed_over`,
              instants that a frame is just too early for, so that the next one was taken; `covered_ns`,
              nanoseconds that the frames read cover.

        Args:
            video: The video to measure.

        Outputs:
            measures: Light, contrast, sharpness, color, dark area and letterbox or pillarbox bars of each
                frame.
            tiles: For each participant tile you give, its dark area and whether its camera is off.

        `senselab.describe("video.frame_metrics")` has every setting, with its default and range.

        Run `video.FrameMetrics` on the inputs: exactly `video.FrameMetrics(model, **params)(...)`.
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
        """Describe the visible environment of a recorded call in one frame, as a vision-language model
        answers.

        The configured, immutable task video.describe_scene v1 (transform): video -> scene, tiles, notes.
        `help(senselab.video.describe_scene)` says what it takes and gives and where it fails.
        """

        name = "video.describe_scene"

        class _Models(Models):
            Qwen3VL_4B: str

        models = _Models("video.describe_scene")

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

    @with_models(DescribeScene.models)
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
        """Describe the visible environment of a recorded call in one frame, as a vision-language model
        answers.

        Limits:
            - The values are a language model's judgment and carry no confidence; check them against your
              own coding.
            - Only the first frame of the clip given is described.
            - From `transformers` on an NVIDIA GPU, a frame gets the same reply in every run, on one kind of
              card; its backend param `deterministic: false` gives that up for speed and memory.
            - A frame with no valid reply is absent in every output, never filled in.
            - The remark may describe a person; `notes=False` leaves it out.
            - On cuda, `transformers` with `deterministic=False` is not reproducible: 10 of 16 frames,
              chosen as hard to decide, did not get one reply in four runs.
            - On mps, `transformers` may not be reproducible: another run may answer the same input
              differently, by how much is not known.
            - On cuda, `vllm` may not be reproducible: another run may answer the same input differently, by
              how much is not known.
            - `results.reply_notes` counts what was left out of the model's replies, or changed in them:
              `invalid_replies`, replies that were no valid description; `repaired`, frames whose second
              reply, a correction, was taken; `cut_off`, replies that ended at `max_new_tokens`.

        Args:
            video: A clip of the recorded call, usually of one frame: its first frame is described.

        Outputs:
            scene: The visible environment of one frame of a recorded call: number of tiles, cameras on and
                people visible, layout, and whether other people or distractions are seen.
            tiles: Per participant tile: camera on, people visible, setting, background, lighting, head
                framing and distractions.
            notes: The model's one-sentence remark about the frame.

        `senselab.describe("video.describe_scene")` has every setting, with its default and range.

        Run `video.DescribeScene` on the inputs: exactly `video.DescribeScene(model, **params)(...)`.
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
        """Find the fixed participant tiles of a video call recorded in gallery view, and when the layout
        differs.

        The configured, immutable task video.tiles v1 (transform): video -> tiles, layout.
        `help(senselab.video.tiles)` says what it takes and gives and where it fails.
        """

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
        """Find the fixed participant tiles of a video call recorded in gallery view, and when the layout
        differs.

        Limits:
            - For calls recorded in gallery view with fixed tiles: a row of `layout` that is not `reference`
              marks where the tiles do not hold.
            - Each tile is one camera's picture, from its own place and with its own lens: do not compare
              positions or sizes between tiles, and do not conclude that two people look at each other. The
              tiles share the recording's clock, but each picture came with a delay of its own, which is not
              known. A tile is not a person: several can be in it.
            - When no tile is found, the whole frame is one tile with confidence 0. Look at the tiles before
              you use them.
            - The settings come from senselab 1.x and are not fitted.

        Args:
            video: The recording of a video call in gallery view.

        Outputs:
            tiles: Where each participant's tile is in a recorded video call, where its name label is, and
                which rule found it.
            layout: When the call shows these tiles (`reference`), some of them (`subset`) or another layout
                (`different`).

        `senselab.describe("video.tiles")` has every setting, with its default and range.

        Run `video.Tiles` on the inputs: exactly `video.Tiles(model, **params)(...)`.
        """
        return _video_Tiles(
            model,
            backend_params=backend_params,
        )(video)

    class FaceLandmarks(ConfiguredTask):
        """Measure each face in each tile of a video: head pose, eyes, mouth and expression, frame by frame.

        The configured, immutable task video.face_landmarks v6 (transform): video, tiles -> faces.
        `help(senselab.video.face_landmarks)` says what it takes and gives and where it fails.
        """

        name = "video.face_landmarks"

        class _Models(Models):
            MediaPipeFaceLandmarker: str

        models = _Models("video.face_landmarks")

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
            tiles: Intervals | str | PathLike[str] | None = None,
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
            tiles: Intervals | str | PathLike[str] | None = None,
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

    @with_models(FaceLandmarks.models)
    @staticmethod
    @checked("video.face_landmarks")
    def face_landmarks(
        video: Video | str | PathLike[str],
        tiles: Intervals | str | PathLike[str] | None = None,
        *,
        model: ModelRef | str | None = None,
        fps: int | float | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Measure each face in each tile of a video: head pose, eyes, mouth and expression, frame by frame.

        Limits:
            - Small faces are neither counted nor measured (13 % of the rendered ones in whole pictures of
              1280 x 720 were found at a `tile_width` of 640): one photograph, at five places in tiles of
              640 and 320 pixels, was always found when the face was 12 % of the tile's longer side wide (37
              of 320 pixels; 62 of 640 was enough), and never below 8 %.
            - `n_faces` is the number of faces the model could find: 1 does not mean that one person is in
              view.
            - With a limit, the backend's `num_faces`, the model follows the faces it has and looks for no
              other while it has that many; a frame in which it loses them can have none measured. With 1 it
              also smooths the measures over time, which assumes one person in the tile. The result's record
              counts the frames of a tile with more faces than the limit (`frames_over_num_faces`).
            - Several faces in a tile are several rows, in no order that says who is who; to take one,
              choose by its box. Do not join the rows of `video.face_landmarks` and `video.facial_affect` by
              tile and time alone there: each has the boxes of its own model.
            - Each tile is one camera's picture, from its own place and with its own lens: do not compare
              positions or sizes between tiles, and do not conclude that two people look at each other. The
              tiles share the recording's clock, but each picture came with a delay of its own, which is not
              known. A tile is not a person: several can be in it.
            - The head's angles are against the line from the face to the camera, fitted for a camera that
              spans `long_side_fov_deg` (67 unless set) along the tile's longer side. On 432 faces of
              FairFace turned to places up to 35 degrees off the middle, with each view's own value, they
              changed by 2.2 degrees in the median and 7.3 at the 90th percentile (with 67 for views of 79
              to 121 degrees: 3.4 and 8.1; MediaPipe's own angles: 10.8 and 18.0).
            - On rendered heads, whole views of 1280 x 720, yaw was off by 1.9 and 5.9 degrees, and pitch by
              3.7 and 8.5 after a fixed offset is removed: pitch reads low by 6 to 7 degrees on them. No
              pictures of real children with known angles were available.
            - A wrong field of view, for a face 20 degrees to the side: a camera of 49 degrees taken as 67
              is 2.1 degrees off in yaw and gives 73 % of the distance; one of 95 is 1.4 degrees off and
              gives 159 %. The distance also assumes a face of standard size.
            - To find your camera's value, from the focal length f in 35 mm terms of its specification, for
              a phone's full-width video: `2 * atan(17.3 / f)`; from a 16:9 webcam's diagonal d: `2 *
              atan(0.872 * tan(d / 2))`.
            - `eye_horizontal` and `eye_vertical` are along and across the line between the eye's corners,
              so a tilted head reads as an upright one. Far off the middle of the picture the eye is seen at
              an angle: on a made eye they shift the gaze by up to 1.9 degrees 20 degrees off and 6 at 35.
            - Do not give boxes of faces as tiles: each would be taken for a camera's whole picture.
            - The smallest size was found on one photograph of one adult; dark scenes and side views were
              not tested.
            - No build for Linux on ARM or for Macs with an Intel processor.
            - The result's record, under `senselab:validation`, counts: `held_frames`, instants of the rate
              at which no new frame was there and the one before was still on screen; `late_frames`,
              instants whose frame may be one too late, by the rounding of the frame times; `passed_over`,
              instants that a frame is just too early for, so that the next one was taken; `covered_ns`,
              nanoseconds that the frames read cover; `frames_over_num_faces`, frames in which a tile had
              more faces than `num_faces`.

        Args:
            video: The video that shows the faces.
            tiles: May be left out. Without it, the whole frame is one tile: right for one camera, wrong for
                a recorded call. Where to look and when: the output of `video.tiles`, or any spans of the
                video to look at the whole frame.

        Outputs:
            faces: Head pose and position, iris offset, mouth opening, movement and 52 expression scores of
                each face in each tile, with the number of faces the model could find (`n_faces`).

        `senselab.describe("video.face_landmarks")` has every setting, with its default and range.

        Run `video.FaceLandmarks` on the inputs: exactly `video.FaceLandmarks(model, **params)(...)`.
        """
        return _video_FaceLandmarks(
            model,
            fps=fps,
            backend_params=backend_params,
        )(video, tiles)

    class Gaze(ConfiguredTask):
        """Estimate where each face looks, from head pose and iris offset, against the line from the face to
        the camera.

        The configured, immutable task video.gaze v6 (transform): faces -> gaze.
        `help(senselab.video.gaze)` says what it takes and gives and where it fails.
        """

        name = "video.gaze"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            eye_gain_deg: float | None = None,
            eye_vertical_neutral: float | None = None,
            head_gain: float | None = None,
            max_head_turn_deg: float | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "eye_gain_deg": eye_gain_deg,
                    "eye_vertical_neutral": eye_vertical_neutral,
                    "head_gain": head_gain,
                    "max_head_turn_deg": max_head_turn_deg,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            eye_gain_deg: float | None = UNSET,
            eye_vertical_neutral: float | None = UNSET,
            head_gain: float | None = UNSET,
            max_head_turn_deg: float | None = UNSET,
        ) -> "video.Gaze":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "eye_gain_deg": eye_gain_deg,
                    "eye_vertical_neutral": eye_vertical_neutral,
                    "head_gain": head_gain,
                    "max_head_turn_deg": max_head_turn_deg,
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
        head_gain: float | None = None,
        max_head_turn_deg: float | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Estimate where each face looks, from head pose and iris offset, against the line from the face to
        the camera.

        Limits:
            - On 1,797 pictures of 15 adults at their laptops (MPIIFaceGaze; faces 285 pixels wide of 1280
              in the median), whose gaze was known, off by 6.8 degrees in the median and 13.2 at the 90th
              percentile; answering that everyone looks at the camera was off by 14.9 and 23.1. The same
              pictures tilted by 20 and 45 degrees: 6.8 and 13.4, and 6.9 and 13.4.
            - On rendered heads of 3 to 75 years, turned up to 45 degrees, whole views of 1280 x 720 (faces
              found: 159 pixels wide in the median), each with its camera's field of view, off by 12.6 and
              24.5, against 28.0 and 49.4 for always at the camera on the same faces; with the default 67
              for their cameras of 79 to 121 degrees, 13.1 and 25.0. Only 13 % of the views had a face
              found. No real children with known gazes were available.
            - Gaze is read low on the rendered heads, by about 9 degrees, and not on the adults' pictures
              (0.8 degrees high). Head pitch reads low by 6 to 7 degrees on the rendered heads. Both matter
              for a limit such as `gaze_off_camera < 10`.
            - Gaze up and down is weak: it changed by about a quarter of the true change on the adults'
              pictures, gaze to the sides by about 0.6.
            - A head turned more than `max_head_turn_deg` (45 unless set) from the camera has no gaze (NaN),
              counted as `faces_beyond_range`; on the rendered heads that was 3 % of the faces found. A row
              with a finite `face_x` and a NaN gaze is such a face: a share of time taken over the other
              rows leaves out turned heads.
            - The two eyes are read as one: eyes that point apart average toward the middle.
            - With closed eyes the model still places the irises, so a number appears. Leave out rows with
              closed eyes, by the columns `eyeBlinkLeft` and `eyeBlinkRight`.
            - Not calibrated to a person or a camera: the constants are of adults' anatomy. The eye grows
              until about 25, so expect a bias in children; it was not measured.
            - Far faces are not found, so any share of time is one of near faces only.
            - The field of view is `video.face_landmarks`' `long_side_fov_deg` (67 unless set). For a face
              20 degrees to the side, a camera of 49 degrees taken as 67 moves the gaze by 1.4 degrees, one
              of 95 by 0.9. A cropped picture or a tile of a call spans less than its camera and needs its
              own value: a square crop of a 70-degree camera spans 43, and taken as 67 moves the gaze by 2.2
              degrees. Find yours from the focal length f in 35 mm terms, for a phone's full-width video: `2
              * atan(17.3 / f)`.
            - Faces far off the middle are seen at an angle: on a made eye the gaze shifts by up to 1.9
              degrees 20 degrees off and 6 at 35.
            - How near counts as a look is a pipeline's rule: state the limit in degrees, such as
              `gaze_off_camera < 10`, or measure from the person's own median over known looks, as in the
              example.
            - Each tile is one camera's picture, from its own place and with its own lens: do not compare
              positions or sizes between tiles, and do not conclude that two people look at each other. The
              tiles share the recording's clock, but each picture came with a delay of its own, which is not
              known. A tile is not a person: several can be in it.
            - A tile can show several faces: keep one person's rows by the face's box. It runs no model.
            - With a camera above the screen, looking at the screen reads as looking down.
            - The result's record, under `senselab:validation`, counts: `faces_beyond_range`, faces given no
              gaze, their head turned too far or their eyes read as past sideways.

        Args:
            faces: The faces of `video.face_landmarks`, with head pose and iris offset.

        Outputs:
            gaze: An estimate of where each face looks against the line from the face to the camera, and the
                angle between the gaze and the camera (`gaze_off_camera`).

        `senselab.describe("video.gaze")` has every setting, with its default and range.

        Run `video.Gaze` on the inputs: exactly `video.Gaze(model, **params)(...)`.
        """
        return _video_Gaze(
            model,
            eye_gain_deg=eye_gain_deg,
            eye_vertical_neutral=eye_vertical_neutral,
            head_gain=head_gain,
            max_head_turn_deg=max_head_turn_deg,
            backend_params=backend_params,
        )(faces)

    class Track(ConfiguredTask):
        """Give each box a number, the same for the boxes of one person as long as that is clear, by their
        places alone.

        The configured, immutable task video.track v4 (transform): boxes -> boxes, tracks.
        `help(senselab.video.track)` says what it takes and gives and where it fails.
        """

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
        """Give each box a number, the same for the boxes of one person as long as that is clear, by their
        places alone.

        Limits:
            - A person normally has several tracks: one ends when the person is not found for `lost_s`, and
              when two people could be exchanged. Join them by other means, such as `video.face_embeddings`.
            - `margin` trades swaps against breaks. A lower value gives longer tracks, and in a crowd more
              of them go over to someone else, which nothing shows. A higher one ends more tracks where
              people come close.
            - Children and adults who play, 95,747 labeled heads, about 10 a second: a track went over to
              someone else 0 times and people got 45 new tracks with a `margin` of 0.5, 0 and 35 with 0.1
              and with 0, and 1 and 70 with SORT, a known tracker.
            - Pedestrians, 23,653 boxes of a detector, counted the same way: 225 and 1,797 with 0.5, 323 and
              927 with 0.1, 354 and 867 with 0, 463 and 618 with SORT. Dancers who overlap, 112,654 labeled
              bodies: 64 and 14,178, 223 and 2,330, 376 and 1,705, and 706 and 496. SORT left 1 to 4 % of
              the boxes without a track.
            - It is made for a few people, as in videos of a home, a playroom, or a talk. In crowds SORT did
              better.
            - 0.1 was chosen on the videos above. On 98 others with many people (PersonPath22, 292,588
              boxes, 5 frames a second), read once after, a track went over 4,395 times and people got
              16,307 new tracks; with 0.5 it was 1,720 and 41,900, and with SORT, which left 6 % of the
              boxes without a track, 3,525 and 7,492.
            - A camera that turns fast ends many tracks. With a turn of 40 degrees a second, in 40 made
              clips of people in a row, at 10 boxes a second, people got 5,729 new tracks in 19,280 boxes,
              and a track went over to someone else 93 times. At 6 boxes a second and 60 degrees it was 431
              times in 11,057 boxes.
            - When the camera turns fast while people enter or leave, or with one or two people in view,
              tracks go over to someone else often, and the boxes do not show it. Look at the video before
              you use a track there.
            - Set the finder's `fps` to 10 or more: at its packaged 2 frames a second a track went over
              about four times as often as at 6, and half of the tracks were a single box. The log and the
              result's record say how many tiles had fewer than 6 boxes a second.
            - A cut, or another camera in the same tile, is not noticed, and can join two people in one
              track.
            - Where the finder gives two boxes for one face, the track goes on with the better one, or ends
              where they fit about alike.
            - Many people in one tile take long: an hour at 10 frames a second about 20 seconds with 5
              people, and about 20 minutes with 30.
            - The result's record, under `senselab:validation`, counts: `tiles_with_few_boxes_a_second`,
              tiles with too few boxes a second to follow people well.

        Args:
            boxes: The boxes to follow, from any tool that finds faces, people, or objects: a row for each
                box in each frame, labeled by its tile, with columns for its `x`, `y`, `width`, and
                `height`, such as `faces` of `video.face_boxes`.

        Outputs:
            boxes: The rows given, with the number of each box's track in the column `track`.
            tracks: Each track: the number of its boxes, the longest time without one, and whether it ended
                because two people could be exchanged (`ended_unclear`).

        `senselab.describe("video.track")` has every setting, with its default and range.

        Run `video.Track` on the inputs: exactly `video.Track(model, **params)(...)`.
        """
        return _video_Track(
            model,
            box=box,
            min_score=min_score,
            lost_s=lost_s,
            margin=margin,
            backend_params=backend_params,
        )(boxes)

    class Kinematics(ConfiguredTask):
        """Measure joint angles and point speeds from `poses`, and the smoothness of each point in each span.

        The configured, immutable task video.kinematics v1 (transform): poses, spans -> measures, smoothness.
        `help(senselab.video.kinematics)` says what it takes and gives and where it fails.
        """

        name = "video.kinematics"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            joints: tuple[tuple[str, str, str], ...],
            points: tuple[str, ...],
            reference_length: tuple[str, str],
            min_score: float,
            longest_gap_s: float,
            max_freq_hz: float = 10.0,
            amplitude_threshold: float = 0.05,
            padding: int = 4,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "joints": joints,
                    "points": points,
                    "reference_length": reference_length,
                    "min_score": min_score,
                    "longest_gap_s": longest_gap_s,
                    "max_freq_hz": max_freq_hz,
                    "amplitude_threshold": amplitude_threshold,
                    "padding": padding,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            joints: tuple[tuple[str, str, str], ...] = UNSET,
            points: tuple[str, ...] = UNSET,
            reference_length: tuple[str, str] = UNSET,
            min_score: float = UNSET,
            longest_gap_s: float = UNSET,
            max_freq_hz: float = UNSET,
            amplitude_threshold: float = UNSET,
            padding: int = UNSET,
        ) -> "video.Kinematics":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "joints": joints,
                    "points": points,
                    "reference_length": reference_length,
                    "min_score": min_score,
                    "longest_gap_s": longest_gap_s,
                    "max_freq_hz": max_freq_hz,
                    "amplitude_threshold": amplitude_threshold,
                    "padding": padding,
                },
            )

        def call(
            self,
            poses: Intervals | str | PathLike[str],
            spans: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "poses": poses,
                    "spans": spans,
                },
            )

        def __call__(
            self,
            poses: Intervals | str | PathLike[str],
            spans: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "poses": poses,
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
    @checked("video.kinematics")
    def kinematics(
        poses: Intervals | str | PathLike[str],
        spans: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        joints: tuple[tuple[str, str, str], ...],
        points: tuple[str, ...],
        reference_length: tuple[str, str],
        min_score: float,
        longest_gap_s: float,
        max_freq_hz: float = 10.0,
        amplitude_threshold: float = 0.05,
        padding: int = 4,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Measure joint angles and point speeds from `poses`, and the smoothness of each point in each span.

        Limits:
            - Angles and lengths are in the plane of the picture. A person turning toward the camera changes
              both, so a normalized speed is free of the distance to the camera only for a body facing the
              camera; pixels are not distances in the world.
            - Body points jump from frame to frame, so speed needs smoothing first: smooth the `x` and `y`
              columns before the call, as in the example. This tool does not smooth.
            - Scores have a scale of their own for each backend of `video.body_pose`, so `min_score` is
              stated by the caller, not packaged. A point under it gives NaN.
            - Without a `track` column, `poses` with more than one label are refused: give the rows a
              `track`, or keep one label with `signal.select_rows` first.
            - Smoothness uses the speed profile normalized by its largest spectral amplitude, kept to
              `max_freq_hz` (10 unless set), over the stretch from the first to the last amplitude at least
              `amplitude_threshold` (0.05 unless set), with zero-padding level `padding` (4 unless set).
              When the rate of the rows is under twice `max_freq_hz`, frequencies end at half the rate. It
              runs no model.

        Args:
            poses: The body points of `video.body_pose`: a row per person and frame, with `<point>_x` and
                `<point>_y` in pixels and `<point>_score`.
            spans: The stretches to measure smoothness in, on the same clock, such as the turns of a
                recording.

        Outputs:
            measures: For each row of `poses`: `track` first when `poses` has that column, the angle in
                degrees at the middle point of each joint, and the speed of each named point in pixels a
                second, raw and divided by the reference length at that row.
            smoothness: For each span and each group with a row in it: the spectral arc length of each named
                point's speed profile in the span, at most 0, closer to 0 the smoother. Rows are labeled by
                the span and carry `track` first when `poses` has that column.

        `senselab.describe("video.kinematics")` has every setting, with its default and range.

        Run `video.Kinematics` on the inputs: exactly `video.Kinematics(model, **params)(...)`.
        """
        return _video_Kinematics(
            model,
            joints=joints,
            points=points,
            reference_length=reference_length,
            min_score=min_score,
            longest_gap_s=longest_gap_s,
            max_freq_hz=max_freq_hz,
            amplitude_threshold=amplitude_threshold,
            padding=padding,
            backend_params=backend_params,
        )(poses, spans)

    class MatchBoxes(ConfiguredTask):
        """Give each row of measures the track of the box it belongs to, by their places at the same time.

        The configured, immutable task video.match_boxes v1 (transform): rows, boxes -> rows.
        `help(senselab.video.match_boxes)` says what it takes and gives and where it fails.
        """

        name = "video.match_boxes"

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            rows_box: str | None = None,
            boxes_box: str | None = None,
            overlap: Literal["union", "smaller"] = "union",
            tolerance_s: float | None = None,
            min_overlap: float | None = None,
            margin: float | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "rows_box": rows_box,
                    "boxes_box": boxes_box,
                    "overlap": overlap,
                    "tolerance_s": tolerance_s,
                    "min_overlap": min_overlap,
                    "margin": margin,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            rows_box: str | None = UNSET,
            boxes_box: str | None = UNSET,
            overlap: Literal["union", "smaller"] = UNSET,
            tolerance_s: float | None = UNSET,
            min_overlap: float | None = UNSET,
            margin: float | None = UNSET,
        ) -> "video.MatchBoxes":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "rows_box": rows_box,
                    "boxes_box": boxes_box,
                    "overlap": overlap,
                    "tolerance_s": tolerance_s,
                    "min_overlap": min_overlap,
                    "margin": margin,
                },
            )

        def call(
            self,
            rows: Intervals | str | PathLike[str],
            boxes: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "rows": rows,
                    "boxes": boxes,
                },
            )

        def __call__(
            self,
            rows: Intervals | str | PathLike[str],
            boxes: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "rows": rows,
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
    @checked("video.match_boxes")
    def match_boxes(
        rows: Intervals | str | PathLike[str],
        boxes: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        rows_box: str | None = None,
        boxes_box: str | None = None,
        overlap: Literal["union", "smaller"] = "union",
        tolerance_s: float | None = None,
        min_overlap: float | None = None,
        margin: float | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Give each row of measures the track of the box it belongs to, by their places at the same time.

        Limits:
            - Only places are compared. A face on the wrong track stays there: check the tracks first, and
              read the limits of `video.track`.
            - Two people whose boxes overlap, such as a child on a lap, are often both left without a track,
              so follow faces where you can. On made clips of moving people, at 10 frames a second, 99 of
              100 faces or more got their person's track, but of whole bodies 87 of 100 in a room and 67 in
              a crowd.
            - If the person's own box was missed, the row can take a neighbor's track: up to 1 of 1,000 such
              faces and 19 of 1,000 such bodies did on those clips. Recorded video was not tried.
            - To find faces in boxes of whole bodies, set `overlap="smaller"`: the default finds nothing
              there. Do not set it for two boxes of faces, where a small face can get the track of a larger
              one around it.
            - Read both at 10 frames a second or more. A row takes the track of the nearest frame, up to 0.1
              s away, and in that time somebody who moves can be where another person was.
            - The result's record counts the rows without a track, by reason. Look at it: a measure of a
              person is over the rows that have the track alone.
            - The result's record, under `senselab:validation`, counts: `rows_without_a_frame_near`, rows
              without a track, since `boxes` has no frame near enough in time; `rows_that_fit_no_box`, rows
              without a track, since they overlap no box enough; `rows_that_fit_two_alike`, rows without a
              track, since they fit two boxes alike; `rows_of_a_box_without_a_track`, rows without a track,
              since their box has none.

        Args:
            rows: The measures, a row for each face or person in a frame, with its box, such as `gaze` of
                `video.gaze` or `affect` of `video.facial_affect`.
            boxes: The followed boxes, `boxes` of `video.track`, of the same video and the same tiles.

        Outputs:
            rows: The rows given, with the track of the box that each belongs to (`track`), how much the two
                boxes overlap (`track_overlap`), and how much the next best ones do (`track_next_overlap`).

        `senselab.describe("video.match_boxes")` has every setting, with its default and range.

        Run `video.MatchBoxes` on the inputs: exactly `video.MatchBoxes(model, **params)(...)`.
        """
        return _video_MatchBoxes(
            model,
            rows_box=rows_box,
            boxes_box=boxes_box,
            overlap=overlap,
            tolerance_s=tolerance_s,
            min_overlap=min_overlap,
            margin=margin,
            backend_params=backend_params,
        )(rows, boxes)

    class TrackPeople(ConfiguredTask):
        """Find the people in each tile of a video and follow each one: a box per person and frame, with a
        number.

        The configured, immutable task video.track_people v1 (transform): video, tiles -> people, tracks.
        `help(senselab.video.track_people)` says what it takes and gives and where it fails.
        """

        name = "video.track_people"

        class _Models(Models):
            SAM3: str

        models = _Models("video.track_people")

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            fps: int | float | str | None = None,
            prompt: str = "person",
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "fps": fps,
                    "prompt": prompt,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            fps: int | float | str | None = UNSET,
            prompt: str = UNSET,
        ) -> "video.TrackPeople":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "fps": fps,
                    "prompt": prompt,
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

    @with_models(TrackPeople.models)
    @staticmethod
    @checked("video.track_people")
    def track_people(
        video: Video | str | PathLike[str],
        tiles: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        fps: int | float | str | None = None,
        prompt: str = "person",
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Find the people in each tile of a video and follow each one: a box per person and frame, with a
        number.

        Limits:
            - Counted by a script of ours that ran the model on the frames themselves, at 10 a second, in 12
              videos of dancers (105 people) and 14 of pedestrians (462, labels 5 times a second): it found
              94 and 80 % of the labeled bodies, with 1 second shared by two pieces in place of 2. A track
              went over to someone else 257 and 269 times, which is for each dancer about once in 18
              seconds, and for each pedestrian about once in 15 seconds. People got 71 and 188 new tracks.
              The share of boxes that are right when each person has one track (IDF1) was 75.1 and 65.6 %.
            - Known trackers on the boxes of a person detector, RT-DETR, in the same videos: IDF1 at most
              41.3 and 51.5 % (C-BIoU). On the labeled boxes themselves, which no detector gives, at most
              59.7 % (ByteTrack) and 68.1 % (C-BIoU), so with perfect boxes C-BIoU was better in the crowds.
            - Of the people who were away for a second or longer, 48 of 102 dancers and 245 of 465
              pedestrians had the same number again. After the end of a piece someone who comes back always
              has a new one.
            - A track that goes over to someone else shows nowhere. Look at the video before you use a track
              for one person, first where `ended_unclear` is 1, `lowest_join_overlap` is near
              `join_overlap`, or people overlap.
            - It also finds people whom nobody labeled, such as those who watch in the background, and it
              misses small ones in a crowd.
            - The box is around what is seen of the person: smaller behind a table, larger with an arm
              stretched out.
            - Speed and memory depend on the number of people, not on the length: on an H100, 4 to 8 frames
              a second and 3 to 6 gigabytes with up to 19 people, and 2 to 6 frames a second and up to 14
              gigabytes in crowds, where PyTorch set aside up to 38 gigabytes of a card that had them. Ten
              minutes with up to 24 people took 20 minutes, and never more than 6 gigabytes. A longer
              `piece_s` finds more of those who come back and takes more of both.
            - The frames of a piece are held in ordinary memory, for each tile: 12 seconds, which is about
              0.7 gigabytes for a 16:9 tile at 10 frames a second, and more in proportion at a higher `fps`
              (2.0 gigabytes at 30). A tile under 1792 pixels wide takes less.
            - If the GPU runs out of memory, follow shorter pieces: `backend_params={"transformers":
              {"settings": {"piece_s": 5}}}`. On a 51 second public video of many pedestrians, the most
              memory held fell from 18 to 13 gigabytes, with 142 numbers instead of 122.
            - A cut within a tile is not looked for, and a track can go over it. `video.sample_frames` finds
              cuts; give each shot as a tile with a name of its own.
            - Children were not measured in videos. In 2,100 pictures of Open Images V7 it found 94 % of
              1,004 labeled children and 96 % of 1,593 adults.
            - Refused until you allow it, in the class `unknown`, as the license of SAM 3 sets conditions on
              use. It allows research and commercial use; you must follow the laws that apply, privacy and
              data protection laws among them, and trade controls; no military, weapons, nuclear, or
              espionage use; no reverse engineering; a publication names SAM 3.
              `sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept={"facebook/sam3"})))` allows it.
            - On a public test video of this repository (5 seconds: a video call of seven adults), it found
              the 7 people of a hand count, each with one number in all 52 frames looked at;
              `video.face_boxes` with `video.track` gave 7 tracks, one from 1.7 seconds on. Nobody crosses
              or leaves, and it is shorter than a piece. It took 71 seconds with loading the model, and 4
              gigabytes of an A100.
            - Counted by program on the function as packaged, in MP4 copies of the 12 videos of dancers, a
              hard case: a dancer's number changed about once in 16 seconds (268 times). Most changes (230)
              and nearly all of those to someone else (189 of 198) were within a piece. Where two pieces
              meet, a number changed about 1 time in 11 (38 of 414), mostly to a new one (29). It found 94 %
              of the labeled bodies, with an IDF1 of 73.9 %. In crowds of pedestrians about 1 in 3 changed
              there (99 of 275, 56 to a new one). Calm scenes longer than a piece were not measured.
            - Masks are not kept. Someone hidden where two pieces of the video meet can get a new number.
            - Each tile is one camera's picture, from its own place and with its own lens: do not compare
              positions or sizes between tiles, and do not conclude that two people look at each other. The
              tiles share the recording's clock, but each picture came with a delay of its own, which is not
              known. A tile is not a person: several can be in it.
            - The result's record, under `senselab:validation`, counts: `held_frames`, instants of the rate
              at which no new frame was there and the one before was still on screen; `late_frames`,
              instants whose frame may be one too late, by the rounding of the frame times; `passed_over`,
              instants that a frame is just too early for, so that the next one was taken; `covered_ns`,
              nanoseconds that the frames read cover; `pieces`, stretches of a tile that were followed in
              one go; `joined`, people of one piece who have the same number in the next; `not_joined`,
              people in the shared frames of one of two pieces who fit nobody of the other.

        Args:
            video: The video that shows the people.
            tiles: Where to look and when: the output of `video.tiles`, or any spans of the video to look at
                the whole frame.

        Outputs:
            people: Each person found in each tile: a number that stays the same (`track`), a box around
                what is seen of the person, and how sure the model is, with the number of people found
                (`n_people`).
            tracks: Each number: how many boxes it has, the longest time without one, how many `joins` of
                two pieces of the video it goes over, the lowest overlap of those joins
                (`lowest_join_overlap`, NaN without one), and whether nobody in the next piece fit
                (`ended_unclear`).

        `senselab.describe("video.track_people")` has every setting, with its default and range.

        Run `video.TrackPeople` on the inputs: exactly `video.TrackPeople(model, **params)(...)`.
        """
        return _video_TrackPeople(
            model,
            fps=fps,
            prompt=prompt,
            backend_params=backend_params,
        )(video, tiles)

    class FaceEmbeddings(ConfiguredTask):
        """Find the faces in each tile of a video, frame by frame, and give for each a vector made to tell
        people apart.

        The configured, immutable task video.face_embeddings v4 (transform): video, tiles -> faces, embeddings.
        `help(senselab.video.face_embeddings)` says what it takes and gives and where it fails.
        """

        name = "video.face_embeddings"

        class _Models(Models):
            SFace: str

        models = _Models("video.face_embeddings")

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

    @with_models(FaceEmbeddings.models)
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
        """Find the faces in each tile of a video, frame by frame, and give for each a vector made to tell
        people apart.

        Limits:
            - The vectors identify people, also ones who did not agree to it. Keep and share them as you do
              the video.
            - Nothing was measured on children, whose faces change quickly, or on relatives, who look alike:
              they can end in one group, and nothing says so.
            - People were compared on 30 photographs of ten adults only, mostly posed and well lit. The
              median cosine was 0.66 for the 31 pairs of pictures of one person and 0.11 for the 404 pairs
              of different people. The two overlap: 0.23 to 0.86 for one person, -0.16 to 0.36 for different
              people. In the two lowest pairs of one person, 0.23 and 0.24, one box was a helmet, the
              largest box of its picture. This does not say how often two people are taken for one, or one
              for two, and gives no value to use as a limit or as a `band`.
            - The ten people were chosen to differ, and to include pairs alike by sex, age and appearance,
              but so few show no difference between groups. The pictures were photographs, not frames of a
              moving, compressed video, and of people in public life, whom the model may have seen in its
              training.
            - Every face found is embedded, whatever its size and turn. Vectors of small, cut, turned or
              blurred faces can look like another person's. One portrait against itself at 160 pixels high
              had a cosine of 0.94 at 80 pixels, 0.78 at 40 and 0.62 at 30, and of 0.57 to 0.65 with half of
              the face cut off: an example, not a limit to use. `face_height_read` has the height the model
              saw; a box within about 1 % of the tile's edge may be that of a cut face.
            - Small faces are missed: of one portrait, faces were found from 30 pixels high in a picture 960
              wide, from 22 in an upright one, none at 10 or 20. Close faces, higher than 480 pixels, are
              found in a smaller copy of the tile. The numbers rest on one person, from the front, enlarged
              for all faces above 115 pixels.
            - Faces that overlap can be given as one: two boxes that share more than 0.3 of the area they
              cover together, the backend's `face_overlap`, are taken for one face, and `n_faces` does not
              say so. Of a face close to the camera, higher than 480 pixels, and one in front of it, a wrong
              box can stand in the place of the one in front, and one in front that is found in the large
              picture only is left out, without a sign. A row whose `face_height_read` is well above 480 is
              normally a box that the smaller copy of the tile did not confirm: look at it.
            - A face on a poster, a screen or a photograph in the room is a face.
            - A box need not be a face: in 2 of the 30 photographs one was not, and in 1 of them it was the
              largest. Look at `face_score`.
            - The cards of both models point to training data with non-commercial terms, so both are refused
              until you allow them. The authors of SFace name CASIA-WebFace, VGGFace2 and MS1MV2, sets of
              photographs collected from the web; which of them trained this file is not stated.
            - The result's record, under `senselab:validation`, counts: `held_frames`, instants of the rate
              at which no new frame was there and the one before was still on screen; `late_frames`,
              instants whose frame may be one too late, by the rounding of the frame times; `passed_over`,
              instants that a frame is just too early for, so that the next one was taken; `covered_ns`,
              nanoseconds that the frames read cover.

        Args:
            video: The video that shows the faces.
            tiles: Where to look and when: the output of `video.tiles`, or any spans of the video to look at
                the whole frame.

        Outputs:
            faces: Each face found in each tile: its box, the detector's score, and the places of the eyes,
                the nose and the corners of the mouth, with the number of faces found (`n_faces`).
            embeddings: A vector for each row of `faces`, in the same order, made to tell people apart:
                those of one person's face should be more alike than those of two. On photographs of ten
                adults they were, with some overlap.

        `senselab.describe("video.face_embeddings")` has every setting, with its default and range.

        Run `video.FaceEmbeddings` on the inputs: exactly `video.FaceEmbeddings(model, **params)(...)`.
        """
        return _video_FaceEmbeddings(
            model,
            fps=fps,
            backend_params=backend_params,
        )(video, tiles)

    class FaceBoxes(ConfiguredTask):
        """Find every face in each tile of a video, frame by frame: how many there are, where, and the
        detector's score.

        The configured, immutable task video.face_boxes v2 (transform): video, tiles -> faces.
        `help(senselab.video.face_boxes)` says what it takes and gives and where it fails.
        """

        name = "video.face_boxes"

        class _Models(Models):
            MetrikaFaceDetector: str
            RetinaFace: str
            BlazeFace: str
            YuNet: str

        models = _Models("video.face_boxes")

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

    @with_models(FaceBoxes.models)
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
        """Find every face in each tile of a video, frame by frame: how many there are, where, and the
        detector's score.

        Limits:
            - `n_faces` is the number of faces the detector found: people who turn away or stand far off are
              not in it.
            - The default is the most widely usable detector, not the most accurate: Metrika's has the
              Apache 2.0 license, asks for no sign-up or permission, and runs on an ordinary computer. For
              more small and turned faces with fewer wrong boxes, take `retinaface` (RetinaFace with a
              ResNet-50): give its line of the table of models as `model=`.
            - COCO val2017, 5,000 pictures, faces found by height in pixels (below 32, 32 to 64, from 32),
              and wrong boxes per 100 pictures: Metrika 82, 95, and 96 %, with 10; RetinaFace 91, 99, and 99
              %, with 2; `mediapipe` 60, 94, and 94 %, with 11; `yunet` at 0.8 72, 93, and 93 %, with 1.
              From 32 pixels at 10 wrong boxes per 100 pictures, WIDER FACE (12,662 faces): Metrika 73,
              RetinaFace 90, `yunet` 82, `mediapipe` 57 %; Open Images (4,627 faces): Metrika 80, RetinaFace
              87, `yunet` 81, `mediapipe` 75 %.
            - Read those figures with their training pictures in mind: Metrika was trained on Open Images,
              on a part it does not name, so its Open Images figure may be too good; RetinaFace and YuNet
              were trained on the training part of WIDER FACE. COCO was not used by either Metrika or
              RetinaFace as far as is known. The figures are of single pictures, not of video, and were made
              with our own scripts, which search and merge boxes a little differently from senselab;
              senselab reads a tile at 960 pixels wide at most.
            - `metrika` shrinks each tile to 640 pixels on its longer side before it searches it: a face 32
              pixels high in a 1920 x 1080 video reaches the network at about 11 pixels. The COCO pictures
              are at most 640 wide, so its 82 % below 32 pixels does not carry over to larger video.
              `face_height_read`, in pixels of the tile, does not show this, and with `parts: 1` a larger
              `tile_width` does not help. For small faces set `backend_params={"metrika": {"settings":
              {"parts": 2}}}`: on COCO it found 97 % of the faces below 32 pixels instead of 82 %, with 37.7
              wrong boxes per 100 pictures instead of 10.4.
            - Time for one picture, on 8 CPU cores and on an H100: `metrika` 8 and 4 ms, `retinaface` 193
              and 12 ms. `metrika` and `retinaface` install torch, several GB on Linux, and have no build
              for Macs with an Intel processor.
            - `yunet` finds more small faces than `metrika` too: at 0.6, its packaged threshold, 93 % of the
              COCO faces below 32 pixels, with 8.5 wrong boxes per 100 pictures. In 25 videos of dancers,
              whose faces are small and often turned away, `mediapipe` gave the least usable tracks in
              `video.track`: 8,471 new tracks in 40,488 boxes, where `yunet` gave 3,874 in 50,127 at 0.8,
              and 8,059 in 91,633 at 0.6. `metrika` and `retinaface` were not compared on tracks.
            - A low `score_threshold` keeps more true faces and more wrong boxes. `signal.select_rows` drops
              rows by `face_score` later; a face that was not found cannot be brought back.
            - In every backend two boxes that share more than 0.3 of the area they cover together
              (`face_overlap`) are taken for one face, and in `metrika`, `retinaface`, and `mediapipe` a box
              of which more than 0.6 lies in another (`face_share`) too: a face in front of a much larger
              one can be left out. `n_faces` does not say so. With `yunet`, a face close to the camera,
              higher than 480 pixels, can also hide one in front of it: a row whose `face_height_read` is
              well above 480 is worth a look.
            - A face on a poster, a screen or a photograph in the room is a face, and a box need not be a
              face: look at `face_score`.
            - Nothing says who a face is, and the order of the rows says nothing about it.
            - Each tile is one camera's picture, from its own place and with its own lens: do not compare
              positions or sizes between tiles, and do not conclude that two people look at each other. The
              tiles share the recording's clock, but each picture came with a delay of its own, which is not
              known. A tile is not a person: several can be in it.
            - `retinaface` and `yunet` are refused until you allow them. Nobody states terms for the weights
              of `retinaface`; YuNet's file has the MIT license; both were trained on WIDER FACE, pictures
              with non-commercial terms.
            - The result's record, under `senselab:validation`, counts: `held_frames`, instants of the rate
              at which no new frame was there and the one before was still on screen; `late_frames`,
              instants whose frame may be one too late, by the rounding of the frame times; `passed_over`,
              instants that a frame is just too early for, so that the next one was taken; `covered_ns`,
              nanoseconds that the frames read cover.

        Args:
            video: The video that shows the faces.
            tiles: Where to look and when: the output of `video.tiles`, or any spans of the video to look at
                the whole frame.

        Outputs:
            faces: Each face found in each tile: its box and the detector's score, with the number of faces
                found (`n_faces`). `retinaface` also gives the eyes, the nose, and the corners of the mouth;
                `yunet` the same; `mediapipe` the eyes, the nose, the middle of the mouth, and the ears;
                `metrika`, the default, gives no points.

        `senselab.describe("video.face_boxes")` has every setting, with its default and range.

        Run `video.FaceBoxes` on the inputs: exactly `video.FaceBoxes(model, **params)(...)`.
        """
        return _video_FaceBoxes(
            model,
            fps=fps,
            backend_params=backend_params,
        )(video, tiles)

    class BodyPose(ConfiguredTask):
        """Measure where the joints of the person in each box are: named points in pixels, each with a score.

        The configured, immutable task video.body_pose v1 (transform): video, boxes -> poses.
        `help(senselab.video.body_pose)` says what it takes and gives and where it fails.
        """

        name = "video.body_pose"

        class _Models(Models):
            MoveNet: str
            MediaPipePose: str
            RTMW: str

        models = _Models("video.body_pose")

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            box: str | None = None,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "box": box,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            box: str | None = UNSET,
        ) -> "video.BodyPose":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "box": box,
                },
            )

        def call(
            self,
            video: Video | str | PathLike[str],
            boxes: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "video": video,
                    "boxes": boxes,
                },
            )

        def __call__(
            self,
            video: Video | str | PathLike[str],
            boxes: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "video": video,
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

    @with_models(BodyPose.models)
    @staticmethod
    @checked("video.body_pose")
    def body_pose(
        video: Video | str | PathLike[str],
        boxes: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        box: str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Measure where the joints of the person in each box are: named points in pixels, each with a score.

        Limits:
            - `movenet` and `mediapipe` need the head up in the picture. Where the body lies across it or is
              upside down, or the video is turned without saying so, their points are wrong. For 500 upright
              people of COCO the likeness to the labels, OKS, fell from 0.81 to 0.46, 0.28, and 0.45 with
              `movenet` when the picture was turned by 90, 180, and 270 degrees, and from 0.70 to 0.16,
              0.11, and 0.19 with `mediapipe`. The middle score of `movenet` fell too, from 0.53 to 0.26,
              0.13, and 0.25; that of `mediapipe` stayed at 0.96 or more. Lying is no trouble in itself:
              drawn infants on their backs with the head up gave 0.94 with both. Use `rtmw` for the others:
              it fell least, from 0.92 to 0.90, 0.77, and 0.90.
            - The default, `movenet`, is the one most people can use: its license is not refused, it needs
              no sign-up, and it runs on an ordinary computer. It is not the most accurate: `rtmw` came much
              closer to the labels.
            - Google's model card of `movenet` names pictures from YouTube among those it was trained on,
              and states no terms for them.
            - Every box gets a pose, also a box with nobody in it. Boxes that a finder got wrong give wrong
              poses.
            - Several people: where they overlap, a point can be on the other person. The model card of
              `movenet` says that it is not for pictures of several people. With the boxes of labeled public
              pictures (COCO val2017), the pose was more like another labeled person's for 16 % of the
              people whose boxes overlap by more than a fifth with `movenet`, for 14 % with `mediapipe`, and
              for 4.5 % with `rtmw`.
            - Hidden limbs get a place too, and it is a guess. The points that people had marked as hidden
              were off by 10 % of the box in the middle case with `movenet`, against 2 % for those in view;
              with `mediapipe` by 18 % against 3 %, and with `rtmw` by 4 % against 1.3 %. The scores tell
              them apart only in part: `movenet` gave the hidden ones 0.24 and the others 0.52, `mediapipe`
              0.98 and 1.00.
            - Small people are measured less well. On COCO's scale from 0 to 1, `movenet` reached 0.69 for
              everybody and 0.59 for people under 100 pixels high, `mediapipe` 0.52 and 0.38, and `rtmw`
              0.87 and 0.83.
            - Hardly tested on young children: 12 babies and toddlers and 79 older children of COCO were
              measured about as well as adults of like size. Not tested on people with a movement disorder,
              in a wheelchair, or with a prosthesis.
            - The scores of no backend are fitted to how often a point is right, and each has a scale of its
              own.
            - The meters of `mediapipe` are the model's guess from one picture, not a measurement, and were
              not tested.
            - Each frame is measured on its own, so points shake from frame to frame. Smooth the series
              before you take a speed from them.
            - The result's record, under `senselab:validation`, counts: `rows_of_several_frames`, rows that
              hold several frames, of which the first was measured; `frames_not_measured`, frames in those
              rows after the first; `rows_without_a_frame`, rows in which no frame starts, so they have no
              pose; `boxes_in_pixels_not_square`, boxes in a video whose pixels are not square, so people
              look squeezed or wide.

        Args:
            video: The video that shows the people.
            boxes: Who to measure and when: a row for each person in each frame, with columns for the `x`,
                `y`, `width`, and `height` of a box around the whole body, in pixels. They come from a tool
                that finds people, from `video.track` over its rows, or from your own marks. The task finds
                nobody itself.

        Outputs:
            poses: The rows given, with the place of each named point of the body and the model's score for
                it.

        `senselab.describe("video.body_pose")` has every setting, with its default and range.

        Run `video.BodyPose` on the inputs: exactly `video.BodyPose(model, **params)(...)`.
        """
        return _video_BodyPose(
            model,
            box=box,
            backend_params=backend_params,
        )(video, boxes)

    class FacialAffect(ConfiguredTask):
        """Score the expression of each face in each tile of a video: emotions, valence, arousal, and, by
        backend, more.

        The configured, immutable task video.facial_affect v4 (transform): video, tiles -> affect.
        `help(senselab.video.facial_affect)` says what it takes and gives and where it fails.
        """

        name = "video.facial_affect"

        class _Models(Models):
            PyFeat: str
            EmotiEffLib: str

        models = _Models("video.facial_affect")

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
            tiles: Intervals | str | PathLike[str] | None = None,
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
            tiles: Intervals | str | PathLike[str] | None = None,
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

    @with_models(FacialAffect.models)
    @staticmethod
    @checked("video.facial_affect")
    def facial_affect(
        video: Video | str | PathLike[str],
        tiles: Intervals | str | PathLike[str] | None = None,
        *,
        model: ModelRef | str | None = None,
        fps: int | float | str | None = None,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Score the expression of each face in each tile of a video: emotions, valence, arousal, and, by
        backend, more.

        Limits:
            - Scores a face's expression as raters would label it, not what a person feels. It is no
              diagnosis.
            - `emotieff` differs from `pyfeat` in giving an eighth emotion, `contempt`, and no action units,
              head pose, or gaze, on faces found by another detector.
            - `emotieff`, on AffectNet's validation photos from the web, mostly of adults, as published by
              others and not measured by senselab: its authors give 61.9 % of 8 emotions right
              (https://github.com/sb-ai-lab/EmotiEffLib), and an independent audit 67.5 % on 4,000 of them,
              with a concordance correlation of 0.58 for `valence` and 0.59 for `arousal`
              (https://arxiv.org/abs/2610.08279). Each emotion has the same number of photos there, so
              always answering one is right 12.5 % of the time. These are on that set's own face crops, not
              on the boxes found here; accuracy with them was not measured.
            - `emotieff` and children: the same audit gives 63.7 % of 7 emotions on posed photos of children
              aged 2 to 8 (CAFE). On spontaneous video of children (LIRIS-CSE), five such models, this one
              among them, reached 0.30 to 0.46, where always giving the most frequent answer reaches 0.34.
              For infants and toddlers, one study of home video used a related EfficientNet-B0 with a
              changed output layer and reports an F1 of 0.54 over children and adults together, not split by
              age, with wrongly found faces removed by hand
              (https://eprints.whiterose.ac.uk/id/eprint/240736/).
            - `emotieff` is refused until you allow it: its repository states Apache-2.0, but it was trained
              on AffectNet, whose agreement allows non-commercial research only, and on VGGFace2. To allow
              it: put
              `https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/8de2d590c5d6174cd6c381848db64da54daff46f/models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx`
              in `sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept={...})))`.
            - `emotieff` gives the numbers of EmotiEffLib's own code: on 30 public portraits of adults,
              probabilities, `valence`, and `arousal` differed from it by less than 0.000001 on a CPU and
              0.001 on a GPU.
            - `pyfeat` is licensed for noncommercial research only. It is the default.
            - Small faces are missed by `pyfeat`: one photograph, at five places in a tile of 480 pixels,
              was always found when the face was 17 pixels wide (3.5 % of the tile's width), and never at
              13.
            - `n_faces` is the number of faces the model could find: 1 does not mean that one person is in
              view.
            - Several faces in a tile are several rows, in no order that says who is who; to take one,
              choose by its box. Do not join the rows of `video.face_landmarks` and `video.facial_affect` by
              tile and time alone there: each has the boxes of its own model.
            - Each tile is one camera's picture, from its own place and with its own lens: do not compare
              positions or sizes between tiles, and do not conclude that two people look at each other. The
              tiles share the recording's clock, but each picture came with a delay of its own, which is not
              known. A tile is not a person: several can be in it.
            - `pyfeat`: by the model's card, AU20 does not work (F1 0.057), and AU06 and AU15 are weak.
            - `pyfeat`: `gaze_pitch` (up) and `gaze_yaw` (to the person's right) are the model's own
              estimate from the face crop, and not those of `video.gaze`. On 1,792 pictures of 15 adults at
              their laptops, whose gaze was known, they were off by 22.9 degrees in the median. To suppose
              that everyone looks straight at the camera was off by 14.8, and `video.gaze` by 6.8. For most
              of these people they also turned the wrong way.
            - Tested on one photograph of one adult, not on children, dark scenes or side views.
            - `pyfeat`: on another device an action unit can differ by a few hundredths in rare frames.
            - `pyfeat`: the license of its face detector, RetinaFace, is unclear. A plan lists it.
            - The result's record, under `senselab:validation`, counts: `held_frames`, instants of the rate
              at which no new frame was there and the one before was still on screen; `late_frames`,
              instants whose frame may be one too late, by the rounding of the frame times; `passed_over`,
              instants that a frame is just too early for, so that the next one was taken; `covered_ns`,
              nanoseconds that the frames read cover.

        Args:
            video: The video that shows the faces.
            tiles: May be left out. Without it, the whole frame is one tile: right for one camera, wrong for
                a recorded call. Where to look and when: the output of `video.tiles`, or any spans of the
                video to look at the whole frame.

        Outputs:
            affect: Emotions, valence, and arousal of each face in each tile, with the number of faces found
                (`n_faces`). `pyfeat` also gives 20 facial action units, head pose, and gaze.

        `senselab.describe("video.facial_affect")` has every setting, with its default and range.

        Run `video.FacialAffect` on the inputs: exactly `video.FacialAffect(model, **params)(...)`.
        """
        return _video_FacialAffect(
            model,
            fps=fps,
            backend_params=backend_params,
        )(video, tiles)

    class ActiveSpeaker(ConfiguredTask):
        """Score how much each visible face looks and sounds like the one speaking, as a logit.

        The configured, immutable task video.active_speaker v1 (transform): video, audio, faces -> speaking.
        `help(senselab.video.active_speaker)` says what it takes and gives and where it fails.
        """

        name = "video.active_speaker"

        class _Models(Models):
            LRASD: str

        models = _Models("video.active_speaker")

        def __init__(
            self,
            model: ModelRef | str | None = None,
            *,
            box: str | None = None,
            longest_gap_s: float = 1.0,
            backend_params: Mapping[str, Any] | None = None,
        ) -> None:
            """Configure the task; params are validated now."""
            super().__init__(
                model,
                {
                    "box": box,
                    "longest_gap_s": longest_gap_s,
                },
                backend_params,
            )

        def with_params(
            self,
            *,
            box: str | None = UNSET,
            longest_gap_s: float = UNSET,
        ) -> "video.ActiveSpeaker":
            """Return a new task with these params changed; this one is unchanged."""
            return self._replace(
                {
                    "box": box,
                    "longest_gap_s": longest_gap_s,
                },
            )

        def call(
            self,
            video: Video | str | PathLike[str],
            audio: Audio | str | PathLike[str],
            faces: Intervals | str | PathLike[str],
        ) -> TaskCall:
            """Return the validated call of this task on the inputs."""
            return self._call(
                {
                    "video": video,
                    "audio": audio,
                    "faces": faces,
                },
            )

        def __call__(
            self,
            video: Video | str | PathLike[str],
            audio: Audio | str | PathLike[str],
            faces: Intervals | str | PathLike[str],
        ) -> Result:
            """Run this task on the inputs on a warm pool and return its one result."""
            return self._run(
                {
                    "video": video,
                    "audio": audio,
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

    @with_models(ActiveSpeaker.models)
    @staticmethod
    @checked("video.active_speaker")
    def active_speaker(
        video: Video | str | PathLike[str],
        audio: Audio | str | PathLike[str],
        faces: Intervals | str | PathLike[str],
        *,
        model: ModelRef | str | None = None,
        box: str | None = None,
        longest_gap_s: float = 1.0,
        backend_params: Mapping[str, Any] | None = None,
    ) -> Result:
        """Score how much each visible face looks and sounds like the one speaking, as a logit.

        Limits:
            - `speaking_score` is a logit, not a probability. The authors call a face speaking when the
              score is 0 or more; no threshold is applied here, and a score near 0 is not a certainty.
            - The authors report a mean average precision of 94.45 % on films (AVA) and an F1 of 86.1 % on a
              panel discussion (Columbia). senselab has not measured its accuracy.
            - In crowded classrooms, with 20 to 25 people talking, F1 was only 36 to 47 % in another group's
              study (arXiv 2612.11818). No figure for young children is known.
            - The sound and the picture must be in step. A shift between them scores the face against the
              wrong sound, and nothing in the output says so.
            - A face that chews, laughs, or sings may score as speaking: the model reads mouth movement and
              sound together, and does not know what made them.
            - A row without a box or a track gets NaN. So does a row in a stretch of fewer than 7 frames at
              25 frames a second, and one after the sound ends; the result's record counts both. A wrong box
              gives a wrong score.
            - The face crop is resized with torch bilinear interpolation without antialiasing, not
              `cv2.resize` bilinear as in the original; the two agree up to rounding.
            - The result's record, under `senselab:validation`, counts: `rows_in_short_pieces`, rows in
              pieces of fewer than 7 frames at 25 frames a second, which the median filter over 13 frames
              would pull to a box of size 0; `rows_without_enough_audio`, rows with no sound at their
              middle, as the sound ends before them.

        Args:
            video: The video that shows the faces.
            audio: Mono sound at 16 kHz, on the same clock as the video and the faces. Other forms are
                refused; convert with `signal.channels` and `signal.resample`.
            faces: Who to score and when: a row for each face and frame, with the `x`, `y`, `width`, and
                `height` of a box in pixels and a `track`, as `video.track` gives them. The task finds no
                faces itself.

        Outputs:
            speaking: The rows given, with `speaking_score` for each: how much the face looks and sounds
                like the one speaking, as a logit.

        `senselab.describe("video.active_speaker")` has every setting, with its default and range.

        Run `video.ActiveSpeaker` on the inputs: exactly `video.ActiveSpeaker(model, **params)(...)`.
        """
        return _video_ActiveSpeaker(
            model,
            box=box,
            longest_gap_s=longest_gap_s,
            backend_params=backend_params,
        )(video, audio, faces)


_audio_Align = audio.Align
_audio_Augment = audio.Augment
_audio_Backchannels = audio.Backchannels
_audio_Classify = audio.Classify
_audio_Describe = audio.Describe
_audio_Diarize = audio.Diarize
_audio_EmbeddingCentre = audio.EmbeddingCentre
_audio_EmbeddingMean = audio.EmbeddingMean
_audio_Embeddings = audio.Embeddings
_audio_Enhance = audio.Enhance
_audio_MaskSpans = audio.MaskSpans
_audio_NormalizeLoudness = audio.NormalizeLoudness
_audio_Redact = audio.Redact
_audio_Reverberate = audio.Reverberate
_audio_SceneQuality = audio.SceneQuality
_audio_Separate = audio.Separate
_audio_SpeakerEnrollment = audio.SpeakerEnrollment
_audio_SpeakerRoles = audio.SpeakerRoles
_audio_SpeakerSimilarity = audio.SpeakerSimilarity
_audio_SpeechProbability = audio.SpeechProbability
_audio_SpeechToText = audio.SpeechToText
_audio_TurnTaking = audio.TurnTaking
_audio_TurnTakingEvents = audio.TurnTakingEvents
_audio_UnwrittenSpeech = audio.UnwrittenSpeech
_audio_VocalAffect = audio.VocalAffect
_audio_VoiceFeatures = audio.VoiceFeatures
_audio_WordConsensus = audio.WordConsensus
_labels_CheckRules = labels.CheckRules
_labels_Entrainment = labels.Entrainment
_labels_FloorTransfers = labels.FloorTransfers
_labels_Membership = labels.Membership
_labels_Overlaps = labels.Overlaps
_metrics_AsrAgreement = metrics.AsrAgreement
_metrics_BoxDetection = metrics.BoxDetection
_metrics_Cca = metrics.Cca
_metrics_Cer = metrics.Cer
_metrics_Cka = metrics.Cka
_metrics_Der = metrics.Der
_metrics_Eer = metrics.Eer
_metrics_EventDetection = metrics.EventDetection
_metrics_ExpectedWords = metrics.ExpectedWords
_metrics_IntervalDetection = metrics.IntervalDetection
_metrics_Mer = metrics.Mer
_metrics_PoseSimilarity = metrics.PoseSimilarity
_metrics_ResampleError = metrics.ResampleError
_metrics_SpanF1 = metrics.SpanF1
_metrics_Tracking = metrics.Tracking
_metrics_Wer = metrics.Wer
_metrics_Wil = metrics.Wil
_metrics_Wip = metrics.Wip
_multimodal_Demux = multimodal.Demux
_signal_AboveBackground = signal.AboveBackground
_signal_Activity = signal.Activity
_signal_BackgroundLevel = signal.BackgroundLevel
_signal_Changes = signal.Changes
_signal_Channels = signal.Channels
_signal_Concatenate = signal.Concatenate
_signal_Crop = signal.Crop
_signal_DetectPeaks = signal.DetectPeaks
_signal_Envelope = signal.Envelope
_signal_EventRhythm = signal.EventRhythm
_signal_Filter = signal.Filter
_signal_GroupEmbeddings = signal.GroupEmbeddings
_signal_Impute = signal.Impute
_signal_Loudness = signal.Loudness
_signal_MaskByLabel = signal.MaskByLabel
_signal_MelFilterBank = signal.MelFilterBank
_signal_MergeWindows = signal.MergeWindows
_signal_Mix = signal.Mix
_signal_NotRequested = signal.NotRequested
_signal_Pad = signal.Pad
_signal_Place = signal.Place
_signal_Qc = signal.Qc
_signal_Reduce = signal.Reduce
_signal_Regularize = signal.Regularize
_signal_Resample = signal.Resample
_signal_Rescale = signal.Rescale
_signal_Segment = signal.Segment
_signal_SelectEmbeddings = signal.SelectEmbeddings
_signal_SelectRows = signal.SelectRows
_signal_Spans = signal.Spans
_signal_Spectrogram = signal.Spectrogram
_signal_Spectrum = signal.Spectrum
_signal_Stack = signal.Stack
_signal_Summarize = signal.Summarize
_signal_Synchronize = signal.Synchronize
_signal_Synchrony = signal.Synchrony
_signal_TrackMovement = signal.TrackMovement
_signal_Windows = signal.Windows
_text_Classify = text.Classify
_text_Decide = text.Decide
_text_DialogueActs = text.DialogueActs
_text_Disfluencies = text.Disfluencies
_text_Embeddings = text.Embeddings
_text_JudgeMasking = text.JudgeMasking
_text_PiiPatterns = text.PiiPatterns
_text_PiiSpans = text.PiiSpans
_text_Syntax = text.Syntax
_text_TurnMarkers = text.TurnMarkers
_text_Turns = text.Turns
_text_Valence = text.Valence
_video_ActiveSpeaker = video.ActiveSpeaker
_video_BodyPose = video.BodyPose
_video_DescribeScene = video.DescribeScene
_video_Embeddings = video.Embeddings
_video_FaceBoxes = video.FaceBoxes
_video_FaceEmbeddings = video.FaceEmbeddings
_video_FaceLandmarks = video.FaceLandmarks
_video_FacialAffect = video.FacialAffect
_video_FrameMetrics = video.FrameMetrics
_video_Gaze = video.Gaze
_video_Kinematics = video.Kinematics
_video_LocalizeEvents = video.LocalizeEvents
_video_MatchBoxes = video.MatchBoxes
_video_SampleFrames = video.SampleFrames
_video_Standardize = video.Standardize
_video_Tiles = video.Tiles
_video_Track = video.Track
_video_TrackPeople = video.TrackPeople
_audio_align = audio.align
_audio_augment = audio.augment
_audio_backchannels = audio.backchannels
_audio_classify = audio.classify
_audio_describe = audio.describe
_audio_diarize = audio.diarize
_audio_embedding_centre = audio.embedding_centre
_audio_embedding_mean = audio.embedding_mean
_audio_embeddings = audio.embeddings
_audio_enhance = audio.enhance
_audio_mask_spans = audio.mask_spans
_audio_normalize_loudness = audio.normalize_loudness
_audio_redact = audio.redact
_audio_reverberate = audio.reverberate
_audio_scene_quality = audio.scene_quality
_audio_separate = audio.separate
_audio_speaker_enrollment = audio.speaker_enrollment
_audio_speaker_roles = audio.speaker_roles
_audio_speaker_similarity = audio.speaker_similarity
_audio_speech_probability = audio.speech_probability
_audio_speech_to_text = audio.speech_to_text
_audio_turn_taking = audio.turn_taking
_audio_turn_taking_events = audio.turn_taking_events
_audio_unwritten_speech = audio.unwritten_speech
_audio_vocal_affect = audio.vocal_affect
_audio_voice_features = audio.voice_features
_audio_word_consensus = audio.word_consensus
_labels_check_rules = labels.check_rules
_labels_entrainment = labels.entrainment
_labels_floor_transfers = labels.floor_transfers
_labels_membership = labels.membership
_labels_overlaps = labels.overlaps
_metrics_asr_agreement = metrics.asr_agreement
_metrics_box_detection = metrics.box_detection
_metrics_cca = metrics.cca
_metrics_cer = metrics.cer
_metrics_cka = metrics.cka
_metrics_der = metrics.der
_metrics_eer = metrics.eer
_metrics_event_detection = metrics.event_detection
_metrics_expected_words = metrics.expected_words
_metrics_interval_detection = metrics.interval_detection
_metrics_mer = metrics.mer
_metrics_pose_similarity = metrics.pose_similarity
_metrics_resample_error = metrics.resample_error
_metrics_span_f1 = metrics.span_f1
_metrics_tracking = metrics.tracking
_metrics_wer = metrics.wer
_metrics_wil = metrics.wil
_metrics_wip = metrics.wip
_multimodal_demux = multimodal.demux
_signal_above_background = signal.above_background
_signal_activity = signal.activity
_signal_background_level = signal.background_level
_signal_changes = signal.changes
_signal_channels = signal.channels
_signal_concatenate = signal.concatenate
_signal_crop = signal.crop
_signal_detect_peaks = signal.detect_peaks
_signal_envelope = signal.envelope
_signal_event_rhythm = signal.event_rhythm
_signal_filter = signal.filter
_signal_group_embeddings = signal.group_embeddings
_signal_impute = signal.impute
_signal_loudness = signal.loudness
_signal_mask_by_label = signal.mask_by_label
_signal_mel_filter_bank = signal.mel_filter_bank
_signal_merge_windows = signal.merge_windows
_signal_mix = signal.mix
_signal_not_requested = signal.not_requested
_signal_pad = signal.pad
_signal_place = signal.place
_signal_qc = signal.qc
_signal_reduce = signal.reduce
_signal_regularize = signal.regularize
_signal_resample = signal.resample
_signal_rescale = signal.rescale
_signal_segment = signal.segment
_signal_select_embeddings = signal.select_embeddings
_signal_select_rows = signal.select_rows
_signal_spans = signal.spans
_signal_spectrogram = signal.spectrogram
_signal_spectrum = signal.spectrum
_signal_stack = signal.stack
_signal_summarize = signal.summarize
_signal_synchronize = signal.synchronize
_signal_synchrony = signal.synchrony
_signal_track_movement = signal.track_movement
_signal_windows = signal.windows
_text_classify = text.classify
_text_decide = text.decide
_text_dialogue_acts = text.dialogue_acts
_text_disfluencies = text.disfluencies
_text_embeddings = text.embeddings
_text_judge_masking = text.judge_masking
_text_pii_patterns = text.pii_patterns
_text_pii_spans = text.pii_spans
_text_syntax = text.syntax
_text_turn_markers = text.turn_markers
_text_turns = text.turns
_text_valence = text.valence
_video_active_speaker = video.active_speaker
_video_body_pose = video.body_pose
_video_describe_scene = video.describe_scene
_video_embeddings = video.embeddings
_video_face_boxes = video.face_boxes
_video_face_embeddings = video.face_embeddings
_video_face_landmarks = video.face_landmarks
_video_facial_affect = video.facial_affect
_video_frame_metrics = video.frame_metrics
_video_gaze = video.gaze
_video_kinematics = video.kinematics
_video_localize_events = video.localize_events
_video_match_boxes = video.match_boxes
_video_sample_frames = video.sample_frames
_video_standardize = video.standardize
_video_tiles = video.tiles
_video_track = video.track
_video_track_people = video.track_people
