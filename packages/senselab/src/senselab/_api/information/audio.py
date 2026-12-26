"""What the `audio.*` tasks tell you about a recording."""

from senselab._api.information.types import About, Output

_EMBEDDING = Output(
    measures="A vector that places the recording in the model's space: recordings that sound alike are close.",
    units="None; compare vectors by cosine similarity, never by their raw values.",
    resolution="One vector per input recording or clip.",
    example="Embedding(vector=[0.031, -0.118, ..., 0.074])  # 192 numbers for the ECAPA speaker model",
)
_ONE_EMBEDDING = (
    "Pooled speaker embeddings are compared across sessions to follow a person's voice over time, and to check that "
    "recordings filed under one participant come from one speaker."
)

ABOUT: dict[str, About] = {
    "audio.speech_to_text": About(
        questions=("words", "production"),
        outputs={
            "transcript": Output(
                measures="What was said: the text, divided into segments and, by default, words, each with its start "
                "and end time. Some backends add a per-word confidence.",
                units="Text; times in seconds from the start of the recording.",
                resolution="Word times on the model's timestamp grid (20 ms for Whisper models); the grid is "
                "recorded on the output.",
                example='segment 0.00-2.84 s "I went to the store"; words: "I" 0.00-0.18, "went" 0.18-0.42, ...',
            )
        },
        use="Transcripts feed language measures (word counts, vocabulary, content), word-level timing for speaking "
        "and pause measures, and the private-information pipeline.",
        limits=(
            "Accuracy falls with noise, overlapping talkers, distant microphones and accents or ages unlike the "
            "model's training data; check a sample by hand before relying on it.",
            "Most models tidy speech: they drop fillers, repetitions and false starts. Use `crisperwhisper` when "
            "disfluencies matter.",
            "Disordered, child or very slow speech is transcribed less accurately.",
            "Whisper models can produce fluent text during silence or noise; check transcripts of quiet stretches.",
        ),
        backends={
            "transformers": "Whisper large-v3 turbo, the default: many languages, runs in your own Python.",
            "crisperwhisper": "Verbatim transcription that keeps fillers (um, uh) and repetitions, with word times.",
            "qwen-asr": "Qwen3-ASR, multilingual, with word times from the Qwen3 aligner; also serves a child-speech "
            "fine-tune.",
            "canary-qwen": "NVIDIA Canary-Qwen 2.5B: English only, inputs up to 40 s, text without word times.",
        },
    ),
    "audio.align": About(
        questions=("words", "production"),
        outputs={
            "transcript": Output(
                measures="The same words, each placed where it is spoken in the audio.",
                units="Text; times in seconds on the audio's clock.",
                resolution="The aligner's grid: 80 ms for `qwen-aligner`, one CTC frame (20 ms) for `mms`.",
                example='"store" 2.36-2.84 s  # within its segment 0.00-2.84 s',
            )
        },
        use="Word times precise enough for pause and speaking-rate measures, for cutting words out of a recording and "
        "for word-precise redaction.",
        limits=(
            "The transcript must match what was said; words that were not spoken are placed anyway.",
            "Each segment is placed within its own span, so a wrong segment span gives wrong word times.",
            "`pasketti-phonetic` returns the phones it hears, not the given text.",
        ),
        backends={
            "qwen-aligner": "Qwen3 forced aligner: many languages, segments up to 180 s.",
            "mms": "MMS-1B-All with a per-language adapter: over 1,000 languages; not for commercial use.",
            "pasketti-phonetic": "A child-speech phone recogniser: IPA phones and word boundaries of what was said.",
        },
    ),
    "audio.diarize": About(
        questions=("speakers",),
        outputs={
            "turns": Output(
                measures="Who speaks when: one interval per speaker turn, labelled by an anonymous speaker label. "
                "Labels are consistent within a recording, not across recordings.",
                units="Times in seconds from the start of the recording; labels such as `SPEAKER_00`.",
                resolution="The model's frame grid, recorded on the output.",
                example="SPEAKER_00 0.00-4.21 s; SPEAKER_01 4.35-9.80 s; SPEAKER_00 9.62-12.10 s",
            )
        },
        use="Separating interviewer from participant, measuring talk time and turn-taking, and finding recordings "
        "where an unexpected second voice is present.",
        limits=(
            "Short turns, back-channels (mm-hm) and overlapping speech are often missed or merged.",
            "Similar voices can be merged into one speaker; one voice can be split in noisy or long recordings.",
            "Giving the number of speakers, when you know it, usually helps.",
        ),
        backends={
            "pyannote": "pyannote community-1, the default: any number of speakers; the model is gated on the Hub.",
            "sortformer": "NVIDIA Sortformer: up to four speakers, overlapping turns, no speaker-count hints; "
            "the model is not for commercial use.",
        },
    ),
    "audio.embeddings": About(
        questions=("speakers", "voice"),
        outputs={
            "embedding": _EMBEDDING,
            "layer_embeddings": Output(
                measures="The model's hidden layers, frame by frame, for analyses that need more than one vector.",
                units="None.",
                resolution="One vector per model frame (20 ms for wav2vec 2.0 and Whisper encoders), per layer.",
                example="LayerEmbeddings(layers=13, frames=250, dim=768)",
            ),
        },
        use="Speaker identity checks, clustering recordings by voice, and features for models of speech and voice. "
        + _ONE_EMBEDDING,
        limits=(
            "A vector describes the model's view of the recording, not a named acoustic property.",
            "Vectors from different models, or different layers, cannot be compared.",
            "Short recordings (under a few seconds) give unstable speaker vectors.",
        ),
        backends={
            "speechbrain": "ECAPA-TDNN trained to tell speakers apart, the default: use it for who-is-speaking work.",
            "transformers": "General speech encoders (wav2vec 2.0, Whisper): use them for speech and voice features "
            "and for layer-by-layer analysis.",
        },
    ),
    "audio.classify": About(
        questions=("affect", "quality", "video"),
        outputs={
            "scores": Output(
                measures="How strongly each of the model's labels applies, window by window: sound events for "
                "AudioSet models, emotion categories for the emotion model.",
                units="Scores from 0 to 1, one column per label.",
                resolution="One row per window of `win_length_s` every `hop_length_s`, or one row for the whole "
                "recording; YAMNet scores 0.96 s frames every 0.48 s.",
                example="window 0-1 s: Speech 0.92, Music 0.03, ...  # or neu 0.71, hap 0.12, ang 0.09, sad 0.08",
            )
        },
        use="Finding music, laughter, crying or background events; screening recordings for non-speech content; "
        "categorical speech emotion scores as an exploratory measure.",
        limits=(
            "Emotion models are trained on acted speech in a few categories; their scores are not validated as "
            "measures of a person's mood or of any clinical state.",
            "Scores are model outputs, not calibrated probabilities across models.",
            "The AudioSet model takes at most about 10 s per window.",
        ),
        backends={
            "transformers": "AST over the 527 AudioSet labels, the default; also the wav2vec 2.0 emotion model "
            "(neutral, happy, angry, sad).",
            "yamnet": "Google's YAMNet over the 521 AudioSet labels, in its own TensorFlow environment; CPU only.",
        },
    ),
    "audio.speaker_enrollment": About(
        questions=("speakers",),
        outputs={"embedding": _EMBEDDING},
        use="Building one reference voice per participant from several recordings. " + _ONE_EMBEDDING,
        limits=(
            "Needs at least two recordings of the speaker.",
            "Recordings of another speaker pull the reference towards them; `reject_contamination` keeps the "
            "largest group.",
        ),
        backends={"numpy": "The only backend: plain arithmetic, no model."},
    ),
    "audio.speaker_similarity": About(
        questions=("speakers",),
        outputs={
            "similarity": Output(
                measures="How alike two voice embeddings are.",
                units="Cosine similarity, from -1 to 1; higher is more alike.",
                resolution="One score per pair.",
                example="cosine 0.71",
            )
        },
        use="Checking whether a recording matches a participant's enrolled voice, with a threshold you choose and "
        "validate on your data.",
        limits=("The score is not a decision; what counts as the same speaker depends on the model and the data.",),
        backends={"numpy": "The only backend: plain arithmetic, no model."},
    ),
    "audio.embedding_mean": About(
        questions=("speakers",),
        outputs={"mean": _EMBEDDING},
        use="The centre of a set of embeddings, for example of a whole cohort, to subtract with "
        "`audio.embedding_centre`.",
        limits=("Needs at least two embeddings from one model.",),
        backends={"numpy": "The only backend: plain arithmetic, no model."},
    ),
    "audio.embedding_centre": About(
        questions=("speakers",),
        outputs={"centred": _EMBEDDING},
        use="Removing what all recordings share (microphone, room, model bias) before comparing voices.",
        limits=("The centre must come from the same model as the embedding.",),
        backends={"numpy": "The only backend: plain arithmetic, no model."},
    ),
    "audio.enhance": About(
        questions=("quality",),
        outputs={
            "enhanced": Output(
                measures="The recording with background noise suppressed.",
                units="Audio samples, at the input's sampling rate.",
                resolution="Sample by sample, the same length and timeline as the input.",
                example="Audio(sampling_rate=16000, samples=160000)",
            )
        },
        use="Cleaner audio for listening and for some downstream models.",
        limits=(
            "Enhancement changes the voice signal itself; do not measure voice quality (jitter, shimmer, HNR) on "
            "enhanced audio.",
            "It can remove quiet speech or a second talker along with the noise.",
        ),
        backends={"sepformer": "SepFormer trained on WHAM! noisy speech at 16 kHz, in the SpeechBrain environment."},
    ),
    "audio.scene_quality": About(
        questions=("quality",),
        outputs={
            "frames": Output(
                measures="Frame by frame: the probability that speech is present, the signal-to-noise ratio and the "
                "room's clarity (C50, how much reverberation blurs speech).",
                units="`vad` from 0 to 1; `snr` and `c50` in dB.",
                resolution="One row per model frame; the step is recorded on the output.",
                example="0.000-0.017 s: vad 0.98, snr 18.4 dB, c50 34.1 dB",
            )
        },
        use="Screening recordings for noise and reverberation before analysis, and recording quality as a covariate.",
        limits=(
            "Estimates from a model trained on simulated rooms and noise, not measurements with a calibrated "
            "microphone.",
            "SNR and C50 are least reliable where no speech is present.",
        ),
        backends={"brouhaha": "Brouhaha, in its own environment; the model is gated on the Hub."},
    ),
    "audio.voice_features": About(
        questions=("voice", "production"),
        outputs={
            "features": Output(
                measures="Acoustic voice measures over the whole recording: pitch (f0), intensity, jitter, shimmer, "
                "harmonics-to-noise ratio, formants, spectral shape; with openSMILE, the 88 eGeMAPS measures, "
                "including voiced and unvoiced segment rates and lengths.",
                units="Per column; the feature table below lists each.",
                resolution="One row for the recording.",
                example="mean_f0_hertz 182.4, local_jitter 0.0061, local_shimmer 0.042, mean_hnr_db 14.9",
                columns={
                    "praat": "senselab.audio.tasks.voice_features.praat:SUMMARY",
                    "opensmile": "senselab.audio.tasks.voice_features.opensmile:UNITS",
                },
            ),
            "tracks": Output(
                measures="The same measures frame by frame: f0, its strength, HNR and formant frequencies and "
                "bandwidths over time.",
                units="Per channel; the feature table below lists each.",
                resolution="Praat's analysis frames (a 5 ms step by default); unvoiced frames are missing (NaN).",
                example="t=1.250 s: f0_hz 176.2, hnr_db 15.3, f1_hz 612, f2_hz 1730",
                columns={"praat": "senselab.audio.tasks.voice_features.praat:TRACKS"},
            ),
        },
        use="Describing voice and its change over time in speech and voice research: pitch level and variability, "
        "voice quality (jitter, shimmer, HNR, spectral tilt for breathiness) and vowel formants.",
        limits=(
            "Jitter, shimmer and HNR assume a sustained, periodic voice; in connected speech, and in rough or "
            "breathy disordered voice, they are less reliable and should be read with the recording.",
            "Measure on the raw recording, not on enhanced audio, and at a consistent microphone distance.",
            "`praat` takes mono 16 kHz audio; resample first.",
        ),
        backends={
            "praat": "Praat through parselmouth, the default, with the pitch range found by the FCPE pitch tracker; "
            "GPL-licensed code.",
            "opensmile": "openSMILE's eGeMAPS v02 set, the standard 88 measures; not for commercial use.",
        },
    ),
    "audio.redact": About(
        questions=("privacy",),
        outputs={
            "audio": Output(
                measures="The recording with the identifying words silenced or replaced by a tone.",
                units="Audio samples, at the input's sampling rate.",
                resolution="Masks start and end at the word times of the transcript, widened by `pad_s`.",
                example="Audio(sampling_rate=16000, samples=480000)  # 3 masks applied",
            ),
            "masked": Output(
                measures="Where the audio was masked, labelled by the category of what was removed.",
                units="Times in seconds on the audio's clock.",
                resolution="Sample-exact edges.",
                example="PERSON 4.12-4.58 s; LOCATION 10.02-10.77 s",
            ),
        },
        use="Sharing recordings with names, places and other identifiers removed.",
        limits=(
            "It removes only what the spans name, at the precision of the transcript's word times; align the "
            "transcript first for word-precise masks.",
            "The voice itself still identifies the speaker.",
        ),
        backends={"numpy": "The only backend: no model."},
    ),
}
"""What each `audio.*` task tells you, by task name."""
