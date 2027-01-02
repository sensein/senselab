"""What each task and packaged pipeline tells you about a recording: the one text of the docs, `describe` and `help`.

`QUESTIONS` are the questions the docs are organized by. `ABOUT` maps each declared task to its `About` and
`PIPELINES` each packaged pipeline to its `PipelineAbout`. The docs site, `tasks.json`, `llms.txt` and the docstrings of
the generated functions are made from them; a contract test checks that they cover each declared task, port and backend.
"""

from senselab._api.information import audio, conversation, metrics, other, people, signal, text
from senselab._api.information.types import CODE_EXAMPLES, About, Output, PipelineAbout, Question

QUESTIONS = (
    Question(
        id="who-is-speaking-and-when",
        question="Who is speaking, and when?",
        answer="Speaker turns with start and end times, voice embeddings that tell speakers apart, and scores for "
        "comparing a voice with a person's enrolled voice. From a timed transcript, each speaker's turns, talk "
        "time and overlaps.",
    ),
    Question(
        id="what-was-said",
        question="What was said, and when?",
        answer="A transcript divided into segments and words, each with its start and end time, and the word error "
        "rate against a reference transcript, or how far two recognizers' transcripts agree when there is none. In "
        "a conversation, what each utterance does and how each speaker manages their turns.",
    ),
    Question(
        id="how-the-voice-sounds",
        question="How does the voice sound: pitch, loudness, voice quality, breathiness?",
        answer="Fundamental frequency (pitch), intensity and loudness, jitter and shimmer, harmonics-to-noise ratio, "
        "formants, spectral slope and tilt, and openSMILE's eGeMAPS set, over the whole recording or frame by frame.",
    ),
    Question(
        id="speech-rate-and-pauses",
        question="How is the speech produced: rate, pauses, articulation?",
        answer="The timing of every word and of the gaps between them, the spans where sound is present, voiced and "
        "unvoiced segment rates and lengths (eGeMAPS), formant frequencies, and in a conversation the "
        "disfluencies, the gaps and overlaps between speakers. Speaking rate and pause "
        "lengths are computed from these; a speech-rate measure in `audio.voice_features` is planned "
        "([#751](https://github.com/sensein/senselab/issues/751)).",
    ),
    Question(
        id="recording-quality",
        question="How good is the recording?",
        answer="Signal-to-noise ratio, room clarity (C50) and speech presence frame by frame, clipping, dropouts, "
        "flat stretches and mains hum, the sound events present, and a noise-suppressed copy of the speech. For "
        "video, light, sharpness and dark area frame by frame.",
    ),
    Question(
        id="emotion-and-affect",
        question="What emotion or affect is expressed?",
        answer="Scores for categorical emotion labels from a speech emotion model, window by window, and the top "
        "labels per window; from a transcript's words, sentiment or emotion scores and a signed valence; from a face "
        "in a video, emotions, valence, arousal and action units; from how a voice sounds, valence, arousal, "
        "and dominance. Voice "
        "measures such as pitch and loudness variability are under the voice question.",
    ),
    Question(
        id="events-in-video",
        question="What is in the video, and when do events happen?",
        answer="A video embedding per clip, its soundtrack on the video's clock, sound events in that soundtrack, "
        "fixed windows and cuts on the video's timeline, still frames at scene cuts, each participant's tile in a "
        "recorded call with head pose, gaze and face movement, a description of the visible "
        "environment in a frame, and a standardized copy that every tool can seek in.",
    ),
    Question(
        id="private-information",
        question="What private information is present, and how is it removed?",
        answer="The spans of a transcript that identify a person, by category, and a copy of the audio with those "
        "words silenced or bleeped, with the masked intervals.",
        note="The lines above the JSON are the model's spans, in senselab's categories (`DATE_TIME`, `CONTACT`, "
        "`LOCATION`). The JSON is not model output: it is the dataset's reference annotation, which uses finer labels "
        "(`DATE`, `DATE_OF_BIRTH`, `PHONE`) and marks the address as one span; "
        "the model marks it as two and leaves out the state, `MA`.",
    ),
    Question(
        id="preparing-recordings",
        question="How do I prepare, cut and combine recordings for analysis?",
        answer="Resampling, channel mixing, filtering, unit conversion, windows and cuts, putting results back on the "
        "original timeline, summaries per label, clock synchronization, gap filling and peak detection.",
    ),
    Question(
        id="evaluating-models",
        question="How well does a model do on my data?",
        answer="Standard error measures against a reference: word error rate, diarization error rate, equal error "
        "rate, span F1 and interval and event detection scores. `sl.evaluation` judges on your data "
        "([evaluation reference](api/senselab/reference/evaluation.html)): `classification_report` takes predictions "
        "made anywhere, such as a classifier of your own, checks the split and gives the scores beside chance; "
        "`compare_classifiers` gives the difference between two of them; "
        "`compare` runs several tools on your recordings and gives each one's score, the differences between them "
        "with intervals over people, and every failure; `check_robustness` says whether a tool runs at all on noisy, "
        "clipped, silent, short or oddly formatted recordings, which is not how well it does; `choose_band` "
        "suggests the `band` of `signal.group_embeddings` from people you know.",
        note=f"Two tools on your own recordings:\n\n```python\n{CODE_EXAMPLES['evaluation.compare']}```\n\n"
        "Whether two tools run on generated recordings of many kinds:\n\n"
        f"```python\n{CODE_EXAMPLES['evaluation.check_robustness']}```",
    ),
)
"""The questions the docs are organized by, in reading order."""

ABOUT: dict[str, About] = {
    **audio.ABOUT,
    **signal.ABOUT,
    **conversation.ABOUT,
    **metrics.ABOUT,
    **other.ABOUT,
    **people.ABOUT,
    **text.ABOUT,
}
"""Each declared task's `About`, by task name."""

PIPELINES: dict[str, PipelineAbout] = other.PIPELINES
"""Each packaged pipeline's `PipelineAbout`, by module name."""

EXAMPLE_DATASET = ("sensein/senselab-examples", "427e01a65937e8b0996a038afb9178a8ea3b8332")
"""The Hugging Face dataset the examples read, and the commit they read it at."""

_READ = "audio/read_speech.flac"
_NOISY = "audio/read_speech_noisy.flac"
SAMPLES: dict[str, dict[str, str]] = {
    "audio.speech_to_text": {"audio": _READ},
    "audio.diarize": {"audio": "audio/conversation_two_speakers.flac"},
    "audio.speaker_roles": {"audio": _READ},
    "audio.embeddings": {"audio": _READ},
    "audio.classify": {"audio": _NOISY},
    "audio.vocal_affect": {"audio": _READ},
    "audio.describe": {"audio": _READ},
    "audio.enhance": {"audio": _NOISY},
    "audio.scene_quality": {"audio": _NOISY},
    "audio.voice_features": {"audio": _READ},
    "signal.resample": {"series": _READ},
    "signal.channels": {"series": _READ},
    "signal.filter": {"series": _READ},
    "signal.envelope": {"series": _READ},
    "signal.windows": {"series": _READ},
    "signal.qc": {"series": "audio/read_speech_telephone.wav"},
    "multimodal.demux": {"video": "video/events_synthetic.mkv"},
    "video.standardize": {"video": "video/big_buck_bunny_10s_no_audio.mp4"},
}
"""Per task, the file of `EXAMPLE_DATASET` its example reads for an input port; other ports keep a placeholder."""

__all__ = [
    "ABOUT",
    "EXAMPLE_DATASET",
    "PIPELINES",
    "QUESTIONS",
    "SAMPLES",
    "About",
    "Output",
    "PipelineAbout",
    "Question",
]
