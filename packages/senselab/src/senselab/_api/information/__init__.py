"""What each task and packaged pipeline tells you about a recording, declared beside the API and read by the docs.

`QUESTIONS` are the questions the docs are organised by. `ABOUT` maps each declared task to its `About` and
`PIPELINES` each packaged pipeline to its `PipelineAbout`. The docs site, `tasks.json` and `llms.txt` are generated
from them; a contract test checks that they cover every declared task, output port and backend.
"""

from senselab._api.information import audio, other, signal
from senselab._api.information.types import About, Output, PipelineAbout, Question

QUESTIONS = (
    Question(
        id="speakers",
        question="Who is speaking, and when?",
        answer="Speaker turns with start and end times, voice embeddings that tell speakers apart, and scores for "
        "comparing a voice with a person's enrolled voice.",
    ),
    Question(
        id="words",
        question="What was said, and when?",
        answer="A transcript divided into segments and words, each with its start and end time, and the word error "
        "rate against a reference transcript.",
    ),
    Question(
        id="voice",
        question="How does the voice sound: pitch, loudness, voice quality, breathiness?",
        answer="Fundamental frequency (pitch), intensity and loudness, jitter and shimmer, harmonics-to-noise ratio, "
        "formants, spectral slope and tilt, and openSMILE's eGeMAPS set, over the whole recording or frame by frame.",
    ),
    Question(
        id="production",
        question="How is the speech produced: rate, pauses, articulation?",
        answer="The timing of every word and of the gaps between them, the spans where sound is present, voiced and "
        "unvoiced segment rates and lengths (eGeMAPS) and formant frequencies. Speaking rate and pause lengths are "
        "computed from these; there is no single speech-rate task yet.",
    ),
    Question(
        id="quality",
        question="How good is the recording?",
        answer="Signal-to-noise ratio, room clarity (C50) and speech presence frame by frame, clipping, dropouts, "
        "flat stretches and mains hum, the sound events present, and a noise-suppressed copy of the speech.",
    ),
    Question(
        id="affect",
        question="What emotion or affect is expressed?",
        answer="Scores for categorical emotion labels from a speech emotion model, window by window, and the top "
        "labels per window. Voice measures such as pitch and loudness variability are under the voice question.",
    ),
    Question(
        id="video",
        question="What is in the video, and when do events happen?",
        answer="A video embedding per clip, its soundtrack on the video's clock, sound events in that soundtrack, "
        "fixed windows and cuts on the video's timeline, and a standardised copy that every tool can seek in.",
    ),
    Question(
        id="privacy",
        question="What private information is present, and how is it removed?",
        answer="The spans of a transcript that identify a person, by category, and a copy of the audio with those "
        "words silenced or bleeped, with the masked intervals.",
    ),
    Question(
        id="preparation",
        question="How do I prepare, cut and combine recordings for analysis?",
        answer="Resampling, channel mixing, filtering, unit conversion, windows and cuts, putting results back on the "
        "original timeline, summaries per label, clock synchronisation, gap filling and peak detection.",
    ),
    Question(
        id="evaluation",
        question="How well does a model do on my data?",
        answer="Standard error measures against a reference: word error rate, diarization error rate, equal error "
        "rate, span F1 and interval and event detection scores.",
    ),
)
"""The questions the docs are organised by, in reading order."""

ABOUT: dict[str, About] = {**audio.ABOUT, **signal.ABOUT, **other.ABOUT}
"""Each declared task's `About`, by task name."""

PIPELINES: dict[str, PipelineAbout] = other.PIPELINES
"""Each packaged pipeline's `PipelineAbout`, by module name."""

__all__ = ["ABOUT", "PIPELINES", "QUESTIONS", "About", "Output", "PipelineAbout", "Question"]
