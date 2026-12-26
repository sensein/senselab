"""What the `text`, `labels`, `metrics`, `multimodal` and `video` tasks and the packaged pipelines tell you."""

from senselab._api.information.types import About, Output, PipelineAbout

_METRIC_ONLY = "The only backend: the standard computation, no model."


def _metric(measures: str, units: str, example: str) -> dict[str, Output]:
    return {"metric": Output(measures=measures, units=units, resolution="One number per comparison.", example=example)}


ABOUT: dict[str, About] = {
    "text.pii_spans": About(
        questions=("privacy",),
        outputs={
            "spans": Output(
                measures="The stretches of a text that identify a person (names, places, dates, contact details, ID "
                "numbers, organisations, rare conditions), each with its category and a score.",
                units="Character offsets into the text; categories such as PERSON or LOCATION.",
                resolution="Character-exact.",
                example='PERSON "Ada" chars 11-14; LOCATION "Springfield" chars 40-51',
            )
        },
        use="Finding identifiers in transcripts before sharing them, and choosing what `audio.redact` removes.",
        limits=(
            "A language model finds most but not all identifiers; review before releasing data.",
            "The packaged guidance is written for English and for the speech tasks it names.",
            "Needs a GPU with about 43 GB (vLLM) or 77 GB (transformers) of memory.",
        ),
        backends={
            "vllm": "Gemma 4 31B served by vLLM, the faster choice when the GPU has room.",
            "transformers": "The same model through transformers, without a server.",
        },
    ),
    "labels.membership": About(
        questions=("affect", "quality"),
        outputs={
            "labels": Output(
                measures="The top labels of each window, from a classifier's scores.",
                units="Labels with their scores from 0 to 1.",
                resolution="One row per kept label per window.",
                example="window 0-1 s: Speech 0.92; window 1-2 s: Laughter 0.64",
            )
        },
        use="Turning per-label scores into a readable list of what was detected where.",
        limits=("Keeps the top `top_k` labels whatever their scores; filter low scores yourself.",),
        backends={"numpy": "The only backend: no model."},
    ),
    "metrics.wer": About(
        questions=("evaluation", "words"),
        outputs=_metric(
            "Word error rate: substituted, deleted and inserted words over the reference's words.",
            "A fraction; 0 is perfect, and it can exceed 1.",
            "wer 0.084",
        ),
        use="Checking a speech recognition model on a hand-transcribed sample of your recordings.",
        limits=('The default normaliser is English; use `normalise="none"` for other languages.',),
        backends={"numpy-wer": _METRIC_ONLY},
    ),
    "metrics.der": About(
        questions=("evaluation", "speakers"),
        outputs=_metric(
            "Diarization error rate: missed speech, false alarm and speaker confusion over the "
            "reference's speech time.",
            "A fraction; 0 is perfect.",
            "der 0.121",
        ),
        use="Checking diarization on hand-labelled turns from your recordings.",
        limits=("A forgiveness collar around boundaries changes the result; report the one used.",),
        backends={"numpy-der": _METRIC_ONLY},
    ),
    "metrics.eer": About(
        questions=("evaluation", "speakers"),
        outputs=_metric(
            "Equal error rate of same-speaker and different-speaker trials scored by cosine.",
            "A fraction; 0 is perfect.",
            "eer 0.032",
        ),
        use="Checking a speaker model, or a threshold for `audio.speaker_similarity`, on your data.",
        limits=("Needs both same-speaker and different-speaker trials.",),
        backends={"numpy-eer": _METRIC_ONLY},
    ),
    "metrics.span_f1": About(
        questions=("evaluation", "privacy"),
        outputs=_metric(
            "Exact-match F1 of found text spans against reference spans.", "A fraction; 1 is perfect.", "f1 0.88"
        ),
        use="Checking identifier detection against a hand-marked sample.",
        limits=("Only exact matches count; a span off by one character is a miss.",),
        backends={"numpy-span-f1": _METRIC_ONLY},
    ),
    "metrics.interval_detection": About(
        questions=("evaluation",),
        outputs=_metric(
            "Detection of intervals against reference intervals by temporal overlap.",
            "A fraction (precision, recall, F1 or average precision).",
            "f1@0.5 0.79",
        ),
        use="Checking event or segment detectors against hand-marked intervals.",
        limits=("Results depend on the overlap threshold; report it.",),
        backends={"numpy-interval-detection": _METRIC_ONLY},
    ),
    "metrics.event_detection": About(
        questions=("evaluation", "video"),
        outputs=_metric(
            "Detection of point events against reference events within a time tolerance.",
            "A fraction (precision, recall or F1).",
            "f1 0.91",
        ),
        use="Checking peak or event detectors against hand-marked times.",
        limits=("Results depend on the tolerance; report it.",),
        backends={"numpy-event-detection": _METRIC_ONLY},
    ),
    "metrics.resample_error": About(
        questions=("evaluation",),
        outputs=_metric("Relative RMS error of a resampled series against its reference.", "A fraction.", "1.2e-05"),
        use="Checking a resampling chain.",
        limits=("Both series must have the same rate and length.",),
        backends={"numpy-resample-error": _METRIC_ONLY},
    ),
    "multimodal.demux": About(
        questions=("video",),
        outputs={
            "audio": Output(
                measures="The soundtrack of a video.",
                units="Audio samples at the stream's own rate and channels.",
                resolution="Sample by sample, on the video's timeline: a time in the audio is that time in the video.",
                example="Audio(sampling_rate=48000, channels=2, ...)",
            )
        },
        use="Analysing the speech in video recordings with the audio tasks.",
        limits=("A video with no audio stream gives no output.",),
        backends={"pyav": "The only backend: PyAV, in its own environment."},
    ),
    "video.standardize": About(
        questions=("video",),
        outputs={
            "video": Output(
                measures="A copy of the video in one standard format (H.264 and AAC in MP4) that every tool can seek "
                "in, with its original timing.",
                units="A video file.",
                resolution="Frame by frame, the input's timestamps.",
                example="Video(path=.../standard.mp4, fps=30)",
            )
        },
        use="Making videos from many phones and cameras readable the same way before analysis.",
        limits=("Re-encoding loses some image quality; analyse the original when that matters.",),
        backends={
            "libx264": "Encodes on the CPU, the default.",
            "nvenc": "Encodes on an NVIDIA GPU, faster for many videos.",
        },
    ),
    "video.embeddings": About(
        questions=("video",),
        outputs={
            "embedding": Output(
                measures="A vector that places one video clip in the model's space: clips with similar content and "
                "motion are close.",
                units="None; compare vectors by cosine similarity.",
                resolution="One vector per clip (64 frames for V-JEPA 2).",
                example="Embedding(vector=[...])  # 1024 numbers for V-JEPA 2 ViT-L",
            )
        },
        use="Clustering, searching or classifying video clips, and features for models of behaviour.",
        limits=("Each clip must be the model's length; window and crop a longer video first.",),
        backends={"transformers": "Meta's V-JEPA 2 video encoders; a GPU is recommended."},
    ),
}
"""What each of these tasks tells you, by task name."""

PIPELINES: dict[str, PipelineAbout] = {
    "speech_pii": PipelineAbout(
        questions=("privacy", "words"),
        need="Share video or audio recordings of speech with the identifying words removed.",
        outputs={
            "audio": Output(
                measures="The soundtrack with identifying words masked.",
                units="Audio samples.",
                resolution="Sample by sample.",
                example="Audio(...)",
            ),
            "masked": Output(
                measures="Where the soundtrack was masked, by category.",
                units="Seconds.",
                resolution="Sample-exact.",
                example="PERSON 4.12-4.58 s",
            ),
            "spans": Output(
                measures="The identifying spans of the transcript.",
                units="Character offsets.",
                resolution="Character-exact.",
                example='PERSON "Ada" chars 11-14',
            ),
            "transcript": Output(
                measures="What was said, word by word on the video's timeline.",
                units="Text and seconds.",
                resolution="The aligner's grid.",
                example='"Ada" 4.18-4.52 s',
            ),
        },
        example="Takes the soundtrack of each video, transcribes it, places every word in time, finds the words "
        "that identify a person, and silences them. Needs a GPU for the identifier model.",
    ),
    "voice_activity": PipelineAbout(
        questions=("speakers", "production"),
        need="Find where anyone is speaking in a recording, for talk time or to cut out silence.",
        outputs={
            "voice": Output(
                measures="Where any voice is present: the union of all speaker turns.",
                units="Seconds.",
                resolution="The diarization model's grid.",
                example="voice 0.0-4.2 s; voice 4.4-12.1 s",
            ),
        },
        example="Diarizes each recording and merges every speaker's turns into one track of voice.",
    ),
}
"""What each packaged pipeline is for, by module name."""
