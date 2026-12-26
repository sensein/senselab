"""What the `text`, `labels`, `metrics`, `multimodal` and `video` tasks and the packaged pipelines tell you."""

from senselab._api.information.types import About, Output, PipelineAbout

_METRIC_ONLY = "The only backend: the standard computation, no model."


def _metric(measures: str, units: str) -> dict[str, Output]:
    return {"metric": Output(measures=measures, units=units, resolution="One number per comparison.")}


ABOUT: dict[str, About] = {
    "text.pii_spans": About(
        questions=("private-information",),
        outputs={
            "spans": Output(
                measures="The stretches of a text that identify a person (names, places, dates, contact details, ID "
                "numbers, organisations, rare conditions), each with its category and a score.",
                units="Character offsets into the text; categories such as PERSON or LOCATION.",
                resolution="Character-exact.",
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
        questions=("emotion-and-affect", "recording-quality"),
        outputs={
            "labels": Output(
                measures="The top labels of each window, from a classifier's scores.",
                units="Labels with their scores from 0 to 1.",
                resolution="One row per kept label per window.",
            )
        },
        use="Turning per-label scores into a readable list of what was detected where.",
        limits=("Keeps the top `top_k` labels whatever their scores; filter low scores yourself.",),
        backends={"numpy": "The only backend: no model."},
    ),
    "metrics.wer": About(
        questions=("evaluating-models", "what-was-said"),
        outputs=_metric(
            "Word error rate: substituted, deleted and inserted words over the reference's words.",
            "A fraction; 0 is perfect, and it can exceed 1.",
        ),
        use="Checking a speech recognition model on a hand-transcribed sample of your recordings.",
        limits=('The default normaliser is English; use `normalise="none"` for other languages.',),
        backends={"numpy-wer": _METRIC_ONLY},
    ),
    "metrics.der": About(
        questions=("evaluating-models", "who-is-speaking-and-when"),
        outputs=_metric(
            "Diarization error rate: missed speech, false alarm and speaker confusion over the "
            "reference's speech time.",
            "A fraction; 0 is perfect.",
        ),
        use="Checking diarization on hand-labelled turns from your recordings.",
        limits=("A forgiveness collar around boundaries changes the result; report the one used.",),
        backends={"numpy-der": _METRIC_ONLY},
    ),
    "metrics.eer": About(
        questions=("evaluating-models", "who-is-speaking-and-when"),
        outputs=_metric(
            "Equal error rate of same-speaker and different-speaker trials scored by cosine.",
            "A fraction; 0 is perfect.",
        ),
        use="Checking a speaker model, or a threshold for `audio.speaker_similarity`, on your data.",
        limits=("Needs both same-speaker and different-speaker trials.",),
        backends={"numpy-eer": _METRIC_ONLY},
    ),
    "metrics.span_f1": About(
        questions=("evaluating-models", "private-information"),
        outputs=_metric("Exact-match F1 of found text spans against reference spans.", "A fraction; 1 is perfect."),
        use="Checking identifier detection against a hand-marked sample.",
        limits=("Only exact matches count; a span off by one character is a miss.",),
        backends={"numpy-span-f1": _METRIC_ONLY},
    ),
    "metrics.interval_detection": About(
        questions=("evaluating-models",),
        outputs=_metric(
            "Detection of intervals against reference intervals by temporal overlap.",
            "A fraction (precision, recall, F1 or average precision).",
        ),
        use="Checking event or segment detectors against hand-marked intervals.",
        limits=("Results depend on the overlap threshold; report it.",),
        backends={"numpy-interval-detection": _METRIC_ONLY},
    ),
    "metrics.event_detection": About(
        questions=("evaluating-models", "events-in-video"),
        outputs=_metric(
            "Detection of point events against reference events within a time tolerance.",
            "A fraction (precision, recall or F1).",
        ),
        use="Checking peak or event detectors against hand-marked times.",
        limits=("Results depend on the tolerance; report it.",),
        backends={"numpy-event-detection": _METRIC_ONLY},
    ),
    "metrics.resample_error": About(
        questions=("evaluating-models",),
        outputs=_metric("Relative RMS error of a resampled series against its reference.", "A fraction."),
        use="Checking a resampling chain.",
        limits=("Both series must have the same rate and length.",),
        backends={"numpy-resample-error": _METRIC_ONLY},
    ),
    "multimodal.demux": About(
        questions=("events-in-video",),
        outputs={
            "audio": Output(
                measures="The soundtrack of a video.",
                units="Audio samples at the stream's own rate and channels.",
                resolution="Sample by sample, on the video's timeline: a time in the audio is that time in the video.",
            )
        },
        use="Analysing the speech in video recordings with the audio tasks.",
        limits=("A video with no audio stream gives an `Absent` audio, marked with its cause.",),
        backends={"pyav": "The only backend: PyAV, in its own environment."},
    ),
    "video.standardize": About(
        questions=("events-in-video",),
        outputs={
            "video": Output(
                measures="A copy of the video in one standard format (H.264 and AAC in MP4) that every tool can seek "
                "in, with its original timing.",
                units="A video file.",
                resolution="Frame by frame, the input's timestamps.",
            )
        },
        use="Making videos from many phones and cameras readable the same way before analysis.",
        limits=("Re-encoding loses some image quality; analyse the original when that matters.",),
        backends={
            "libx264": "Encodes on the CPU, the default.",
            "nvenc": "Encodes on an NVIDIA GPU, faster for many videos.",
        },
    ),
    "video.localize_events": About(
        questions=("events-in-video",),
        outputs={
            "segments": Output(
                measures="When each event of a label set you give occurs in a clip, as a video-language model "
                "answers from its frames and sound: one interval per event.",
                units="`start_ns`/`end_ns`, integer nanoseconds from the clip's start; your labels.",
                resolution="The coarser of the model's frame grid at `fps` and `reply_resolution_s`; recorded on the "
                "output.",
            ),
            "points": Output(
                measures="The instants of the labels you declare as points, such as an onset.",
                units="`time_ns`, integer nanoseconds from the clip's start; your labels.",
                resolution="As `segments`.",
            ),
        },
        use="Annotating behaviour in video with a label set written for the study, as a first pass for review.",
        limits=(
            "The answers come from a language model: they are not validated measurements, and can miss or invent "
            "events; check them against human annotation before use.",
            "Each clip must fit the model; a long video is windowed and cropped first (the `localize_events` "
            "pipeline does this).",
            "Needs a GPU served by vLLM.",
        ),
        backends={"vllm": "Qwen3-Omni 30B served by vLLM, in its own environment; the only backend."},
    ),
    "video.embeddings": About(
        questions=("events-in-video",),
        outputs={
            "embedding": Output(
                measures="A vector that places one video clip in the model's space: clips with similar content and "
                "motion are close.",
                units="None; compare vectors by cosine similarity.",
                resolution="One vector per clip (64 frames for V-JEPA 2).",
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
        questions=("private-information", "what-was-said"),
        need="Share video or audio recordings of speech with the identifying words removed.",
        outputs={
            "audio": Output(
                measures="The soundtrack with identifying words masked.",
                units="Audio samples.",
                resolution="Sample by sample.",
            ),
            "masked": Output(
                measures="Where the soundtrack was masked, by category.",
                units="`start_ns`/`end_ns`, integer nanoseconds.",
                resolution="Sample-exact.",
            ),
            "spans": Output(
                measures="The identifying spans of the transcript.",
                units="Character offsets.",
                resolution="Character-exact.",
            ),
            "transcript": Output(
                measures="What was said, word by word on the video's timeline.",
                units="Text; each word has a span, `start_ns`/`end_ns`, integer nanoseconds.",
                resolution="The aligner's grid.",
            ),
        },
        steps="Takes the soundtrack of each video, transcribes it, places every word in time, finds the words "
        "that identify a person, and silences them. Needs a GPU for the identifier model.",
    ),
    "localize_events": PipelineAbout(
        questions=("events-in-video",),
        need="Find when the events of a label set written for the study happen across a whole video.",
        steps="Standardises the video, takes its soundtrack, cuts the video into overlapping windows, asks the "
        "video-language model for the events in each window, and joins the answers on the video's timeline.",
        outputs={
            "segments": Output(
                measures="When each labelled event occurs over the whole video.",
                units="`start_ns`/`end_ns`, integer nanoseconds on the video's clock.",
                resolution="As `video.localize_events`.",
            ),
            "points": Output(
                measures="The instants of the labels declared as points; instants of one label at most `gap_s` "
                "apart become one, at the first.",
                units="`time_ns`, integer nanoseconds on the video's clock.",
                resolution="As `video.localize_events`.",
            ),
        },
    ),
    "voice_activity": PipelineAbout(
        questions=("who-is-speaking-and-when", "speech-rate-and-pauses"),
        need="Find where anyone is speaking in a recording, for talk time or to cut out silence.",
        outputs={
            "voice": Output(
                measures="Where any voice is present: the union of all speaker turns.",
                units="`start_ns`/`end_ns`, integer nanoseconds.",
                resolution="The diarization model's grid.",
            ),
        },
        steps="Diarizes each recording and merges every speaker's turns into one track of voice.",
    ),
}
"""What each packaged pipeline is for, by module name."""
