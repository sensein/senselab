"""What the `text`, `labels`, `multimodal` and `video` tasks and the packaged pipelines tell you."""

from senselab._api.information.types import CODE_EXAMPLES, About, Output, PipelineAbout

_NS = "`start_ns`/`end_ns`, integer nanoseconds"
_FACES_IN = "The video that shows the faces."
_TILES_IN = "Where to look and when: the output of `video.tiles`, or any spans of the video to look at the whole frame."
_TILES_OR_FRAME = (
    f"Without it, the whole frame is one tile: right for one camera, wrong for a recorded call. {_TILES_IN}"
)
_FRAMES = "senselab.video.tasks.frame_metrics.pyav"


_STATUS = "Experimental, not for event times: "


def _missed(starts: str, chance: str, made_up: str, first: str, later: str) -> str:
    """Return the measured limits on 54 landscape clips, in the counting of a task or of a pipeline."""
    return (
        f"With the default model, in 54 public landscape clips at 640x360, {starts} of 140 starts were within a second "
        f"({chance} by chance), 54 events had no answer, and {made_up} answers were made up: they neither start within "
        f"a second of an event nor touch one. The start of a clip's first event was found in {first} of 54 clips, a "
        f"later one's {later} of 86 times. The run says nothing on whether the model reports events that are absent, "
        "and the model may have been trained on these clips "
        "([#883](https://github.com/sensein/senselab/issues/883))."
    )


_GLIMMER_GAIN = "What `glimmer` adds over guessing is fewer made-up answers, hardly more starts."
_GLIMMER = (
    f"{_GLIMMER_GAIN} On 24 short public videos with 59 events, a guess every four seconds without looking gets 35 "
    "starts within a second, but 64 of its 122 answers are made up. `glimmer` got 32 to 39 in four runs that differ "
    "only in `seed`, with 12 to 19 of 64 to 70 made up. The default backend got 19, with 3 of 31 made up, and 26, with "
    "6 of 51, in the windows of `sweep_events`. Less the share that as many evenly spaced answers get, that is 14 "
    "points for the guess, 30 to 41 for `glimmer`, and 20 and 24 for the default backend."
)
_GLIMMER_UNTESTED = (
    "Do not use the `glimmer` backend for event counts or times without checking them. It was tested on those 24 "
    "videos only (17 to 29 seconds, one label each, some of them from the train split), not on long recordings, "
    "clinic or lab video, or `points`."
)
_GLIMMER_COST = (
    "The `glimmer` backend hears no sound and is slow. In `sweep_events` it is asked about one window at a time: 49 "
    "GPU seconds for a window of 14 seconds, about 3.5 GPU minutes for a minute of video (default backend: 6 "
    "seconds), and up to two minutes to start."
)
_GLIMMER_RUNS = (
    "The same video can give clearly different events with another `seed`: only 12 of the 24 videos got the same "
    "answers in all four runs. 26 of the 59 starts were found in every run, 18 in some and 15 in none, and 9 of the 25 "
    "places where an event was made up came back in every run. A second run finds a few more, and what both give can "
    "still be made up."
)
_GLIMMER_NEEDS = (
    "The `glimmer` backend needs a GPU with about 79 GB of memory, such as an H100, and an NVIDIA driver for CUDA 13 "
    "(580 or later; tested with 620 only). A smaller GPU is refused. It uses a development build of vLLM; if its "
    "environment can no longer be built, see [#995](https://github.com/sensein/senselab/issues/995)."
)
_ACROSS = "A segment can span a window in `failed` when `gap_s` is wider than the hole the window leaves."
_GLIMMER_POLICY = (
    "Muse Glimmer comes with a use policy besides its license: read the model's entry in the catalogue first."
)
_DRIFT = (
    "Also measured on made-up clips only: in long windows, what is seen late in a window is placed too early, by a "
    "few seconds; the packaged rate and window length were not measured for this."
)
_TWO_PEOPLE = (
    "Several faces in a tile are several rows, in no order that says who is who; to take one, choose by its box. "
    "Do not join the rows of `video.face_landmarks` and `video.facial_affect` by tile and time alone there: each has "
    "the boxes of its own model."
)
_CAMERAS = (
    "Each tile is one camera's picture, from its own place and with its own lens: do not compare positions or sizes "
    "between tiles, and do not conclude that two people look at each other. The tiles share the recording's clock, but "
    "each picture came with a delay of its own, which is not known. A tile is not a person: several can be in it."
)
_FACES_TOGETHER = (
    "Faces that overlap can be given as one: two boxes that share more than 0.3 of the area they cover together, the "
    "backend's `face_overlap`, are taken for one face, and `n_faces` does not say so. Of a face close to the camera, "
    "higher than 480 pixels, and one in front of it, a wrong box can stand in the place of the one in front, and one "
    "in front that is found in the large picture only is left out, without a sign. A row whose `face_height_read` is "
    "well above 480 is normally a box that the smaller copy of the tile did not confirm: look at it."
)
_UNTESTED = "Tested on one photograph of one adult, not on children, dark scenes or side views."
_REDUCE = (
    "In made-up landscape clips of 7 and 14 seconds, far fewer starts were right at 960x540 than at 640x360, so a "
    'larger video can be reduced first with `sl.video.standardize(video, profile="transient", resolution=640)`. Real '
    "clips did not show this: at 960x540 slightly more events had both edges within a second."
)

ABOUT: dict[str, About] = {
    "text.pii_spans": About(
        questions=("private-information",),
        inputs={
            "text": "The text to search, such as the text of a transcript.",
        },
        outputs={
            "spans": Output(
                measures="The stretches of a text that identify a person (names, places, dates, contact details, ID "
                "numbers, organizations, rare conditions), each with its category and a score.",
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
        inputs={
            "scores": "One row per window and one score column per label, as `audio.classify` gives them, or one row "
            "per span and label with its score, as `text.classify` gives them.",
        },
        outputs={
            "labels": Output(
                measures="The top labels of each window or span, from a classifier's scores.",
                units="Labels with the classifier's scores: shares or sigmoid scores from 0 to 1, or "
                "unbounded logits where the classifier gives those.",
                resolution="One row per kept label per window or span, of the type of `scores`.",
            )
        },
        use="Turning per-label scores into a readable list of what was detected where.",
        limits=(
            "Keeps the top `top_k` labels whatever their scores; filter low scores yourself.",
            "Rows of `TextSpans` with the same start and end are one span; a label twice in a span is refused.",
        ),
        backends={"numpy": "The only backend: no model."},
    ),
    "labels.check_rules": About(
        questions=("recording-quality",),
        inputs={
            "measures": "The measurements to judge, one set per entry of `names`, in that order.",
        },
        outputs={
            "answer": Output(
                measures="True when any rule fires, False when none does.",
                units="A boolean.",
                resolution="One value per call.",
            ),
            "evidence": Output(
                measures="Which rules fired, and what each read. A row's label is the whole rule, such as "
                "`loud: mean of frames.level > 0.5 [dB]`; `value` is what it read, `threshold` what that was compared "
                "with, `fired` and `missing` are 1 or 0, and `missing_count` is how many readings were left out.",
                units="`value` and `threshold` in the unit in brackets in the row's label, `s` for durations and none "
                "for a `count`; the others have none.",
                resolution="One row per rule, on no recording's clock.",
            ),
        },
        use="Deciding whether a pipeline takes a step, such as asking a person to look at a recording: `answer` can be "
        "the gate of a `route`. The rules stand in one place, where you read and change them.",
        limits=(
            "A `Metric`, such as `metrics.wer` gives, is not taken: write its value as one row of an `Intervals`.",
            "A missing measure, an empty one, or a column in which nothing was measured has no value, and `if_missing` "
            "says whether the rule fires. The exception is `count` over a measure that is there, which reads 0.",
            "In a dB column a reading without power, as in digital silence, is left out of every statistic, `min` too. "
            "`missing_count` says how many were, so a recording that is mostly silent is judged on the rest.",
            "A rule in another unit than its column is refused. Two measures that share a column name and a unit, "
            "given in another order than `names`, are not noticed.",
            "Readings are finite or missing: an `Intervals` holds no infinite value.",
            "A column that a measure does not carry is an error, also in a measure with no rows; so is a rule on the "
            "spans of a measure without times, such as a single value.",
            "Comparisons are exact, with no tolerance.",
        ),
        backends={"numpy": "The only backend: no model."},
        example=CODE_EXAMPLES["labels.check_rules"],
    ),
    "multimodal.demux": About(
        questions=("events-in-video",),
        inputs={
            "video": "The video whose sound to take.",
        },
        outputs={
            "audio": Output(
                measures="The soundtrack of a video.",
                units="Audio samples at the stream's own rate and channels.",
                resolution="Sample by sample, on the video's timeline: a time in the audio is that time in the video.",
            )
        },
        use="Analyzing the speech in video recordings with the audio tasks.",
        limits=(
            "A video with no audio stream gives an `Absent` audio, marked with its cause.",
            "Of several sound tracks the first that can be decoded is taken, unless `stream` names one. The lineage of "
            "the result says which it was.",
            "Of a clip only its own part of the sound is held in memory. PCM, FLAC and ALAC in MP4, MOV and M4A "
            "are read from there, and PCM in AVI. AAC, Opus, MP3 and other sound, and all sound in MKV, WebM and "
            "other files, is decoded from the start of the file, so a clip late in a long file costs the decoding up "
            "to its end.",
            "For many clips of one long file, take the sound of the whole video once and cut it with `signal.crop`.",
        ),
        backends={"pyav": "The only backend: PyAV, in its own environment."},
    ),
    "video.standardize": About(
        questions=("events-in-video",),
        inputs={
            "video": "The video to encode again.",
        },
        outputs={
            "video": Output(
                measures="A copy of the video in one standard format (H.264 and AAC in MP4) that every tool can seek "
                "in, with its original timing.",
                units="A video file.",
                resolution="Frame by frame, the input's timestamps.",
            )
        },
        use="Making videos from many phones and cameras readable the same way before analysis.",
        limits=("Re-encoding loses some image quality; analyze the original when that matters.",),
        backends={
            "libx264": "Encodes on the CPU, the default.",
            "nvenc": "Encodes on an NVIDIA GPU, faster for many videos.",
        },
    ),
    "video.localize_events": About(
        questions=("events-in-video",),
        inputs={
            "video": "The clip to search: a video, or a part of one, short enough for the model.",
            "audio": "Without it, the video goes alone. The sound of the whole video, from `multimodal.demux`, "
            "made one channel at the model's rate. `glimmer` does not use it.",
        },
        outputs={
            "segments": Output(
                measures=f"{_STATUS}the events of a label set you give that a video-language model finds in a "
                "clip's frames and sound, one interval per answer. Many events are missed and times are rough.",
                units="`start_ns`/`end_ns`, integer nanoseconds from the clip's start; your labels.",
                resolution="The coarser of the model's frame grid at `fps` and `reply_resolution_s`; recorded on the "
                "output.",
            ),
            "points": Output(
                measures=f"{_STATUS}the model's instants of the labels you declare as points, such as an onset.",
                units="`time_ns`, integer nanoseconds from the clip's start; your labels.",
                resolution="As `segments`.",
            ),
        },
        use="Trying a video-language model on a label set written for the study, checked against human annotation.",
        limits=(
            "The default model is hardly better than a guess made without looking, such as one every four seconds. "
            "Its share of starts found, less chance, was 6 points above the better of two such guesses in the 54 "
            "landscape clips (95 % interval -4 to 17), and 10 points above it in all 70 videos (0.3 to 19).",
            "The answers come from a language model: they are not validated measurements, and can miss or invent "
            "events; check them against human annotation before use.",
            _GLIMMER,
            _GLIMMER_UNTESTED,
            "Each clip must fit the model; the `localize_events` pipeline cuts a long video to fit.",
            "Needs a GPU served by vLLM.",
            _missed(starts="49", chance="23 to 24", made_up="24 of 98", first="27", later="22"),
            "In 14 public upright clips, 24 of 42 starts were within a second (10 to 12 by chance) and no answer was "
            "made up. In made-up upright clips most times were wrong by more than a second at every size measured.",
            _REDUCE,
            _DRIFT,
            _GLIMMER_COST,
            _GLIMMER_RUNS,
            _GLIMMER_NEEDS,
            _GLIMMER_POLICY,
        ),
        backends={
            "vllm": "Qwen3-Omni 30B in vLLM, in its own environment: the default. Choose it for a first look at many "
            "recordings, and for events that are heard.",
            "glimmer": "Experimental: Muse Glimmer 1.5 30B in a development build of vLLM, in its own environment. "
            f"{_GLIMMER_GAIN} Choose it to try a larger model on events you can see, when the GPU time does not matter "
            "and you check every answer; the `sweep_events` pipeline gives it the trial's windows. The task's `prompt` "
            "and `strict` do nothing here: it has a prompt of its own in `backend_params`, and always reads a reply "
            "strictly. `request.max_reply_tokens` there takes the place of `max_new_tokens`.",
        },
    ),
    "text.decide": About(
        questions=("private-information", "what-was-said"),
        inputs={
            "texts": "The text the questions are about, in a list of one; or several texts, such as an original and "
            "its masked copy, with a name for each in `names`.",
        },
        outputs={
            "probabilities": Output(
                measures="How probable each option is as the answer to its question. Those of a question sum to 1.",
                units="Probabilities from 0 to 1, as the model gives them. Whether they are calibrated for your "
                "questions is not known.",
                resolution="One row per question and option.",
            ),
            "answers": Output(
                measures="The most probable option of each question. Options that share the highest probability are a "
                "row each, so a question with two rows has no single answer.",
                units="Probabilities from 0 to 1.",
                resolution="One row per question, more on a tie.",
            ),
            "levels": Output(
                measures="The `expected_level` of each `score`: the mean of its levels weighted by their "
                "probabilities. Without a `score` there are no rows.",
                units="Levels, counted from 0 for the first one given. The rows are about no time.",
                resolution="One row per question of the type `score`.",
            ),
            "size": Output(
                measures="The tokens of the texts, the tokens of the whole input, and the most that are taken.",
                units="Tokens of the model. The row is about no time.",
                resolution="One row.",
            ),
        },
        use="Asking closed questions about a transcript: whether something personal is left in it, which topic it is "
        "about, how severe a complaint is. The threshold and what follows from it are yours.",
        limits=(
            "Nothing is decided and no reason is given: the model writes no text.",
            "The probabilities were not measured on speech transcripts. Measure them on texts whose answers you know "
            "before a rule reads them.",
            "All questions are answered together: another question, or another order, can change the probabilities.",
            "An input over 16,384 tokens, texts and questions together, is refused and never cut. To take more, give "
            '`backend_params={"clef": {"max_input_tokens": 32768}}` (`"clef-flash"` for the other); how well a longer '
            "text is answered is not known.",
            "The wording of a question matters. Asked whether a text holds a name, address, or phone number, both "
            "models said yes to a text where each was replaced by a placeholder such as `[NAME]`. Told that "
            "placeholders do not count, they said no, but also when the name was left in beside the other "
            "placeholders. This was one short text: do not take a low probability as a sign that nothing personal is "
            "left.",
            "Needs a GPU with about 62 GB (`clef`) or 23 GB (`clef-flash`) of memory; they were run on an H100. A "
            "higher `max_input_tokens` needs more.",
            "A text asked again mostly gets the same numbers. Clef gave the same ones for five texts in two runs, and "
            "Clef Flash in three; in another run of Clef Flash they moved by up to 0.0009.",
            "The model cards state no languages, so none is refused. How well a text that is not English is answered "
            "was not measured: single texts in Spanish, Chinese, and Icelandic got an answer, and nobody checked it.",
            "Text that holds instructions to the model can change its answers. A text with one of the model's control "
            "tokens, such as `<|im_end|>`, is refused.",
        ),
        backends={
            "clef": "Clef (27B), the default.",
            "clef-flash": "Clef Flash (9B): faster, and less memory.",
        },
        example=CODE_EXAMPLES["text.decide"],
    ),
    "text.classify": About(
        questions=("emotion-and-affect",),
        inputs={
            "text": "The text to score, such as an utterance.",
        },
        outputs={
            "scores": Output(
                measures="A probability for each of the model's labels (sentiment or emotion) over the text, summing "
                "to one.",
                units="Probabilities from 0 to 1; `start`/`end` are character offsets into the text.",
                resolution="One row per label for the text scored.",
            ),
            "windows": Output(
                measures="The same probabilities for each window of a long text.",
                units="As `scores`.",
                resolution="One row per window and label; a window is at most the text the model reads at once.",
            ),
        },
        use="Scoring the sentiment or emotion expressed in the words of a transcript.",
        limits=(
            "Scores the words only, not how they sound.",
            "The default model gives sentiment; for emotion, pick `j-hartmann/emotion-english-distilroberta-base`, "
            "which states no license.",
            "A text longer than the model takes (512 tokens for both packaged models) is scored in windows, or on the "
            'first alone with `long_text="truncate"`.',
            "Both packaged models are for English. A text in another language is refused: one with that `language`, "
            "or a transcript that names it. With no language known the result records that English was assumed; "
            "with a model of your own, that its languages are not known to senselab.",
            "A model whose labels do not exclude each other is refused.",
        ),
        backends={"transformers": "Hugging Face sequence classifiers, on a CPU or a GPU."},
    ),
    "text.valence": About(
        questions=("emotion-and-affect",),
        inputs={
            "scores": "Spans of a text with a score per label, positive and negative among them.",
        },
        outputs={
            "valence": Output(
                measures="The positive score less the negative score of each scored span of a text.",
                units="From -1 to 1; `start`/`end` are character offsets into the text.",
                resolution="One row per span of the scores given.",
            )
        },
        use="One signed number per transcript, or per window of it, from `text.classify` sentiment scores.",
        limits=(
            "Other labels, such as neutral, do not enter the number.",
            "Every span needs both labels; with an emotion model, name them in `positive` and `negative`.",
        ),
        backends={"numpy": "The only backend: a subtraction, no model."},
    ),
    "video.sample_frames": About(
        questions=("events-in-video", "preparing-recordings"),
        inputs={
            "video": "The video to take still frames from.",
        },
        outputs={
            "frames": Output(
                measures="The still frames chosen: one at each scene cut and one per interval between them, with the "
                "color-histogram distance to the frame compared before it.",
                units=f"{_NS} on the video's clock; the distance from 0 to 1.",
                resolution="Frame by frame: each row runs from its frame to the next.",
                columns={"pyav": "senselab.video.tasks.sample_frames.pyav:COLUMNS"},
            )
        },
        use="Choosing which frames of a long recording to cut out and describe.",
        limits=(
            "The default settings come from senselab 1.x and are not fitted; the scene-cut threshold has not been "
            "checked on recorded calls.",
            "Cuts are found at the rate frames are compared (`analysis_fps`), and a cross-fade gives one frame.",
            "An interval in a gap of the frame times has no frame; the result's record says where (`held_frames`, "
            "under `senselab:validation`).",
        ),
        backends={"pyav": "The only backend: PyAV, in its own environment."},
    ),
    "video.frame_metrics": About(
        questions=("recording-quality", "events-in-video"),
        inputs={
            "video": "The video to measure.",
        },
        outputs={
            "measures": Output(
                measures="Light, contrast, sharpness, color, dark area and letterbox or pillarbox bars of each frame.",
                units=f"{_NS} on the video's clock; the columns are unitless.",
                resolution="One row per frame taken: every frame, or at the `fps` given.",
                columns={"pyav": f"{_FRAMES}:COLUMNS"},
            ),
            "tiles": Output(
                measures="For each participant tile you give, its dark area and whether its camera is off.",
                units=f"{_NS} on the video's clock; a fraction, and 1 or 0.",
                resolution="One row per frame and tile.",
                columns={"pyav": f"{_FRAMES}:TILE_COLUMNS"},
            ),
        },
        use="Screening video recordings for dark, blurred or camera-off stretches.",
        limits=(
            "`laplacian_variance` (sharpness) compares only between frames measured at one size.",
            "A gap in the frame times has no row of its own: the row before it lasts until the next frame, so a "
            "row much longer than the others is a gap. With `fps` the result's record also says where "
            "(`held_frames`, under `senselab:validation`); without it `held_frames` is 0. `covered_ns` there runs"
            " from the first frame to the end of the last, gaps included.",
            "The dark-area, bar and camera-off thresholds come from senselab 1.x and are not fitted.",
            "Tiles are not detected: without boxes you give, `tiles` is absent.",
        ),
        backends={"pyav": "The only backend: PyAV, in its own environment; no model."},
    ),
    "video.describe_scene": About(
        questions=("events-in-video", "recording-quality"),
        inputs={
            "video": "A clip of the recorded call, usually of one frame: its first frame is described.",
        },
        outputs={
            "scene": Output(
                measures="The visible environment of one frame of a recorded call: number of tiles, cameras on and "
                "people visible, layout, and whether other people or distractions are seen.",
                units=f"{_NS} on the video's clock; counts, and flags of 1 or 0.",
                resolution="One row for the one frame described.",
            ),
            "tiles": Output(
                measures="Per participant tile: camera on, people visible, setting, background, lighting, head "
                "framing and distractions.",
                units=f"{_NS} on the video's clock; counts, and flags of 1 or 0.",
                resolution="One row per tile of the frame.",
            ),
            "notes": Output(
                measures="The model's one-sentence remark about the frame.",
                units="Text.",
                resolution="One per frame.",
            ),
        },
        use="Coding the recording environment of many video calls, one chosen frame at a time.",
        limits=(
            "The values are a language model's judgment and carry no confidence; check them against your own coding.",
            "Only the first frame of the clip given is described.",
            "From `transformers` on an NVIDIA GPU, a frame gets the same reply in every run, on one kind of card; its "
            "backend param `deterministic: false` gives that up for speed and memory.",
            "A frame with no valid reply is absent in every output, never filled in.",
            "The remark may describe a person; `notes=False` leaves it out.",
        ),
        backends={
            "transformers": "Qwen3-VL 4B through transformers, on a GPU, Apple silicon or a CPU.",
            "vllm": "The same model served by vLLM on an NVIDIA GPU, its replies held to the expected shape.",
        },
    ),
    "video.embeddings": About(
        questions=("events-in-video",),
        inputs={
            "video": "The clip to embed, a video or a part of one: `frames_per_clip` frames, or one more, at `fps`.",
        },
        outputs={
            "embedding": Output(
                measures="A vector that places one video clip in the model's space: clips with similar content and "
                "motion are close.",
                units="None; compare vectors by cosine similarity.",
                resolution="One vector per clip (64 frames for V-JEPA 2).",
            )
        },
        use="Clustering, searching or classifying video clips, and features for models of behavior.",
        limits=(
            "Each clip must be the model's length; window and crop a longer video first.",
            "A clip with too few frames, as a gap in its frame times leaves, is absent.",
            "An `fps` above the video's own rate takes every frame, so 64 frames cover more time than asked for: the "
            "result's record has the time (`covered_ns`, under `senselab:validation`).",
            "Whether a vector can identify a person in the clip is not known: treat it as if it can.",
        ),
        backends={"transformers": "Meta's V-JEPA 2 video encoders; a GPU is recommended."},
    ),
    "video.tiles": About(
        questions=("preparing-recordings", "events-in-video"),
        inputs={
            "video": "The recording of a video call in gallery view.",
        },
        outputs={
            "tiles": Output(
                measures="Where each participant's tile is in a recorded video call, where its name label is, and "
                "which rule found it.",
                units=f"{_NS} on the video's clock; boxes in pixels of the upright frame; a confidence from 0 to 1.",
                resolution="One row per tile, over the whole video.",
                columns={"opencv": "senselab.video.tasks.tiles.opencv:TILE_COLUMNS"},
            ),
            "layout": Output(
                measures="When the call shows these tiles (`reference`), some of them (`subset`) or another layout "
                "(`different`).",
                units=f"{_NS} on the video's clock; counts.",
                resolution="One row per run of sampled frames; a change is timed to the sample that first shows it.",
                columns={"opencv": "senselab.video.tasks.tiles.opencv:LAYOUT_COLUMNS"},
            ),
        },
        use="Telling the participants of a recorded call apart before measuring each one's face.",
        limits=(
            "For calls recorded in gallery view with fixed tiles: a row of `layout` that is not `reference` marks "
            "where the tiles do not hold.",
            _CAMERAS,
            "When no tile is found, the whole frame is one tile with confidence 0. Look at the tiles before you use "
            "them.",
            "The settings come from senselab 1.x and are not fitted.",
        ),
        backends={"opencv": "The only backend: image rules and OpenCV's face detector, on the CPU."},
    ),
    "video.face_boxes": About(
        questions=("events-in-video",),
        inputs={
            "video": _FACES_IN,
            "tiles": _TILES_IN,
        },
        outputs={
            "faces": Output(
                measures="Each face found in each tile: its box and the detector's score, with the number of faces "
                "found (`n_faces`). `retinaface` also gives the eyes, the nose, and the corners of the mouth; `yunet` "
                "the same; `mediapipe` the eyes, the nose, the middle of the mouth, and the ears; `metrika`, the "
                "default, gives no points.",
                units=f"{_NS} on the video's clock; boxes and points in pixels of the upright frame; scores without a "
                "unit; `face_height_read` in pixels of the picture the face was found in.",
                resolution="One row per face, tile and analyzed frame: 2 frames a second unless you set `fps`, or "
                "every frame of a slower video. A tile without a face is one row.",
                columns={
                    "metrika": "senselab.video.tasks.face_boxes.metrika:COLUMNS",
                    "retinaface": "senselab.video.tasks.face_boxes.retinaface:COLUMNS",
                    "yunet": "senselab.video.tasks.face_embeddings.sface:COLUMNS",
                    "mediapipe": "senselab.video.tasks.face_boxes.mediapipe:COLUMNS",
                },
            )
        },
        use="Counting the faces in view over time, and saying where they are. It does not say who they are or what "
        "they show.",
        limits=(
            "`n_faces` is the number of faces the detector found: people who turn away or stand far off are not in it.",
            "The default is the most widely usable detector, not the most accurate: Metrika's has the Apache 2.0 "
            "license, asks for no sign-up or permission, and runs on an ordinary computer. For more small and turned "
            "faces with fewer wrong boxes, take `retinaface` (RetinaFace with a ResNet-50): give its line of the table "
            "of models as `model=`.",
            "COCO val2017, 5,000 pictures, faces found by height in pixels (below 32, 32 to 64, from 32), and wrong "
            "boxes per 100 pictures: Metrika 82, 95, and 96 %, with 10; RetinaFace 91, 99, and 99 %, with 2; "
            "`mediapipe` 60, 94, and 94 %, with 11; `yunet` at 0.8 72, 93, and 93 %, with 1. From 32 pixels at 10 "
            "wrong boxes per 100 pictures, WIDER FACE (12,662 faces): Metrika 73, RetinaFace 90, `yunet` 82, "
            "`mediapipe` 57 %; Open Images (4,627 faces): Metrika 80, RetinaFace 87, `yunet` 81, `mediapipe` 75 %.",
            "Read those figures with their training pictures in mind: Metrika was trained on Open Images, on a part "
            "it does not name, so its Open Images figure may be too good; RetinaFace and YuNet were trained on the "
            "training part of WIDER FACE. COCO was not used by either Metrika or RetinaFace as far as is known. The "
            "figures are of single pictures, not of video, and were made with our own scripts, which search and "
            "merge boxes a little differently from senselab; senselab reads a tile at 960 pixels wide at most.",
            "`metrika` shrinks each tile to 640 pixels on its longer side before it searches it: a face 32 pixels high "
            "in a 1920 x 1080 video reaches the network at about 11 pixels. The COCO pictures are at most 640 wide, so "
            "its 82 % below 32 pixels does not carry over to larger video. `face_height_read`, in pixels of the tile, "
            "does not show this, and with `parts: 1` a larger `tile_width` does not help. For small faces set "
            '`backend_params={"settings": {"parts": 2}}`: on COCO it found 97 % of the faces below 32 pixels instead '
            "of 82 %, with 37.7 wrong boxes per 100 pictures instead of 10.4.",
            "Time for one picture, on 8 CPU cores and on an H100: `metrika` 8 and 4 ms, `retinaface` 193 and 12 ms. "
            "`metrika` and `retinaface` install torch, several GB on Linux, and have no build for Macs with an Intel "
            "processor.",
            "`yunet` finds more small faces than `metrika` too: at 0.6, its packaged threshold, 93 % of the COCO faces "
            "below 32 pixels, with 8.5 wrong boxes per 100 pictures. In 25 videos of dancers, whose faces are small "
            "and often turned away, `mediapipe` gave the least usable tracks in `video.track`: 8,471 new tracks in "
            "40,488 boxes, where `yunet` gave 3,874 in 50,127 at 0.8, and 8,059 in 91,633 at 0.6. `metrika` and "
            "`retinaface` were not compared on tracks.",
            "A low `score_threshold` keeps more true faces and more wrong boxes. `signal.select_rows` drops rows by "
            "`face_score` later; a face that was not found cannot be brought back.",
            "In every backend two boxes that share more than 0.3 of the area they cover together (`face_overlap`) are"
            " taken for one face, and in `metrika`, `retinaface`, and `mediapipe` a box of which more than 0.6 lies "
            "in another (`face_share`) too: a face in front of a much larger one can be left out. `n_faces` does not "
            "say so. With `yunet`, a face close to the camera, higher than 480 pixels, can also hide one in front of "
            "it: a row whose `face_height_read` is well above 480 is worth a look.",
            "A face on a poster, a screen or a photograph in the room is a face, and a box need not be a face: look at "
            "`face_score`.",
            "Nothing says who a face is, and the order of the rows says nothing about it.",
            _CAMERAS,
            "`retinaface` and `yunet` are refused until you allow them. Nobody states terms for the weights of "
            "`retinaface`; YuNet's file has the MIT license; both were trained on WIDER FACE, pictures with "
            "non-commercial terms.",
        ),
        backends={
            "metrika": "The default: Metrika's FaceDetector Medium, on a GPU or the CPU. Apache 2.0, no permission; "
            "boxes and scores, no points.",
            "retinaface": "RetinaFace with a ResNet-50, on a GPU or the CPU, and slower on a CPU. It finds more small "
            "and turned faces with fewer wrong boxes, gives five points, and asks for your permission.",
            "mediapipe": "MediaPipe's full-range face detector, on the CPU, in the tile whole and in 2 x 2 "
            "overlapping parts (`parts`). It is made for faces within about 5 meters, asks for no permission, gives "
            "the ears too, and does not run on Linux on ARM.",
            "yunet": "OpenCV's YuNet, on the CPU, as in `video.face_embeddings`. It finds more small and distant "
            "faces than `metrika` and `mediapipe` (on COCO below 32 pixels, 93 % at its threshold of 0.6), and asks "
            "for your permission.",
        },
        example=CODE_EXAMPLES["video.face_boxes"],
    ),
    "video.face_landmarks": About(
        questions=("emotion-and-affect", "events-in-video"),
        inputs={
            "video": _FACES_IN,
            "tiles": _TILES_OR_FRAME,
        },
        outputs={
            "faces": Output(
                measures="Head pose and position, iris offset, mouth opening, movement and 52 expression scores of "
                "each face in each tile, with the number of faces the model could find (`n_faces`).",
                units=f"{_NS} on the video's clock; degrees, cm, pixels of the upright frame, and ratios or "
                "scores without a unit.",
                resolution="One row per face, tile and analyzed frame: 8 frames a second unless you set `fps`, or "
                "every frame of a slower video.",
                columns={"mediapipe": "senselab.video.tasks.face_landmarks.mediapipe:COLUMNS"},
            )
        },
        use="Following head movement, blinks, mouth movement and expression of each face.",
        limits=(
            "Small faces are neither counted nor measured (13 % of the rendered ones in whole pictures of 1280 x 720 "
            "were found at a `tile_width` of 640): one photograph, at five places in tiles of 640 and 320 "
            "pixels, was always found when the face was 12 % of the tile's longer side wide (37 of 320 pixels; 62 of "
            "640 was enough), and never below 8 %.",
            "`n_faces` is the number of faces the model could find: 1 does not mean that one person is in view.",
            "With a limit, the backend's `num_faces`, the model follows the faces it has and looks for no other while "
            "it has that many; a frame in which it loses them can have none measured. With 1 it also smooths the "
            "measures over time, which assumes one person in the tile. The result's record counts the frames of a "
            "tile with more faces than the limit (`frames_over_num_faces`).",
            _TWO_PEOPLE,
            _CAMERAS,
            "The head's angles are against the line from the face to the camera, fitted for a camera that spans "
            "`long_side_fov_deg` (67 unless set) along the tile's longer side. On 432 faces of FairFace turned to "
            "places up to 35 degrees off the middle, with each view's own value, they changed by 2.2 degrees in the "
            "median and 7.3 at the 90th percentile (with 67 for views of 79 to 121 degrees: 3.4 and 8.1; MediaPipe's "
            "own angles: 10.8 and 18.0).",
            "On rendered heads, whole views of 1280 x 720, yaw was off by 1.9 and 5.9 degrees, and pitch by 3.7 and "
            "8.5 after a fixed offset is removed: pitch reads low by 6 to 7 degrees on them. No pictures of real "
            "children with known angles were available.",
            "A wrong field of view, for a face 20 degrees to the side: a camera of 49 degrees taken as 67 is 2.1 "
            "degrees off in yaw and gives 73 % of the distance; one of 95 is 1.4 degrees off and gives 159 %. The "
            "distance also assumes a face of standard size.",
            "To find your camera's value, from the focal length f in 35 mm terms of its specification, for a phone's "
            "full-width video: `2 * atan(17.3 / f)`; from a 16:9 webcam's diagonal d: `2 * atan(0.872 * tan(d / 2))`.",
            "`eye_horizontal` and `eye_vertical` are along and across the line between the eye's corners, so a tilted "
            "head reads as an upright one. Far off the middle of the picture the eye is seen at an angle: on a made "
            "eye they shift the gaze by up to 1.9 degrees 20 degrees off and 6 at 35.",
            "Do not give boxes of faces as tiles: each would be taken for a camera's whole picture.",
            "The smallest size was found on one photograph of one adult; dark scenes and side views were not tested.",
            "No build for Linux on ARM or for Macs with an Intel processor.",
        ),
        backends={"mediapipe": "The only backend: Google's Face Landmarker, on the CPU."},
        example=CODE_EXAMPLES["video.face_landmarks"],
    ),
    "video.gaze": About(
        questions=("events-in-video",),
        inputs={
            "faces": "The faces of `video.face_landmarks`, with head pose and iris offset.",
        },
        outputs={
            "gaze": Output(
                measures="An estimate of where each face looks against the line from the face to the camera, and the "
                "angle between the gaze and the camera (`gaze_off_camera`).",
                units=f"{_NS} on the video's clock; degrees up, to the person's right and off the camera; the face's "
                "box in pixels of the upright video, as `video.face_landmarks` gives it.",
                resolution="The rows of `video.face_landmarks`.",
            )
        },
        use="Measuring how far from the camera each face looks, wherever in the picture it is.",
        limits=(
            "On 1,797 pictures of 15 adults at their laptops (MPIIFaceGaze; faces 285 pixels wide of 1280 in the "
            "median), whose gaze was known, off by 6.8 degrees in the median and 13.2 at the 90th percentile; "
            "answering that everyone looks at the camera was off by 14.9 and 23.1. The same pictures tilted by 20 and "
            "45 degrees: 6.8 and 13.4, and 6.9 and 13.4.",
            "On rendered heads of 3 to 75 years, turned up to 45 degrees, whole views of 1280 x 720 (faces found: 159 "
            "pixels wide in the median), each with its camera's field of view, off by 12.6 and 24.5, against 28.0 and "
            "49.4 for always at the camera on the same faces; with the default 67 for their cameras of 79 to 121 "
            "degrees, 13.1 and 25.0. Only 13 % of the views had a face found. No real children with known gazes were "
            "available.",
            "Gaze is read low on the rendered heads, by about 9 degrees, and not on the adults' pictures (0.8 "
            "degrees high). Head pitch reads low by 6 to 7 degrees on the rendered heads. Both matter for a limit "
            "such as `gaze_off_camera < 10`.",
            "Gaze up and down is weak: it changed by about a quarter of the true change on the adults' pictures, gaze "
            "to the sides by about 0.6.",
            "A head turned more than `max_head_turn_deg` (45 unless set) from the camera has no gaze (NaN), counted as "
            "`faces_beyond_range`; on the rendered heads that was 3 % of the faces found. A row with a finite `face_x` "
            "and a NaN gaze is such a face: a share of time taken over the other rows leaves out turned heads.",
            "The two eyes are read as one: eyes that point apart average toward the middle.",
            "With closed eyes the model still places the irises, so a number appears. Leave out rows with closed "
            "eyes, by the columns `eyeBlinkLeft` and `eyeBlinkRight`.",
            "Not calibrated to a person or a camera: the constants are of adults' anatomy. The eye grows until about "
            "25, so expect a bias in children; it was not measured.",
            "Far faces are not found, so any share of time is one of near faces only.",
            "The field of view is `video.face_landmarks`' `long_side_fov_deg` (67 unless set). For a face 20 degrees "
            "to the side, a camera of 49 degrees taken as 67 moves the gaze by 1.4 degrees, one of 95 by 0.9. A "
            "cropped picture or a tile of a call spans less than its camera and needs its own value: a square crop of "
            "a 70-degree camera spans 43, and taken as 67 moves the gaze by 2.2 degrees. Find yours from the focal "
            "length f in 35 mm terms, for a phone's full-width video: `2 * atan(17.3 / f)`.",
            "Faces far off the middle are seen at an angle: on a made eye the gaze shifts by up to 1.9 degrees 20 "
            "degrees off and 6 at 35.",
            "How near counts as a look is a pipeline's rule: state the limit in degrees, such as `gaze_off_camera < "
            "10`, or measure from the person's own median over known looks, as in the example.",
            _CAMERAS,
            "A tile can show several faces: keep one person's rows by the face's box. It runs no model.",
            "With a camera above the screen, looking at the screen reads as looking down.",
        ),
        backends={"numpy": "The only backend: geometry, no model."},
        example=CODE_EXAMPLES["video.gaze"],
    ),
    "video.body_pose": About(
        questions=("events-in-video",),
        inputs={
            "video": "The video that shows the people.",
            "boxes": "Who to measure and when: a row for each person in each frame, with columns for the `x`, `y`, "
            "`width`, and `height` of a box around the whole body, in pixels. They come from a tool that finds people, "
            "from `video.track` over its rows, or from your own marks. The task finds nobody itself.",
        },
        outputs={
            "poses": Output(
                measures="The rows given, with the place of each named point of the body and the model's score for it.",
                units=f"{_NS} on the video's clock; places in pixels of the upright frame; scores without a unit; the "
                "`_world_` columns of `mediapipe` in meters from the middle of the hips.",
                resolution="The rows given, in their order, each measured in the first frame that starts in it.",
                columns={
                    "mediapipe": "senselab.video.tasks.body_pose.mediapipe:COLUMNS",
                    "movenet": "senselab.video.tasks.body_pose.movenet:COLUMNS",
                    "rtmw": "senselab.video.tasks.body_pose.rtmw:COLUMNS",
                },
            )
        },
        use="Following how a person moves, sits, or holds the arms, as series over time.",
        limits=(
            "`movenet` and `mediapipe` need the head up in the picture. Where the body lies across it or is upside "
            "down, or the video is turned without saying so, their points are wrong. For 500 upright people of COCO "
            "the likeness to the labels, OKS, fell from 0.81 to 0.46, 0.28, and 0.45 with `movenet` when the picture "
            "was turned by 90, 180, and 270 degrees, and from 0.70 to 0.16, 0.11, and 0.19 with `mediapipe`. The "
            "middle score of `movenet` fell too, from 0.53 to 0.26, 0.13, and 0.25; that of `mediapipe` stayed at 0.96 "
            "or more. Lying is no trouble in itself: drawn infants on their backs with the head up gave 0.94 with "
            "both. Use `rtmw` for the others: it fell least, from 0.92 to 0.90, 0.77, and 0.90.",
            "The default, `movenet`, is the one most people can use: its license is not refused, it needs no sign-up, "
            "and it runs on an ordinary computer. It is not the most accurate: `rtmw` came much closer to the labels.",
            "Google's model card of `movenet` names pictures from YouTube among those it was trained on, and states no "
            "terms for them.",
            "Every box gets a pose, also a box with nobody in it. Boxes that a finder got wrong give wrong poses.",
            "Several people: where they overlap, a point can be on the other person. The model card of `movenet` says "
            "that it is not for pictures of several people. With the boxes of labeled public pictures (COCO val2017), "
            "the pose was more like another labeled person's for 16 % of the people whose boxes overlap by more than a "
            "fifth with `movenet`, for 14 % with `mediapipe`, and for 4.5 % with `rtmw`.",
            "Hidden limbs get a place too, and it is a guess. The points that people had marked as hidden were off by "
            "10 % of the box in the middle case with `movenet`, against 2 % for those in view; with `mediapipe` by "
            "18 % against 3 %, and with `rtmw` by 4 % against 1.3 %. The scores tell them apart only in part: "
            "`movenet` gave the hidden ones 0.24 and the others 0.52, `mediapipe` 0.98 and 1.00.",
            "Small people are measured less well. On COCO's scale from 0 to 1, `movenet` reached 0.69 for everybody "
            "and 0.59 for people under 100 pixels high, `mediapipe` 0.52 and 0.38, and `rtmw` 0.87 and 0.83.",
            "Hardly tested on young children: 12 babies and toddlers and 79 older children of COCO were measured about "
            "as well as adults of like size. Not tested on people with a movement disorder, in a wheelchair, or with a "
            "prosthesis.",
            "The scores of no backend are fitted to how often a point is right, and each has a scale of its own.",
            "The meters of `mediapipe` are the model's guess from one picture, not a measurement, and were not tested.",
            "Each frame is measured on its own, so points shake from frame to frame. Smooth the series before you take "
            "a speed from them.",
        ),
        backends={
            "movenet": "The default, and the fastest: 17 points of the body in 2D, without feet, hands, or face, by "
            "Google's MoveNet Thunder, Google's own file with 16-bit weights, fetched from Kaggle without sign-up.",
            "mediapipe": "33 points of the body, by the network of Google's Pose Landmarker. Choose it for the heels, "
            "the tips of the feet, and a guess of the depth. Its scores stay high where it is wrong.",
            "rtmw": "133 points of body, feet, face, and hands, and the closest to the labels. Choose it for hands, "
            "face, or toes, and for people who overlap or are not upright. It is about ten times slower than "
            "`movenet`. Refused until you allow it: labels it was trained on are for research and non-commercial use "
            "only.",
        },
        example=CODE_EXAMPLES["video.body_pose"],
    ),
    "video.track": About(
        questions=("events-in-video",),
        inputs={
            "boxes": "The boxes to follow, from any tool that finds faces, people, or objects: a row for each box in "
            "each frame, labeled by its tile, with columns for its `x`, `y`, `width`, and `height`, such as `faces` of "
            "`video.face_boxes`.",
        },
        outputs={
            "boxes": Output(
                measures="The rows given, with the number of each box's track in the column `track`.",
                units=f"{_NS} on the video's clock; `track` without a unit; the other columns as they were given.",
                resolution="The rows given, in their order. A row without a box has no track (NaN). The numbers start "
                "again in each recording.",
            ),
            "tracks": Output(
                measures="Each track: the number of its boxes, the longest time without one, and whether it ended "
                "because two people could be exchanged (`ended_unclear`).",
                units=f"{_NS} on the video's clock; `longest_gap` in s; the rest without a unit.",
                resolution="One row per track, from its first box to the end of its last.",
            ),
        },
        use="Following each person in view, or each object, from frame to frame, to measure one of them alone.",
        limits=(
            "A person normally has several tracks: one ends when the person is not found for `lost_s`, and when two "
            "people could be exchanged. Join them by other means, such as `video.face_embeddings`.",
            "`margin` trades swaps against breaks. A lower value gives longer tracks, and in a crowd more of them go "
            "over to someone else, which nothing shows. A higher one ends more tracks where people come close.",
            "Children and adults who play, 95,747 labeled heads, about 10 a second: a track went over to someone else "
            "0 times and people got 45 new tracks with a `margin` of 0.5, 0 and 35 with 0.1 and with 0, and 1 "
            "and 70 with SORT, a known tracker.",
            "Pedestrians, 23,653 boxes of a detector, counted the same way: 225 and 1,797 with 0.5, 323 and 927 with "
            "0.1, 354 and 867 with 0, 463 and 618 with SORT. Dancers who overlap, 112,654 labeled bodies: 64 and "
            "14,178, 223 and 2,330, 376 and 1,705, and 706 and 496. SORT left 1 to 4 % of the boxes without a track.",
            "It is made for a few people, as in videos of a home, a playroom, or a talk. In crowds SORT did better.",
            "0.1 was chosen on the videos above. On 98 others with many people (PersonPath22, 292,588 boxes, 5 frames "
            "a second), read once after, a track went over 4,395 times and people got 16,307 new tracks; with 0.5 it "
            "was 1,720 and 41,900, and with SORT, which left 6 % of the boxes without a track, 3,525 and 7,492.",
            "A camera that turns fast ends many tracks. With a turn of 40 degrees a second, in 40 made clips of people "
            "in a row, at 10 boxes a second, people got 5,729 new tracks in 19,280 boxes, and a track went over to "
            "someone else 93 times. At 6 boxes a second and 60 degrees it was 431 times in 11,057 boxes.",
            "When the camera turns fast while people enter or leave, or with one or two people in view, tracks go over "
            "to someone else often, and the boxes do not show it. Look at the video before you use a track there.",
            "Set the finder's `fps` to 10 or more: at its packaged 2 frames a second a track went over about four "
            "times as often as at 6, and half of the tracks were a single box. The log and the result's record say how "
            "many tiles had fewer than 6 boxes a second.",
            "A cut, or another camera in the same tile, is not noticed, and can join two people in one track.",
            "Where the finder gives two boxes for one face, the track goes on with the better one, or ends where "
            "they fit about alike.",
            "Many people in one tile take long: an hour at 10 frames a second about 20 seconds with 5 people, and "
            "about 20 minutes with 30.",
        ),
        backends={"numpy": "The only backend: the places of the boxes, no model."},
        example=CODE_EXAMPLES["video.track"],
    ),
    "video.match_boxes": About(
        questions=("events-in-video",),
        inputs={
            "rows": "The measures, a row for each face or person in a frame, with its box, such as `gaze` of "
            "`video.gaze` or `affect` of `video.facial_affect`.",
            "boxes": "The followed boxes, `boxes` of `video.track`, of the same video and the same tiles.",
        },
        outputs={
            "rows": Output(
                measures="The rows given, with the track of the box that each belongs to (`track`), how much the two "
                "boxes overlap (`track_overlap`), and how much the next best ones do (`track_next_overlap`).",
                units=f"{_NS} on the video's clock; the three without a unit; the other columns as they were given.",
                resolution="The rows given, in their order. A row that fits no box, or two alike, has no track (NaN).",
            )
        },
        use="Giving each measure of a face the number of the person, when the tool that measured and the tool that "
        "found the boxes to follow are not the same.",
        limits=(
            "Only places are compared. A face on the wrong track stays there: check the tracks first, and read the "
            "limits of `video.track`.",
            "Two people whose boxes overlap, such as a child on a lap, are often both left without a track, so follow "
            "faces where you can. On made clips of moving people, at 10 frames a second, 99 of 100 faces or more got "
            "their person's track, but of whole bodies 87 of 100 in a room and 67 in a crowd.",
            "If the person's own box was missed, the row can take a neighbor's track: up to 1 of 1,000 such faces and "
            "19 of 1,000 such bodies did on those clips. Recorded video was not tried.",
            'To find faces in boxes of whole bodies, set `overlap="smaller"`: the default finds nothing there. Do not '
            "set it for two boxes of faces, where a small face can get the track of a larger one around it.",
            "Read both at 10 frames a second or more. A row takes the track of the nearest frame, up to 0.1 s away, "
            "and in that time somebody who moves can be where another person was.",
            "The result's record counts the rows without a track, by reason. Look at it: a measure of a person is "
            "over the rows that have the track alone.",
        ),
        backends={"numpy": "The only backend: the places of the boxes, no model."},
        example=CODE_EXAMPLES["video.match_boxes"],
    ),
    "video.face_embeddings": About(
        questions=("events-in-video",),
        inputs={
            "video": _FACES_IN,
            "tiles": _TILES_IN,
        },
        outputs={
            "faces": Output(
                measures="Each face found in each tile: its box, the detector's score, and the places of the eyes, the "
                "nose and the corners of the mouth, with the number of faces found (`n_faces`).",
                units=f"{_NS} on the video's clock; boxes and points in pixels of the upright frame; scores without a "
                "unit; `face_height_read` in pixels of the picture the face was found in.",
                resolution="One row per face, tile and analyzed frame: 2 frames a second unless you set `fps`, or "
                "every frame of a slower video. A tile without a face is one row.",
                columns={"sface": "senselab.video.tasks.face_embeddings.sface:COLUMNS"},
            ),
            "embeddings": Output(
                measures="A vector for each row of `faces`, in the same order, made to tell people apart: those of one "
                "person's face should be more alike than those of two. On photographs of ten adults they were, with "
                "some overlap.",
                units="128 numbers of length 1, without a unit; compare two by their cosine.",
                resolution="The rows of `faces`. A row without a face (`no-face`), with one too small to be read "
                "(`too-small`), or for which the model gave no usable numbers (`invalid-vector`) has none.",
            ),
        },
        use="Seeing which faces of a recording, or of several, are the same person's, such as how long each person is "
        "in view. The task compares nobody itself: `signal.group_embeddings` does.",
        limits=(
            "The vectors identify people, also ones who did not agree to it. Keep and share them as you do the video.",
            "Nothing was measured on children, whose faces change quickly, or on relatives, who look alike: they can "
            "end in one group, and nothing says so.",
            "People were compared on 30 photographs of ten adults only, mostly posed and well lit. The median cosine "
            "was 0.66 for the 31 pairs of pictures of one person and 0.11 for the 404 pairs of different people. The "
            "two overlap: 0.23 to 0.86 for one person, -0.16 to 0.36 for different people. In the two lowest "
            "pairs of one person, 0.23 and 0.24, one box was a helmet, the largest box of its picture. This does not "
            "say how often two people are taken for one, or one for two, and gives no value to use as a limit or as a "
            "`band`.",
            "The ten people were chosen to differ, and to include pairs alike by sex, age and appearance, but so few "
            "show no difference between groups. The pictures were photographs, not frames of a moving, compressed "
            "video, and of people in public life, whom the model may have seen in its training.",
            "Every face found is embedded, whatever its size and turn. Vectors of small, cut, turned or blurred faces "
            "can look like another person's. One portrait against itself at 160 pixels high had a cosine of 0.94 at 80 "
            "pixels, 0.78 at 40 and 0.62 at 30, and of 0.57 to 0.65 with half of the face cut off: an example, not a "
            "limit to use. `face_height_read` has the height the model saw; a box within about 1 % of the "
            "tile's edge may be that of a cut face.",
            "Small faces are missed: of one portrait, faces were found from 30 pixels high in a picture 960 wide, from "
            "22 in an upright one, none at 10 or 20. Close faces, higher than 480 pixels, are found in a smaller copy "
            "of the tile. The numbers rest on one person, from the front, enlarged for all faces above 115 pixels.",
            _FACES_TOGETHER,
            "A face on a poster, a screen or a photograph in the room is a face.",
            "A box need not be a face: in 2 of the 30 photographs one was not, and in 1 of them it was the largest. "
            "Look at `face_score`.",
            "The cards of both models point to training data with non-commercial terms, so both are refused until you "
            "allow them. The authors of SFace name CASIA-WebFace, VGGFace2 and MS1MV2, sets of photographs collected "
            "from the web; which of them trained this file is not stated.",
        ),
        backends={"sface": "The only backend: OpenCV's YuNet and SFace, on the CPU."},
        example=CODE_EXAMPLES["video.face_embeddings"],
    ),
    "video.facial_affect": About(
        questions=("emotion-and-affect",),
        inputs={
            "video": _FACES_IN,
            "tiles": _TILES_OR_FRAME,
        },
        outputs={
            "affect": Output(
                measures="Seven emotions, valence, arousal, 20 facial action units, head pose and gaze of each "
                "face in each tile, with the number of faces found (`n_faces`).",
                units=f"{_NS} on the video's clock; probabilities that sum to 1, valence and arousal from -1 to 1, "
                "action units from 0 to 1, degrees, boxes in pixels of the upright frame.",
                resolution="One row per face, tile and analyzed frame: 2 frames a second unless you set `fps`, or "
                "every frame of a slower video.",
                columns={"pyfeat": "senselab.video.tasks.facial_affect.pyfeat:COLUMNS"},
            )
        },
        use="Scoring the facial expression of each face over a call.",
        limits=(
            "Scores what a face shows, as raters labeled other faces; it does not measure what a person feels.",
            "Small faces are missed: one photograph, at five places in a tile of 480 pixels, was always found when "
            "the face was 17 pixels wide (3.5 % of the tile's width), and never at 13.",
            "`n_faces` is the number of faces the model could find: 1 does not mean that one person is in view.",
            _TWO_PEOPLE,
            _CAMERAS,
            "By the model's card, AU20 does not work (F1 0.057), and AU06 and AU15 are weak.",
            "`gaze_pitch` (up) and `gaze_yaw` (to the person's right) are the model's own estimate from the face crop, "
            "and not those of `video.gaze`. On 1,792 pictures of 15 adults at their laptops, whose gaze was known, "
            "they were off by 22.9 degrees in the median. To suppose that everyone looks straight at the camera was "
            "off by 14.8, and `video.gaze` by 6.8. For most of these people they also turned the wrong way.",
            _UNTESTED,
            "The default model is licensed for noncommercial research only.",
            "On another device an action unit can differ by a few hundredths in rare frames.",
            "The license of the face detector, RetinaFace, is unclear. A plan lists it.",
        ),
        backends={"pyfeat": "The only backend: py-feat's model, on a GPU of at least 2.2 GB, else on the CPU."},
        example=CODE_EXAMPLES["video.facial_affect"],
    ),
}
"""What each of these tasks tells you, by task name."""

PIPELINES: dict[str, PipelineAbout] = {
    "speech_pii": PipelineAbout(
        questions=("private-information", "what-was-said"),
        need="Share video or audio recordings of speech with the words that identify a person removed. **It does not "
        "remove every name.** A word that the recognizer does not write is not searched. In three meetings of four "
        "people that was 21 % of the words spoken. The pipeline also silences speech with no written word near it and "
        "speech of several people at once, whatever is said there, and even so 60 % of the unwritten words stayed "
        "audible. The identifier, Gemma 4 31B "
        "(`google/gemma-4-31B-it-qat-w4a16-ct`) with its packaged instruction, is asked for what the HIPAA Safe Harbor "
        "rule lists: names of people, places smaller than a state, dates, ages over 89, contact details, ID numbers, "
        "employers, schools, and institutions, rare conditions, and other things that single a person out. It can miss "
        "a person. Countries and states are left in on purpose; other companies and characters of fiction are not "
        "asked for.",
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
            "gaps": Output(
                measures="Where someone speaks and no word was written (`UNRECOGNIZED_SPEECH`), whether masked or not. "
                "Absent (`not-requested`) with `mask_unwritten: none`: such speech was then not looked for.",
                units="`start_ns`/`end_ns`, integer nanoseconds; `duration_s` in s.",
                resolution="The diarizer's grid.",
            ),
            "overlaps": Output(
                measures="Where several people speak at once (`OVERLAPPED_SPEECH`), whether masked or not. Absent as "
                "`gaps` is.",
                units="`start_ns`/`end_ns`, integer nanoseconds; `duration_s` in s.",
                resolution="The diarizer's grid.",
            ),
        },
        steps="Takes the soundtrack of each video, transcribes it, places every word in time, finds the words "
        "that identify a person, and silences them. Finds who speaks when, and silences speech that was not written. "
        "Needs a GPU for the identifier model.",
        limits=(
            "When the recognizer hears nothing, nothing is searched. All speech that the diarizer finds is then in "
            "`gaps`, and is silenced unless `mask_unwritten` leaves it. When the diarizer finds none either, the sound "
            "comes back as it was. The run warns of each recording in which nothing was silenced, and has an "
            "`unplaced` event of the alignment step: `no word to place`.",
            "Empty `gaps` and `overlaps` do not say that nothing is left: they hold what the diarizer heard, and it "
            "misses speech too.",
            "The diarizer is `nvidia/diar_streaming_sortformer_4spk-v2`: anyone can download it, and commercial use "
            "is allowed. It was chosen for that, not as the best. It tells at most four people apart; what it does "
            "with more was not measured here. `diarize_model` names another, as "
            "`pyannote/speaker-diarization-community-1`, which needs a sign-up: accept its terms on the Hugging Face "
            "Hub and give your token as `HF_TOKEN`, or the run stops before any work.",
            "The two diarizers in four recordings of two meetings (78 minutes, four people): Sortformer silenced 41 % "
            "of the unwritten words and pyannote 40 %; in one meeting 63 and 57 %, in the other 24 and 27 %. With the "
            "names, 11.6 and 10.2 % of the written words were silenced. Two meetings do not say which is better, and "
            "Sortformer was trained on meetings of the same collection. Neither was measured here on children, "
            "disordered voices, or recordings at home.",
            "An `align_model` that writes the words it hears in place of the recognizer's, such as "
            "`pasketti-phonetic`, is refused before the run: names would not be found in them.",
            "A recording with words whose language could not be told is refused. The language is a setting of the "
            "whole run, `pipelines.speech_pii.language` in the run config: run the refused recordings alone, with that "
            "set. About one in four single short sentences of children was refused when this was measured; set it from "
            "the start when all recordings are in one language you know.",
            "A recording whose transcript was cut off at the model's limit is refused, as words in the missing part "
            "would not be masked. No setting accepts it: shorten the audio.",
            "The mask is wide on purpose, as the time of a word can be wrong. It runs from the end of the word before "
            "to the start of the word after, whoever speaks (`expand_to_neighbors`), and 0.3 s further on both sides "
            "(`pad_s`).",
            "The wide mask costs other words. In meetings at a table microphone, with 2 % of the words masked, it "
            "silenced 19 % of the others, against 15 % without `expand_to_neighbors`. With segments of 30 s and not "
            "10 s it was 32 and 29 %.",
            "A word that the aligner gives no time silences its whole segment. That was 2 % of the words of read "
            "English and 34 % in those meetings, most often short words and where people talk at once. A long segment "
            "with one such name is silent as a whole: of a public video of 182 s, 83 s were silenced for 8 finds, "
            "some of them no names, 55 of the 83 for one segment of 57 s.",
            "Some of a masked word can stay audible. In those meetings 2.4 % of the masked words did so in part, and "
            "0.7 % were wholly outside the mask; with segments of 30 s 3.8 and 1.5 %. Of 9,467 words of read English "
            "none did. These numbers are for right transcripts with right segments.",
            "A word that the recognizer does not write is not searched. In three whole meetings, each recorded in two "
            "ways, 14,236 words were spoken. For 2,959 (21 %) the default recognizer wrote nothing: 1,512 of them were "
            "spoken while someone else spoke, and 1,022 were neither that nor a sound such as `mm` or `yeah`. For 865 "
            "(6 %) it wrote another word, which can still be marked, such as `Fransana` for Francina.",
            "`mask_unwritten` silences speech that was not written: `gaps` is speech with no word within 0.3 s "
            "(`unwritten_margin_s`), `overlaps` is speech of several people at once, and `both` is the default. "
            "Silenced for at least half of their length were 14 % of the unwritten words by `gaps`, 28 % by "
            "`overlaps`, and 40 % by both. Most of the others lie under a word that was written. It costs 765 s of "
            "6,788, about 15 % of all speech, and 9 % of the written words. The diarizer found half of the time in "
            "which people spoke at once. These numbers are with pyannote as the diarizer, and the margin was chosen "
            "on these meetings.",
            "With `mask_unwritten: none` no diarizer runs or is needed, and nobody looks for speech that was not "
            "written: `gaps` and `overlaps` say so (`not-requested`), and are not empty lists.",
            "Of the 8,880 words of those meetings that were compared, all of them written as they were said, 117 "
            "(1.3 %) would stay audible at least in part if they were masked, and 68 (0.8 %) wholly: the aligner put "
            "27 at another place in the segment, 7 were spoken outside it, and for 34 the same word was said by "
            "someone at the masked place, so the count may be wrong for them.",
            "In those meetings people in the room were named 12 times. In both recordings of each, 10 were silent, and "
            "2 were audible in part in one of the two. Two countries and a company were named once each and stayed "
            "audible, as did characters (Garfield three times, a T-Rex once) in 7 of their 8 places. No person "
            "outside the room was named, so how often such a name is missed was not measured. A person should listen "
            "to the result before it is shared.",
            "No setting of the pipeline marks more kinds: `family` only names a speech task whose own words are left "
            "in. To mark all places and companies, call `text.pii_spans` with a `profile` of your own on the "
            "`transcript`, and `audio.redact` with its spans. That was not measured.",
            "A small part of what the recognizer left out is masked all the same: where more than 5 s as loud as "
            "speech are in no segment, they are masked whole, labeled `UNRECOGNIZED_SPEECH`. A name in a segment too "
            "short for its text, or out of order with a neighbor, is masked from the segment before to the one after. "
            "`mask_doubtful_times` turns both off. In those meetings they silenced 58 s more of 6,788, 12 of them "
            "speech. A segment with a wrong time that is long enough for its text is not found.",
            "[A run config](#settings) changes the mask: `expand_to_neighbors: False` masks a word "
            "only at its own times, widened by `pad_s`, which left 10 % of the masked words in those meetings audible "
            "in part. `pad_s`, `fill` (`silence` or `bleep`, with `bleep_hz`) and `align_model` are set there too. "
            "The lineage of the `audio` holds what was used.",
        ),
    ),
    "localize_events": PipelineAbout(
        questions=("events-in-video",),
        need=f"{_STATUS}list the events of a label set written for the study that a model finds in a whole video.",
        steps="Standardizes the video, takes its soundtrack, cuts the video into overlapping windows, asks the "
        "video-language model for the events in each window, and joins the answers on the video's timeline.",
        limits=(
            "The answers come from a language model: check them against human annotation before use.",
            _missed(starts="43", chance="17 to 19", made_up="7 of 66", first="26", later="17")
            + " These are the pipeline's results, which join answers up to `gap_s` apart; `video.localize_events` has "
            "the model's own.",
            "The pipeline keeps the source size: its `Standardize` step gets no `resolution`, and its config cannot "
            "set one. " + _REDUCE,
            _DRIFT,
        ),
        outputs={
            "segments": Output(
                measures=f"{_STATUS}the labeled events the model finds over the whole video. Many events are missed "
                "and times are rough.",
                units="`start_ns`/`end_ns`, integer nanoseconds on the video's clock.",
                resolution="As `video.localize_events`.",
            ),
            "points": Output(
                measures=f"{_STATUS}the model's instants of the labels declared as points; instants of one label at "
                "most `gap_s` apart become one, at the first.",
                units="`time_ns`, integer nanoseconds on the video's clock.",
                resolution="As `video.localize_events`.",
            ),
            "failed": Output(
                measures="The windows without a result, each labeled with why, such as a clip too long for the model; "
                "empty when every window has one. A window whose answer could not be read is not in it: its events "
                "are missing. The run warns with the number of such windows, and `unread_windows(results)` of "
                "`senselab.pipelines.localize_events` names each. The answer is stored, so the same window "
                "gets it again: look at it yourself, or run with another `length_s` or `hop_s`, which cuts others. "
                + _ACROSS,
                units="`start_ns`/`end_ns`, integer nanoseconds on the video's clock.",
                resolution="The windows as cut.",
            ),
        },
    ),
    "sweep_events": PipelineAbout(
        questions=("events-in-video",),
        need=f"{_STATUS}look for the events you can see with a larger model than `localize_events` uses. "
        f"{_GLIMMER_GAIN}",
        steps="Cuts the video into windows of 14 s, asks Muse Glimmer 1.5 for the events in each, from 4 pictures a "
        "second and without the sound, and joins the answers on the video's timeline.",
        limits=(
            "The answers come from a language model: check them against human annotation before use.",
            _GLIMMER,
            _GLIMMER_UNTESTED,
            _GLIMMER_COST,
            _GLIMMER_RUNS,
            _GLIMMER_NEEDS,
            _GLIMMER_POLICY,
            "An event that crosses the edge of two windows can come back as two.",
            "Use `localize_events` for events that are heard, or for a first look at many recordings.",
        ),
        outputs={
            "segments": Output(
                measures=f"{_STATUS}the labeled events the model finds over the whole video; answers of one label up "
                "to `gap_s` apart are joined. A window in `failed` adds none.",
                units="`start_ns`/`end_ns`, integer nanoseconds on the video's clock.",
                resolution="As `video.localize_events`.",
            ),
            "points": Output(
                measures=f"{_STATUS}the model's instants of the labels declared as points.",
                units="`time_ns`, integer nanoseconds on the video's clock.",
                resolution="As `video.localize_events`.",
            ),
            "unjoined": Output(
                measures="The model's segments of every window, before joining.",
                units="As `segments`.",
                resolution="As `segments`.",
            ),
            "failed": Output(
                measures="The windows without a valid answer, each labeled with the cause. Nothing is known about "
                "events in them. " + _ACROSS,
                units="`start_ns`/`end_ns`, integer nanoseconds on the video's clock.",
                resolution="One window.",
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
        steps="Averages the channels of each recording and resamples it to the rate the diarization takes, whatever "
        "form it has. Then it diarizes it and merges every speaker's turns into one track of voice.",
        limits=("Refuses a recording whose channels cancel each other, as their average is silence.",),
    ),
}
"""What each packaged pipeline is for, by module name."""
