"""What the `audio.*` tasks tell you about a recording."""

from senselab._api.information.types import CODE_EXAMPLES, About, Output

_EMBEDDING = Output(
    measures="A vector that places the recording in the model's space: recordings that sound alike are close.",
    units="None; compare vectors by cosine similarity, never by their raw values.",
    resolution="One vector per input recording or clip.",
)
_ONE_EMBEDDING = (
    "Pooled speaker embeddings are compared across sessions to follow a person's voice over time, and to check that "
    "recordings filed under one participant come from one speaker. A voice changes with age, a child's most, and close "
    "relatives can sound alike: over years, or within a family, check by listening."
)


def _vector(measures: str) -> Output:
    return Output(measures=measures, units=_EMBEDDING.units, resolution=_EMBEDDING.resolution)


_IDENTIFYING = (
    "A vector made from a speaker model's embeddings can identify the person, so treat it as identifying data."
)


ABOUT: dict[str, About] = {
    "audio.speech_to_text": About(
        questions=("what-was-said", "speech-rate-and-pauses"),
        inputs={
            "audio": "The speech to transcribe, one channel.",
        },
        outputs={
            "transcript": Output(
                measures="What was said: the text, divided into segments and, by default, words, each with its start "
                "and end time. `transformers` and `crisperwhisper` add a confidence to the words, the probability "
                "that the model gave the text. It is missing where a word cannot be matched to it; with "
                "`transformers` the result counts those. With `transformers`, a transcript of one segment also "
                "carries `no_speech_prob` and `token_entropy` on that segment. `no_speech_prob` is the model's "
                "probability that the segment holds no speech: the share of the no-speech token right after the "
                "start token, before the first word, the least over the pieces of a longer recording. "
                "`openai/whisper-large-v3-turbo` gave 0 for silence and for noise too, so with it the number says "
                "nothing; `openai/whisper-tiny` gave 0.94 for silence, 0.68 for noise, and 0.06 for speech. "
                "`token_entropy` is the mean, over the text tokens, without time or other control tokens, "
                "of all pieces, of each token's entropy in nats. Neither is given per "
                "word, nor on any segment of a transcript with several, nor by other backends: it is missing, "
                "not guessed. Empty text has no segment, so no `no_speech_prob`.",
                units="Text; each segment and word has a span, `start_ns`/`end_ns`, integer nanoseconds from the "
                "start of the recording.",
                resolution="Word times on the model's timestamp grid (20 ms for Whisper models); the grid is "
                "recorded on the output.",
            )
        },
        use="Transcripts feed language measures (word counts, vocabulary, content), word-level timing for speaking "
        "and pause measures, and the private-information pipeline.",
        limits=(
            "`qwen-asr` keeps what it writes, repeats that the model made up too. Its backend param "
            "`cut_repeats=True` cuts 20 or more copies on end to one, which also shortens real repeats, as in "
            "stuttering and syllable tasks. `crisperwhisper` cuts only where its text would otherwise run into "
            "`max_new_tokens`, from 40 copies on (`copies_to_cut`); a text that ends by itself keeps all of them. Its"
            " `cut_repeats=False` turns the cut off: a recording on which it writes one syllable on and on until the "
            "limit is then refused, unless `accept_cut_off=True`. `crisperwhisper` also decodes slow speech a second "
            "time, unless `decode_again=False`. The run counts the repeats removed and the windows decoded again, and"
            " says where, in the provenance (`senselab:validation`). A model can also leave out repeats by itself, "
            "which nothing counts. Children and people who stutter were not tested.",
            "Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and `signal.resample`.",
            "Accuracy falls with noise, overlapping talkers, distant microphones and accents or ages unlike the "
            "model's training data; check a sample by hand before relying on it.",
            "Most models tidy speech: they drop fillers, repetitions and false starts. Use `crisperwhisper` when "
            "disfluencies matter.",
            "Disordered, child or very slow speech is transcribed less accurately.",
            "Whisper models can produce fluent text during silence or noise; check transcripts of quiet stretches.",
            "`transformers` hears 30 seconds at once. It cuts a longer recording into pieces that do not overlap, each "
            "at the quietest place of its last `cut_within_s` seconds (5 when not given). Where nobody pauses in "
            "them, a word can be cut in two and heard wrongly. Each piece has one language: where a recording "
            "changes from one language to another inside a piece, one of the two can be missing.",
            "With `transformers` the run warns when times cannot be right: a segment too short for its text or out "
            "of order with the one beside it, or more than 5 seconds as loud as speech in no segment. It names the "
            "recordings, and `senselab.doubtful.doubtful_times(results)` gives the places. The other backends do not "
            "check this.",
            "With `transformers` and `crisperwhisper` a recording fails when 30 seconds of it need more text than the "
            "model may write (`max_new_tokens`), as the rest would be missing. It happens in languages with many "
            "tokens a word, such as Hindi and Telugu, and when the model repeats a phrase. The backend param "
            "`accept_cut_off` returns the transcript as it is, and `results.reply_notes` counts the windows that were "
            "cut off.",
            "With `transformers` at `word` and `segment`, and with `crisperwhisper` at `word`, a start or end the "
            "model did not report is filled in by senselab. `results.reply_notes` counts how many starts and ends "
            "were filled in, as `filled_in_starts` and `filled_in_ends`; the times themselves do not change.",
            "With no `language` the model detects it and the transcript holds it; `und` means it could not be told, or "
            "more than one was heard. Give `language` for recordings of a few words, for children and for disordered "
            "speech, and when a recording is cut into short pieces: one piece heard in another language makes the "
            "joined transcript `und`. `canary-qwen` cannot detect: the run says it took English.",
            "Measured with Whisper on English sentences of 2 to 10 seconds read by children, native speakers of "
            "Mandarin: the language was left open in 219 of 832 and wrong in 21; with a child's sentences joined to 1 "
            "to 2 minutes it was left open in 1 of 104 and never wrong. Disordered speech and children who are native "
            "speakers of English were not tried, so give `language` when you know it.",
        ),
        backends={
            "transformers": "Whisper large-v3 turbo, the default: many languages, runs in your own Python.",
            "crisperwhisper": "Verbatim transcription that keeps fillers (um, uh) and repetitions, with word "
            "times; its model is not for commercial use.",
            "qwen-asr": "Qwen3-ASR, multilingual, with word times from the Qwen3 aligner; also serves a child-speech "
            "fine-tune for English.",
            "canary-qwen": "NVIDIA Canary-Qwen 2.5B: English only, inputs up to 40 s, text without word times.",
        },
    ),
    "audio.word_consensus": About(
        questions=("what-was-said", "evaluating-models"),
        inputs={
            "transcripts": "The transcripts of one recording by several recognizers.",
        },
        outputs={
            "transcript": Output(
                measures="One transcript of the recording, with every word that any recognizer read. Where they read "
                "different words at one place it has the one that most read, and of equally many that of the "
                "transcript you list first.",
                units="Text; each word has a span, `start_ns`/`end_ns`, the medians of the recognizers' starts and "
                "ends in integer nanoseconds, and none where no recognizer gave a time. Where the medians run against "
                "the order of the words, neighbors share one.",
                resolution="One segment. The grid of the times is the coarsest of the transcripts.",
            ),
            "agreement": Output(
                measures="Per word of `transcript`: the share of the recognizers that read it (`agreement`), how many "
                "read any word at that place (`read_by`) and how many of them timed it (`timed_by`), and how far "
                "their starts and ends lie apart, and how far the word was moved from their median to keep the words "
                "in order (`moved_s`). Then per word and recognizer what it read there: `text`, `span`, "
                "`confidence`, and whether it is the word of `transcript` (`agrees`).",
                units="`agreement` is a fraction, from 0 to 1, of the recognizers whose transcript was not absent, "
                "one that heard nothing included. `start_spread_s` and `end_spread_s` are in s, the latest less the "
                "earliest, NaN where fewer than two gave a time. `moved_s` is in s, 0 for a word that was not "
                "moved and NaN for one without a time. `span` is in integer nanoseconds.",
                resolution="One row per word, the same rows as the words of `transcript`, and one per word and "
                "recognizer: `word` is the row of the word and `recognizer` the place, from 0, of the transcript in "
                "your list.",
            ),
        },
        use="One transcript to work with where no single recognizer is good enough, and the words to check by hand: "
        "those that few recognizers read, or that they place at different times. Which agreement is enough and whose "
        "times to use are your choice, made from `agreement` as in the example, without running a recognizer again.",
        limits=(
            "Agreement is not accuracy: recognizers trained on similar data make the same mistakes.",
            "A word that one recognizer made up is in `transcript` too, with a low `agreement`; no word is left "
            "out for you, but one that is only a symbol, such as `&` or `♪`, leaves no reading.",
            "All transcripts must be of one recording, as made by `audio.speech_to_text` from the same file. "
            "Recognizers that tidy speech lower the agreement on fillers and repetitions that were said.",
            "Where people speak at once and the recognizers write one after the other, the times run against the order "
            "of the words. They are then put in order, which can move a word by many seconds though all agree on it: "
            "`moved_s` says how far. The recognizers' own times are in `span`.",
            "What a recognizer writes in brackets, such as `[laughter]` or `<unk>`, is a word like any other, since a "
            "name can stand there too.",
            "A number written `20` and `twenty`, or two spellings of a word, are different words.",
            "In scripts written without spaces each letter is a word, with the time of the recognizer's word it is "
            "part of. So are the parts of a compound such as `ice-cream`. A compound in one word, such as `cowshed`, "
            "does not agree with `cow shed`: one of these two words then stands alone, with a low `agreement`.",
            "An hour of speech from three recognizers, 10,000 words each, takes about 25 seconds; time grows with the "
            "square of the length. Cut longer recordings into parts first.",
        ),
        backends={"numpy": "The only backend: an alignment of the words, no model."},
        example=CODE_EXAMPLES["audio.word_consensus"],
    ),
    "audio.align": About(
        questions=("what-was-said", "speech-rate-and-pauses"),
        inputs={
            "audio": "The recording in which the words are spoken, one channel.",
            "transcript": "The words to place, on the clock of the audio. Times of its segments, when it has them, "
            "say where to look.",
        },
        outputs={
            "transcript": Output(
                measures="The same words, each placed where it is spoken in the audio.",
                units="Text; each word has a span, `start_ns`/`end_ns`, integer nanoseconds on the audio's clock.",
                resolution="The aligner's grid: 80 ms for `qwen-aligner`, one CTC frame (20 ms) for `mms`.",
            )
        },
        use="Word times precise enough for pause and speaking-rate measures, for cutting words out of a recording and "
        "for word-precise redaction.",
        limits=(
            "Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and `signal.resample`.",
            "The transcript must match what was said; words that were not spoken are placed anyway.",
            "Each segment is placed within its own span, so a wrong segment span gives wrong word times.",
            "With no `language` the transcript's is used, and English, which the run says, when it names none. A "
            "transcript with words whose language is `und` is refused until `language` is given, and one with words "
            "in a language the backend does not take always is.",
            "A transcript without words (no segment or, for `qwen-aligner` and `mms`, only segments without a word) "
            "gives an empty transcript, whatever its language, and a note that says so.",
            "`qwen-aligner` can give words times that are out of order. Those are changed to fit the words around them "
            "and can be wrong: in meetings at a table microphone 4 % of the words had such a time, and 15 % of these "
            "were wholly outside it by more than 0.3 seconds. A note of the run, `changed_times`, counts them and says "
            "where they are. Another 14 % of the words were left with no length and so have no time "
            "(0.2 % in read English).",
            "`qwen-aligner` gave no time to 34 % of the words of those meetings, and to 2 % of read English: those of "
            "no length, some words beside them, and those across the edge of their segment.",
            "`pasketti-phonetic` listens inside segments: with no segment at all it hears nothing, even when there is "
            "speech.",
            "Words of `mms` start late and end early. In read English the start is 60 ms late at the median and more "
            "than 180 ms in 1 % of words; the end is 40 ms early, and more than 210 ms in 1 %. Before a pause of half "
            "a second or more the end is 90 ms early at the median, more than 180 ms in 5 % and 220 ms in 1 %. Leave "
            "padding when you cut words out; for redaction, see the limits of `audio.redact`.",
            "In meetings, 18 % of the words of `mms` end more than 0.2 seconds from the reference with a headset and "
            "19 % with a table microphone; in version 5 it was 5 and 11 %. The reference partly explains this: it has "
            "no gap between words shorter than 0.4 seconds.",
            "Pauses from `mms` are 0.18 seconds too long at the median in read English, 1.0 to 1.3 times their length "
            "for pauses of half a second or more. Shorter gaps can thus count as pauses: at 0.2 seconds, the default "
            "of `pause_s` in `text.turns` and `silent_pause_s` in `text.disfluencies`, twice as many as there are. "
            "Raise these limits, or measure pauses from the sound.",
            "A word that is not in the sound gets a time all the same. A `confidence` near 0 marks words that may "
            "not have been said or are in the wrong place; no limit is set, as none was found that holds for all "
            "recordings.",
            "With several people speaking at once into a distant microphone, about one word in six of `mms` starts "
            "more than 0.2 seconds off. Speech that the transcript leaves out also moves the words around it.",
            "In very quiet recordings the word times of `mms` still depend a little on the level.",
            "`pasketti-phonetic` returns the phones it hears, not the given text: a search for names does not find "
            "them there, so `speech_pii` refuses it.",
        ),
        backends={
            "qwen-aligner": "Qwen3 forced aligner: many languages, segments up to 180 s.",
            "mms": "MMS-1B-All with a per-language adapter: 28 languages, listed under Supports; its "
            "model is not for commercial use.",
            "pasketti-phonetic": "A child-speech phone recognizer: IPA phones and word boundaries of what was said.",
        },
    ),
    "audio.diarize": About(
        questions=("who-is-speaking-and-when",),
        inputs={
            "audio": "The speech of one or more people, one channel.",
        },
        outputs={
            "turns": Output(
                measures="Who speaks when: one interval per speaker turn, labeled by an anonymous speaker label. "
                "Labels are consistent within a recording, not across recordings.",
                units="Turns as `start_ns`/`end_ns`, integer nanoseconds from the start of the recording; labels "
                "such as `speaker_0`.",
                resolution="The model's frame grid, recorded on the output.",
            )
        },
        use="Separating interviewer from participant, measuring talk time and turn-taking, and finding recordings "
        "where an unexpected second voice is present.",
        limits=(
            "Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and `signal.resample`.",
            "Short turns, back-channels (mm-hm) and overlapping speech are often missed or merged.",
            "Similar voices can be merged into one speaker; one voice can be split in noisy or long recordings.",
            "The default is chosen because most people can use it, not as the most accurate. It tells at most four "
            "speakers apart. With more, some are given the label of another, and a result with four speakers carries "
            "the count `at_speaker_limit`. It does not run on an Apple GPU, and uses the CPU there.",
            "Sortformer takes no number of speakers. With pyannote, giving the number, when you know it, usually "
            "helps: `num_speakers`, `min_speakers`, and `max_speakers`.",
            "pyannote gives one speaker per instant by default, so overlapping speech has one of its speakers; "
            '`backend_params={"pyannote": {"exclusive": False}}` keeps overlaps. Sortformer gives overlapping turns '
            "without a setting.",
            "pyannote gives a voice that never speaks alone for 2 of 10 seconds to the most similar speaker. The "
            "result's record, under `senselab:validation`, has two counts over all windows of 10 seconds: "
            "`window_voices`, and those too short to help find the speakers (`window_voices_not_grouped`). They count "
            "voices per window, not people: one person is counted again in each window, and windows overlap.",
            "The streaming model of Sortformer reads a long recording in chunks of about 27 seconds and remembers "
            "the voices between them, so it takes longer recordings than version 1, which reads a "
            "recording whole and runs out of memory on long ones.",
            "On a CPU (8 cores of a Xeon Platinum 8462Y+), the streaming model took 94 seconds per hour of sound, "
            "after loading, and 1.9 GiB of memory on one recording of 3 minutes, and gave the turns it gave on a GPU.",
            "How many speakers there are depends on settings of the backends, such as `speaker_penalty` of "
            "pyannote and `onset` of Sortformer. Their effect on children, disordered voices, recordings at home, and "
            "languages other than English was not measured.",
        ),
        backends={
            "pyannote": "pyannote community-1 (`pyannote/speaker-diarization-community-1`): any number of speakers, "
            "and a known number of speakers with `num_speakers`; runs on a CPU, an NVIDIA GPU, or an Apple GPU. "
            "Name it for more than four speakers or when you know how many there are. The model is gated on the Hub.",
            "sortformer": "NVIDIA Sortformer, the default: at most four speakers, overlapping turns, no speaker-count "
            "hints, on a CPU or an NVIDIA GPU. "
            "`nvidia/diar_streaming_sortformer_4spk-v2` needs no sign-up and allows commercial use (CC-BY-4.0); "
            "`nvidia/diar_sortformer_4spk-v1` does not.",
        },
        example=CODE_EXAMPLES["audio.diarize"],
    ),
    "audio.speaker_roles": About(
        questions=("who-is-speaking-and-when",),
        inputs={
            "audio": "A recording in which children and adults may be heard, one channel.",
        },
        outputs={
            "spans": Output(
                measures="When each voice type of the model is heard, in the model's own labels: `child`, `adult` and "
                "`both` with `whisper-child-adult`; `KCHI` (the child who wears the recorder), `OCH` (another child), "
                "`MAL` (a man) and `FEM` (a woman) with `vtc`. A voice type is no person: two women are both `FEM`.",
                units="Spans as `start_ns`/`end_ns`, integer nanoseconds from the start of the recording. `score` is "
                "the mean of the model's score for the label over the span, from 0 to 1, and is not calibrated.",
                resolution="The models' frames of 20 ms.",
            ),
            "roles": Output(
                measures="The same speech as `child` and `adult`: `both` is one of each, `KCHI` and `OCH` are `child`, "
                "and `MAL` and `FEM` are `adult`. Rows of the two overlap where both are heard.",
                units="As `spans`. In a frame, the score of a role is the sum of `both` and its own label with "
                "`whisper-child-adult`, and the higher score of its two labels with `vtc`.",
                resolution="The models' frames of 20 ms.",
            ),
        },
        use="How long, and when, a child and an adult speak in recordings of the two together, and whether an adult is "
        "heard in a recording of a child, as when a parent helps.",
        limits=(
            "Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and `signal.resample`.",
            "`child` and `adult` are types of voice, never speakers. Do not use them as names of people, to compare "
            "people between recordings, or to count them: `audio.diarize` tells the speakers of a recording apart.",
            "Older children are heard as adults. In conversations put together from read English of 122 children and "
            "128 adults, native speakers of Mandarin, `whisper-child-adult` found the child in 74 % of the time a "
            "child of 5 to 6 years spoke alone, in 41 % at 7 to 9, 23 % at 10 to 12, and 5 % at 13 to 17. `vtc` "
            "found 55, 23, 8, and 1 %. Most of the rest was given as an adult.",
            "In those recordings the adult was found in 91 to 98 % of the time an adult spoke alone. An adult was "
            "also heard as a child, in conversations of two adults for 12 % of the time with `whisper-child-adult` "
            "and 1 % with `vtc`. In audiobooks read by 40 adults it was under 0.1 % with both.",
            "Short pauses are partly filled: in those of 0.2 to 1.5 seconds someone was heard for about 25 % of the "
            "time with `whisper-child-adult` and 44 % with `vtc`. When a child and an adult spoke at once, "
            "`whisper-child-adult` gave both for 59 to 73 % of the time. `vtc` did for 43 % with the youngest "
            "children and 6 % with the oldest.",
            "`whisper-child-adult` was trained on conversations that its authors put together from AudioSet, short "
            "pieces of YouTube videos labeled as the speech of a man, a woman, or a child. The children in them are "
            "mostly young, and its authors presume that this is why it finds older children less well. It saw no real "
            "conversation of a child and an adult in training.",
            "Not tried here: natural conversations of children and adults, children under 5, children who speak "
            "their first language, a far microphone, and rooms with noise. The authors of `whisper-child-adult` "
            "report results in English only, worse from 8 years on, and false finds in noise. Those of `vtc` made it "
            "for children up to about 5 years in many languages, and `OCH` is its weakest label.",
            "`vtc` gives digital silence, samples of exactly 0 as in a muted part, as a woman (`FEM`) when it lasts "
            "longer than about 10 seconds. The run warns of it and says in which recording and when: leave those "
            "times out.",
        ),
        backends={
            "whisper-child-adult": "The default. For a child and an adult who talk to each other, best with a child of "
            "about 6 years or younger, as its authors say.",
            "vtc": "VTC 2.1 (`coml/VTC-2`), for long recordings of a small child at home, made by a recorder the "
            "child wears. It states no license, and its base, BabyHuBERT, forbids commercial use and surveillance "
            "and was not designed or validated for clinical use: it does not run until you accept these terms.",
        },
    ),
    "audio.embeddings": About(
        questions=("who-is-speaking-and-when", "how-the-voice-sounds"),
        inputs={
            "audio": "The speech to embed, one channel, best of one speaker.",
        },
        outputs={
            "embedding": _EMBEDDING,
            "layer_embeddings": Output(
                measures="The model's hidden layers, frame by frame, for analyses that need more than one vector.",
                units="None.",
                resolution="One vector per model frame (20 ms for wav2vec 2.0 and Whisper encoders), per layer.",
            ),
        },
        use="Speaker identity checks, clustering recordings by voice, and features for models of speech and voice. "
        + _ONE_EMBEDDING,
        limits=(
            "Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and `signal.resample`.",
            "A vector describes the model's view of the recording, not a named acoustic property.",
            "Vectors from different models, or different layers, cannot be compared.",
            "Short recordings (under a few seconds) give unstable speaker vectors.",
            "The default model reads the recording in one pass, so a long one needs much GPU memory: a minute fits, "
            "and an hour ran out of memory on an NVIDIA H100. Lengths between were not measured. Cut a long recording "
            "first; one vector of an hour also mixes everyone who speaks in it.",
            "The default model's vectors are made to tell people apart, so they are identifying data. Whether another "
            "model's vectors identify a person is not known: treat them the same way.",
        ),
        backends={
            "speechbrain": "ECAPA-TDNN trained to tell speakers apart, the default: use it for who-is-speaking work.",
            "transformers": "General speech encoders (wav2vec 2.0, Whisper): use them for speech and voice features "
            "and for layer-by-layer analysis.",
        },
    ),
    "audio.classify": About(
        questions=("emotion-and-affect", "recording-quality", "events-in-video"),
        inputs={
            "audio": "The recording to score, one channel.",
        },
        outputs={
            "scores": Output(
                measures="A score per label of the model, window by window: sound events for AudioSet models, "
                "emotion categories for the emotion model. With the default `transformers` activation (softmax) the "
                "scores of a window are shares that sum to 1 across labels, so a small score can still rank high; "
                "`function_to_apply` selects `sigmoid` (each label from 0 to 1 on its own) or `none` (raw logits).",
                units="Softmax shares or sigmoid scores from 0 to 1, or unbounded logits under `none`; one column per "
                "label. Windows are `start_ns`/`end_ns`, integer nanoseconds.",
                resolution="One row per window. With `win_length_s`, windows of that length every `hop_length_s` (half "
                "the window when not given); without it, tiling windows of the model's longest input (about 10 s for "
                "AST), or one window over the recording for a model with no limit. YAMNet scores 0.96 s frames every "
                "0.48 s.",
            )
        },
        use="Finding music, laughter, crying or background events; screening recordings for non-speech content; "
        "categorical speech emotion scores as an exploratory measure.",
        limits=(
            "Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and `signal.resample`.",
            "The emotion model is trained on acted English speech in a few categories; its scores are not validated as "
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
    "audio.vocal_affect": About(
        questions=("emotion-and-affect",),
        inputs={
            "audio": "The recording to score, one channel, at 16 kHz.",
            "spans": "Without it, the whole recording. With it, where to look: any intervals on the recording's "
            "clock, such as the turns of `audio.diarize`.",
        },
        outputs={
            "affect": Output(
                measures="How the voice sounds, window by window: `valence` (0 very negative, 1 very positive), "
                "`arousal` (0 very calm, 1 very active), and `dominance` (0 very weak, 1 very strong), as the model "
                "learned them from raters' averages. `valence` and `arousal` are named as in `video.facial_affect`, "
                "where they run from -1 to 1. A window shorter than `min_length_s` (1 second unless set), or whose "
                "samples are all equal, is NaN.",
                units="Numbers that are about 0 to 1 and can fall a little outside; one column each. Windows are "
                "`start_ns`/`end_ns`, integer nanoseconds, labeled by their span, or by their number without `spans`.",
                resolution="One row per window: with `win_length_s`, windows of that length every `hop_length_s` (half "
                "the window when not given); without it, windows of 12 seconds, the model's longest input, that tile "
                "each span.",
            )
        },
        use="Describing how valence, arousal, and dominance heard in a voice differ between conditions or change over "
        "a conversation, in adults who speak English, as an exploratory measure.",
        limits=(
            "Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and `signal.resample`.",
            "The numbers are not measures of what a person feels, of mood, or of any clinical state. Not evaluated by "
            "senselab.",
            "On natural podcast speech (MSP-Podcast, test set 3 of the Odyssey 2024 challenge), the authors give a "
            "concordance correlation (CCC) with the raters' average of 0.577 for `valence`, 0.577 for `arousal`, and "
            "0.405 for `dominance` (multi-task model; "
            "https://github.com/MSP-UTD/MSP-Podcast_Challenge/blob/main/Baseline_Model.pdf). "
            "The column labels of the model's card give `arousal` and `dominance` the other way round. Raters agreed "
            "only moderately: Krippendorff's alpha, a different measure, was 0.59, 0.61, and 0.58 on test set 3 of "
            "MSP-Podcast 2.0 (https://arxiv.org/abs/2509.09791).",
            "English only, and trained on podcasts. Tried on no children.",
            "The default model is refused until you allow it: its card gives MIT, but it was trained on MSP-Podcast, "
            "whose academic agreement allows non-commercial research only. To allow it: "
            '`allowed = {"3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes"}`, then '
            "`sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept=allowed)))`.",
            "Do not read low values in speech affected by a speech or voice disorder as feelings. A sibling of this "
            "model, which names emotions, called 69 to 82 % of the less intelligible read speech of people with "
            'Parkinson\'s disease, cerebral palsy, ALS, or similar conditions "sad", and 49 to 74 % of the more '
            "intelligible, against 4 % of the read speech of others (https://arxiv.org/abs/2504.16283). That study "
            "did not test this model in the same way.",
            "The model was trained on turns of about 3 to 11 seconds. On 614 utterances of read English of 10 seconds "
            "or more (LibriSpeech), the values of a piece of 1 second were off from those of the utterance's first 12 "
            "seconds by 0.06 to 0.07 in the mean, and of a piece of 2.75 seconds by 0.03 to 0.05; two utterances "
            "differ by about 0.1. With `min_length_s` 1, turns under 1 second get no values.",
            "It does not look for a voice: noise or music gets numbers too.",
        ),
        backends={"transformers": "WavLM large with three regression outputs, the default and only one."},
    ),
    "audio.describe": About(
        questions=("recording-quality",),
        inputs={
            "audio": "The recording to describe, one channel, at 16 kHz, at most 600 s.",
        },
        outputs={
            "description": Output(
                measures="The text a language model writes in answer to `prompt` about the recording.",
                units="Text.",
                resolution="One text per recording.",
            )
        },
        use="A first description in words of what a recording holds, or a free question about it.",
        limits=(
            "The description is written by a language model and may be wrong or invented. It is not a transcript, "
            "and not a clinical statement.",
            "Its accuracy is not evaluated.",
            "Silence is not refused, and the model may describe sounds that are not there.",
            "Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and `signal.resample`.",
            "A recording longer than 600 s is refused, never read in part; cut it first, for example with "
            "`signal.windows`.",
            "A reply cut off at `max_new_tokens` is absent, never a short answer; `results.reply_notes` counts them.",
            "The default model needs an NVIDIA GPU with about 80 GB of memory.",
            "Audio Flamingo 3 is for non-commercial research only and is refused until you allow it: "
            '`allowed = {"nvidia/audio-flamingo-3-hf"}`, then '
            "`sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept=allowed)))`. Its authors say that parts of "
            "its training data were made under the Qwen Research License and OpenAI's terms of use.",
        ),
        backends={
            "vllm": "Qwen3-Omni in vLLM's engine, the default; greedy, each recording alone, on an NVIDIA GPU.",
            "audio-flamingo-3": "Audio Flamingo 3 by transformers, on a CPU or an NVIDIA GPU; greedy, each "
            "recording alone.",
        },
    ),
    "audio.speaker_enrollment": About(
        questions=("who-is-speaking-and-when",),
        inputs={
            "embeddings": "Embeddings of recordings of one speaker, all of one model.",
        },
        outputs={"embedding": _vector("One reference vector for a speaker, pooled from their recordings.")},
        use="Building one reference voice per participant from several recordings. " + _ONE_EMBEDDING,
        limits=(
            "Needs at least two recordings of the speaker.",
            "Recordings of another speaker pull the reference towards them; `reject_contamination` keeps the "
            "largest group.",
            _IDENTIFYING,
        ),
        backends={"numpy": "The only backend: plain arithmetic, no model."},
        example=CODE_EXAMPLES["audio.speaker_enrollment"],
    ),
    "audio.speaker_similarity": About(
        questions=("who-is-speaking-and-when",),
        inputs={
            "left": "The embedding of one voice.",
            "right": "The embedding of the voice to compare it with, of the same model.",
        },
        outputs={
            "similarity": Output(
                measures="How alike two voice embeddings are.",
                units="Cosine similarity, from -1 to 1; higher is more alike.",
                resolution="One score per pair.",
            )
        },
        use="Checking whether a recording matches a participant's enrolled voice, with a threshold you choose and "
        "validate on your data.",
        limits=(
            "The score is not a decision; what counts as the same speaker depends on the model and the data.",
            "A score identifies nobody by itself, but a table of scores can still link the recordings of one person.",
            "This is senselab 1.x's cosine similarity, for two vectors of one space: `metrics.cca` and `metrics.cka` "
            "compare whole sets instead, and no second cosine task is needed.",
        ),
        backends={"numpy": "The only backend: plain arithmetic, no model."},
    ),
    "audio.embedding_mean": About(
        questions=("who-is-speaking-and-when",),
        inputs={
            "embeddings": "The embeddings to average, at least two, all of one model.",
        },
        outputs={"mean": _vector("The mean of a set of embeddings.")},
        use="The center of a set of embeddings, for example of a whole cohort, to subtract with "
        "`audio.embedding_centre`.",
        limits=(
            "Needs at least two embeddings from one model.",
            _IDENTIFYING,
        ),
        backends={"numpy": "The only backend: plain arithmetic, no model."},
        example=CODE_EXAMPLES["audio.embedding_mean"],
    ),
    "audio.embedding_centre": About(
        questions=("who-is-speaking-and-when",),
        inputs={
            "embedding": "The embedding to center.",
            "centre": "The embedding to subtract, of the same model, such as the mean of many speakers.",
        },
        outputs={"centred": _vector("The embedding with the center subtracted.")},
        use="Removing what all recordings share (microphone, room, model bias) before comparing voices.",
        limits=(
            "The center must come from the same model as the embedding.",
            "A centered vector can be compared only with vectors centered on the same center, not with vectors that "
            "were not centered.",
            _IDENTIFYING,
        ),
        backends={"numpy": "The only backend: plain arithmetic, no model."},
    ),
    "audio.enhance": About(
        questions=("recording-quality",),
        inputs={
            "audio": "The noisy speech, one channel.",
        },
        outputs={
            "enhanced": Output(
                measures="The recording with background noise suppressed.",
                units="Audio samples, at the input's sampling rate.",
                resolution="Sample by sample, the same length and timeline as the input.",
            ),
            "residual": Output(
                measures="What enhancement removed: the input minus `enhanced`, sample by sample. `Absent` "
                "(`not-requested`) unless `with_residual` is true.",
                units="Audio samples, at the input's sampling rate.",
                resolution="Sample by sample, the same length and timeline as the input.",
            ),
        },
        use="Cleaner audio for listening and for some downstream models.",
        limits=(
            "Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and `signal.resample`.",
            "Enhancement changes the voice signal itself; do not measure voice quality (jitter, shimmer, HNR) on "
            "enhanced audio.",
            "It can remove quiet speech or a second talker along with the noise.",
            "`clearvoice` is not evaluated in senselab.",
            "`clearvoice` takes up to two minutes in one pass, and a longer recording in windows of one second. A "
            "recording of only zeros fails.",
        ),
        backends={
            "sepformer": "SepFormer trained on WHAM! noisy speech at 16 kHz, in the SpeechBrain environment; chosen "
            "with `model=sl.audio.enhance.models.SepFormer` once you accept its terms.",
            "clearvoice": "FRCRN_SE_16K at 16 kHz, in the ClearVoice environment; the default.",
        },
    ),
    "audio.separate": About(
        questions=("who-is-speaking-and-when",),
        inputs={
            "audio": "The overlapping speech, one channel.",
        },
        outputs={
            "separated": Output(
                measures="The two voices the model separated, as two channels of one recording. The channel order "
                "means nothing, and the voices can swap between the channels in a long recording.",
                units="Audio samples, at the input's sampling rate.",
                resolution="Sample by sample, the same length and timeline as the input.",
            )
        },
        use="Listening to one voice at a time in overlapping speech. It does not name the speakers. "
        '`signal.channels` with `op="select"` takes one channel.',
        limits=(
            "Not evaluated in senselab.",
            "Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and `signal.resample`.",
            "The order of the voices has no meaning. A recording over two seconds is decoded in two-second windows, "
            "one and a half seconds apart, and no step matches the voices of one window to those of the next, so they "
            "can swap between the channels in a long recording.",
            "The model was trained on two voices, so a recording with one voice or with three still gives two "
            "channels.",
            "Each channel is scaled to the RMS level of the input, so the levels do not say how loud each voice was. "
            "A recording of only zeros fails.",
        ),
        backends={
            "clearvoice": "MossFormer2_SS_16K at 16 kHz, in the ClearVoice environment; two voices per recording.",
        },
    ),
    "audio.scene_quality": About(
        questions=("recording-quality",),
        inputs={
            "audio": "The recording to judge, one channel.",
        },
        outputs={
            "frames": Output(
                measures="Frame by frame: the probability that speech is present, the signal-to-noise ratio and the "
                "room's clarity (C50, how much reverberation blurs speech).",
                units="`vad` from 0 to 1; `snr` and `c50` in dB.",
                resolution="One row per model frame; the step is recorded on the output.",
            )
        },
        use="Screening recordings for noise and reverberation before analysis, and recording quality as a covariate.",
        limits=(
            "Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and `signal.resample`.",
            "Estimates from a model trained on simulated rooms and noise, not measurements with a calibrated "
            "microphone.",
            "SNR and C50 are least reliable where no speech is present.",
        ),
        backends={"brouhaha": "Brouhaha, in its own environment; the model is gated on the Hub."},
    ),
    "audio.speech_probability": About(
        questions=("speech-rate-and-pauses", "recording-quality"),
        inputs={
            "audio": "The recording to listen to, one channel at 16 kHz.",
        },
        outputs={
            "probability": Output(
                measures="For each 32 ms chunk of the recording, the model's probability that it holds speech.",
                units="`speech_probability`, from 0 to 1, without a unit.",
                resolution="One value per chunk of 512 samples (32 ms, 31.25 values a second). Value `k` stands at "
                "the start of its chunk, `k` times 32 ms after the recording's first sample. A last chunk that is not "
                "full is filled with zeros.",
            )
        },
        use="Seeing where speech is likely over time, and as the track that `signal.activity` cuts into spans at "
        "thresholds you state.",
        limits=(
            "Not evaluated by senselab.",
            "It does not say who speaks, and gives no spans: `signal.activity` makes them from the track.",
            "A span made from the track can end up to 32 ms after the recording does, as the last chunk is filled "
            "with zeros.",
            "A recording shorter than 32 ms gives no track.",
            "Takes mono 16 kHz audio; convert other recordings first with `signal.channels` and `signal.resample`.",
        ),
        backends={"silero": "Silero VAD, a small model run by ONNX Runtime on the CPU."},
        example=CODE_EXAMPLES["audio.speech_probability"],
    ),
    "audio.unwritten_speech": About(
        questions=("private-information", "what-was-said"),
        inputs={
            "turns": "Who speaks when, labeled by speaker, as `audio.diarize` gives it. Keep the overlaps: Sortformer "
            "gives them without a setting, and pyannote with "
            '`backend_params={"pyannote": {"exclusive": False}}`.',
            "transcript": "The transcript of the recording, with the times of its words.",
        },
        outputs={
            "gaps": Output(
                measures="Where someone speaks and no word is written near (`UNRECOGNIZED_SPEECH`).",
                units="`start_ns`/`end_ns`, integer nanoseconds; `duration_s` in s.",
                resolution="The coarser grid of the two inputs.",
            ),
            "overlaps": Output(
                measures="Where two or more people speak at once (`OVERLAPPED_SPEECH`), whether or not words are "
                "written there.",
                units="`start_ns`/`end_ns`, integer nanoseconds; `duration_s` in s.",
                resolution="The coarser grid of the two inputs.",
            ),
        },
        use="Finding what a transcript lacks before you rely on it: which parts to listen to, or to silence before "
        "sharing.",
        limits=(
            "It finds a minority of the words that are missing. In three meetings, each recorded in two ways, 2,959 of "
            "14,236 words were not written. With `margin_s` at 0.3, at least half of a missing word was in a gap for "
            "14 %, in an overlap for 28 %, and in either for 40 %. Most of the others are at the time of a word that "
            "was written.",
            "A smaller margin finds more and takes in more written words: at 0.1 s 24 % of the missing words were in "
            "gaps, with 6 % of the written ones; at 0.3 s 14 and 1.6 %; at 0.5 s 10 and 0.8 %.",
            "It is as good as the turns. In those meetings `audio.diarize` found half of the time in which people "
            "spoke at once, and 78 % of what it gave as such was right.",
            "Two empty lists do not say that nothing is missing: speech that neither the recognizer nor the diarizer "
            "heard is in neither. With words and no turns at all, a run warns that nothing was compared.",
            "Do not add the seconds of the two lists: people who speak at once where no word is written are in both.",
            "An overlap says that words may be missing, not that they are. A sound that the diarizer takes for "
            "speech counts as unwritten too.",
        ),
        backends={"numpy": "The only backend: no model."},
    ),
    "audio.voice_features": About(
        questions=("how-the-voice-sounds", "speech-rate-and-pauses"),
        inputs={
            "audio": "The speech to measure, one channel, best of one speaker.",
        },
        outputs={
            "features": Output(
                measures="Acoustic voice measures over the whole recording: pitch (f0), intensity, jitter, shimmer, "
                "harmonics-to-noise ratio, formants, spectral shape, cepstral peak prominence (CPP), and speech "
                "rate; with openSMILE, the 88 eGeMAPS measures, including voiced and unvoiced segment rates and "
                "lengths.",
                units="Per column; the feature table below lists each.",
                resolution="One row for the recording.",
                columns={
                    "praat": "senselab.audio.tasks.voice_features.praat:SUMMARY",
                    "opensmile": "senselab.audio.tasks.voice_features.opensmile:UNITS",
                },
            ),
            "tracks": Output(
                measures="Frame by frame, only pitch (f0), its strength, HNR and formant frequencies "
                "and bandwidths; the "
                "other measures have no track.",
                units="Per channel; the feature table below lists each.",
                resolution="Each group on its own frames: `f0_hz` and `f0_strength` from the FCPE tracker on a fixed "
                "10 ms step (`hop_length_s` does not change it); HNR and formants on Praat's frames, a 5 ms step "
                "by default. Unvoiced frames are missing (NaN). Frame times are integer nanoseconds.",
                columns={"praat": "senselab.audio.tasks.voice_features.praat:TRACKS"},
            ),
            "nuclei": Output(
                measures="The times of the syllable nuclei the speech-rate features count, with their intensity in dB.",
                units="`time_ns` in integer nanoseconds; `value` in dB.",
                resolution="One event per nucleus counted, on the audio's clock.",
            ),
            "period_marks": Output(
                measures="The opening pulse of each glottal period, with its duration in s.",
                units="`time_ns` in integer nanoseconds; `value` in s.",
                resolution="One event per period inside the f0 range, on the audio's clock.",
            ),
        },
        use="Describing voice and its change over time in speech and voice research: pitch level and variability, "
        "voice quality (jitter, shimmer, HNR, spectral tilt for breathiness) and vowel formants, cepstral peak "
        "prominence, and an estimated speech rate.",
        limits=(
            "Jitter, shimmer and HNR assume a sustained, periodic voice; in connected speech, and in rough or "
            "breathy disordered voice, they are less reliable and should be read with the recording.",
            "Praat leaves the most irregular periods out of jitter and shimmer, so a very rough voice can get a lower "
            "value than a less rough one. `jitter_periods_left_out` and `shimmer_periods_left_out` are the shares "
            "that `local_jitter` and `local_shimmer` leave out of the pairs of neighboring periods (a pause counts as "
            "one long period). The measures over several periods, such as `ppq5_jitter`, leave out more.",
            "`time_without_periods` is the share of the recording where Praat found no periods: voiceless sounds, "
            "pauses, and breaks of the voice alike. Read it with the shares above, which can fall in the roughest "
            "voice as fewer periods are found.",
            "HNR leaves out the frames that are quiet beside the loudest part of the recording, and more of them when "
            "the voice is breathy, which makes the HNR look better. `hnr_frames_left_out` is their share.",
            "`opensmile` leaves out frames by rules of its own and does not say how many.",
            "A higher `mean_cpp` means a stronger cepstral peak over the trend line in each frame, read as a more "
            "periodic voice. CPP depends on the `cpp_*` settings, so values from two settings must not be compared.",
            "Noise raises the speech rate: one read passage gave 3.8 syllables a second, and 4.8 with noise added.",
            "The speech-rate features are an estimate from the sound alone, with no transcript: `nuclei` are intensity "
            "peaks Praat counts as syllables. `mean_pause_dur` is missing for a recording without a pause; 1.x "
            "gave 0. For a rate from words, use `audio.speech_to_text` for the word times and count the words over "
            "the time they span.",
            "Measure on the raw recording, not on enhanced audio, and at a consistent microphone distance.",
            "`praat` takes mono 16 kHz audio and `opensmile` mono audio; convert other recordings first with "
            "`signal.channels` and `signal.resample`.",
        ),
        backends={
            "praat": "Praat through parselmouth, the default, with the pitch range found by the FCPE pitch tracker; "
            "GPL-licensed code.",
            "opensmile": "openSMILE's eGeMAPS v02 set, the standard 88 measures; not for commercial use.",
        },
    ),
    "audio.redact": About(
        questions=("private-information",),
        inputs={
            "audio": "The recording to mask.",
            "spans": "The parts of the text to mask, as `text.pii_spans` gives them: positions in the transcript's "
            "text, its segments joined by one space.",
            "transcript": "The transcript of the recording, with the times of its words or segments.",
        },
        outputs={
            "audio": Output(
                measures="The recording with the identifying words silenced or replaced by a tone.",
                units="Audio samples, at the input's sampling rate.",
                resolution="Masks start and end at the word times of the transcript, widened by `pad_s`; with "
                "`expand_to_neighbors`, from the end of the word before to the start of the word after in time.",
            ),
            "masked": Output(
                measures="Where the audio was masked, labeled by the category of what was removed.",
                units="`start_ns`/`end_ns`, integer nanoseconds on the audio's clock.",
                resolution="Sample-exact edges.",
            ),
        },
        use="Sharing recordings with names, places and other identifiers removed.",
        limits=(
            "It removes only what the spans name, at the precision of the transcript's word times; align the "
            "transcript first for word-precise masks.",
            "The times of an aligned word can miss its first and last sounds, which then stay audible unless `pad_s` "
            "covers them. With `mms`, 0.3 covers 99.7 % of words of read English to within 5 ms, but only 85 to 86 % "
            "in meetings, and 79 to 85 % when people talk at once. With `qwen-aligner`, the words of all speakers of "
            "meetings in one transcript, and a table microphone, 0.3 left 10.5 % of words audible in part and 1.6 % "
            "wholly outside the mask; with `expand_to_neighbors` it was 2.4 and 0.7 %.",
            "With `expand_to_neighbors`, a mask runs from the end of the word before to the start of the word after, "
            "in time and whoever speaks, widened by `pad_s`. The first and the last word are masked to the start and "
            "the end of the recording. It leaves less of a name audible than `pad_s` alone, but it is no guarantee. "
            "With word times of `mms` and `pad_s` at 0.3, more than 5 ms of a word stayed outside the mask for none of "
            "9,467 words of read English. In meetings it was 0.6 % of words at a headset and 2.1 % at a table "
            "microphone, and when people talked at once 0.7 and 9.2 %.",
            "Where the time of the word or of one near it is wrong, a whole word can stay audible: at the table "
            "microphone, when people talked at once, 82 of 2,252 words were wholly outside the mask, the longest of "
            "3.5 s. Listen to the result before you share it. With `mms` and the words of all speakers in one "
            "transcript, 8.8 % of words were audible in part there, and 3.0 % were wholly outside the mask.",
            "For more safety, let the span take in the words before and after too, with `expand_to_neighbors` on. In "
            "the same meetings this left 0 and 0.4 %, and when people talked at once 0.1 and 3.6 %; it hides those "
            "words too.",
            "A segment can have a wrong time, and a name in it is then masked at the wrong place. "
            "`mask_doubtful_times` finds segments too short for their text, two neighbors out of order, and speech in "
            "no segment, and masks more there. A segment with a wrong time that is long enough is not found, nor is "
            "the first of two in a row that were both put too late.",
            "It also masks the silence beside a word, however long, and speech there that has no word times. A "
            "transcript without word times is masked whole, so align it first.",
            "The voice itself still identifies the speaker.",
        ),
        backends={"numpy": "The only backend: no model."},
    ),
    "audio.augment": About(
        questions=("preparing-recordings", "evaluating-models"),
        inputs={
            "audio": "The recording to change, any number of channels.",
        },
        outputs={
            "audio": Output(
                measures="The recording with one change, named by `transform`, at its rate and length. Every channel "
                "gets the same change; `add_noise` draws its noise independently per channel.",
                units="Audio samples, in full scale, as the input.",
                resolution="Sample by sample, on the input's clock.",
            ),
            "applied": Output(
                measures="One row over the whole result, labeled with the transform, with the values used: `gain_db`, "
                "`snr_db` (the ratio achieved), `clip_share` (the share clipped), `shift_samples` or `polarity`. NaN "
                "where a transform sets no such value.",
                units="`dB` for `gain_db` and `snr_db`, `1` for `clip_share` and `polarity`, `samples` for "
                "`shift_samples`.",
                resolution="One row over the whole recording.",
            ),
        },
        use="Testing how robust a tool is, one change at a time: noise at a stated ratio, gain, polarity, clipping or "
        "timing. For reverberation, use `audio.reverberate`.",
        limits=(
            "`add_noise` refuses silence: a recording of all zeros has no signal-to-noise ratio.",
            "The noise of `add_noise` has nothing below `noise_low_hz`, 20 Hz by default, the lower limit of hearing.",
            "The same `seed` gives every recording of the same length and channels the same noise; give each recording "
            "its own seed where the noise must differ.",
            "A setting of another transform is refused, not ignored, and so is a call without the transform or its "
            "setting.",
            "`seed` affects `add_noise` only.",
            "The result is float and is never scaled down or cut off, so sound above full scale stays above full "
            "scale: `write_audio` refuses it until you say to scale it or to clip it.",
            "Time stretch, pitch shift and mixing two recordings at a stated ratio are not offered.",
            "`clip` holds the largest absolute values at one rail, a quantile of the whole recording, so the rail "
            "is not full scale and the share in `applied` is the share measured, not the one asked for. A rail of 0, "
            "which would silence the recording, is refused.",
            "`shift` by at least the recording's length gives only zeros.",
        ),
        backends={"numpy": "The only backend: plain signal processing, no model."},
    ),
    "audio.reverberate": About(
        questions=("preparing-recordings", "evaluating-models"),
        inputs={
            "audio": "The recording to reverberate, any number of channels.",
            "impulse_response": "The impulse response of a room or device, at the recording's rate: one channel for "
            "every channel of the recording, or as many channels, each for its own.",
        },
        outputs={
            "audio": Output(
                measures="Each channel convolved with the impulse response, longer by the response's length less one "
                "sample.",
                units="Audio samples, in full scale, as the input.",
                resolution="Sample by sample, on the input's clock, the first sample at its time.",
            ),
        },
        use="Testing how robust a tool is to a room or a device, with an impulse response you give.",
        limits=(
            "The impulse response is used as it is, not normalized, so it sets the level of the result.",
            "The result is float and is never scaled down or cut off: `write_audio` refuses sound above full scale "
            "until you say to scale it or to clip it.",
            "An impulse response at another rate, or with another number of channels than one or the recording's, is "
            "refused.",
        ),
        backends={"numpy": "The only backend: plain signal processing, no model."},
    ),
    "audio.mask_spans": About(
        questions=("private-information",),
        inputs={
            "audio": "The recording to mask.",
            "spans": "One or more lists of stretches to mask, on the recording's clock.",
        },
        outputs={
            "audio": Output(
                measures="The recording with the stretches silenced or replaced by a tone.",
                units="Audio samples, at the input's sampling rate.",
                resolution="Sample by sample.",
            ),
            "masked": Output(
                measures="Where the audio was masked, with the labels of the stretches that met joined by `+`.",
                units="`start_ns`/`end_ns`, integer nanoseconds on the audio's clock.",
                resolution="Sample-exact edges.",
            ),
        },
        use="Silencing stretches that another tool or a person marked, such as speech that nobody wrote down.",
        limits=(
            "It masks what it is given and looks for nothing. To mask words that text spans mark, use `audio.redact`.",
            "Everything in a stretch is silenced, whoever speaks. What is said outside the stretches stays audible.",
        ),
        backends={"numpy": "The only backend: no model."},
    ),
    "audio.turn_taking": About(
        questions=("who-is-speaking-and-when",),
        inputs={
            "audio": "A conversation of two people, each on a channel of their own.",
        },
        outputs={
            "frames": Output(
                measures="For each of two speakers, who is projected to hold the floor 0 to 0.6 s and 0.6 to 2 s "
                "ahead (`p_now`, `p_future`), whether they are speaking (`vad`) and whether they give a backchannel "
                "now (`p_bc`).",
                units="Per speaker, shares and probabilities from 0 to 1; `start_ns`/`end_ns`, integer nanoseconds "
                "on the recording's clock.",
                resolution="One row every 100 ms; a row uses only the audio up to its end.",
            )
        },
        use="Studying how the two people in a conversation coordinate turns.",
        limits=(
            "The models were trained on English conversations. Give `language` when you know it: another one is "
            "refused, and with none given the result records that English was assumed.",
            "Needs two channels at 16 kHz, one speaker on each; `signal.resample` changes the rate.",
            "The whole recording is read into memory, so memory grows with its length.",
            "For now no faster on a GPU than on 8 CPU cores ([#874](https://github.com/sensein/senselab/issues/874)).",
        ),
        backends={"maai": "The only backend: MaAI's streaming models, on a CPU or an NVIDIA GPU."},
    ),
    "audio.backchannels": About(
        questions=("who-is-speaking-and-when",),
        inputs={
            "ipus": "Stretches of one speaker's speech between pauses, labeled by speaker.",
            "turns": "The speaker turns, labeled by speaker.",
        },
        outputs={
            "backchannels": Output(
                measures="Short stretches of one speaker's speech whose midpoint lies inside another speaker's turn.",
                units="Speaker labels; `start_ns`/`end_ns`, integer nanoseconds on the recording's clock.",
                resolution="One row per backchannel.",
            )
        },
        use="Counting listener responses such as 'mm-hm' in a conversation.",
        limits=(
            "A rule on timing alone: it reads no words, and the longest length taken (`max_s`) was not fitted to "
            "labeled dialogue.",
        ),
        backends={"numpy": "The only backend: a rule on the spans, no model."},
    ),
    "audio.turn_taking_events": About(
        questions=("who-is-speaking-and-when", "speech-rate-and-pauses"),
        inputs={
            "frames": "The frames of `audio.turn_taking`.",
            "turns": "The speaker turns, labeled as the frames' columns name the speakers.",
            "ipus": "Stretches of one speaker's speech between pauses, labeled the same way.",
            "backchannels": "The backchannels, labeled the same way, as `audio.backchannels` gives them.",
        },
        outputs={
            name: Output(
                measures=measures,
                units=f"{units}; `start_ns`/`end_ns`, integer nanoseconds on the recording's clock.",
                resolution=resolution,
                columns={"numpy": f"senselab.audio.tasks.turn_taking.summary:{name.upper()[:-1]}_COLUMNS"}
                if name in ("shifts", "pauses")
                else {"numpy": f"senselab.audio.tasks.turn_taking.summary:{constant}"},
            )
            for name, constant, measures, units, resolution in (
                (
                    "shifts",
                    None,
                    "Each change of speaker: the gap, and whether the projection foresaw who takes the floor.",
                    "Columns in `s`, shares and flags",
                    "One row per change of speaker.",
                ),
                (
                    "pauses",
                    None,
                    "Each mutual silence: whether the floor changed and whether the projection called it.",
                    "Flags and shares",
                    "One row per pause.",
                ),
                (
                    "opportunities",
                    "OPPORTUNITY_COLUMNS",
                    "The moments a listener is projected to give a backchannel, and whether one answered; absent "
                    "when the frames were made with `backchannel=False`.",
                    "A probability and a row number",
                    "One row per opportunity, at 100 ms frames.",
                ),
                (
                    "backchannels",
                    "BACKCHANNEL_COLUMNS",
                    "Each given backchannel with the projected probability at its onset.",
                    "A probability and a row number",
                    "One row per backchannel.",
                ),
                (
                    "speakers",
                    "SPEAKER_COLUMNS",
                    "Each speaker's counts, means and rates of the above.",
                    "Per column; counts, `s`, rates per minute and fractions",
                    "One row per speaker.",
                ),
                (
                    "dyad",
                    "DYAD_COLUMNS",
                    "The counts and accuracies of the shifts and pauses for the two speakers together.",
                    "Per column; counts and fractions",
                    "One row for the recording.",
                ),
            )
        },
        use="Measuring how predictable a dyad's turn changes and backchannels are.",
        limits=(
            "Reads the frames of `audio.turn_taking`, with the limits of its models: trained on English "
            "conversations, and two speakers.",
            "The thresholds and windows in the params are not fitted to labeled dialogue.",
        ),
        backends={"numpy": "The only backend: a read-out of the frames, no model."},
    ),
    "audio.normalize_loudness": About(
        questions=("preparing-recordings",),
        inputs={"audio": "The audio to bring to `target_lufs`, one or more channels."},
        outputs={
            "audio": Output(
                measures="The audio times one gain, in its rate, length, and clock.",
                units="Audio samples, in full scale.",
                resolution="Sample by sample, the timeline of the input.",
            ),
            "report": Output(
                measures="`measured_lufs` before the gain, the `gain_db` applied, `gain_lowered` (1 when the gain "
                "was lowered to keep the largest sample at full scale), and `peak_after`.",
                units="LUFS (NaN when the recording has no loudness), dB, 1 or 0, and full scale.",
                resolution="One row over the whole recording.",
            ),
        },
        use="Bringing recordings to one loudness without changing their dynamic range.",
        limits=(
            "One gain only: the dynamic range is unchanged, and 1.x's `dynamic_range_normalize` has no 2.x form.",
            'With the default `peak_action="lower_gain"` a recording with high peaks ends quieter than the target: '
            "read `gain_lowered`.",
            "The peak is the largest sample, not the true peak between samples, which can pass full scale.",
            'With `peak_action="allow"` samples can pass full scale, which `sl.write_audio` refuses until told how.',
            "A recording with no loudness is returned unchanged.",
            "Loudness in LUFS is relative to full scale, not a sound pressure level.",
            "More than three channels need `channel_weights`. The sampling rate must be above 3364 Hz.",
            "The same sound in two channels reads 3 LU louder than in one, so it gets 3 dB less gain.",
            "The whole recording is held in memory: 10 minutes of 48 kHz stereo needs about 1.7 GB.",
        ),
        backends={"numpy": "The only backend: signal processing, no model."},
    ),
}
"""What each `audio.*` task tells you, by task name."""
