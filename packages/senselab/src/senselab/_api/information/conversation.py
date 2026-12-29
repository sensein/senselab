"""What the conversation tasks tell you: the `text.*` turn measures and the `labels.*` timing and likeness measures."""

from senselab._api.information.types import About, Output

_NS = "`start_ns`/`end_ns`, integer nanoseconds on the recording's clock"
_TRANSCRIPT_IN = "The transcript with one segment per turn, as `text.turns` gives it."
_SPEAKERS_IN = "Who said each segment: the `turns` of `text.turns`."
_NUMPY = {"numpy": "The only backend: counts and arithmetic, no model."}
_ENGLISH = (
    "The packaged word lists are for English. A transcript that names no language is read as English, which the run "
    "says; one in another language is refused until `lexicon` gives the lists."
)


def _rows(measures: str, units: str, resolution: str) -> Output:
    return Output(measures=measures, units=f"{_NS}; {units}.", resolution=resolution)


def _speakers(measures: str, units: str) -> Output:
    return _rows(measures, units, "One row per speaker.")


_MEMORY = "The whole transcript is held in memory, so memory use grows with its length."

ABOUT: dict[str, About] = {
    "text.turns": About(
        questions=("who-is-speaking-and-when", "speech-rate-and-pauses"),
        inputs={
            "transcript": "The transcript of the conversation, with the time of each word.",
            "speakers": "Who spoke when: a row per word, or spans such as the speaker turns of `audio.diarize`.",
        },
        outputs={
            "transcript": Output(
                measures="The transcript divided into one segment per turn or backchannel, in start order.",
                units="Text; each word has a span, `start_ns`/`end_ns`, integer nanoseconds.",
                resolution="Word by word.",
            ),
            "turns": _rows("Who holds each turn or backchannel.", "speaker labels and flags", "One row per segment."),
            "units": _rows(
                "Each speaker's inter-pausal units: words less than `pause_s` apart.",
                "speaker labels and flags",
                "One row per unit.",
            ),
            "by_speaker": _speakers(
                "Each speaker's turns and backchannels: counts, rates per minute, seconds spoken and their share.",
                "counts, times in `s` and fractions",
            ),
        },
        use="Turning a timed transcript and a diarization into turns, for talk time and other conversation measures.",
        limits=(
            _MEMORY,
            "Needs a transcript with word times, and speaker spans on the same clock.",
            "The packaged backchannel words are for English. A transcript that names no language is read as English, "
            "which the run says; one in another language is refused until `lexicon` gives the list.",
        ),
        backends=_NUMPY,
    ),
    "text.dialogue_acts": About(
        questions=("what-was-said",),
        inputs={
            "transcript": _TRANSCRIPT_IN,
            "speakers": _SPEAKERS_IN,
        },
        outputs={
            "acts": _rows(
                "What each utterance does: asks, states, directs, agrees, thanks and so on, with a confidence.",
                "act labels and a confidence from 0 to 1",
                "One row per utterance.",
            ),
            "turn_acts": _rows("The act of each turn.", "act labels", "One row per turn."),
            "turns": _rows("The turns, with whether each ends in a question.", "flags of 1 or 0", "One row per turn."),
            "by_speaker": _speakers("How often each speaker performs each act.", "counts"),
        },
        use="Counting questions, directives and agreements in interviews and clinical conversations.",
        limits=(
            _MEMORY,
            "On 1,594 human-tagged utterances of American English telephone conversations, `rules` matches the human's "
            "act for 88.5% and `vllm` for 90.7%; `statement` for every utterance would match 60.7%. Expect less on "
            "recognized speech.",
            "Agreements are often taken for backchannels, mostly by `rules`.",
            "In a transcript without punctuation a whole turn is one utterance, and with `vllm` a turn too long for "
            "the model fails the whole conversation.",
            "The test corpus is public and the `vllm` model may have seen it, so its figure may be too high.",
            "The rules, word lists and sentence-final marks are for English. A transcript that names no language is "
            "read as English, which the run says; `rules` refuses one in another language, and `vllm` until `lexicon` "
            "gives its lists.",
        ),
        backends={
            "rules": "An English lexicon and punctuation, on a CPU; the default, for most work. Its confidence is the "
            "strength of the rule, not a probability.",
            "vllm": "A language model on a server, on an NVIDIA GPU under Linux; runs when `model` names one.",
        },
    ),
    "text.disfluencies": About(
        questions=("speech-rate-and-pauses",),
        inputs={
            "transcript": _TRANSCRIPT_IN,
            "speakers": _SPEAKERS_IN,
        },
        outputs={
            "disfluencies": _rows(
                "Each filled pause, repetition, cut-off word and prolongation, with the silence around filled pauses.",
                "event labels, times in `s` and counts of words",
                "One row per event, from word times.",
            ),
            "by_speaker": _speakers(
                "Each speaker's counts of disfluencies and their rates per 100 words and per minute spoken.",
                "counts and rates",
            ),
        },
        use="Measuring fluency in conversational speech.",
        limits=(
            _MEMORY,
            "Finds only what the transcript holds: a recognizer that drops filled pauses leaves them uncounted.",
            _ENGLISH,
        ),
        backends=_NUMPY,
    ),
    "text.turn_markers": About(
        questions=("what-was-said",),
        inputs={
            "transcript": _TRANSCRIPT_IN,
            "speakers": _SPEAKERS_IN,
        },
        outputs={
            "markers": _rows(
                "Per turn: discourse markers, hedges, pronouns, politeness strategies and the share of content words "
                "taken up from the other speaker.",
                "counts and a fraction",
                "One row per turn.",
            ),
            "by_speaker": _speakers(
                "Each speaker's rates per 100 words, politeness counts and mean lexical alignment.",
                "rates, counts and a fraction",
            ),
        },
        use="Describing how each speaker manages a conversation in words.",
        limits=(
            _MEMORY,
            "Counts come from word lists, which do not read meaning or context.",
            _ENGLISH,
        ),
        backends=_NUMPY,
    ),
    "labels.floor_transfers": About(
        questions=("who-is-speaking-and-when", "speech-rate-and-pauses"),
        inputs={
            "turns": "The speaker turns, labeled by speaker.",
        },
        outputs={
            "transfers": _rows(
                "The gap or overlap at every change of speaker between consecutive turns.",
                "`offset_s` in `s`, negative in an overlap",
                "One row per change of speaker.",
            ),
            "by_speaker": _speakers(
                "How quickly each speaker takes the floor: mean and median offset and the share of gaps and overlaps, "
                "overall and after questions.",
                "counts, times in `s` and fractions",
            ),
        },
        use="Response latency in interviews and conversations.",
        limits=(
            "Only as precise as the turn times it is given.",
            "Figures after questions need `ends_in_question`, which `text.dialogue_acts` writes.",
        ),
        backends=_NUMPY,
    ),
    "labels.overlaps": About(
        questions=("who-is-speaking-and-when", "speech-rate-and-pauses"),
        inputs={
            "spans": "Stretches of speech, labeled by speaker, such as those between pauses.",
        },
        outputs={
            "overlaps": _rows(
                "Where two speakers' spans overlap, whether the overlap is competitive and who keeps speaking.",
                "labels `backchannel`, `competitive` or `non_competitive`, and a flag",
                "One row per overlapping pair.",
            ),
            "by_speaker": _speakers(
                "Each speaker's overlaps, those they made and received, and how many took the floor.",
                "counts and a fraction",
            ),
        },
        use="Describing interruptions and simultaneous talk.",
        limits=(
            "Competitive or not is judged from timing alone, by the windows in the params.",
            "It sees only the overlaps the spans hold; a diarization that keeps one speaker at a time has none.",
        ),
        backends={"numpy": "The only backend: a sweep over the spans, no model."},
    ),
    "labels.entrainment": About(
        questions=("how-the-voice-sounds",),
        inputs={
            "turns": "The speaker turns, labeled by speaker, with a value column per measurement, such as the mean "
            "pitch.",
        },
        outputs={
            "entrainment": _rows(
                "Whether a speaker's measurements, such as mean pitch per turn, move toward and with those of the turn "
                "they answer: proximity, convergence and synchrony, each with a surrogate mean and a p-value.",
                "distances in the measurement's unit, correlations and p-values",
                "One row for all speakers and one per responding speaker.",
            )
        },
        use="Studying how speakers in a conversation become alike.",
        limits=(
            "A turn without a value is passed over, and its neighbors are paired as if they followed each other.",
            "With few turns a statistic is missing.",
        ),
        backends={"numpy": "The only backend: seeded random re-pairings, no model."},
    ),
}
"""What each of these tasks tells you, by task name."""
