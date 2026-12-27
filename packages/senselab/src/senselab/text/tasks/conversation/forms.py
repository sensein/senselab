"""The form the contract input of `text.disfluencies` takes, made of any transcript of words (`input_forms`)."""

from senselab_core.kernel.results import Transcript, TranscriptNode

FILLED_PAUSE = "um"


def hesitant(transcript: Transcript) -> Transcript:
    """Return `transcript` with a filled pause before the first word of each segment, in the first half of its time."""
    segments = []
    for segment in transcript.segments:
        first, *others = segment.children
        assert first.span is not None
        middle = (first.span.start_ns + first.span.end_ns) // 2
        pause = TranscriptNode(text=FILLED_PAUSE, span=first.span.model_copy(update={"end_ns": middle}))
        word = TranscriptNode(text=first.text, span=first.span.model_copy(update={"start_ns": middle}))
        segments.append(
            TranscriptNode(text=f"{FILLED_PAUSE} {segment.text}", span=segment.span, children=(pause, word, *others))
        )
    return Transcript(
        segments=tuple(segments),
        extent=transcript.extent,
        time_step_ns=transcript.time_step_ns,
        language=transcript.language,
    )
