"""What the diagram of each packaged pipeline calls its inputs, steps, and outputs, in plain words.

A name is of a step by its id, of an input as `input.<port>`, or of an output as `output.<port>`. Steps, or outputs, of
one name are one box.
"""

_SOUND = "Take the soundtrack"
_PREPARE = "Mix it to one channel, at the rate the models take"
_PIECES = "Cut it into pieces"
_ASK = "Ask the model which events each piece shows"
_JOIN = "Join the answers on the video's timeline"
_EVENTS = "Events with a start and an end"
_INSTANTS = "Events at one instant"
_FAILED = "Pieces that got no answer"
_SILENCE = "Silence both in the soundtrack"
_UNWRITTEN = "Speech that was not written down, and people talking at once"

DIAGRAMS: dict[str, dict[str, str]] = {
    "voice_activity": {
        "input.audio": "Your recording",
        "mono": _PREPARE,
        "rate": _PREPARE,
        "diarize": "Find who speaks when",
        "spans": "Join all speakers' turns",
        "output.voice": "Where anyone is speaking",
    },
    "speech_pii": {
        "input.video": "Your video",
        "demux": _SOUND,
        "mono": _PREPARE,
        "rate": _PREPARE,
        "asr": "Write down what is said",
        "align": "Find when each word is said",
        "pii": "Find the words that identify a person",
        "turns": "Find who speaks when",
        "unwritten": "Find speech that was not written down",
        "redact": _SILENCE,
        "mask": _SILENCE,
        "output.audio": "The soundtrack with that speech silenced",
        "output.masked": "Where it was silenced",
        "output.spans": "The identifying words that were found",
        "output.transcript": "What was said, word by word",
        "output.gaps": _UNWRITTEN,
        "output.overlaps": _UNWRITTEN,
    },
    "localize_events": {
        "input.video": "Your video",
        "standardize": "Bring the video to one format",
        "demux": _SOUND,
        "mono": _PREPARE,
        "rate": _PREPARE,
        "windows": _PIECES,
        "clips": _PIECES,
        "localize_events": _ASK,
        "segments": _JOIN,
        "points": _JOIN,
        "output.segments": _EVENTS,
        "output.points": _INSTANTS,
        "output.failed": _FAILED,
    },
    "sweep_events": {
        "input.video": "Your video",
        "demux": f"{_SOUND} (this model does not use it)",
        "windows": _PIECES,
        "clips": _PIECES,
        "localize_events": _ASK,
        "segments": _JOIN,
        "points": _JOIN,
        "place": "Place each answer on the video's timeline",
        "output.segments": _EVENTS,
        "output.points": _INSTANTS,
        "output.unjoined": "Each piece's own answers",
        "output.failed": _FAILED,
    },
}
"""The names in each packaged pipeline's diagram, by module name."""
