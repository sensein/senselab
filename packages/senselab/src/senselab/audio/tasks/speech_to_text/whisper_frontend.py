"""The Whisper front end shared by the Whisper backends of `audio.speech_to_text`: the shortest input, the time step."""

from collections.abc import Iterable, Sequence
from fractions import Fraction
from typing import Any, Final

from senselab_worker.notes import validation
from senselab_worker.units import NS_PER_S

N_FFT = 400
RATE = 16_000
MIN_INPUT_NS = N_FFT * NS_PER_S // RATE
"""The shortest audio, in ns, whose STFT has one `N_FFT` window at `RATE`."""
CHUNK_LENGTH_S: Final = 30  # invariant: every Whisper's window, `chunk_length`; the stubs' geometry
MAX_SOURCE_POSITIONS = 1500
"""A Whisper's encoder positions per window (`max_source_positions`), the stubs' geometry."""
POSITIONS: Final = (
    448  # invariant: every Whisper's decoder positions, `max_target_positions`, for prompt and new tokens
)
CUT_OFF = "cut_off_windows"
FILLED_START = "filled_in_starts"
"""The count of starts the model did not report, filled in by senselab."""
FILLED_END = "filled_in_ends"
"""The count of ends the model did not report, filled in by senselab."""


def cut_off_message(limit: int, most: int) -> str:
    """Return what to tell the caller of a transcript cut off at `limit` tokens, where the model allows `most`."""
    way_out = "shorten the audio, or in a call of your own set accept_cut_off to take it as it is"
    if limit < most:
        return f"the transcript was cut off at {limit} tokens; raise max_new_tokens (at most {most}), {way_out}"
    return f"the transcript was cut off at {limit} tokens, the most the model allows; {way_out}"


def cut_off_note(backend: str, windows: Sequence[tuple[int, int] | None]) -> dict[str, Any]:
    """Return the note of the `windows` whose text was cut off, each its span in ns, or none when it is not known."""
    return validation(backend, {CUT_OFF: len(windows)}, {CUT_OFF: [w for w in windows if w is not None]})


def missing_times(timed: Iterable[tuple[str, float | None, float | None]]) -> tuple[int, int]:
    """Return `(starts, ends)` of the timed items with text and no start or end."""
    kept = [(start, end) for text, start, end in timed if text.strip()]
    return (sum(start is None for start, _ in kept), sum(end is None for _, end in kept))


def filled_note(backend: str, starts: int, ends: int) -> list[dict[str, Any]]:
    """Return the note of `starts` and `ends` filled in by `backend` for times the model did not report.

    No note is returned when neither was filled in.
    """
    counts = {name: n for name, n in ((FILLED_START, starts), (FILLED_END, ends)) if n}
    return [validation(backend, counts)] if counts else []


def time_step_ns(chunk_length_s: float, max_source_positions: int) -> int:
    """Return the step, in ns, of a Whisper's timestamps: its window over its encoder positions, to the nearest ns.

    It is the transformers pipeline's `time_precision`, `chunk_length / max_source_positions`.
    """
    return round(Fraction(chunk_length_s) * NS_PER_S / max_source_positions)
