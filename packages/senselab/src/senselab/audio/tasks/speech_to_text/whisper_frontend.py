"""The Whisper front end shared by the Whisper backends of `audio.speech_to_text`: the shortest input, the time step."""

from fractions import Fraction
from typing import Final

from senselab_worker.units import NS_PER_S

N_FFT = 400
RATE = 16_000
MIN_INPUT_NS = N_FFT * NS_PER_S // RATE
"""The shortest audio, in ns, whose STFT has one `N_FFT` window at `RATE`."""
CHUNK_LENGTH_S: Final = 30  # invariant: every Whisper's window, `chunk_length`; the stubs' geometry
MAX_SOURCE_POSITIONS = 1500
"""A Whisper's encoder positions per window (`max_source_positions`), the stubs' geometry."""


def time_step_ns(chunk_length_s: float, max_source_positions: int) -> int:
    """Return the step, in ns, of a Whisper's timestamps: its window over its encoder positions, to the nearest ns.

    It is the transformers pipeline's `time_precision`, `chunk_length / max_source_positions`.
    """
    return round(Fraction(chunk_length_s) * NS_PER_S / max_source_positions)
