"""The pieces a recording is cut into for a model that hears a bounded length at once."""

from importlib import resources
from typing import Annotated, Any

import numpy
from pydantic import Field
from senselab_core.runtime.config import load_yaml

from senselab.audio.tasks.speech_to_text.whisper_frontend import CHUNK_LENGTH_S

PIECES_FILE = "audio/data/speech_to_text_pieces.yaml"
PIECES: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(PIECES_FILE), "speech_to_text_pieces.yaml")

CutWithin = Annotated[
    float,
    Field(
        ge=0,
        le=CHUNK_LENGTH_S / 2,
        description=(
            "How much of the end of 30 s, in seconds, is searched for the quietest place to cut a recording that is "
            "longer than the model hears at once. 0 cuts every 30 s, also inside a word."
        ),
    ),
]


def pieces(samples: numpy.ndarray, longest: int, within: int, quiet: int, step: int) -> list[tuple[int, int]]:
    """Return the `(start, end)` in samples of the pieces of `samples`, one after the other and at most `longest` long.

    A cut is at the quietest `quiet` samples of the last `within` of a piece; the last cut is so about its middle that
    the two pieces beside it are of like length. Every cut is on a multiple of `step`.
    """
    cuts = [0]
    while (rest := samples.size - cuts[-1]) > longest:
        if rest > 2 * longest - within:
            first, last = longest - within, longest
        else:
            first, last = max(rest - longest, (rest - within) // 2), min(longest, (rest + within) // 2)
        cut = cuts[-1] + first + _quietest(samples[cuts[-1] + first : cuts[-1] + last], quiet)
        cuts.append(cut // step * step)
    return list(zip(cuts, [*cuts[1:], samples.size], strict=True))


def _quietest(samples: numpy.ndarray, length: int) -> int:
    """Return the middle of the `length` samples with the least energy, the first of several, or of a shorter part."""
    if samples.size <= length:
        return samples.size // 2
    energy = numpy.concatenate([[0.0], numpy.cumsum(numpy.square(samples, dtype=numpy.float64))])
    return int(numpy.argmin(energy[length:] - energy[:-length])) + length // 2
