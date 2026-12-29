"""Sound samples as whole numbers of 16 or 24 bits: how many bits they need, the range they fit, and the rounding."""

import io
import logging
from collections.abc import Iterator
from typing import Final, Literal, NamedTuple, get_args

import numpy

from senselab_core.kernel._base import require_finite

logger = logging.getLogger("senselab")

OutOfRange = Literal["raise", "warn", "normalize"]
"""What to do with sound above full scale: refuse it, cut the samples off with a warning, or scale all of it down."""
Bits = Literal[16, 24]
SHORT: Final = 16
LONG: Final = 24
"""The two bit depths: `SHORT` for samples that are 16-bit numbers already, `LONG` for every other."""
BLOCK: Final = 2**16  # invariant: frames handled at a time, so what a pass holds does not grow with the sound

_FLOAT32 = numpy.finfo(numpy.float32)


class Measured(NamedTuple):
    """The highest sample of a sound, sign aside, the share of samples above full scale, and the bits it needs."""

    peak: float
    out_of_range_fraction: float
    bits: Bits


class Held(NamedTuple):
    """A sound as a store holds it: frozen float32 samples, the exponent of their numbers, and the most a sample moved.

    `changed` is False when each sample is the one given, to the bit; -0 becomes 0, which moves no sample.
    """

    samples: numpy.ndarray
    exponent: int
    moved: float
    changed: bool


def blocks(samples: numpy.ndarray) -> Iterator[numpy.ndarray]:
    """Yield `(channels, frames)` samples a block of frames at a time."""
    return (samples[:, i : i + BLOCK] for i in range(0, samples.shape[1], BLOCK))


def measure(samples: numpy.ndarray) -> Measured:
    """Return what `(channels, frames)` samples, full scale 1, need.

    Raises:
        ValueError: a sample is not finite.
    """
    peak, outside, short = 0.0, 0, True
    for block in blocks(samples):
        held = require_finite(block, "sound samples").astype(numpy.float64)
        peak = max(peak, float(numpy.abs(held).max(initial=0.0)))
        outside += int(numpy.count_nonzero(numpy.abs(held) > 1.0))
        short = short and bool((_whole(held, SHORT) == held * 2 ** (SHORT - 1)).all())
    return Measured(peak, outside / samples.size if samples.size else 0.0, SHORT if short else LONG)


def require_policy(out_of_range: OutOfRange) -> None:
    """Raise ValueError unless `out_of_range` is one of `OutOfRange`."""
    if out_of_range not in get_args(OutOfRange):
        raise ValueError(f"out_of_range is one of {get_args(OutOfRange)}, got {out_of_range!r}")


def fitted_gain(measured: Measured, out_of_range: OutOfRange, what: str) -> float:
    """Return the factor that `what`, a sound of `measured`, is to be multiplied by; 1 but for `"normalize"`.

    Raises:
        ValueError: `out_of_range` is no policy, or it is `"raise"` and the sound is above full scale.
    """
    require_policy(out_of_range)
    if measured.peak <= 1.0:
        return 1.0
    said = (
        f"{100 * measured.out_of_range_fraction:.4g}% of the samples of {what} are above full scale "
        f"(peak {numpy.float32(measured.peak)!s}), which whole numbers cannot hold"
    )
    if out_of_range == "raise":
        raise ValueError(
            f"{said}: pass out_of_range='normalize' to scale the sound down, with the gain in the report, or "
            "out_of_range='warn' to cut those samples off"
        )
    if out_of_range == "warn":
        logger.warning("%s; they are cut off", said)
        return 1.0
    gain = 1.0 / measured.peak
    logger.warning("%s; the sound is multiplied by %.9g", said, gain)
    return gain


def fitted_exponent(samples: numpy.ndarray) -> int:
    """Return the smallest exponent with which `rounded` cuts no sample of `samples` off at `LONG` bits; 0 for silence.

    `samples` are `(channels, frames)` float32 numbers. The exponent stays where every number is a float32 number; at
    the upper end of float32 the highest one is cut off by half a step.

    Raises:
        ValueError: a sample is not finite.
    """
    highest = lowest = 0.0
    for block in blocks(samples):
        held = require_finite(block, "sound samples")
        highest, lowest = float(held.max(initial=highest)), float(held.min(initial=lowest))
    if highest == lowest:
        return 0
    full = 2 ** (LONG - 1)
    above = int(numpy.frexp(max(highest, -lowest))[1])
    smallest = next(
        e
        for e in (above - 1, above, above + 1)
        if _nearest(highest, LONG, e) < full and _nearest(lowest, LONG, e) >= -full
    )
    return min(max(smallest, _FLOAT32.minexp), _FLOAT32.maxexp)


def rounded(samples: numpy.ndarray, bits: int, gain: float = 1.0, exponent: int = 0) -> tuple[numpy.ndarray, float]:
    """Return `samples` times `gain` as int32 numbers of `bits` bits, and the most a sample moved by it.

    A number `n` stands for `n / 2**(bits - 1) * 2**exponent`; with exponent 0 a decoder reads it so. A sample above
    the highest number is cut off; `2**exponent` itself is one step above it.
    """
    wanted = samples.astype(numpy.float64) * gain
    whole = _whole(wanted, bits, exponent)
    moved = numpy.abs(whole * 2.0 ** (exponent - (bits - 1)) - wanted).max(initial=0.0)
    return whole.astype(numpy.int32), float(moved)


def held(samples: numpy.ndarray) -> Held:
    """Return finite `(channels, frames)` float32 `samples` as a store holds them, rounded at their fitted exponent."""
    exponent, moved, changed = fitted_exponent(samples), 0.0, False
    kept = io.BytesIO()
    if samples.size:  # take the room for all of it at once
        kept.seek(samples.size * _FLOAT32.dtype.itemsize - 1)
        kept.write(b"\0")
        kept.seek(0)
    for block in (b for i in range(len(samples)) for b in blocks(samples[i : i + 1])):
        whole, by = rounded(block, LONG, exponent=exponent)
        out = (whole * 2.0 ** (exponent - (LONG - 1))).astype(numpy.float32)
        kept.write(out.tobytes())
        moved = max(moved, by)
        changed = changed or not numpy.array_equal(out.view(numpy.int32), block.view(numpy.int32))
    frozen = numpy.frombuffer(kept.getvalue(), numpy.float32).reshape(samples.shape)
    return Held(frozen, exponent, moved, changed)


def _nearest(samples: numpy.ndarray | float, bits: int, exponent: int) -> numpy.ndarray:
    return numpy.asarray(numpy.rint(samples * 2.0 ** (bits - 1 - exponent)))


def _whole(samples: numpy.ndarray, bits: int, exponent: int = 0) -> numpy.ndarray:
    full = 2 ** (bits - 1)
    lowest = -full if exponent < _FLOAT32.maxexp else 1 - full  # `-2**maxexp` is no float32 number
    nearest: numpy.ndarray = numpy.clip(_nearest(samples, bits, exponent), lowest, full - 1)
    return nearest
