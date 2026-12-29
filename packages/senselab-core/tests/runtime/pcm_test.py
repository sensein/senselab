"""Samples as 24-bit whole numbers times a power of two: the smallest power that holds a sound, and the rounding."""

import tracemalloc

import numpy
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as arrays
from senselab_core.kernel._base import is_frozen
from senselab_core.runtime import pcm

pytestmark = pytest.mark.logic

HIGHEST = float(numpy.finfo(numpy.float32).max)
SMALLEST = float(numpy.finfo(numpy.float32).smallest_subnormal)
SOUNDS = arrays.arrays(
    numpy.float32,
    st.tuples(st.integers(1, 2), st.integers(0, 12)),
    elements=st.one_of(
        st.floats(-1, 1, width=32),
        st.floats(width=32, allow_nan=False, allow_infinity=False),
        st.sampled_from([HIGHEST, -HIGHEST]),
    ),
)


def _read(whole: numpy.ndarray, exponent: int) -> numpy.ndarray:
    return numpy.ldexp(whole.astype(numpy.float64), exponent - (pcm.LONG - 1))


@given(SOUNDS)
def test_a_sound_moves_by_at_most_half_a_step_and_is_exact_in_float32(samples: numpy.ndarray) -> None:
    """The step is `2**(exponent - 23)`; every number it gives is a float32 number."""
    exponent = pcm.fitted_exponent(samples)
    whole, moved = pcm.rounded(samples, pcm.LONG, exponent=exponent)
    read = _read(whole, exponent)
    numpy.testing.assert_array_equal(read.astype(numpy.float32), read)
    assert moved == numpy.abs(read - samples).max(initial=0.0) <= 2.0 ** (exponent - pcm.LONG)


@given(SOUNDS)
def test_rounding_a_rounded_sound_changes_nothing(samples: numpy.ndarray) -> None:
    """The second rounding, with the exponent fitted again, moves no sample; nor does one of a part of the sound."""
    exponent = pcm.fitted_exponent(samples)
    once = _read(pcm.rounded(samples, pcm.LONG, exponent=exponent)[0], exponent).astype(numpy.float32)
    for part in (once, once[:, 1:4]):
        assert pcm.rounded(part, pcm.LONG, exponent=pcm.fitted_exponent(part))[1] == 0


@given(SOUNDS)
def test_a_held_sound_is_held_as_it_is(samples: numpy.ndarray) -> None:
    """A stored sound is the rounded one; stored again, whole or a part of it, no bit of it changes."""
    held = pcm.held(samples)
    whole, moved = pcm.rounded(samples, pcm.LONG, exponent=held.exponent)
    numpy.testing.assert_array_equal(held.samples, _read(whole, held.exponent))
    assert held.samples.dtype == numpy.float32 and held.moved == moved
    assert held.changed == (held.samples.tobytes() != samples.tobytes())
    for part in (held.samples, held.samples[:, 1:4]):
        assert not pcm.held(part).changed


def test_a_long_sound_is_held_by_blocks_with_one_exponent() -> None:
    """The peak in the last block sets the exponent of the first, and the largest movement is that of any block."""
    samples = numpy.full((1, pcm.BLOCK + 2), 1 / 3, dtype=numpy.float32)
    samples[0, -1] = 1.0
    held = pcm.held(samples)
    assert held.exponent == 1 and held.moved == abs(float(held.samples[0, 0]) - float(samples[0, 0])) > 0
    assert held.samples[0, -1] == 1 and numpy.unique(held.samples[0, :-1]).size == 1


def test_what_holding_a_sound_needs_beside_it_does_not_grow_with_its_length() -> None:
    """Beside the stored samples, no more than some blocks of 64-bit numbers are held at a time."""
    samples = numpy.full((1, 100 * pcm.BLOCK), 1 / 3, dtype=numpy.float32)
    tracemalloc.start()
    try:
        held = pcm.held(samples)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak - held.samples.nbytes < 8 * pcm.BLOCK * numpy.dtype(numpy.float64).itemsize < samples.nbytes
    assert is_frozen(held.samples)  # so a value made of them copies nothing


@given(SOUNDS)
def test_the_exponent_is_the_smallest_that_cuts_no_sample_off(samples: numpy.ndarray) -> None:
    """One lower and a sample is outside the range of the numbers; only float32's own range ends the search."""
    exponent = pcm.fitted_exponent(samples)
    full = 2 ** (pcm.LONG - 1)

    def fits(at: int) -> bool:
        whole = numpy.rint(numpy.ldexp(samples.astype(numpy.float64), pcm.LONG - 1 - at))
        return bool(((whole >= -full) & (whole < full)).all())

    assert fits(exponent) or exponent == numpy.finfo(numpy.float32).maxexp
    assert not samples.any() or exponent == numpy.finfo(numpy.float32).minexp or not fits(exponent - 1)


@pytest.mark.parametrize(
    ("samples", "exponent"),
    [
        ([0.0, 0.0], 0),
        ([], 0),
        ([-1.0, 0.5], 0),
        ([1.0], 1),
        ([1 - 2.0**-23], 0),
        ([1 - 2.0**-24], 1),
        ([3e-5], -15),
        ([SMALLEST], -126),
        ([HIGHEST], 128),
        ([-HIGHEST], 128),
    ],
)
def test_the_exponent_of_a_known_sound(samples: list[float], exponent: int) -> None:
    """Full scale itself needs one more; silence has 0; the ends are those of float32."""
    assert pcm.fitted_exponent(numpy.array([samples], dtype=numpy.float32)) == exponent


@pytest.mark.parametrize("bits", [pcm.SHORT, pcm.LONG])
def test_whole_numbers_of_a_file_keep_their_values(bits: int) -> None:
    """Every sample of a 16-bit file, and the ends of a 24-bit one, are held as they are."""
    full = 2 ** (bits - 1)
    whole = numpy.array([[-full, -1, 0, 1, full - 1]]) if bits == pcm.LONG else numpy.arange(-full, full)[None]
    samples = (whole / full).astype(numpy.float32)
    assert pcm.rounded(samples, pcm.LONG, exponent=pcm.fitted_exponent(samples))[1] == 0


@pytest.mark.parametrize("bad", [numpy.nan, numpy.inf, -numpy.inf])
@pytest.mark.parametrize("at", [0, pcm.BLOCK])
def test_a_sample_that_is_not_finite_has_no_exponent(bad: float, at: int) -> None:
    """It is refused in whichever block it is."""
    samples = numpy.full((1, pcm.BLOCK + 1), 0.5, dtype=numpy.float32)
    samples[0, at] = bad
    with pytest.raises(ValueError, match="sound samples"):
        pcm.fitted_exponent(samples)
