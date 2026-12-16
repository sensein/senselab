"""The fixture's own filter: `iir` gives what `scipy.signal.lfilter` gave, so the goldens taken with either agree."""

import json
from pathlib import Path

import numpy
import pytest
import voice_signals_fixture as voice_signals

GOLDEN = json.loads((Path(__file__).resolve().parent / "data" / "iir_lfilter.json").read_text())
"""`lfilter` of 512 samples of white noise through the glottal tilt and each formant resonator in turn."""


def _array(hexed: str) -> numpy.ndarray:
    return numpy.frombuffer(bytes.fromhex(hexed), dtype="<f8")


@pytest.mark.logic
def test_iir_equals_scipys_lfilter_through_each_stage_of_the_voice() -> None:
    """Stage by stage, to the rounding of a differently ordered sum (a sample near a zero crossing differs by 3e-14)."""
    y = _array(GOLDEN["x"])
    for stage in GOLDEN["stages"]:
        y = voice_signals.iir(stage["b"], stage["a"], y)
        numpy.testing.assert_allclose(y, _array(stage["y"]), rtol=1e-9, atol=1e-12)


@pytest.mark.logic
def test_iir_is_the_impulse_response_of_its_denominator() -> None:
    """A one-pole filter 1 / (1 - 0.5 z^-1) answers an impulse with 1, 0.5, 0.25, ..."""
    impulse = numpy.zeros(6)
    impulse[0] = 1.0
    assert voice_signals.iir([1.0], [1.0, -0.5], impulse).tolist() == [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125]


@pytest.mark.logic
def test_the_excursion_voices_are_reproducible_and_differ_by_seed() -> None:
    """A voice is its seed's: the same call gives the same samples, another seed other ones."""
    a, b = voice_signals.excursion("120 to 330"), voice_signals.excursion("120 to 330")
    assert numpy.array_equal(a, b) and not numpy.array_equal(a, voice_signals.excursion("120 to 330", 1))
