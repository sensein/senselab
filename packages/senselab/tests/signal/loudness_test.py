"""`signal.loudness`: integrated loudness after ITU-R BS.1770-4, on signals whose loudness is known."""

import math
from typing import Any

import numpy
import pytest
from pydantic import ValidationError
from senselab.signal.tasks import loudness
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.signals import Audio
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_worker.faults import UnsupportedInput

LOCK_RECORDS = packaged_lock_records("senselab")
RATE = 48_000


def _sine(dbfs: float, seconds: float, rate: int = RATE, hz: float = 997.0) -> numpy.ndarray:
    t = numpy.arange(round(seconds * rate)) / rate
    return numpy.asarray(10.0 ** (dbfs / 20.0) * numpy.sin(2.0 * numpy.pi * hz * t))


def _audio(*channels: numpy.ndarray, rate: int = RATE) -> Audio:
    return Audio.from_array(numpy.asarray(channels, dtype=numpy.float32), rate)


def _value(run: Run, audio: Audio, **params: Any) -> float:  # noqa: ANN401
    out = run(loudness, params, audio=audio)["loudness"]
    assert out.value_names == ("loudness",) and out.value_units == ("LUFS",) and out.values.shape == (1, 1)
    return float(out.values[0, 0])


@pytest.mark.logic
def test_the_filters_at_48_khz_are_the_coefficients_the_standard_prints() -> None:
    """Tables 1 and 2 of ITU-R BS.1770-4."""
    expected = [
        [1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241, 0.73248077421585],
        [1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621],
    ]
    numpy.testing.assert_allclose(loudness.k_weighting(48_000), expected, rtol=0, atol=1e-9)


@pytest.mark.logic
@pytest.mark.parametrize("rate", [8_000, 16_000, 22_050, 44_100, 48_000, 96_000])
def test_a_full_scale_997_hz_sine_in_one_channel_reads_minus_3_01_lufs(run: Run, rate: int) -> None:
    """The calibration signal of the standard, at every rate; EBU Tech 3341 allows 0.1 LU."""
    assert _value(run, _audio(_sine(0.0, 2.0, rate), rate=rate)) == pytest.approx(-3.01, abs=0.05)


@pytest.mark.logic
def test_a_stereo_1_khz_sine_at_minus_23_dbfs_reads_minus_23_lufs(run: Run) -> None:
    """EBU Tech 3341, case 1."""
    tone = _sine(-23.0, 3.0, hz=1000.0)
    assert _value(run, _audio(tone, tone)) == pytest.approx(-23.0, abs=0.1)


@pytest.mark.logic
def test_both_gates_leave_the_quiet_stretches_out(run: Run) -> None:
    """EBU Tech 3341, case 4, shortened: -72, -36, -23, -36, and -72 dBFS read -23 LUFS."""
    levels = ((-72.0, 2.0), (-36.0, 2.0), (-23.0, 12.0), (-36.0, 2.0), (-72.0, 2.0))
    tone = numpy.concatenate([_sine(db, seconds, hz=1000.0) for db, seconds in levels])
    assert _value(run, _audio(tone, tone)) == pytest.approx(-23.0, abs=0.1)


@pytest.mark.logic
def test_a_stretch_within_10_lu_counts(run: Run) -> None:
    """Equal stretches at -20 and -26 dBFS are both kept: the mean power is between them."""
    tone = numpy.concatenate([_sine(-20.0, 10.0), _sine(-26.0, 10.0)])
    expected = 10.0 * math.log10((10.0**-2.0 + 10.0**-2.6) / 2.0) - 3.01
    assert _value(run, _audio(tone)) == pytest.approx(expected, abs=0.1)


@pytest.mark.logic
def test_channel_weights_multiply_each_channel_power(run: Run) -> None:
    """5.1 with the standard's weights: the LFE is left out and each surround weighs 1.41."""
    tone = _sine(0.0, 1.0)
    value = _value(run, _audio(*[tone] * 6), channel_weights=[1, 1, 1, 0, 1.41, 1.41])
    assert value == pytest.approx(-3.01 + 10.0 * math.log10(5.82), abs=0.02)


@pytest.mark.logic
def test_more_than_three_channels_need_weights_that_fit(run: Run, refused: Refused) -> None:
    """No layout is guessed."""
    audio = _audio(*[_sine(0.0, 1.0)] * 4)
    error = refused(loudness, {}, audio=audio)
    assert isinstance(error, UnsupportedInput) and "channel_weights" in str(error)
    error = refused(loudness, {"channel_weights": [1, 1]}, audio=audio)
    assert isinstance(error, UnsupportedInput) and "4 channels" in str(error)
    with pytest.raises(ValidationError):
        loudness.LoudnessParams(channel_weights=[-1.0])


@pytest.mark.logic
@pytest.mark.parametrize("samples", [_sine(0.0, 0.399), numpy.zeros(RATE), _sine(-100.0, 1.0)])
def test_too_short_silent_or_too_quiet_has_no_loudness(run: Run, samples: numpy.ndarray) -> None:
    """NaN, never a number."""
    assert math.isnan(_value(run, _audio(samples)))


@pytest.mark.logic
def test_a_rate_under_twice_the_shelf_is_refused(run: Run, refused: Refused) -> None:
    """The shelf has no place under the Nyquist frequency."""
    error = refused(loudness, {}, audio=_audio(_sine(0.0, 1.0, 3000), rate=3000))
    assert isinstance(error, UnsupportedInput) and "signal.resample" in str(error)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.loudness::", "signal.loudness/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
