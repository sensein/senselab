"""`signal.resample`: duration, pass band, stop band and linearity follow from the filter's design."""

import math
from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
from hypothesis import example, given, settings
from hypothesis import strategies as st
from senselab.signal.tasks import resample as rs
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.signals import RegularGroup, audio_channels
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused
from senselab_worker.faults import ContentFault

LOCK_RECORDS = packaged_lock_records("senselab")

RATES = [8000, 11025, 16000, 22050, 32000, 44100, 48000]
ALL_PAIRS = [(a, b) for a in RATES for b in RATES if a != b]
PAIRS = st.sampled_from(ALL_PAIRS)
SLOW = settings(max_examples=20, deadline=None)
N_IN = 4000
EPS = float(numpy.finfo(numpy.float64).eps)


def _ratio(rate: int, target: int) -> tuple[int, int]:
    g = math.gcd(rate, target)
    return target // g, rate // g


def _interior(rate: int, target: int, n_out: int) -> slice:
    """The output samples whose filter support lies wholly inside the signal."""
    up, _ = _ratio(rate, target)
    edge = math.ceil(rs.design(*_ratio(rate, target)).delay / (rate * up) * target) + 2
    return slice(edge, n_out - edge)


def _tone_amplitude(y: numpy.ndarray, target: int, f: float) -> float:
    t = numpy.arange(y.size) / target
    basis = numpy.stack([numpy.cos(2 * numpy.pi * f * t), numpy.sin(2 * numpy.pi * f * t)], axis=1)
    coef, *_ = numpy.linalg.lstsq(basis, y, rcond=None)
    return float(math.hypot(*coef))


def _image_gains(rate: int, target: int, f: float) -> tuple[float, float, float]:
    """The filter's gain at a unit tone `f`, the summed gain at its other images, and the float64 rounding."""
    up, down = _ratio(rate, target)
    h = rs.design(up, down).taps / up
    j = numpy.arange(h.size) - (h.size - 1) // 2
    k = numpy.arange(up + 1)
    images = numpy.concatenate([k * rate + f, k[1:] * rate - f])
    images = images[images <= rate * up / 2]
    gains = numpy.concatenate(
        [
            numpy.abs(numpy.cos(2 * numpy.pi * numpy.outer(chunk, j) / (rate * up)) @ h)
            for chunk in numpy.array_split(images, max(1, images.size // 16))
        ]
    )
    return float(gains[0]), float(gains[1:].sum()), EPS * (h.size + 4 * math.pi * f * N_IN / rate)


def _tone(rate: int, f: float, n: int = N_IN) -> numpy.ndarray:
    return numpy.sin(2 * numpy.pi * f * numpy.arange(n) / rate)[None, :]


SPEECH = Path(__file__).resolve().parents[4] / "src" / "tests" / "data_for_testing" / "had_that_curiosity.wav"
MEMBERS = Path(__file__).resolve().parents[1] / "consolidation" / "members.yaml"
KAISER_BEST = {"lowpass_filter_width": 64, "rolloff": 0.9475937167399596, "beta": 14.769656459379492}
"""torchaudio's `kaiser_best` resampling kernel, the one 1.x `resample_audios` applies."""
REFERENCE_ATOL = 1e-12
"""271 terms of magnitude 1 (16000 to 8000) round within 6e-14 in float64; the bound adds the taps' rounding."""


def _kaiser_best(x: numpy.ndarray, rate: int, target: int) -> numpy.ndarray:
    """Return `x` `(channels, samples)` resampled by the `kaiser_best` windowed sinc, summed directly in float64."""
    width, rolloff, beta = (KAISER_BEST[k] for k in ("lowpass_filter_width", "rolloff", "beta"))
    base = min(rate, target) * rolloff
    n = x.shape[1]
    out = numpy.zeros((x.shape[0], -(-n * target // rate)))
    j = numpy.arange(n)
    for m in range(out.shape[1]):
        u = base * (j / rate - m / target)
        near = numpy.abs(u) < width
        u = u[near]
        window = numpy.i0(beta * numpy.sqrt(1 - (u / width) ** 2)) / numpy.i0(beta)
        out[:, m] = x[:, j[near]] @ (base / rate * numpy.sinc(u) * window)
    return out


def _speech(seconds: float = 0.4) -> numpy.ndarray:
    samples, rate = soundfile.read(SPEECH, dtype="float64")
    assert rate == 16000  # noqa: PLR2004 - the fixture's rate
    return numpy.asarray(samples[None, : int(seconds * rate)])


def _kaiser_best_cases() -> list[Any]:
    tones = [(0.5, 0.5), (0.5, 0.97)]
    cases = [pytest.param(_speech(), 16000, t, id=f"speech-{t}") for t in (8000, 11025, 22050, 16000 * 3)]
    for amplitude, fraction in tones:
        for rate, target in ((16000, 8000), (48000, 44100), (8000, 12000)):
            f = fraction * min(rate, target) / 2
            cases.append(
                pytest.param(amplitude * _tone(rate, f, 3000), rate, target, id=f"tone-{f:.0f}-{rate}-{target}")
            )
    return cases


@pytest.mark.logic
@pytest.mark.parametrize(("x", "rate", "target"), _kaiser_best_cases())
def test_numpy_sinc_is_the_kaiser_best_kernel(x: numpy.ndarray, rate: int, target: int) -> None:
    """Speech and tones, in the pass band and in the transition band, equal the `kaiser_best` resampling."""
    numpy.testing.assert_allclose(
        rs.resample_array(x, rate, target), _kaiser_best(x, rate, target), rtol=0, atol=REFERENCE_ATOL
    )


@pytest.mark.logic
def test_member_resample_audios_parity() -> None:
    """C-20's `resample_audios` member, ported at its inventoried configuration, resamples as its reference kernel."""
    inventory = load_inventory(MEMBERS)
    (member,) = [m for g in inventory.groups for m in g.members if m.name == "resample_audios"]
    assert (member.task, member.backend, member.status) == ("signal.resample", None, "ported")
    assert member.former_defaults == {"lowcut": "None", "order": "4"}
    x = _speech()
    numpy.testing.assert_allclose(
        rs.resample_array(x, 16000, 8000), _kaiser_best(x, 16000, 8000), rtol=0, atol=REFERENCE_ATOL
    )


@pytest.mark.logic
def test_the_output_that_keeps_its_input_class_is_a_new_version() -> None:
    """Stored version 3 results are bare groups, so the class-keeping task and its backend are version 4."""
    assert REGISTRY.spec("signal.resample").version == "4"
    assert {b.version for b in REGISTRY.backends("signal.resample")} == {"4"}


@pytest.mark.logic
def test_the_kernel_data_is_the_kaiser_best_parameters() -> None:
    """The packaged filter parameters are torchaudio's `kaiser_best` ones."""
    assert {k: rs.KERNEL[k] for k in KAISER_BEST} == KAISER_BEST


@pytest.mark.logic
@SLOW
@given(pair=PAIRS, n=st.integers(1, 3000))
def test_duration_preserved_within_one_sample(pair: tuple[int, int], n: int) -> None:
    """The output spans the input's duration to within one output sample."""
    rate, target = pair
    y = rs.resample_array(numpy.ones((1, n)), rate, target)
    assert y.shape == (1, math.ceil(n * target / rate))
    assert abs(y.shape[1] / target - n / rate) < 1 / target


@pytest.mark.logic
@SLOW
@given(pair=PAIRS, fraction=st.floats(0.01, 1.0))
@example(pair=(8000, 11025), fraction=1.0)
def test_passband_within_design_ripple(pair: tuple[int, int], fraction: float) -> None:
    """A tone up to the pass-band edge keeps unit gain to within the design's ripple."""
    rate, target = pair
    f = fraction * rs.passband_edge(rate, target)
    y = rs.resample_array(_tone(rate, f), rate, target)[0]
    amplitude = _tone_amplitude(y[_interior(rate, target, y.size)], target, f)
    assert abs(20 * math.log10(amplitude)) <= rs.design_bounds()[0]


def _residual(rate: int, target: int, f: float) -> float:
    """Largest interior deviation of the resampled tone from the ideal sine sampled at `m / target`."""
    y = rs.resample_array(_tone(rate, f), rate, target)[0]
    ideal = numpy.sin(2 * numpy.pi * f * numpy.arange(y.size) / target)
    window = _interior(rate, target, y.size)
    return float(numpy.abs(y[window] - ideal[window]).max())


@pytest.mark.logic
@SLOW
@given(pair=PAIRS, fraction=st.floats(0.01, 1.0))
def test_passband_tone_matches_ideal_sine(pair: tuple[int, int], fraction: float) -> None:
    """A pass-band tone comes out as the ideal sine at `m / target`: no delay or phase error beyond the design."""
    rate, target = pair
    f = fraction * rs.passband_edge(rate, target)
    in_band, images, rounding = _image_gains(rate, target, f)
    assert _residual(rate, target, f) <= abs(in_band - 1) + images + rounding


@pytest.mark.logic
@SLOW
@given(pair=PAIRS.filter(lambda p: p[1] > p[0]), fraction=st.floats(0.5, 1.0))
def test_upsampling_images_below_design_attenuation(pair: tuple[int, int], fraction: float) -> None:
    """Images of a tone near the input's pass-band edge, above the input's Nyquist, stay within their filter gains."""
    rate, target = pair
    f = fraction * rs.passband_edge(rate, target)
    y = rs.resample_array(_tone(rate, f), rate, target)[0]
    window = _interior(rate, target, y.size)
    in_band, images, rounding = _image_gains(rate, target, f)
    t = numpy.arange(y.size) / target
    tone = y - in_band * numpy.sin(2 * numpy.pi * f * t)
    assert numpy.abs(tone[window]).max() <= images + rounding


@pytest.mark.logic
@SLOW
@given(pair=PAIRS.filter(lambda p: p[1] < p[0]), fraction=st.floats(0.0, 1.0))
@example(pair=(48000, 44100), fraction=0.04020100502512563)
def test_stopband_below_design_attenuation(pair: tuple[int, int], fraction: float) -> None:
    """A tone between the target's Nyquist and the input's stays within the filter's summed gain at its images."""
    rate, target = pair
    f = target / 2 + fraction * (rate / 2 - target / 2) * 0.999
    y = rs.resample_array(_tone(rate, f), rate, target)[0]
    interior = y[_interior(rate, target, y.size)]
    assert numpy.abs(interior).max() <= sum(_image_gains(rate, target, f))


@pytest.mark.logic
@SLOW
@given(pair=PAIRS, seed=st.integers(0, 2**16), gain=st.floats(0.01, 100.0))
def test_channel_order_and_gain_invariance(pair: tuple[int, int], seed: int, gain: float) -> None:
    """Channels resample independently and in order, and the output scales with the input."""
    rate, target = pair
    x = numpy.random.default_rng(seed).standard_normal((3, 600))
    y = rs.resample_array(x, rate, target)
    numpy.testing.assert_array_equal(rs.resample_array(x[::-1], rate, target), y[::-1])
    numpy.testing.assert_allclose(rs.resample_array(gain * x, rate, target), gain * y, rtol=1e-12, atol=1e-12)
    numpy.testing.assert_allclose(rs.resample_array(x[1:2], rate, target), y[1:2], rtol=1e-12, atol=1e-12)


@pytest.mark.logic
def test_handle_returns_a_regular_group_wire_form() -> None:
    """A worker result is the wire form of a regular group at the target rate, channels kept."""
    group = RegularGroup(channels=audio_channels(2), sampling_rate=16000.0, data=numpy.zeros((2, 160), numpy.float32))
    [result] = rs.handle(None, [{"id": "a", "inputs": {"series": group}}], {"target_rate": 8000, "backend_params": {}})
    out: Any = from_wire_form(result["outputs"]["series"])
    assert isinstance(out, RegularGroup) and out.sampling_rate == 8000.0
    assert out.channels == group.channels and out.frames == 80 and out.read().dtype == numpy.float32


@pytest.mark.logic
def test_a_non_integer_input_rate_is_a_content_fault() -> None:
    """A rate with no whole-Hz ratio fails that item, not the batch."""
    group = RegularGroup(channels=audio_channels(1), sampling_rate=16000.5, data=numpy.zeros((1, 16), numpy.float32))
    [result] = rs.handle(None, [{"id": "a", "inputs": {"series": group}}], {"target_rate": 8000})
    assert "error" in result


@pytest.mark.logic
@pytest.mark.parametrize("pair", [(16000, 8000), (8000, 16000), (16000, 16000)], ids=lambda p: f"{p[0]}-{p[1]}")
def test_a_series_without_samples_is_a_content_fault(pair: tuple[int, int], refused: Refused) -> None:
    """A zero-frame series is refused as content, whether or not the rate changes."""
    empty = RegularGroup(channels=audio_channels(1), sampling_rate=float(pair[0]), data=numpy.zeros((1, 0), "f4"))
    assert isinstance(refused(rs, {"target_rate": pair[1]}, series=empty), ContentFault)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.resample::", "numpy-sinc::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()


@pytest.mark.logic
@pytest.mark.parametrize("pair", ALL_PAIRS, ids=lambda p: f"{p[0]}-{p[1]}")
def test_realised_gain_within_design_bounds(pair: tuple[int, int]) -> None:
    """The taps hold `design_bounds()` ripple to `passband_edge` and its stop-band level above the edge's mirror."""
    rate, target = pair
    up, down = _ratio(rate, target)
    h = rs.design(up, down).taps / up
    gain = numpy.abs(numpy.fft.rfft(h, 1 << 21))
    freq = numpy.arange(gain.size) / (1 << 21) * rate * up
    ripple_db, stopband_db = rs.design_bounds()
    edge = rs.passband_edge(rate, target)
    band = gain[freq <= edge]
    assert max(abs(20 * math.log10(band.max())), abs(20 * math.log10(band.min()))) <= ripple_db
    assert gain[freq >= min(rate, target) - edge].max() <= 10.0 ** (-stopband_db / 20.0)


@pytest.mark.logic
@pytest.mark.parametrize("dtype", [numpy.float32, numpy.float64, numpy.int16])
def test_the_sum_is_float64_and_the_output_float32(dtype: Any) -> None:  # noqa: ANN401
    """Whatever the input's dtype, the worker returns float32 samples equal to the float64 sum rounded once."""
    x = (0.5 * _tone(16000, 3000.0, 800) * (30000 if dtype is numpy.int16 else 1)).astype(dtype)
    group = RegularGroup(channels=audio_channels(1), sampling_rate=16000.0, data=x)
    [result] = rs.handle(None, [{"id": "a", "inputs": {"series": group}}], {"target_rate": 11025, "backend_params": {}})
    data = result["outputs"]["series"]["data"]
    numpy.testing.assert_array_equal(
        data, rs.resample_array(x.astype(numpy.float64), 16000, 11025).astype(numpy.float32)
    )
    assert data.dtype == numpy.float32


@pytest.mark.logic
def test_the_cached_taps_cannot_be_written_to() -> None:
    """The filter shared by every resample at a ratio is read-only, so no caller can change it for the next."""
    taps = rs.design(1, 2).taps
    with pytest.raises(ValueError, match="read-only"):
        taps[0] = 0.0


@pytest.mark.logic
def test_the_filter_of_a_ratio_is_designed_once() -> None:
    """Resampling twice at one ratio designs the filter once."""
    rs.design.cache_clear()
    for _ in range(2):
        rs.resample_array(_tone(22050, 1000.0, 400), 22050, 16000)
    assert (rs.design.cache_info().misses, rs.design.cache_info().hits) == (1, 1)
