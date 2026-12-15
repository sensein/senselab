"""`signal.filter`: zero-phase Butterworth filters, a notch and a detrend, against known gains."""

import math
from typing import Any

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab.signal.tasks import filter as flt
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.signals import Accelerometry, Audio, ChannelInfo, RegularGroup
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_worker.faults import ContentFault

LOCK_RECORDS = packaged_lock_records("senselab")
RATE = 1000
N = 4000
SLOW = settings(max_examples=15, deadline=None)
INTERIOR = slice(N // 4, -N // 4)
"""The samples away from the edges, where the narrowest stop band (a notch's, about 2 Hz) has settled."""


def _sine(f: float, amplitude: float = 1.0) -> numpy.ndarray:
    return amplitude * numpy.sin(2 * numpy.pi * f * numpy.arange(N) / RATE)


def _audio(*rows: numpy.ndarray) -> Audio:
    return Audio.from_array(numpy.stack(rows).astype(numpy.float32), RATE)


def _amplitude(y: numpy.ndarray, f: float) -> float:
    t = numpy.arange(N) / RATE
    basis = numpy.stack([numpy.cos(2 * numpy.pi * f * t), numpy.sin(2 * numpy.pi * f * t)], axis=1)[INTERIOR]
    coef, *_ = numpy.linalg.lstsq(basis, y[INTERIOR], rcond=None)
    return float(math.hypot(*coef))


def _filtered(run: Run, series: Any, kind: str, cutoff_hz: tuple[float, ...] = (), order: int | None = None) -> Any:  # noqa: ANN401
    params = {"kind": kind, "cutoff_hz": list(cutoff_hz), "order": order}
    return run(flt, params, series=series)["filtered"]


@pytest.mark.logic
def test_a_notch_removes_the_line_frequency_and_keeps_the_rest(run: Run) -> None:
    """A 50 Hz line is attenuated by over 60 dB and a 20 Hz signal passes within 0.1 %."""
    out = _filtered(run, _audio(_sine(50.0, 0.5) + _sine(20.0)), "notch", (50.0,))
    y = out.read()[0].astype(numpy.float64)
    assert _amplitude(y, 50.0) < 0.5e-3 * 0.5
    assert abs(_amplitude(y, 20.0) - 1.0) < 1e-3


@pytest.mark.logic
def test_a_lowpass_passes_below_and_stops_above_its_cutoff(run: Run) -> None:
    """Zero-phase gain is the Butterworth gain squared: flat in the pass band, steep above the cutoff."""
    out = _filtered(run, _audio(_sine(10.0) + _sine(300.0)), "lowpass", (100.0,))
    y = out.read()[0].astype(numpy.float64)
    assert abs(_amplitude(y, 10.0) - 1.0) < 1e-3
    assert _amplitude(y, 300.0) < 1e-3


@pytest.mark.logic
def test_a_highpass_removes_the_offset_and_passes_above_its_cutoff(run: Run) -> None:
    """A constant offset (gravity on an accelerometer axis) goes; a tone above the cutoff stays."""
    x = numpy.stack([1.0 + _sine(40.0, 0.1), 1.0 + 0 * _sine(1.0), 1.0 + _sine(40.0, 0.1)])
    series = Accelerometry.from_group(
        RegularGroup(
            channels=tuple(ChannelInfo(name=n, type="accel", units="g") for n in "xyz"),
            sampling_rate=float(RATE),
            data=x.astype(numpy.float32),
        )
    )
    out = _filtered(run, series, "highpass", (5.0,))
    assert isinstance(out, Accelerometry) and [c.name for c in out.channels] == ["x", "y", "z"]
    y = out.read().astype(numpy.float64)
    assert numpy.abs(y[1, INTERIOR]).max() < 1e-4
    assert abs(_amplitude(y[0], 40.0) - 0.1) < 1e-4


@pytest.mark.logic
def test_a_bandpass_and_a_bandstop_are_complements_at_their_centre(run: Run) -> None:
    """A tone at the centre of the band passes a bandpass and is removed by the bandstop over the same band."""
    series = _audio(_sine(60.0))
    passed = _filtered(run, series, "bandpass", (50.0, 70.0)).read()[0].astype(numpy.float64)
    stopped = _filtered(run, series, "bandstop", (50.0, 70.0)).read()[0].astype(numpy.float64)
    assert abs(_amplitude(passed, 60.0) - 1.0) < 1e-2
    assert _amplitude(stopped, 60.0) < 1e-3


@pytest.mark.logic
def test_the_filter_has_zero_phase(run: Run) -> None:
    """A pulse filtered by a lowpass stays centred on its sample: the response is symmetric about it."""
    pulse = numpy.zeros(N)
    pulse[N // 2] = 1.0
    y = _filtered(run, _audio(pulse), "lowpass", (100.0,)).read()[0]
    centre = N // 2
    assert int(numpy.argmax(y)) == centre
    numpy.testing.assert_allclose(y[centre + 1 : centre + 200], y[centre - 1 : centre - 200 : -1], atol=1e-7)


@pytest.mark.logic
def test_detrend_removes_a_line_and_an_offset(run: Run) -> None:
    """Order 1 removes a ramp and its offset exactly; order 0 removes the mean only."""
    ramp = 3.0 + 0.001 * numpy.arange(N)
    out = _filtered(run, _audio(ramp), "detrend", order=1).read()[0]
    assert numpy.abs(out).max() < 1e-4
    mean_only = _filtered(run, _audio(ramp), "detrend", order=0).read()[0]
    numpy.testing.assert_allclose(mean_only, ramp - ramp.mean(), atol=1e-5)


@pytest.mark.logic
def test_a_series_keeps_its_class_rate_and_channels(run: Run) -> None:
    """The output is the input's class at its rate, one filtered row per channel, in float32."""
    audio = _audio(_sine(10.0), _sine(20.0))
    out = _filtered(run, audio, "lowpass", (100.0,))
    assert isinstance(out, Audio) and out.sampling_rate == RATE and out.channels == audio.channels
    assert out.read().dtype == numpy.float32 and out.read().shape == audio.read().shape


@pytest.mark.logic
@SLOW
@given(seed=st.integers(0, 2**16), gain=st.floats(0.1, 10.0), kind=st.sampled_from(["lowpass", "highpass", "notch"]))
def test_the_filter_is_linear_and_acts_on_each_channel_alone(seed: int, gain: float, kind: str) -> None:
    """Scaling the input scales the output; a channel filtered alone equals that row of the filtered pair."""
    cutoff = (50.0,) if kind == "notch" else (100.0,)
    x = numpy.random.default_rng(seed).standard_normal((2, N))
    both = flt.filtered(x, RATE, kind, cutoff, None)
    numpy.testing.assert_allclose(flt.filtered(gain * x, RATE, kind, cutoff, None), gain * both, rtol=1e-9, atol=1e-9)
    numpy.testing.assert_allclose(flt.filtered(x[1:], RATE, kind, cutoff, None), both[1:], rtol=1e-12, atol=1e-12)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("kind", "cutoff_hz", "order"),
    [
        ("lowpass", (), None),
        ("lowpass", (10.0, 20.0), None),
        ("highpass", (-1.0,), None),
        ("bandpass", (10.0,), None),
        ("bandpass", (20.0, 10.0), None),
        ("bandstop", (10.0, 10.0), None),
        ("notch", (50.0, 60.0), None),
        ("detrend", (10.0,), None),
        ("lowpass", (10.0,), 0),
        ("detrend", (), -1),
    ],
)
def test_a_cutoff_count_or_order_the_kind_cannot_take_is_refused_at_params(
    kind: str, cutoff_hz: tuple[float, ...], order: int | None
) -> None:
    """Each kind takes one cutoff, two ascending ones or none, all positive, and an order it can design."""
    with pytest.raises(ValidationError):
        flt.FilterParams(kind=kind, cutoff_hz=cutoff_hz, order=order)


@pytest.mark.logic
def test_a_cutoff_at_or_above_nyquist_is_a_content_fault(refused: Refused) -> None:
    """A cutoff the series' rate cannot represent fails the item and names the Nyquist frequency."""
    error = refused(flt, {"kind": "lowpass", "cutoff_hz": [500.0], "order": None}, series=_audio(_sine(10.0)))
    assert isinstance(error, ContentFault) and "Nyquist" in str(error)


@pytest.mark.logic
def test_a_series_too_short_to_filter_is_a_content_fault(refused: Refused) -> None:
    """A series shorter than the zero-phase padding fails the item rather than raising from the filter."""
    short = Audio.from_array(numpy.ones((1, 8), dtype=numpy.float32), RATE)
    error = refused(flt, {"kind": "lowpass", "cutoff_hz": [100.0], "order": None}, series=short)
    assert isinstance(error, ContentFault) and "samples" in str(error)


@pytest.mark.logic
def test_every_kind_has_a_default_order_in_the_packaged_data() -> None:
    """A call that gives no order takes the one `data/filter.yaml` holds for its kind."""
    kinds = {"lowpass", "highpass", "bandpass", "bandstop", "notch", "detrend"}
    assert set(flt.DESIGN["default_order"]) == kinds
    assert flt.default_order("detrend") == 1 and flt.default_order("lowpass") == flt.DESIGN["default_order"]["lowpass"]


@pytest.mark.logic
@pytest.mark.parametrize(("rate", "edges"), [(250.0, (5.0, 15.0)), (50.0, (0.5, 3.0))])
def test_a_filtered_sample_depends_on_no_sample_further_than_the_settle_length(
    rate: float, edges: tuple[float, float]
) -> None:
    """An impulse moves the zero-phase result no further than `settle_samples` either side, to float32's resolution."""
    reach = flt.settle_samples(rate, "bandpass", edges, None, limit=10**7)
    n = 6 * reach
    impulse = numpy.zeros((1, n))
    impulse[0, n // 2] = 1.0
    response = numpy.abs(flt.filtered(impulse, rate, "bandpass", edges, None)[0])
    resolution = float(numpy.finfo(numpy.float32).eps) * response.max()
    outside = numpy.r_[response[: n // 2 - reach], response[n // 2 + reach + 1 :]]
    assert 0 < reach < n // 6 + 1 and outside.max() <= resolution
    assert response[n // 2 - reach // 4 : n // 2 + reach // 4].max() > 100 * resolution


@pytest.mark.logic
def test_the_settle_length_is_at_most_its_limit() -> None:
    """A series shorter than the filter settles in is bounded by its length, not by the impulse response."""
    assert flt.settle_samples(16000.0, "bandpass", (0.5, 3.0), None, limit=500) == 500


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.filter::", "signal.filter/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
