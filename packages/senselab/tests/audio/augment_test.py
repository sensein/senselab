"""`audio.augment`: one named change per call, seeded, with the values applied said in `applied`."""

from typing import Any

import numpy
import pytest
from pydantic import ValidationError
from senselab.audio.tasks import augment as ag
from senselab.audio.tasks import reverberate as rv
from senselab_core.kernel._base import Frozen
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.audio_io import READER
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault

LOCK_RECORDS = packaged_lock_records("senselab")
RATE = 8000.0


def _audio(*channels: list[float]) -> Audio:
    return Audio.from_array(numpy.array(channels, dtype=numpy.float32), RATE)


def _run(params: dict[str, Any], audio: Audio) -> dict[str, Any]:
    wired = {p: wire_form(v, READER) if isinstance(v, Frozen) else v for p, v in {"audio": audio}.items()}
    [result] = ag.handle(None, [{"id": "a", "inputs": wired}], {**params, "backend_params": {}})
    assert "error" not in result, result["error"]
    return {port: from_wire_form(form) if isinstance(form, dict) else form for port, form in result["outputs"].items()}


def _refused(params: dict[str, Any], audio: Audio) -> BaseException:
    wired = {p: wire_form(v, READER) if isinstance(v, Frozen) else v for p, v in {"audio": audio}.items()}
    [result] = ag.handle(None, [{"id": "a", "inputs": wired}], {**params, "backend_params": {}})
    assert "outputs" not in result, result["outputs"]
    error = result["error"]
    assert isinstance(error, BaseException)
    return error


def _applied(out: dict[str, Any]) -> dict[str, float]:
    applied = out["applied"]
    assert isinstance(applied, Intervals) and applied.values is not None
    return dict(zip(applied.value_names, applied.values[0], strict=True))


def _slope(x: numpy.ndarray) -> float:
    """Return the log-log slope of the mean periodogram of the rows of `x`, over the middle frequencies."""
    power = numpy.mean(numpy.abs(numpy.fft.rfft(x, axis=1)) ** 2, axis=0)
    freqs = numpy.fft.rfftfreq(x.shape[1], 1.0 / RATE)
    keep = (freqs >= RATE / 16) & (freqs <= RATE / 4)
    return float(numpy.polyfit(numpy.log10(freqs[keep]), numpy.log10(power[keep]), 1)[0])


@pytest.mark.logic
def test_noise_measures_the_stated_snr_over_the_whole_recording() -> None:
    """The added noise, recovered as output less input, has the stated SNR against the whole input."""
    rng = numpy.random.default_rng(7)
    signal = rng.standard_normal((2, 20000)).astype(numpy.float32) * 0.1
    out = _run({"transform": "add_noise", "color": "pink", "snr_db": 5.0, "seed": 3}, _audio(*signal.tolist()))
    added = out["audio"].read().astype(numpy.float64) - signal.astype(numpy.float64)
    snr = 10 * numpy.log10(numpy.mean(signal.astype(numpy.float64) ** 2) / numpy.mean(added**2))
    assert snr == pytest.approx(5.0, abs=0.05)
    assert _applied(out)["snr_db"] == pytest.approx(5.0, abs=0.01)
    assert not numpy.array_equal(added[0], added[1]), "noise is independent per channel"


@pytest.mark.logic
@pytest.mark.parametrize(
    ("color", "slope"),
    [("white", 0.0), ("pink", -1.0), ("brown", -2.0), ("blue", 1.0), ("violet", 2.0)],
)
def test_each_noise_color_has_its_spectral_slope(color: str, slope: float) -> None:
    """Noise added to silence is not allowed, so the color is read from the added noise of a quiet tone."""
    tone = 0.01 * numpy.sin(2 * numpy.pi * 1000 * numpy.arange(32768) / RATE)
    out = _run({"transform": "add_noise", "color": color, "snr_db": 0.0, "seed": 11}, _audio(tone.tolist()))
    added = out["audio"].read()[0].astype(numpy.float64) - tone
    assert _slope(added[None, :]) == pytest.approx(slope, abs=0.35)


@pytest.mark.logic
def test_the_same_seed_gives_the_same_sound() -> None:
    """Two calls with one seed agree sample for sample; another seed differs."""
    signal = _audio([0.1, -0.2, 0.3] * 100)
    params = {"transform": "add_noise", "color": "brown", "snr_db": 10.0, "seed": 42}
    first = _run(params, signal)["audio"].read()
    second = _run(params, signal)["audio"].read()
    other = _run({**params, "seed": 43}, signal)["audio"].read()
    assert numpy.array_equal(first, second)
    assert not numpy.array_equal(first, other)


@pytest.mark.logic
def test_noise_refuses_silence_which_has_no_ratio() -> None:
    """A signal of zero power has no signal-to-noise ratio."""
    error = _refused({"transform": "add_noise", "color": "white", "snr_db": 5.0}, _audio([0.0, 0.0, 0.0]))
    assert isinstance(error, ContentFault) and "silence" in str(error).lower()


@pytest.mark.logic
@pytest.mark.parametrize("seconds", [1, 60])
@pytest.mark.parametrize("color", ["white", "brown"])
def test_noise_has_nothing_below_noise_low_hz_and_the_stated_snr_above_it(color: str, seconds: int) -> None:
    """The ratio counted from 20 Hz up is the one asked for, whatever the length; below, there is no noise."""
    n = int(RATE) * seconds
    tone = (0.1 * numpy.sin(2 * numpy.pi * 500 * numpy.arange(n) / RATE)).astype(numpy.float32)
    out = _run({"transform": "add_noise", "color": color, "snr_db": 10.0, "seed": 1}, _audio(tone.tolist()))
    added = out["audio"].read()[0].astype(numpy.float64) - tone
    power = numpy.abs(numpy.fft.rfft(added)) ** 2
    above = numpy.fft.rfftfreq(n, 1.0 / RATE) >= 20.0
    assert power[~above].sum() < 1e-6 * power[above].sum()
    spectrum = numpy.fft.rfft(added) * above
    heard = numpy.mean(numpy.fft.irfft(spectrum, n) ** 2)
    assert 10 * numpy.log10(numpy.mean(tone.astype(numpy.float64) ** 2) / heard) == pytest.approx(10.0, abs=0.05)


@pytest.mark.logic
def test_noise_low_hz_at_half_the_rate_is_refused() -> None:
    """No noise can lie above half the rate."""
    params = {"transform": "add_noise", "snr_db": 5.0, "noise_low_hz": RATE / 2}
    error = _refused(params, _audio([0.5, -0.5] * 50))
    assert isinstance(error, ContentFault) and "noise_low_hz" in str(error)


@pytest.mark.logic
@pytest.mark.parametrize("share", [0.0, 0.5])
def test_a_clip_whose_rail_is_zero_is_refused(share: float) -> None:
    """A rail of 0 would silence the recording: many zeros and a large share, or silence."""
    samples = [0.0, 0.0, 0.0, 0.5] if share else [0.0, 0.0]
    error = _refused({"transform": "clip", "clip_share": share}, _audio(samples))
    assert isinstance(error, ContentFault) and "clip_share" in str(error)


def _reverberate(audio: Audio, impulse_response: Audio) -> dict[str, Any]:
    wired = {p: wire_form(v, READER) for p, v in {"audio": audio, "impulse_response": impulse_response}.items()}
    [result] = rv.handle(None, [{"id": "a", "inputs": wired}], {"backend_params": {}})
    return result


@pytest.mark.logic
def test_one_sample_impulse_response_changes_nothing() -> None:
    """An impulse response of `[1.0]` leaves every sample and the length as they are."""
    signal = _audio([0.25, -0.5, 0.75, 0.0])
    out = from_wire_form(_reverberate(signal, _audio([1.0]))["outputs"]["audio"])
    assert isinstance(out, Audio) and out.read().tolist() == signal.read().tolist()


@pytest.mark.logic
def test_reverberation_delays_the_input_by_the_impulse_response() -> None:
    """An impulse at sample 2 with `[0.5, 1.0]` lands at samples 2 and 3 of each channel, one sample longer."""
    two = _audio([0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0])
    out = from_wire_form(_reverberate(two, _audio([0.5, 1.0]))["outputs"]["audio"])
    assert isinstance(out, Audio)
    numpy.testing.assert_allclose(out.read(), [[0.0, 0.0, 0.5, 1.0, 0.0], [0.0, 0.5, 1.0, 0.0, 0.0]], atol=1e-7)


@pytest.mark.logic
def test_each_channel_is_convolved_with_its_own_channel_of_the_impulse_response() -> None:
    """An impulse in both channels gives each its own response, `[0.5, 1.0]` and `[0.0, 2.0]`, one sample later."""
    out = from_wire_form(
        _reverberate(_audio([0.0, 1.0], [0.0, 1.0]), _audio([0.5, 1.0], [0.0, 2.0]))["outputs"]["audio"]
    )
    assert isinstance(out, Audio)
    numpy.testing.assert_allclose(out.read(), [[0.0, 0.5, 1.0], [0.0, 0.0, 2.0]], atol=1e-7)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("impulse_response", "said"),
    [
        (Audio.from_array(numpy.ones((1, 4), dtype=numpy.float32), 16000.0), "16000"),
        (_audio([1.0], [1.0], [1.0]), "3 channels and the recording 2"),
    ],
    ids=["rate", "channels"],
)
def test_an_impulse_response_that_does_not_fit_is_refused(impulse_response: Audio, said: str) -> None:
    """Another rate, and channels that are neither one nor the recording's, are content faults."""
    error = _reverberate(_audio([0.5, -0.5], [0.5, 0.5]), impulse_response)["error"]
    assert isinstance(error, ContentFault) and said in str(error)


@pytest.mark.logic
def test_gain_and_polarity_keep_length_and_clock() -> None:
    """+6.02 dB doubles the samples; polarity negates them; neither moves a sample in time."""
    signal = _audio([0.25, -0.5])
    gained = _run({"transform": "gain", "gain_db": 6.0206}, signal)
    numpy.testing.assert_allclose(gained["audio"].read(), 10 ** (6.0206 / 20) * signal.read(), rtol=1e-6)
    flipped = _run({"transform": "polarity"}, signal)
    assert flipped["audio"].read().tolist() == [[-0.25, 0.5]]
    assert flipped["audio"].anchor == signal.anchor and _applied(flipped)["polarity"] == -1.0


@pytest.mark.logic
def test_clipping_holds_the_stated_share_at_the_rail() -> None:
    """About one sample in five ends at the largest absolute value, and none exceeds it."""
    rng = numpy.random.default_rng(1)
    signal = rng.standard_normal(20000).astype(numpy.float32)
    out = _run({"transform": "clip", "clip_share": 0.2}, _audio(signal.tolist()))
    changed = out["audio"].read()[0].astype(numpy.float64)
    rail = numpy.abs(changed).max()
    assert numpy.abs(changed).mean() <= rail and (numpy.abs(changed) == rail).mean() == pytest.approx(0.2, abs=0.01)
    assert _applied(out)["clip_share"] == pytest.approx(0.2, abs=0.01)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("samples", "expected"),
    [(1, [0.0, 0.0, 0.0, 1.0, 0.0]), (-2, [1.0, 0.0, 0.0, 0.0, 0.0])],
)
def test_shift_moves_content_and_fills_with_zeros(samples: int, expected: list[float]) -> None:
    """One sample later puts the impulse at 3; two earlier puts it at 0, with zeros at the far end."""
    out = _run({"transform": "shift", "shift_s": samples / RATE}, _audio([0.0, 0.0, 1.0, 0.0, 0.0]))
    assert out["audio"].read().tolist() == [expected]
    assert _applied(out)["shift_samples"] == pytest.approx(samples)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("params", "said"),
    [
        ({"transform": "clip"}, "clip_share"),
        ({"transform": "shift"}, "shift_s"),
    ],
)
def test_clip_and_shift_take_their_own_setting(params: dict[str, Any], said: str) -> None:
    """`clip` and `shift` refuse a call without their setting, instead of doing nothing."""
    with pytest.raises(ValidationError, match=said):
        ag.AugmentParams.model_validate(params)


@pytest.mark.logic
def test_clip_share_zero_leaves_the_input_and_reports_zero() -> None:
    """A share of 0 holds no sample above the rail, so nothing changes and none is reported clipped."""
    signal = _audio([0.25, -0.5, 0.75, 0.0])
    out = _run({"transform": "clip", "clip_share": 0.0}, signal)
    assert out["audio"].read().tolist() == signal.read().tolist()
    assert _applied(out)["clip_share"] == 0.0


@pytest.mark.logic
def test_colored_noise_on_one_sample_is_refused() -> None:
    """One sample has only 0 Hz, below `noise_low_hz`, so no noise power can be made."""
    error = _refused({"transform": "add_noise", "color": "pink", "snr_db": 5.0}, _audio([0.5]))
    assert isinstance(error, ContentFault) and "pink" in str(error) and "longer" in str(error)


@pytest.mark.logic
@pytest.mark.parametrize("snr_db", [10000.0, -10000.0])
def test_snr_db_beyond_the_representable_range_is_refused(snr_db: float) -> None:
    """An `snr_db` whose scale overflows or underflows gives a `ContentFault` naming the value."""
    error = _refused({"transform": "add_noise", "color": "white", "snr_db": snr_db}, _audio([0.5, -0.25]))
    assert isinstance(error, ContentFault) and str(snr_db) in str(error)


@pytest.mark.logic
@pytest.mark.parametrize("gain_db", [10000.0, -10000.0])
def test_gain_db_with_a_factor_out_of_range_is_refused(gain_db: float) -> None:
    """A `gain_db` whose factor overflows or underflows to zero gives a `ContentFault` naming the value."""
    error = _refused({"transform": "gain", "gain_db": gain_db}, _audio([0.5, -0.25]))
    assert isinstance(error, ContentFault) and str(gain_db) in str(error)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("params", "said"),
    [
        ({"transform": "add_noise", "color": "white"}, "snr_db"),
        ({"transform": "gain", "gain_db": 1.0, "snr_db": 5.0}, "snr_db"),
        ({"transform": "reverberate"}, "transform"),
        ({"transform": "gain"}, "gain_db"),
        ({}, "transform"),
        ({"transform": "gain", "gain_db": 1.0, "noise_low_hz": 50.0}, "noise_low_hz"),
        ({"transform": "clip", "clip_share": 1.0}, "clip_share"),
        ({"transform": "shift", "shift_s": 0.1, "gain_db": 1.0}, "gain_db"),
        ({"transform": "gain", "seed": -1}, "seed"),
    ],
)
def test_settings_of_another_transform_are_refused_by_name(params: dict[str, Any], said: str) -> None:
    """Each transform takes only its own settings; a setting of another is named, not ignored."""
    with pytest.raises(ValidationError, match=said):
        ag.AugmentParams.model_validate(params)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(
            ("audio.augment::", "audio.augment/numpy::", "audio.reverberate::", "audio.reverberate/numpy::")
        )
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
