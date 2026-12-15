"""`signal.detect_peaks`: one detector, a profile of data per signal type, and values a dataset fits read as slices."""

from pathlib import Path
from typing import Any

import numpy
import pytest
from pydantic import ValidationError
from senselab.signal.tasks import peaks
from senselab.signal.tasks import series as series_helpers
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset_profile import DatasetProfile
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Events
from senselab_core.kernel.signals import ChannelInfo, RegularGroup
from senselab_core.runtime.call import RunConfig, TaskCall
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.planner import plan
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_worker.faults import ContentFault, UnsupportedInput

LOCK_RECORDS = packaged_lock_records("senselab")
NS = 1_000_000_000
STEP_G = 3.9e-3
"""A 12-bit converter at +-8 g."""
ECG_RATE = 250.0
ECG_RR_S = 0.8
STEP_RATE = 50.0
CADENCE_HZ = 1.8
SECONDS = 60
EDGE_S = 2.0
"""Peaks this close to either end of a series are not compared: the filter's start-up reaches them."""
ECG_SLICE = "dataset.fitted.peaks.ecg_rpeak"
STEP_SLICE = "dataset.fitted.peaks.accel_step"


def _ecg(seconds: int = SECONDS) -> tuple[RegularGroup, numpy.ndarray]:
    """Return mV of R waves every 0.8 s from 0.5 s, a T wave after each, baseline wander and noise; and the R times."""
    rng = numpy.random.default_rng(2)
    t = numpy.arange(int(seconds * ECG_RATE)) / ECG_RATE
    beats = numpy.arange(0.5, seconds - 0.5, ECG_RR_S)
    x = 0.5 * numpy.sin(2 * numpy.pi * 0.3 * t) + 0.02 * rng.standard_normal(t.size)
    for b in beats:
        x += numpy.exp(-0.5 * ((t - b) / 0.012) ** 2) + 0.25 * numpy.exp(-0.5 * ((t - b - 0.25) / 0.04) ** 2)
    channel = ChannelInfo(name="ecg", type="ecg", units="mV")
    return RegularGroup(channels=(channel,), sampling_rate=ECG_RATE, data=x.astype(numpy.float32)[None]), beats


def _steps(seconds: int = SECONDS, *, step: float | None = None) -> tuple[RegularGroup, numpy.ndarray]:
    """Return the magnitude, in g, of a walker's acceleration at 1.8 steps/s over gravity; and the step times."""
    rng = numpy.random.default_rng(4)
    t = numpy.arange(int(seconds * STEP_RATE)) / STEP_RATE
    x = 1.0 + 0.5 * numpy.sin(2 * numpy.pi * CADENCE_HZ * t) + 0.01 * rng.standard_normal(t.size)
    if step is not None:
        x = numpy.round(x / step) * step
    peaks_at = (0.25 + numpy.arange(int(seconds * CADENCE_HZ) - 1)) / CADENCE_HZ
    channel = ChannelInfo(name="magnitude", type="accel", units="g")
    return RegularGroup(channels=(channel,), sampling_rate=STEP_RATE, data=x.astype(numpy.float32)[None]), peaks_at


def _detect(run: Run, source: Any, profile: str, fitted: dict[str, Any]) -> tuple[Events, Events]:  # noqa: ANN401
    out = run(peaks, {"profile": profile, "slices": {f"dataset.fitted.peaks.{profile}": fitted}}, series=source)
    assert isinstance(out["peaks"], Events) and isinstance(out["prominences"], Events)
    return out["peaks"], out["prominences"]


def _within_samples(found: Events, planted: numpy.ndarray, rate: float, samples: int) -> bool:
    """Whether the peaks found away from the ends are the planted ones, each within `samples`."""
    got = found.time_ns / NS
    got, want = (v[(v >= EDGE_S) & (v <= SECONDS - EDGE_S)] for v in (got, planted))
    return len(got) == len(want) and bool(numpy.all(numpy.abs(got - want) <= samples / rate))


@pytest.mark.logic
def test_detect_peaks_one_engine_all_profiles(run: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    """R waves and steps go through the one `detect`; the profiles differ in data, with the same fields."""
    calls: list[str] = []
    real = peaks.detect

    def counted(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        calls.append("detect")
        return real(*args, **kwargs)

    monkeypatch.setattr(peaks, "detect", counted)
    ecg, beats = _ecg()
    walking, strides = _steps()
    r_waves, _ = _detect(run, ecg, "ecg_rpeak", {"prominence": 0.1})
    step_events, _ = _detect(run, walking, "accel_step", {"prominence": 0.3})
    assert calls == ["detect", "detect"]
    assert _within_samples(r_waves, beats, ECG_RATE, 2) and _within_samples(step_events, strides, STEP_RATE, 2)
    fields = {name: set(peaks.profile(name)) for name in peaks.PROFILES}
    assert len(fields) == 2 and len({frozenset(f) for f in fields.values()}) == 1
    assert len(REGISTRY.backends("signal.detect_peaks")) == 1


@pytest.mark.logic
def test_peaks_carry_amplitude_and_prominence_of_the_band_limited_series(run: Run) -> None:
    """Each peak's amplitude and prominence are positive, in the series' units, one of each per peak."""
    walking, _ = _steps()
    found, prominent = _detect(run, walking, "accel_step", {"prominence": 0.3})
    assert found.value is not None and prominent.value is not None
    assert len(found.time_ns) == len(prominent.time_ns) == len(found.value) == len(prominent.value) > 0
    assert (prominent.value > 0.3).all() and (found.value > 0).all()
    assert found.value.max() < 1.0, "gravity is not in the band, so the values are the band-limited series'"
    assert found.clock_id == series_helpers.clock_of(walking) and found.time_step_ns == 20_000_000
    assert numpy.array_equal(found.time_ns, prominent.time_ns)


@pytest.mark.logic
def test_a_converter_quantised_walk_gives_the_same_steps(run: Run) -> None:
    """Magnitudes rounded to a 12-bit converter's step still find each step once."""
    walking, strides = _steps(step=STEP_G)
    found, _ = _detect(run, walking, "accel_step", {"prominence": 0.3})
    assert _within_samples(found, strides, STEP_RATE, 2)


@pytest.mark.logic
def test_a_dataset_value_overrides_the_packaged_profile(run: Run) -> None:
    """A fitted `refractory_s` over the cadence's period leaves every second step out."""
    walking, strides = _steps()
    found, _ = _detect(run, walking, "accel_step", {"prominence": 0.3, "refractory_s": 0.7})
    assert len(found.time_ns) <= len(strides) // 2 + 1


@pytest.mark.logic
def test_a_rate_over_the_prior_keeps_the_most_prominent_peaks(run: Run) -> None:
    """At 0.5 peaks a second a minute holds 30: the 30 of the most prominent, each as prominent as any left out."""
    walking, _ = _steps()
    everything, every_prominence = _detect(run, walking, "accel_step", {"prominence": 0.3})
    found, prominent = _detect(run, walking, "accel_step", {"prominence": 0.3, "max_rate_hz": 0.5})
    assert len(found.time_ns) == 30 < len(everything.time_ns)
    assert found.time_ns.tolist() == sorted(found.time_ns.tolist())
    left_out = set(everything.time_ns.tolist()) - set(found.time_ns.tolist())
    assert every_prominence.value is not None and prominent.value is not None
    times, levels = everything.time_ns.tolist(), every_prominence.value.tolist()
    assert prominent.value.min() >= max(p for t, p in zip(times, levels, strict=True) if t in left_out)


@pytest.mark.logic
def test_detect_peaks_profile_by_channel_type(refused: Refused) -> None:
    """The default profile of a channel type is a function of the type; a profile of another type is refused."""
    assert peaks.default_profile("ecg") == "ecg_rpeak" and peaks.default_profile("accel") == "accel_step"
    with pytest.raises(ValueError, match="audio"):
        peaks.default_profile("audio")
    assert peaks.PeaksParams().profile == peaks.default_profile("ecg")
    walking, _ = _steps(seconds=20)
    error = refused(
        peaks,
        {"profile": "ecg_rpeak", "slices": {ECG_SLICE: {"prominence": 0.1}}},
        series=walking,
    )
    assert isinstance(error, UnsupportedInput) and "ecg" in str(error) and "accel" in str(error)
    with pytest.raises(ValidationError, match="speech_syllable"):
        peaks.PeaksParams(profile="speech_syllable")


@pytest.mark.logic
def test_the_declared_slice_is_named_by_the_params_profile() -> None:
    """The task declares one slice, filled from `profile`: refit of one profile rekeys only its readers."""
    spec = REGISTRY.spec("signal.detect_peaks")
    assert spec.profile_slices == ("dataset.fitted.peaks.{profile}",)
    assert spec.resolved_slices({"profile": "accel_step"}) == (STEP_SLICE,)


@pytest.mark.logic
def test_unfitted_peak_value_is_absent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A dataset whose profile has no prominence yet plans the node `Absent(content, unfitted)`; fitted, it runs."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    walking, _ = _steps(seconds=10)
    call = TaskCall(
        task="signal.detect_peaks", task_version="1", inputs={"series": walking}, params={"profile": "accel_step"}
    )

    def planned(prominence: float | None) -> Any:  # noqa: ANN401 - a Plan
        profile = DatasetProfile(name="walk", fitted={"peaks": {"accel_step": {"prominence": prominence}}})
        return plan(call, config=RunConfig(), dataset_profile=profile)

    unfitted = planned(None)
    assert dict(unfitted.absent) == {"call": Absent(cause_class="content", cause="unfitted")}
    assert dict(planned(0.3).absent) == {} and unfitted.hash != planned(0.3).hash
    assert dict(planned(0.3).slice_values["call"]) == {STEP_SLICE: {"prominence": 0.3}}


@pytest.mark.logic
def test_a_profile_value_no_one_fitted_gives_unfitted_outputs(run: Run) -> None:
    """A packaged `null` that the dataset's slice does not give is `Absent(content, unfitted)` on both ports."""
    walking, _ = _steps(seconds=20)
    out = run(peaks, {"profile": "accel_step", "slices": {STEP_SLICE: {}}}, series=walking)
    assert out == {"peaks": peaks.UNFITTED, "prominences": peaks.UNFITTED}


@pytest.mark.logic
def test_a_null_over_a_nested_value_is_unfitted_too(run: Run) -> None:
    """`null` where the packaged profile has a mapping, as at any depth, is unfitted."""
    walking, _ = _steps(seconds=20)
    for fitted in ({"prominence": 0.3, "band": None}, {"prominence": 0.3, "band": {"low_hz": None}}):
        out = run(peaks, {"profile": "accel_step", "slices": {STEP_SLICE: fitted}}, series=walking)
        assert out == {"peaks": peaks.UNFITTED, "prominences": peaks.UNFITTED}


@pytest.mark.logic
def test_a_value_the_profile_does_not_have_is_refused(refused: Refused) -> None:
    """A fitted key that names no value of the profile is a defect of the dataset profile."""
    walking, _ = _steps(seconds=20)
    error = refused(
        peaks, {"profile": "accel_step", "slices": {STEP_SLICE: {"prominence": 0.3, "bandwidth": 1.0}}}, series=walking
    )
    assert isinstance(error, UnsupportedInput) and "bandwidth" in str(error)


@pytest.mark.logic
def test_slices_reach_the_body_only_as_declared(refused: Refused) -> None:
    """The body reads the slices a request sent, by name; one it did not send is a runtime gap, a `LookupError`."""
    walking, _ = _steps(seconds=20)
    error = refused(
        peaks, {"profile": "accel_step", "slices": {"dataset.fitted.other": {"prominence": 0.3}}}, series=walking
    )
    assert isinstance(error, LookupError)
    none_sent = refused(peaks, {"profile": "accel_step"}, series=walking)
    assert isinstance(none_sent, LookupError)


@pytest.mark.logic
def test_a_series_of_several_channels_or_a_band_past_nyquist_is_refused(refused: Refused) -> None:
    """One channel is read, and a band edge at or above the Nyquist frequency cannot be filtered."""
    wide = RegularGroup(
        channels=tuple(ChannelInfo(name=f"a{i}", type="accel", units="g") for i in range(3)),
        sampling_rate=STEP_RATE,
        data=numpy.zeros((3, 600), dtype=numpy.float32),
    )
    params = {"profile": "accel_step", "slices": {STEP_SLICE: {"prominence": 0.3}}}
    error = refused(peaks, params, series=wide)
    assert isinstance(error, UnsupportedInput) and "signal.channels" in str(error)
    slow = RegularGroup(
        channels=(ChannelInfo(name="m", type="accel", units="g"),),
        sampling_rate=4.0,
        data=numpy.zeros((1, 600), dtype=numpy.float32),
    )
    error = refused(peaks, params, series=slow)
    assert isinstance(error, ContentFault) and "Nyquist" in str(error)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.detect_peaks::", "signal.detect_peaks/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
