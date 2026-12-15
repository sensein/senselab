"""`signal.detect_peaks`: one detector, a profile of data per signal type, and values a dataset fits read as slices."""

from pathlib import Path
from typing import Any

import numpy
import pytest
from pydantic import ValidationError
from senselab.signal.tasks import filter as flt
from senselab.signal.tasks import peaks
from senselab.signal.tasks import series as series_helpers
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset_profile import DatasetProfile
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Events
from senselab_core.kernel.signals import ChannelInfo, RegularGroup
from senselab_core.runtime.call import RunConfig, TaskCall
from senselab_core.runtime.keys import InvalidProfileSlice, MissingProfileSlice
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
def test_detect_peaks_one_engine_all_profiles(run: Run) -> None:
    """R waves and steps are `detect` over a profile's values: the task adds nothing of its own per profile."""
    cases = [(_ecg(), "ecg_rpeak", 0.1, ECG_RATE), (_steps(), "accel_step", 0.3, STEP_RATE)]
    for (source, planted), name, prominence, rate in cases:
        found, _ = _detect(run, source, name, {"prominence": prominence})
        assert _within_samples(found, planted, rate, 2)
        index = _blocked(source, name, prominence, source.frames)[0]
        assert found.time_ns.tolist() == [series_helpers.ns_at(int(i), rate) for i in index]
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


def _planned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fitted: Any) -> Any:  # noqa: ANN401 - a Plan
    """Plan `signal.detect_peaks`, accel_step profile, over a dataset whose `fitted.peaks.accel_step` is `fitted`."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    walking, _ = _steps(seconds=10)
    call = TaskCall(
        task="signal.detect_peaks", task_version="1", inputs={"series": walking}, params={"profile": "accel_step"}
    )
    profile = DatasetProfile(name="walk", fitted={"peaks": {"accel_step": fitted}})
    return plan(call, config=RunConfig(), dataset_profile=profile)


@pytest.mark.logic
def test_unfitted_peak_value_is_absent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A dataset whose profile has a null prominence plans the node `Absent(content, unfitted)`; fitted, it runs."""
    unfitted = _planned(tmp_path, monkeypatch, {"prominence": None})
    assert dict(unfitted.absent) == {"call": Absent(cause_class="content", cause="unfitted")}
    fitted = _planned(tmp_path, monkeypatch, {"prominence": 0.3})
    assert dict(fitted.absent) == {} and unfitted.hash != fitted.hash
    assert dict(fitted.slice_values["call"]) == {STEP_SLICE: {"prominence": 0.3}}
    nested = _planned(tmp_path, monkeypatch, {"prominence": 0.3, "band": {"low_hz": None}})
    assert dict(nested.absent) == dict(unfitted.absent)


@pytest.mark.logic
@pytest.mark.parametrize("fitted", [{}, {"band": {"low_hz": 1.0}}, {"refractory_s": 0.3}])
def test_a_dataset_slice_that_leaves_the_prominence_out_is_refused_at_plan_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fitted: Any,  # noqa: ANN401 - a fitted mapping
) -> None:
    """No job is planned for a dataset that does not say its prominence, null or a number: the plan refuses it once."""
    with pytest.raises(
        MissingProfileSlice, match=r"signal\.detect_peaks.*dataset\.fitted\.peaks\.accel_step.*prominence"
    ):
        _planned(tmp_path, monkeypatch, fitted)


@pytest.mark.logic
def test_an_entry_the_profile_does_not_have_is_refused_at_plan_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A key that names no value of the profile is one refusal at plan time, not an error per item at run time."""
    with pytest.raises(InvalidProfileSlice, match="bogus"):
        _planned(tmp_path, monkeypatch, {"prominence": 0.3, "bogus": 1.0})
    with pytest.raises(InvalidProfileSlice, match="low_hz|hz_low"):
        _planned(tmp_path, monkeypatch, {"prominence": 0.3, "band": {"hz_low": 1.0}})


@pytest.mark.logic
def test_a_dataset_value_over_a_packaged_one_plans_and_a_null_there_is_unfitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An override the profile has is accepted; a null for a value that is packaged is unfitted as well."""
    assert dict(_planned(tmp_path, monkeypatch, {"prominence": 0.3, "refractory_s": 0.3}).absent) == {}
    assert dict(_planned(tmp_path, monkeypatch, {"prominence": 0.3, "refractory_s": None}).absent) != {}


@pytest.mark.logic
def test_an_unfitted_value_that_reaches_the_body_is_a_content_fault(refused: Refused) -> None:
    """Plan-time absence keeps an unfitted value from a body; one that arrives anyway is refused, never run."""
    walking, _ = _steps(seconds=20)
    for fitted in ({"prominence": None}, {"prominence": 0.3, "band": {"low_hz": None}}):
        error = refused(peaks, {"profile": "accel_step", "slices": {STEP_SLICE: fitted}}, series=walking)
        assert isinstance(error, ContentFault) and "unfitted" in str(error)


@pytest.mark.logic
def test_the_body_checks_the_slice_as_the_plan_does(refused: Refused) -> None:
    """A body called without a plan has the same check: a missing prominence and an unknown key are refused."""
    walking, _ = _steps(seconds=20)
    missing = refused(peaks, {"profile": "accel_step", "slices": {STEP_SLICE: {}}}, series=walking)
    assert isinstance(missing, LookupError) and "prominence" in str(missing)
    unknown = refused(
        peaks, {"profile": "accel_step", "slices": {STEP_SLICE: {"prominence": 0.3, "bogus": 1}}}, series=walking
    )
    assert isinstance(unknown, ValueError) and "bogus" in str(unknown)


def _pulses(seconds: int) -> RegularGroup:
    """Return identical pulses every 200 samples at 250 Hz, noise-free: every peak the same height."""
    t = (numpy.arange(int(seconds * ECG_RATE)) % 200 - 100) / ECG_RATE
    x = numpy.exp(-0.5 * (t / 0.012) ** 2)
    return RegularGroup(
        channels=(ChannelInfo(name="ecg", type="ecg", units="mV"),),
        sampling_rate=ECG_RATE,
        data=x.astype(numpy.float32)[None],
    )


def _blocked(group: RegularGroup, name: str, prominence: float, block: int) -> tuple[Any, Any, Any]:
    data = group.read()[0].astype(numpy.float64)
    values = {**peaks.profile(name), "prominence": prominence}
    return peaks.detect(lambda a, b: data[a:b], data.size, group.sampling_rate, values, block=block)


@pytest.mark.logic
@pytest.mark.parametrize("block", [2000, 1999, 3001])
@pytest.mark.parametrize("kind", ["jittered", "tied"])
def test_blocks_with_a_halo_give_the_whole_series_result(kind: str, block: int) -> None:
    """Peaks, amplitudes and prominences read in blocks equal the whole series', ties and block edges too."""
    group = _ecg()[0] if kind == "jittered" else _pulses(SECONDS)
    whole = _blocked(group, "ecg_rpeak", 0.1, group.frames)
    blocked = _blocked(group, "ecg_rpeak", 0.1, block)
    assert len(whole[0]) > 0 and whole[0].tolist() == blocked[0].tolist()
    assert numpy.allclose(whole[1], blocked[1], rtol=1e-6) and numpy.allclose(whole[2], blocked[2], rtol=1e-6)


@pytest.mark.logic
def test_blocks_of_a_slow_band_give_the_whole_series_result() -> None:
    """A 0.5 Hz lower edge settles over many seconds; its halo is that long, and blocks of 16 s still agree."""
    walking, _ = _steps()
    whole = _blocked(walking, "accel_step", 0.3, walking.frames)
    blocked = _blocked(walking, "accel_step", 0.3, 800)
    assert len(whole[0]) > 50 and whole[0].tolist() == blocked[0].tolist()
    assert numpy.allclose(whole[2], blocked[2], rtol=1e-6)


@pytest.mark.logic
@pytest.mark.parametrize(("over", "reach_s"), [({}, 0.0), ({"wlen_s": 10.0}, 5.0), ({"wlen_s": 20.0}, 10.0)])
def test_the_halo_covers_the_filter_and_the_prominence_window(over: dict[str, float], reach_s: float) -> None:
    """A block is read with the filter's settling and half the prominence window either side of its core."""
    values = {**peaks.profile("ecg_rpeak"), "prominence": 0.1, **over}
    settle = flt.settle_samples(ECG_RATE, "bandpass", (5.0, 15.0), None, 10**7)
    assert peaks.halo_samples(ECG_RATE, values, 10**7) >= settle + int(reach_s * ECG_RATE)


def _beats(seconds: int, period: int, rise: float) -> RegularGroup:
    """Return identical beats every `period` samples at 250 Hz, each `rise` taller than the last: ties when it is 0."""
    n = int(seconds * ECG_RATE)
    beat = numpy.arange(n) // period
    t = (numpy.arange(n) % period - period // 2) / ECG_RATE
    x = (1.0 + rise * beat) * numpy.exp(-0.5 * (t / 0.012) ** 2)
    return RegularGroup(
        channels=(ChannelInfo(name="ecg", type="ecg", units="mV"),),
        sampling_rate=ECG_RATE,
        data=x.astype(numpy.float32)[None],
    )


BLOCKS = [900, 990, 997, 4096, 20000, 65536]


@pytest.mark.logic
@pytest.mark.parametrize("block", BLOCKS)
@pytest.mark.parametrize(("period", "rise"), [(45, 1e-4), (45, 0.0), (30, 0.0)])
def test_chains_of_rising_and_of_tied_maxima_select_as_the_whole_series_does(
    period: int, rise: float, block: int
) -> None:
    """Beats under the refractory period, rising or tied, some on block edges (900 and 990), pick the whole's peaks."""
    group = _beats(300, period, rise)
    whole = _blocked(group, "ecg_rpeak", 0.01, group.frames)
    blocked = _blocked(group, "ecg_rpeak", 0.01, block)
    assert len(whole[0]) > 500 and whole[0].tolist() == blocked[0].tolist()
    assert numpy.allclose(whole[2], blocked[2], rtol=1e-6)


@pytest.mark.logic
def test_the_refractory_period_is_applied_among_the_peaks_that_pass_the_prominence() -> None:
    """A peak too low to pass the prominence removes no neighbour, and the taller of two close ones that pass stays."""
    t = numpy.arange(2500) / ECG_RATE
    x = numpy.zeros(2500)
    for centre, height in ((2.0, 1.0), (2.1, 0.5), (4.0, 0.02), (4.1, 1.5), (6.0, 1.0), (6.1, 1.2)):
        x += height * numpy.exp(-0.5 * ((t - centre) / 0.012) ** 2)
    group = RegularGroup(
        channels=(ChannelInfo(name="ecg", type="ecg", units="mV"),),
        sampling_rate=ECG_RATE,
        data=x.astype(numpy.float32)[None],
    )
    index = _blocked(group, "ecg_rpeak", 0.05, group.frames)[0] / ECG_RATE
    assert numpy.allclose(index[[0, 1, 2]], [2.0, 4.1, 6.1], atol=0.02) and len(index) == 3


@pytest.mark.logic
def test_a_value_of_the_wrong_kind_is_refused(refused: Refused) -> None:
    """A mapping where the profile has a number, and a number where it has a mapping, are refused."""
    walking, _ = _steps(seconds=20)
    for fitted in ({"prominence": 0.3, "refractory_s": {"x": 1}}, {"prominence": 0.3, "band": 5.0}):
        error = refused(peaks, {"profile": "accel_step", "slices": {STEP_SLICE: fitted}}, series=walking)
        assert isinstance(error, ValueError)


@pytest.mark.logic
def test_peaks_of_one_height_are_ordered_by_position() -> None:
    """Of two equal peaks under the spacing the earlier stays, and a height within float32's step is equal."""
    index = numpy.array([100, 130, 400, 430])
    height = numpy.array([1.0, 1.0 + 1e-9, 2.0, 2.0])
    assert peaks._spaced(index, height, 50).tolist() == [True, False, True, False]  # noqa: SLF001


@pytest.mark.logic
def test_every_profile_bounds_its_prominence_window() -> None:
    """A profile states `wlen_s`, so a peak's prominence is a local measure and a block can compute it."""
    assert all(peaks.profile(name)["wlen_s"] > peaks.profile(name)["refractory_s"] for name in peaks.PROFILES)


@pytest.mark.logic
def test_the_series_is_read_in_blocks_with_a_halo(monkeypatch: pytest.MonkeyPatch) -> None:
    """No read asks for more than a block and its two halos, however long the series."""
    group = _pulses(240)
    data = group.read()[0].astype(numpy.float64)
    asked: list[int] = []

    def read(a: int, b: int) -> numpy.ndarray:
        asked.append(b - a)
        return numpy.asarray(data[a:b])

    values = {**peaks.profile("ecg_rpeak"), "prominence": 0.1}
    peaks.detect(read, data.size, ECG_RATE, values, block=4000)
    halo = peaks.halo_samples(ECG_RATE, values, data.size)
    assert len(asked) > 10 and max(asked) <= 4000 + 2 * halo and max(asked) < data.size // 4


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
