"""`signal.synchronize`: the `TimeMap` from one series' clock to another's, against planted offsets and drifts."""

import functools
from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab.evaluation.conditions import conditions
from senselab.reference import _robustness_tools as tools
from senselab.signal.tasks import series as series_helpers
from senselab.signal.tasks import synchronize
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.signals import ChannelInfo, RegularGroup
from senselab_core.kernel.time import TimeMap
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_worker.faults import ContentFault, UnsupportedInput

LOCK_RECORDS = packaged_lock_records("senselab")
RATE = 100.0
SECONDS = 600
WINDOW_S = 30.0
MAX_OFFSET_S = 1.0
STEP_NS = 10_000_000
"""One sample at `RATE`, the resolution the estimate is held to."""
OFFSET_S = 0.35
DRIFT_PPM = 150.0
STEP_G = 3.9e-3
"""A 12-bit converter at +-8 g."""


GAIT_HZ = 1.8
SEGMENT_S = 20.0
KINDS = (
    "broadband",
    "locomotion",
    "gait",
    "sine",
    "narrowband",
    "mostly_periodic",
    "slow_tone",
    "metronome",
    "breathing",
    "echo",
    "weak_echo",
)
REPEATING = ("gait", "sine", "narrowband", "slow_tone", "metronome", "breathing", "echo", "weak_echo")


@functools.cache
def _world(seed: int = 3, low: float = 0.3, high: float = 8.0) -> Any:  # noqa: ANN401 - a function of time
    """Return smooth noise of band `low` to `high` Hz as a function of time in seconds, defined well past `SECONDS`."""
    rng = numpy.random.default_rng(seed)
    fine = 1000.0
    n = int((SECONDS + 10) * fine)
    spectrum = numpy.fft.rfft(rng.standard_normal(n))
    freqs = numpy.fft.rfftfreq(n, 1 / fine)
    spectrum[(freqs < low) | (freqs > high)] = 0
    signal = numpy.fft.irfft(spectrum, n)
    signal /= numpy.abs(signal).max()
    times = numpy.arange(n) / fine
    return lambda t: numpy.interp(t, times, signal)


def _tone(hz: float, t: Any) -> Any:  # noqa: ANN401 - times in seconds
    return numpy.sin(2 * numpy.pi * hz * t)


@functools.cache
def _signal(kind: str) -> Any:  # noqa: ANN401 - a function of time
    """Return the signal of `kind` as a function of time: broadband noise, or one that repeats itself.

    `gait` is a 1.8 Hz sine with a little broadband noise, `sine` the sine alone, `narrowband` noise of 1.7 to 1.9 Hz,
    `mostly_periodic` the sine in three of every four 20 s segments and broadband noise in the fourth, `slow_tone` a
    0.6 Hz tone, `metronome` 0.7 Hz with a harmonic, `breathing` 0.25 Hz, `echo` noise and its copy 2 s later and
    `weak_echo` noise and 0.9 of its copy 1.3 s later; `locomotion` is noise of 0.5 to 3 Hz.
    """
    broad = _world()
    table: dict[str, Any] = {
        "broadband": broad,
        "locomotion": _world(5, 0.5, 3.0),
        "narrowband": _world(4, 1.7, 1.9),
        "sine": lambda t: _tone(GAIT_HZ, t),
        "gait": lambda t: _tone(GAIT_HZ, t) + 0.05 * broad(t),
        "slow_tone": lambda t: _tone(0.6, t) + 0.2 * broad(t),
        "metronome": lambda t: _tone(0.7, t) + 0.3 * _tone(1.4, t) + 0.1 * broad(t),
        "breathing": lambda t: _tone(0.25, t) + 0.05 * broad(t),
        "echo": lambda t: broad(t) + broad(t - 2.0),
        "weak_echo": lambda t: broad(t) + 0.9 * broad(t - 1.3),
        "mostly_periodic": lambda t: numpy.where((t // SEGMENT_S) % 4 == 3, broad(t), _tone(GAIT_HZ, t)),
    }
    return table[kind]


def _group(values: numpy.ndarray, rate: float = RATE, channels: int = 1) -> RegularGroup:
    info = tuple(ChannelInfo(name=f"c{i}", type="accel", units="g") for i in range(channels))
    return RegularGroup(channels=info, sampling_rate=rate, data=numpy.tile(values.astype(numpy.float32), (channels, 1)))


def _pair(  # noqa: PLR0913 - one argument per property of the planted pair
    offset_s: float = OFFSET_S,
    drift_ppm: float = DRIFT_PPM,
    *,
    step: float | None = None,
    seconds: int = SECONDS,
    kind: str = "broadband",
) -> tuple[RegularGroup, RegularGroup]:
    """Return a reference and an `other` that reads the reference `offset_s` later, drifting by `drift_ppm`.

    `other` at its time `t` is the world at `t + offset_s + drift_ppm * 1e-6 * t`, so its map onto the reference's
    clock is `t + offset_s + drift * t`.
    """
    world = _signal(kind)
    t = numpy.arange(int(seconds * RATE)) / RATE
    reference, other = world(t), world(t + offset_s + drift_ppm * 1e-6 * t)
    if step is not None:
        reference, other = (numpy.round(v / step) * step for v in (reference, other))
    return _group(reference), _group(other)


def _truth(t_ns: int, offset_s: float = OFFSET_S, drift_ppm: float = DRIFT_PPM) -> int:
    return round(t_ns + offset_s * 1e9 + drift_ppm * 1e-6 * t_ns)


def _sync(run: Run, reference: Any, other: Any, **params: Any) -> TimeMap:  # noqa: ANN401
    given = {"window_s": WINDOW_S, "max_offset_s": MAX_OFFSET_S, **params}
    out = run(synchronize, given, reference=reference, other=other)["timemap"]
    assert isinstance(out, TimeMap)
    return out


@pytest.mark.logic
def test_synchronize_recovers_planted_offset_and_drift(run: Run) -> None:
    """A series that reads the reference 0.35 s late and 150 ppm fast maps back to within a sample, over its length."""
    reference, other = _pair()
    found = _sync(run, reference, other)
    assert found.source == series_helpers.clock_of(other) and found.target == series_helpers.clock_of(reference)
    end_ns = SECONDS * 1_000_000_000
    for t in (0, end_ns // 2, end_ns):
        assert abs(found.map(t) - _truth(t)) < STEP_NS
    assert abs(found.drift_ppm - DRIFT_PPM) < 5.0


@pytest.mark.logic
def test_the_estimate_states_an_uncertainty_that_covers_its_error(run: Run) -> None:
    """The uncertainty is at least one sample and at least the error of the map at either end of the series."""
    reference, other = _pair()
    found = _sync(run, reference, other)
    end_ns = SECONDS * 1_000_000_000
    assert found.uncertainty_ns >= STEP_NS
    assert all(abs(found.map(t) - _truth(t)) <= found.uncertainty_ns for t in (0, end_ns))


@pytest.mark.logic
def test_a_converter_quantised_pair_is_recovered_as_well(run: Run) -> None:
    """Samples rounded to a 12-bit converter's step, as a worn sensor reports them, give the map within a sample."""
    reference, other = _pair(step=STEP_G)
    found = _sync(run, reference, other)
    end_ns = SECONDS * 1_000_000_000
    for t in (0, end_ns):
        assert abs(found.map(t) - _truth(t)) < STEP_NS


@pytest.mark.logic
@pytest.mark.parametrize(("offset_s", "drift_ppm"), [(-0.42, -80.0), (0.0, 0.0), (0.8, 60.0)])
def test_offsets_and_drifts_of_either_sign_are_recovered(run: Run, offset_s: float, drift_ppm: float) -> None:
    """Negative and zero offsets and drifts read back with their signs."""
    reference, other = _pair(offset_s, drift_ppm)
    found = _sync(run, reference, other)
    end_ns = SECONDS * 1_000_000_000
    for t in (0, end_ns):
        assert abs(found.map(t) - _truth(t, offset_s, drift_ppm)) < STEP_NS


@pytest.mark.logic
def test_a_pair_at_different_rates_is_refused(run: Run, refused: Refused) -> None:
    """Rates differ: the cross-correlation is of equal grids, so the caller resamples first."""
    reference, other = _pair(seconds=120)
    slower = _group(other.read()[0, ::2], rate=RATE / 2)
    error = refused(
        synchronize, {"window_s": WINDOW_S, "max_offset_s": MAX_OFFSET_S}, reference=reference, other=slower
    )
    assert isinstance(error, UnsupportedInput) and "resample" in str(error)


@pytest.mark.logic
def test_a_series_of_several_channels_is_refused(refused: Refused) -> None:
    """One channel is correlated; the mean or magnitude of several is `signal.channels`."""
    reference, other = _pair(seconds=120)
    wide = _group(other.read()[0], channels=3)
    error = refused(synchronize, {"window_s": WINDOW_S, "max_offset_s": MAX_OFFSET_S}, reference=reference, other=wide)
    assert isinstance(error, UnsupportedInput) and "signal.channels" in str(error)


@pytest.mark.logic
def test_a_pair_too_short_for_two_windows_is_refused(refused: Refused) -> None:
    """A drift needs two windows apart: a recording of one window plus its search margin has none."""
    reference, other = _pair(seconds=40)
    error = refused(synchronize, {"window_s": WINDOW_S, "max_offset_s": MAX_OFFSET_S}, reference=reference, other=other)
    assert isinstance(error, UnsupportedInput)


@pytest.mark.logic
def test_a_single_window_with_signal_is_not_a_drift(refused: Refused) -> None:
    """A reference that is flat but for one window gives one lag, and a slope needs two."""
    reference, other = _pair(seconds=120)
    data = numpy.zeros(reference.frames)
    width = int(WINDOW_S * RATE)
    data[: width + int(MAX_OFFSET_S * RATE)] = reference.read()[0, : width + int(MAX_OFFSET_S * RATE)]
    error = refused(
        synchronize, {"window_s": WINDOW_S, "max_offset_s": MAX_OFFSET_S}, reference=_group(data), other=other
    )
    assert isinstance(error, ContentFault)


@pytest.mark.logic
def test_a_fractional_sample_offset_is_recovered_below_a_sample(run: Run) -> None:
    """An offset of 35.37 samples reads to a tenth of a sample: the peak of each window is refined between samples."""
    reference, other = _pair(0.3537, 0.0)
    found = _sync(run, reference, other)
    assert abs(found.map(0) - _truth(0, 0.3537, 0.0)) < STEP_NS // 10


@pytest.mark.logic
@pytest.mark.parametrize("offset_s", [2.5, 1.2, -1.7])
def test_a_lag_beyond_the_search_range_is_refused_not_mapped(refused: Refused, offset_s: float) -> None:
    """Series 2.5 s, 1.2 s or -1.7 s apart match nowhere within 1 s: no window counts, and the error names the range."""
    reference, other = _pair(offset_s, 0.0)
    error = refused(synchronize, {"window_s": WINDOW_S, "max_offset_s": MAX_OFFSET_S}, reference=reference, other=other)
    assert isinstance(error, ContentFault) and "max_offset_s" in str(error)


@pytest.mark.logic
def test_a_pair_whose_lags_cross_the_search_bound_maps_by_the_windows_inside_it() -> None:
    """A drift that carries the lag out of range part way maps by the windows still inside, within its bound."""
    reference, other = _pair(0.9, 600.0, seconds=300)
    params = synchronize.SynchronizeParams(window_s=WINDOW_S, max_offset_s=MAX_OFFSET_S)
    found = synchronize._work({"reference": reference, "other": other}, params)["timemap"]  # noqa: SLF001
    for t in (0, 150_000_000_000):
        assert abs(found.map(t) - _truth(t, 0.9, 600.0)) <= found.uncertainty_ns


@pytest.mark.logic
@pytest.mark.parametrize(("noise_share", "accepted"), [(0.5, True), (5.0, False)])
def test_windows_that_match_less_than_the_floor_do_not_count(noise_share: float, accepted: bool) -> None:
    """Noise of `noise_share` times the signal's variance leaves a correlation of 0.82 or 0.41; the floor is between."""
    reference, other = _pair(seconds=120)
    noise = (
        numpy.random.default_rng(5).standard_normal(other.frames) * numpy.sqrt(noise_share) * float(other.read().std())
    )
    noisy = _group(other.read()[0] + noise)
    params = synchronize.SynchronizeParams(window_s=10.0, max_offset_s=MAX_OFFSET_S)
    if accepted:
        synchronize._work({"reference": reference, "other": noisy}, params)  # noqa: SLF001
    else:
        with pytest.raises(ContentFault, match="max_offset_s"):
            synchronize._work({"reference": reference, "other": noisy}, params)  # noqa: SLF001
    assert 0.41 < synchronize.MIN_CORRELATION < 0.82


def _honest(kind: str, offset_s: float, drift_ppm: float, seconds: int = 120, window_s: float = 10.0) -> TimeMap | None:
    """Synchronise the planted pair and return its map, or None when it is refused; a map must hold its bound."""
    reference, other = _pair(offset_s, drift_ppm, seconds=seconds, kind=kind)
    params = synchronize.SynchronizeParams(window_s=window_s, max_offset_s=MAX_OFFSET_S)
    try:
        found = synchronize._work({"reference": reference, "other": other}, params)["timemap"]  # noqa: SLF001
    except (ContentFault, UnsupportedInput):
        return None
    for t in (0, seconds * 1_000_000_000):
        assert abs(found.map(t) - _truth(t, offset_s, drift_ppm)) <= found.uncertainty_ns, (kind, offset_s)
    assert isinstance(found, TimeMap)
    return found


@settings(max_examples=40, deadline=None)
@given(kind=st.sampled_from(KINDS), offset_s=st.floats(-3.0, 3.0), drift_ppm=st.floats(-300.0, 300.0))
@pytest.mark.logic
def test_whenever_a_map_is_returned_its_error_is_within_its_uncertainty(
    kind: str, offset_s: float, drift_ppm: float
) -> None:
    """Over broadband, periodic and narrowband signals and offsets in and out of range, a map holds its bound."""
    _honest(kind, offset_s, drift_ppm)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("kind", "offset_s"),
    [("gait", 1.2), ("sine", 1.2), ("narrowband", 1.2), ("narrowband", 2.5), ("gait", 2.5), ("mostly_periodic", 1.2)],
)
def test_a_period_apart_alias_in_range_is_not_taken_for_a_lag_out_of_range(kind: str, offset_s: float) -> None:
    """A lag past `max_offset_s` of a periodic signal has an alias in range: no map, or one within its bound."""
    _honest(kind, offset_s, 0.0, seconds=300, window_s=WINDOW_S)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("kind", "offset_s", "max_offset_s"),
    [
        ("gait", 1.2, 1.0),
        ("sine", 1.2, 1.0),
        ("narrowband", 1.2, 1.0),
        ("gait", 2.5, 1.0),
        ("slow_tone", 1.5, 1.0),
        ("slow_tone", 3.0, 1.0),
        ("metronome", 1.2, 1.0),
        ("metronome", 3.0, 1.0),
        ("breathing", 3.0, 2.0),
        ("echo", 1.2, 1.0),
        ("weak_echo", 1.2, 1.0),
    ],
)
def test_a_signal_that_repeats_itself_is_too_periodic_to_align(
    kind: str, offset_s: float, max_offset_s: float, refused: Refused
) -> None:
    """Repeats shorter and longer than the search range, and a delayed echo, are refused, and the error says why."""
    reference, other = _pair(offset_s, 0.0, kind=kind)
    error = refused(synchronize, {"window_s": WINDOW_S, "max_offset_s": max_offset_s}, reference=reference, other=other)
    assert isinstance(error, ContentFault) and "max_offset_s" in str(error) and "periodic" in str(error)


@pytest.mark.logic
@pytest.mark.parametrize("kind", ["gait", "sine", "slow_tone", "echo"])
def test_a_periodic_signal_is_refused_in_range_too(kind: str, refused: Refused) -> None:
    """A lag of a periodic signal is known only to a period, so correlation does not resolve it even in range."""
    reference, other = _pair(0.35, 0.0, kind=kind)
    error = refused(synchronize, {"window_s": WINDOW_S, "max_offset_s": MAX_OFFSET_S}, reference=reference, other=other)
    assert isinstance(error, ContentFault) and "periodic" in str(error)


@pytest.mark.logic
def test_a_mostly_periodic_signal_is_mapped_by_its_aperiodic_windows() -> None:
    """Windows in the noise segments are unambiguous and map the pair; those in the periodic ones are left out."""
    found = _honest("mostly_periodic", 0.35, 100.0, seconds=300, window_s=10.0)
    assert found is not None and abs(found.map(0) - _truth(0, 0.35, 100.0)) < STEP_NS


@pytest.mark.logic
def test_windows_without_signal_are_not_evidence(refused: Refused) -> None:
    """A flat reference has no window to correlate: the pair is refused, not mapped by zero."""
    reference, other = _pair(seconds=120)
    flat = _group(numpy.zeros(reference.frames))
    error = refused(synchronize, {"window_s": WINDOW_S, "max_offset_s": MAX_OFFSET_S}, reference=flat, other=other)
    assert isinstance(error, ContentFault)


@pytest.mark.logic
def test_windows_are_read_one_at_a_time() -> None:
    """A long series is read in windows, never whole: no read asks for more than a window plus its search margin."""
    reference, other = _pair(seconds=300)
    reads: list[int] = []

    class Counted(RegularGroup):
        def read(self, start_ns: int | None = None, end_ns: int | None = None, reader: Any = None) -> Any:  # noqa: ANN401
            samples = super().read(start_ns, end_ns, reader)
            reads.append(samples.shape[1])
            return samples

    counted = Counted(channels=other.channels, sampling_rate=RATE, data=other.read())
    params = synchronize.SynchronizeParams(window_s=WINDOW_S, max_offset_s=MAX_OFFSET_S)
    synchronize._work({"reference": reference, "other": counted}, params)  # noqa: SLF001
    assert reads and max(reads) <= int((WINDOW_S + 2 * MAX_OFFSET_S) * RATE)


@pytest.mark.logic
def test_params_have_no_default_window_or_search_range() -> None:
    """The window and the search range are the caller's: neither has a default, and both are positive."""
    with pytest.raises(ValidationError):
        synchronize.SynchronizeParams.model_validate({})
    with pytest.raises(ValidationError):
        synchronize.SynchronizeParams(window_s=0.0, max_offset_s=1.0)
    with pytest.raises(ValidationError):
        synchronize.SynchronizeParams(window_s=30.0, max_offset_s=-1.0)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.synchronize::", "signal.synchronize/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()


@pytest.mark.logic
@pytest.mark.parametrize("kind", ["broadband", "locomotion"])
def test_ordinary_broadband_and_locomotion_band_data_still_map_exactly_in_range(kind: str, run: Run) -> None:
    """Noise of 0.3 to 8 Hz and of the locomotion band 0.5 to 3 Hz, 0.35 s apart and drifting, map within a sample."""
    reference, other = _pair(kind=kind)
    found = _sync(run, reference, other)
    end_ns = SECONDS * 1_000_000_000
    assert all(abs(found.map(t) - _truth(t)) < STEP_NS // 10 for t in (0, end_ns))


@pytest.mark.logic
def test_a_window_whose_own_autocorrelation_has_a_second_lobe_is_not_evidence() -> None:
    """The reference window is tested by itself: a repeat longer than the search range makes its lag a modulus."""
    t = numpy.arange(3000) / RATE
    rng = numpy.random.default_rng(1)
    noise = rng.standard_normal(3400)
    tone = numpy.sin(2 * numpy.pi * 0.6 * numpy.arange(3400) / RATE)
    near = tone + 0.2 * noise
    assert synchronize.window_lag(near[200:3200], near) is None
    assert synchronize.window_lag(noise[200:3200], noise) == pytest.approx(0.0, abs=0.01) and t.size == 3000


@pytest.mark.logic
def test_an_other_series_with_an_echo_the_reference_lacks_is_not_unique() -> None:
    """Two peaks of the cross-correlation, 0.6 s apart, are as good: `other` has a reflection, so no lag is taken."""
    broad = _world()
    t = numpy.arange(3400) / RATE
    reference = broad(t + 5.0)[200:3200]
    other = broad(t + 5.0 + 0.35) + broad(t + 5.0 - 0.25)
    assert synchronize.window_lag(reference, other) is None
    assert synchronize.window_lag(reference, broad(t + 5.0 + 0.35)) is not None


@pytest.mark.logic
def test_what_the_page_of_tried_recordings_says_of_it_is_so(tmp_path: Path, run: Run, refused: Refused) -> None:
    """With the params it is tried with: each recording as both series."""
    root = Path(__file__).resolve().parents[4]
    [tool] = [t for t in tools.tool_ids() if t.task == "signal.synchronize"]
    params, said = dict(tools.params_of(root, tool)), tools.note(root, tool) or ""
    assert f"windows of {params['window_s']:g} s" in said
    held = {}
    for made in conditions("audio"):
        if made.name in ("clean", "stereo", "very_short"):
            wave, rate = soundfile.read(made.make(tmp_path), always_2d=True)
            info = tuple(ChannelInfo(name=f"c{i}", type="mic", units="1") for i in range(wave.shape[1]))
            held[made.name] = RegularGroup(channels=info, sampling_rate=rate, data=wave.T.astype(numpy.float32))
    assert set(tools.sources(root, tool).values()) == {tools.RECORDING} and "twice" in said
    for name, why in {"clean": "too periodic", "stereo": "signal.channels", "very_short": "0 windows"}.items():
        assert why in str(refused(synchronize, params, reference=held[name], other=held[name])), name
    hiss = _group(numpy.random.default_rng(0).standard_normal(5 * 16000), rate=16000.0)
    assert run(synchronize, params, reference=hiss, other=hiss)["timemap"].offset_ns == 0
