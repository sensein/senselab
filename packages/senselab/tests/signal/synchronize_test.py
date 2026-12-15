"""`signal.synchronize`: the `TimeMap` from one series' clock to another's, against planted offsets and drifts."""

import functools
from typing import Any

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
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


@functools.cache
def _world(seed: int = 3) -> Any:  # noqa: ANN401 - a function of time
    """Return a smooth band-limited signal as a function of time in seconds, defined well past `SECONDS`."""
    rng = numpy.random.default_rng(seed)
    fine = 1000.0
    n = int((SECONDS + 10) * fine)
    spectrum = numpy.fft.rfft(rng.standard_normal(n))
    freqs = numpy.fft.rfftfreq(n, 1 / fine)
    spectrum[(freqs < 0.3) | (freqs > 8.0)] = 0
    signal = numpy.fft.irfft(spectrum, n)
    signal /= numpy.abs(signal).max()
    times = numpy.arange(n) / fine
    return lambda t: numpy.interp(t, times, signal)


def _group(values: numpy.ndarray, rate: float = RATE, channels: int = 1) -> RegularGroup:
    info = tuple(ChannelInfo(name=f"c{i}", type="accel", units="g") for i in range(channels))
    return RegularGroup(channels=info, sampling_rate=rate, data=numpy.tile(values.astype(numpy.float32), (channels, 1)))


def _pair(
    offset_s: float = OFFSET_S, drift_ppm: float = DRIFT_PPM, *, step: float | None = None, seconds: int = SECONDS
) -> tuple[RegularGroup, RegularGroup]:
    """Return a reference and an `other` that reads the reference `offset_s` later, drifting by `drift_ppm`.

    `other` at its time `t` is the world at `t + offset_s + drift_ppm * 1e-6 * t`, so its map onto the reference's
    clock is `t + offset_s + drift * t`.
    """
    world = _world()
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


@settings(max_examples=25, deadline=None)
@given(offset_s=st.floats(-3.0, 3.0), drift_ppm=st.floats(-300.0, 300.0))
@pytest.mark.logic
def test_whenever_a_map_is_returned_its_error_is_within_its_uncertainty(offset_s: float, drift_ppm: float) -> None:
    """Over offsets in and out of the search range, a returned map is within its `uncertainty_ns` at both ends."""
    reference, other = _pair(offset_s, drift_ppm, seconds=120)
    params = synchronize.SynchronizeParams(window_s=10.0, max_offset_s=MAX_OFFSET_S)
    try:
        found = synchronize._work({"reference": reference, "other": other}, params)["timemap"]  # noqa: SLF001
    except (ContentFault, UnsupportedInput):
        return
    for t in (0, 120_000_000_000):
        assert abs(found.map(t) - _truth(t, offset_s, drift_ppm)) <= found.uncertainty_ns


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
