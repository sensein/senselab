"""`signal.synchrony`: lagged correlation of two series on one clock, against circular shifts."""

import math
from typing import Any

import numpy
import pytest
from senselab._api.call import ApiError
from senselab.signal.tasks import synchrony
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import ChannelInfo, RegularGroup, RegularRecording
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_worker.faults import UnsupportedInput

import senselab as sl

LOCK_RECORDS = packaged_lock_records("senselab")
RATE = 100.0


def _group(values: numpy.ndarray, rate: float = RATE, channels: int = 1) -> RegularGroup:
    info = tuple(ChannelInfo(name=f"c{i}", type="accel", units="g") for i in range(channels))
    return RegularGroup(channels=info, sampling_rate=rate, data=numpy.tile(values.astype(numpy.float32), (channels, 1)))


def _rows(out: Intervals) -> list[dict[str, float]]:
    assert out.values is not None
    return [dict(zip(out.value_names, row, strict=True)) for row in out.values.tolist()]


def _best(rows: list[dict[str, float]]) -> dict[str, float]:
    finite = [row for row in rows if not math.isnan(row["r"])]
    assert finite
    return max(finite, key=lambda row: row["r"])


@pytest.mark.logic
def test_second_leading_by_three_samples_peaks_at_lag_three(run: Run) -> None:
    """`second` shows the pattern three samples earlier: the highest correlation is at lag +3, near 1."""
    pattern = numpy.random.default_rng(1).standard_normal(200)
    out = run(
        synchrony,
        {"max_lag_s": 0.05, "n_surrogates": 20},
        first=_group(pattern),
        second=_group(numpy.roll(pattern, -3)),
    )
    rows = _rows(out["synchrony"])
    assert len(rows) == 11 and rows[0]["lag_samples"] == -5.0 and rows[-1]["lag_samples"] == 5.0
    best = _best(rows)
    assert best["lag_samples"] == 3.0 and best["lag_s"] == pytest.approx(0.03) and best["r"] == pytest.approx(1.0)
    assert best["pairs"] == 197.0
    assert all(row["seed"] == 0.0 for row in rows)


@pytest.mark.logic
def test_second_lagging_by_four_samples_peaks_at_lag_minus_four(run: Run) -> None:
    """`second` shows the pattern four samples later: the highest correlation is at lag -4, near 1."""
    pattern = numpy.random.default_rng(2).standard_normal(200)
    out = run(
        synchrony, {"max_lag_s": 0.05, "n_surrogates": 0}, first=_group(pattern), second=_group(numpy.roll(pattern, 4))
    )
    best = _best(_rows(out["synchrony"]))
    assert best["lag_samples"] == -4.0 and best["r"] == pytest.approx(1.0) and best["pairs"] == 196.0
    assert all(math.isnan(row["surrogate_abs_r"]) and math.isnan(row["surrogate_p"]) for row in _rows(out["synchrony"]))


@pytest.mark.logic
def test_windows_measure_each_stretch_separately(run: Run) -> None:
    """One window leads by 3 and the next lags by 2: each window's peak is its own lag."""
    first = numpy.concatenate(
        [numpy.random.default_rng(3).standard_normal(100), numpy.random.default_rng(4).standard_normal(100)]
    )
    second = numpy.concatenate([numpy.roll(first[:100], -3), numpy.roll(first[100:], 2)])
    out = run(
        synchrony, {"max_lag_s": 0.05, "window_s": 1.0, "n_surrogates": 0}, first=_group(first), second=_group(second)
    )
    rows = _rows(out["synchrony"])
    assert out["synchrony"].label.tolist() == [0] * 11 + [1] * 11
    assert _best(rows[:11])["lag_samples"] == 3.0 and _best(rows[11:])["lag_samples"] == -2.0


@pytest.mark.logic
def test_the_seed_fixes_the_circular_shift_baseline(run: Run) -> None:
    """The same seed gives the same baseline, another seed another, and the baseline stays below the peak."""
    pattern = numpy.random.default_rng(5).standard_normal(100)
    given = {"max_lag_s": 0.05, "n_surrogates": 20}
    first, second = _group(pattern), _group(numpy.roll(pattern, -2))
    alone = _rows(run(synchrony, {**given, "seed": 7}, first=first, second=second)["synchrony"])
    again = _rows(run(synchrony, {**given, "seed": 7}, first=first, second=second)["synchrony"])
    assert alone == again and all(row["seed"] == 7.0 for row in alone)
    other = _rows(run(synchrony, {**given, "seed": 8}, first=first, second=second)["synchrony"])
    assert [row["surrogate_abs_r"] for row in other] != [row["surrogate_abs_r"] for row in alone]
    best = _best(alone)
    assert 0.0 < best["surrogate_abs_r"] < 0.5 and best["surrogate_p"] < 0.05


@pytest.mark.logic
def test_a_constant_series_gives_no_value_never_zero(run: Run) -> None:
    """A constant `first` has no correlation at any lag: NaN, not 0."""
    pattern = numpy.random.default_rng(6).standard_normal(60)
    out = run(synchrony, {"max_lag_s": 0.03, "n_surrogates": 10}, first=_group(numpy.ones(60)), second=_group(pattern))
    rows = _rows(out["synchrony"])
    assert all(math.isnan(row[name]) for row in rows for name in ("r", "surrogate_abs_r", "surrogate_p"))
    assert all(row["pairs"] > 0 for row in rows)


@pytest.mark.logic
def test_a_constant_stretch_at_one_lag_has_no_value() -> None:
    """`x` is flat but for its last sample: the lags that leave that sample out have no value."""
    x = numpy.array([2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 7.0])
    found = synchrony.correlations(x, numpy.arange(7.0), 2)
    assert numpy.isnan(found[:2]).all() and numpy.isfinite(found[2:]).all()


@pytest.mark.logic
def test_each_lag_is_the_pearson_correlation_of_its_pairs() -> None:
    """Every lag equals `numpy.corrcoef` of the two stretches, also where one stretch varies very little."""
    rng = numpy.random.default_rng(11)
    x, y = rng.standard_normal(80) + 40.0, rng.standard_normal(80)
    x[:70] = 40.0 + 1e-7 * x[:70]
    found = synchrony.correlations(x, y, 15)
    for lag, value in zip(range(-15, 16), found, strict=True):
        a, b = (x[lag:], y[: 80 - lag]) if lag >= 0 else (x[:lag], y[-lag:])
        assert value == pytest.approx(numpy.corrcoef(a, b)[0, 1], abs=1e-6)


@pytest.mark.logic
def test_only_the_common_length_is_compared(run: Run) -> None:
    """The longer series is read only up to the shorter one's length, on the same clock."""
    pattern = numpy.random.default_rng(7).standard_normal(100)
    longer = numpy.concatenate([pattern, numpy.random.default_rng(8).standard_normal(20)])
    out = run(
        synchrony, {"max_lag_s": 0.05, "n_surrogates": 0}, first=_group(longer), second=_group(numpy.roll(pattern, -3))
    )
    rows = _rows(out["synchrony"])
    assert (
        _best(rows)["lag_samples"] == 3.0 and next(row for row in rows if row["lag_samples"] == 0.0)["pairs"] == 100.0
    )


@pytest.mark.logic
def test_different_rates_and_clocks_are_refused(run: Run, refused: Refused) -> None:
    """Different rates name `signal.resample`; two recordings on different clocks are refused by name."""
    pattern = numpy.random.default_rng(9).standard_normal(50)
    error = refused(synchrony, {"max_lag_s": 0.05}, first=_group(pattern), second=_group(pattern, rate=50.0))
    assert isinstance(error, UnsupportedInput) and "signal.resample" in str(error)
    first, second = (
        RegularRecording.from_group(_group(pattern)).model_copy(
            update={"anchor": TimeAnchor(clock_id=clock, absolute_start_ns=None)}
        )
        for clock in ("one", "elsewhere")
    )
    with pytest.raises(ApiError, match="one, elsewhere|elsewhere, one"):
        sl.signal.synchrony(first, second, max_lag_s=0.05)


@pytest.mark.logic
def test_several_channels_are_refused_naming_channels(run: Run, refused: Refused) -> None:
    """One channel is correlated; several are taken down to one with `signal.channels` first."""
    pattern = numpy.random.default_rng(10).standard_normal(50)
    error = refused(synchrony, {"max_lag_s": 0.05}, first=_group(pattern, channels=2), second=_group(pattern))
    assert isinstance(error, UnsupportedInput) and "signal.channels" in str(error)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.synchrony::", "signal.synchrony/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()


@pytest.mark.logic
def test_a_short_series_uses_each_shift_once_so_p_is_at_least_one_over_n(run: Run) -> None:
    """10 samples have 9 shifts: each row uses at most those, and `surrogate_p` is a tenth or more."""
    rng = numpy.random.default_rng(12)
    out = run(synchrony, {"max_lag_s": 0.02}, first=_group(rng.standard_normal(10)), second=_group(rng.random(10)))
    rows = _rows(out["synchrony"])
    assert [row["surrogates"] for row in rows] == [9.0] * 5
    assert all(row["surrogate_p"] >= 0.1 for row in rows)


@pytest.mark.logic
def test_under_independence_surrogate_p_is_uniform(run: Run) -> None:
    """With all 9 shifts of independent windows, `surrogate_p` is uniform on tenths (Dvoretzky-Kiefer-Wolfowitz)."""
    windows, width = 10_000, 10
    rng = numpy.random.default_rng(13)
    first, second = rng.standard_normal(windows * width), rng.standard_normal(windows * width)
    out = run(
        synchrony, {"max_lag_s": 0.01, "window_s": 0.1, "n_surrogates": 9}, first=_group(first), second=_group(second)
    )
    p = numpy.array([row["surrogate_p"] for row in _rows(out["synchrony"]) if row["lag_samples"] == 0.0])
    tenths = numpy.rint(p * width)
    assert len(p) == windows and numpy.allclose(p * width, tenths)
    share = numpy.array([(tenths <= j).mean() for j in range(1, width + 1)])
    bound = math.sqrt(math.log(2 / 1e-6) / (2 * windows))  # exceeded by chance less than once in a million
    assert numpy.abs(share - numpy.arange(1, width + 1) / width).max() <= bound
