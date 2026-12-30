"""`signal.synchrony`: Pearson correlation of two series on one clock, by lag, against circular shifts.

The backend `numpy` and its worker (`load`, `handle`) are this module; `correlations` is the curve of one window.
"""

import math
from collections.abc import Callable, Mapping
from importlib import resources
from typing import Any, Final

import numpy
from pydantic import Field
from senselab_core.kernel.declare import InputsAgree, TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Recording, RegularSeries
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import UnsupportedInput

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.signal.tasks.synchrony"
SETTINGS_FILE = "signal/data/synchrony.yaml"
SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(SETTINGS_FILE), "synchrony.yaml")
FEWEST_PAIRS: Final = 3  # invariant: a correlation of two points is always 1 or -1
ILL_CONDITIONED: Final = 1e-8  # invariant: under this share of the window's spread, FFT rounding can reach r
TIE: Final = 1e-7  # invariant: above the FFT rounding of r, so equal correlations count as equal
COLUMNS = ("lag_s", "lag_samples", "r", "surrogate_abs_r", "surrogate_p", "surrogates", "pairs", "seed")
UNITS = ("s", "1", "1", "1", "1", "1", "1", "1")


class SynchronyParams(TaskParams):
    """Params of `signal.synchrony`: the `max_lag_s` searched, the `window_s` of each row block, and the shifts."""

    max_lag_s: float = Field(
        default=SETTINGS["max_lag_s"],
        gt=0,
        allow_inf_nan=False,
        description="The largest lag, either way, searched, in seconds.",
        examples=[1.0],
        json_schema_extra={"contract_probe": 0.01},
    )
    window_s: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="The length of each window, in seconds; None takes the whole series as one window. Windows tile "
        "from the start and a shorter last stretch is left out.",
        examples=[5.0],
    )
    n_surrogates: int = Field(
        default=SETTINGS["n_surrogates"],
        ge=0,
        description="The most circular shifts of `second` per lag, each used once; 0 gives no baseline.",
        examples=[1000],
        json_schema_extra={"contract_probe": 10},
    )
    seed: int = Field(
        default=SETTINGS["seed"],
        ge=0,
        le=2**53,  # invariant: the largest whole number the `seed` column holds exactly
        description="The seed of the circular shifts.",
        examples=[0],
    )


@task(
    name="signal.synchrony",
    version="1",
    kind="transform",
    constraints=(InputsAgree(ports=("first", "second"), property="clock_id"),),
    data_sources=(SETTINGS_FILE,),
)
class Synchrony:
    """The correlation of `first` with `second` at each lag, over the whole series or in windows.

    A positive lag means `second` leads `first`: at lag `k`, `first[i + k]` is paired with `second[i]`, so a pattern
    that appears 3 samples earlier in `second` gives its highest correlation at lag +3, and one that appears later
    gives it at a negative lag. `synchrony` has one row per window and per lag from `-max_lag_s` to `max_lag_s`,
    labeled by its window, with `lag_s`, `lag_samples`, the Pearson correlation `r` over the pairs at that lag, their
    number `pairs`, the `seed`, and three numbers against chance: `second` is shifted in a circle by `n_surrogates`
    different amounts, drawn from `seed`; `surrogate_abs_r` is the mean `|r|` of the shifts, `surrogate_p` the share
    of them, with the observed one counted, that reach the observed `|r|`, and `surrogates` the number of shifts both
    are of. A window of `n` samples has only `n - 1` shifts, all used when `n_surrogates` is larger, so `surrogate_p`
    is never under `1/n`. The tool gives no yes or no on whether the series move together.

    Drift is not handled: two series that both rise or fall have a high `|r|` and a low `surrogate_p` with no link
    between them. Remove slow changes first, with `signal.filter` (`detrend` or `highpass`).

    Each `surrogate_p` is of its own lag: it is not corrected for how many lags or windows you read. A lag with fewer
    than 3 pairs, or with either paired stretch constant, has no value: `r`, `surrogate_abs_r` and `surrogate_p` are
    NaN, never 0. Only the length both series have is used. The series need one channel and one rate, on one clock;
    `signal.channels` takes several channels down to one, `signal.resample` brings rates together. Sample 0 of a
    series without a clock is taken as the other's sample 0. Both series are held in memory, and the time grows with
    their length times the number of shifts, so give a track, such as a level or a movement, not sound at its sampling
    rate. Missing values are refused: handle the gaps of a track, such as the unvoiced stretches of a pitch, first.
    """

    inputs = {"first": RegularSeries, "second": RegularSeries}
    outputs = {"synchrony": Intervals}
    Params = SynchronyParams


@series.host_backend("signal.synchrony", WORKER_MODULE, requirements=("numpy", "pyyaml"), data_sources=(SETTINGS_FILE,))
class Numpy:
    """Lagged correlations and their circular-shift baselines, in numpy."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _pearson(a: numpy.ndarray, b: numpy.ndarray) -> float:
    """Return the Pearson correlation of `a` with `b`; NaN for fewer than `FEWEST_PAIRS`, or a constant side."""
    if len(a) < FEWEST_PAIRS or numpy.ptp(a) == 0 or numpy.ptp(b) == 0:
        return math.nan
    a, b = a - a.mean(), b - b.mean()
    return float(numpy.clip(a @ b / numpy.sqrt(a @ a * (b @ b)), -1.0, 1.0))


def _correlator(x: numpy.ndarray, max_lag: int) -> Callable[[numpy.ndarray], numpy.ndarray]:
    """Return the function of `y` that `correlations` is, with the transform of `x` taken once."""
    n = len(x)
    lags = numpy.arange(-max_lag, max_lag + 1)
    pairs = numpy.maximum(n - numpy.abs(lags), 0)
    x_first, y_first = numpy.clip(lags, 0, n), numpy.clip(-lags, 0, n)
    length = 1 << (n + max_lag).bit_length()
    centred_x = x - x.mean()
    transform = numpy.fft.rfft(centred_x, length)

    def sums(values: numpy.ndarray, first: numpy.ndarray) -> numpy.ndarray:
        running = numpy.concatenate(([0.0], numpy.cumsum(values)))
        return numpy.asarray(running[first + pairs] - running[first])

    sum_x, sum_xx = sums(centred_x, x_first), sums(centred_x * centred_x, x_first)

    def curve(y: numpy.ndarray) -> numpy.ndarray:
        if numpy.ptp(x) == 0 or numpy.ptp(y) == 0:
            return numpy.full(len(lags), numpy.nan)
        centred_y = y - y.mean()
        cross = numpy.fft.irfft(transform * numpy.fft.rfft(centred_y, length).conj(), length)[lags % length]
        sum_y, sum_yy = sums(centred_y, y_first), sums(centred_y * centred_y, y_first)
        count = numpy.maximum(pairs, 1)
        spread_x, spread_y = sum_xx - sum_x**2 / count, sum_yy - sum_y**2 / count
        plain = (spread_x > ILL_CONDITIONED * (centred_x @ centred_x)) & (
            spread_y > ILL_CONDITIONED * (centred_y @ centred_y)
        )
        plain &= pairs >= FEWEST_PAIRS
        out = numpy.full(len(lags), numpy.nan)
        out[plain] = (cross - sum_x * sum_y / count)[plain] / numpy.sqrt(spread_x[plain] * spread_y[plain])
        for i in numpy.flatnonzero(~plain & (pairs >= FEWEST_PAIRS)):
            kept, at_x, at_y = pairs[i], x_first[i], y_first[i]
            out[i] = _pearson(x[at_x : at_x + kept], y[at_y : at_y + kept])
        return numpy.asarray(numpy.clip(out, -1.0, 1.0))

    return curve


def correlations(x: numpy.ndarray, y: numpy.ndarray, max_lag: int) -> numpy.ndarray:
    """Return the correlation of `x` with `y`, of one length, at lags `-max_lag` to `max_lag`.

    At lag `k` >= 0, `x[i + k]` pairs with `y[i]`; at lag `k` < 0, `x[i]` pairs with `y[i - k]`. So a positive lag
    means `y` leads `x`. Each side is centred over its own pairs.
    """
    return _correlator(x, max_lag)(y)


def _baseline(
    curve: Callable[[numpy.ndarray], numpy.ndarray],
    y: numpy.ndarray,
    observed: numpy.ndarray,
    n_surrogates: int,
    rng: numpy.random.Generator,
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Return the mean `|r|`, the share reaching `|observed|` and the count, over distinct circular shifts of `y`.

    The shifts are `n_surrogates` of the `len(y) - 1`, or all of them.
    """
    total = numpy.zeros_like(observed)
    finite = numpy.zeros_like(observed)
    reached = numpy.zeros_like(observed)
    for shift in rng.permutation(len(y) - 1)[:n_surrogates] + 1:
        shifted = numpy.abs(curve(numpy.roll(y, int(shift))))
        kept = numpy.isfinite(shifted)
        total += numpy.where(kept, shifted, 0.0)
        finite += kept
        reached += kept & (shifted >= numpy.abs(observed) - TIE)
    given = numpy.isfinite(observed) & (finite > 0)
    nothing = numpy.full_like(observed, numpy.nan)
    mean = numpy.divide(total, finite, out=nothing.copy(), where=given)
    return mean, numpy.divide(1 + reached, finite + 1, out=nothing, where=given), finite


def _one_channel(name: str, given: Any) -> None:  # noqa: ANN401 - a series
    if len(given.channels) != 1:
        raise UnsupportedInput(
            f"signal.synchrony reads one channel, {name} has {len(given.channels)}; "
            "take their mean with signal.channels"
        )


def _windows(common: int, window_s: float | None, rate: float) -> list[tuple[int, int]]:
    """Return the `[first, stop)` sample ranges measured: the whole series, or full windows tiling from the start.

    Raises:
        UnsupportedInput: a window holds fewer than `FEWEST_PAIRS` samples, or no full window fits.
    """
    if window_s is None:
        return [(0, common)]
    width = math.floor(series.samples_in(window_s, rate))
    if width < FEWEST_PAIRS:
        raise UnsupportedInput(
            f"window_s {window_s} s is {width} samples at {rate} Hz; a correlation needs {FEWEST_PAIRS}"
        )
    windows = [(first, first + width) for first in range(0, common - width + 1, width)]
    if not windows:
        raise UnsupportedInput(f"{common} samples at {rate} Hz hold no full window of {window_s} s")
    return windows


def _work(inputs: Mapping[str, Any], params: SynchronyParams) -> dict[str, Any]:
    first, second = series.track_of(inputs["first"]), series.track_of(inputs["second"])
    for name, given in (("first", first), ("second", second)):
        _one_channel(name, given)
    if first.sampling_rate != second.sampling_rate:
        raise UnsupportedInput(
            f"the series are at {first.sampling_rate} Hz and {second.sampling_rate} Hz; resample one first "
            "(signal.resample)"
        )
    rate = first.sampling_rate
    common = min(first.frames, second.frames)
    if common < FEWEST_PAIRS:
        raise UnsupportedInput(
            f"the series have {common} samples in common; a correlation needs at least {FEWEST_PAIRS}"
        )
    max_lag = math.floor(series.samples_in(params.max_lag_s, rate))
    if max_lag < 1:
        raise UnsupportedInput(f"max_lag_s {params.max_lag_s} s is under one sample at {rate} Hz")
    windows = _windows(common, params.window_s, rate)
    if windows[0][1] - windows[0][0] <= max_lag:
        raise UnsupportedInput(
            f"max_lag_s {params.max_lag_s} s reaches the end of a window; a lag needs samples on both sides"
        )
    x = series.samples_of(first)[0].astype(numpy.float64)[:common]
    y = series.samples_of(second)[0].astype(numpy.float64)[:common]
    rng = numpy.random.default_rng(params.seed)
    starts: list[int] = []
    stops: list[int] = []
    labels: list[int] = []
    values: list[list[float]] = []
    for index, (first_at, stop) in enumerate(windows):
        curve = _correlator(x[first_at:stop], max_lag)
        found = curve(y[first_at:stop])
        mean, p, used = _baseline(curve, y[first_at:stop], found, params.n_surrogates, rng)
        starts += [series.ns_at(first_at, rate)] * (2 * max_lag + 1)
        stops += [series.ns_at(stop, rate)] * (2 * max_lag + 1)
        labels += [index] * (2 * max_lag + 1)
        for lag, r, chance, share, shifts in zip(range(-max_lag, max_lag + 1), found, mean, p, used, strict=True):
            count = max(stop - first_at - abs(lag), 0)
            values.append([lag / rate, lag, r, chance, share, shifts, count, params.seed])
    return {
        "synchrony": Intervals(
            start_ns=numpy.array(starts, dtype=numpy.int64),
            end_ns=numpy.array(stops, dtype=numpy.int64),
            label=numpy.array(labels, dtype=numpy.int64),
            clock_id=series.clock_of(second if isinstance(second, Recording) else first),
            time_step_ns=series.step_ns(rate),
            value_names=COLUMNS,
            value_units=UNITS,
            values=numpy.array(values, dtype=numpy.float64),
        )
    }


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"synchrony": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, SynchronyParams, _work)
