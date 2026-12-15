"""`signal.synchronize`: the `TimeMap` from one series' clock to another's, by cross-correlation in windows.

The backend `numpy` and its worker (`load`, `handle`) are this module; `window_lag` is the estimate of one window.
"""

import math
from collections.abc import Mapping
from importlib import resources
from typing import Any

import numpy
from pydantic import Field
from scipy import signal as scipy_signal
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.signals import RegularSeries
from senselab_core.kernel.time import TimeMap
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import ContentFault, UnsupportedInput
from senselab_worker.units import NS_PER_S

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.signal.tasks.synchronize"
_SETTINGS_FILE = "signal/data/synchronize.yaml"
_SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(_SETTINGS_FILE), "synchronize.yaml")
MIN_CORRELATION = float(_SETTINGS["min_correlation"])
MAX_SIDELOBE_RATIO = float(_SETTINGS["max_sidelobe_ratio"])
MIN_WINDOWS = 2
"""A drift is a slope, which two windows apart are the least to give."""
MIN_WINDOW_SAMPLES = 2
"""A window has a mean and a variation only from two samples."""


class SynchronizeParams(TaskParams):
    """Params of `signal.synchronize`: the window each lag is measured over and the offset searched either way."""

    window_s: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="The length of each window of the reference, in seconds; the windows tile the series.",
        examples=[30.0],
        json_schema_extra={"contract_probe": 0.25},
    )
    max_offset_s: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="The largest lag, either way, searched in each window, in seconds.",
        examples=[1.0],
        json_schema_extra={"contract_probe": 0.01},
    )


@task(name="signal.synchronize", version="1", kind="transform", data_sources=(_SETTINGS_FILE,))
class Synchronize:
    """The `TimeMap` from the clock of `other` to the clock of `reference`, with its uncertainty.

    The reference is cut into windows of `window_s`, each at least `max_offset_s` from the series' ends. Each window
    is cross-correlated with `other` over lags of at most `max_offset_s`, normalised by `other`'s energy under the
    window, and its peak, refined by a parabola through it, is that window's lag. A window counts only when the lag is
    unambiguous, which `data/synchronize.yaml` bounds: its peak is inside the search range and not at its end, its
    correlation is at least `MIN_CORRELATION`, the lags reaching `MAX_SIDELOBE_RATIO` of the peak are one stretch, and
    the reference window's own autocorrelation, to half the window, has one stretch at that level too. A line through
    the lags of the windows that count gives the offset and the drift, and `uncertainty_ns` is the largest distance of
    a lag from the line, at least one sample.

    A true lag beyond `max_offset_s` of a signal that does not repeat matches nowhere in range. A signal that repeats
    itself, or holds a delayed copy of itself, has the same lag at its repeats: one a period or a delay from the best in
    range, or, with a repeat longer than the range, an alias in range that is unique there. Correlation cannot resolve
    a lag known only to a repeat, in range or not, so such windows do not count. A repeat longer than half a window is
    not seen, so give a window at least twice the longest period the signal has. Both series have one channel and one
    rate; resample or take a mean first (`signal.resample`, `signal.channels`). Fewer than two windows, or fewer than
    two that count, give no drift and are refused.
    """

    inputs = {"reference": RegularSeries, "other": RegularSeries}
    outputs = {"timemap": TimeMap}
    Params = SynchronizeParams


@series.host_backend(
    "signal.synchronize", WORKER_MODULE, requirements=("numpy", "pyyaml", "scipy"), data_sources=(_SETTINGS_FILE,)
)
class Numpy:
    """Windowed normalised cross-correlation in numpy and scipy."""


def _lobes(curve: numpy.ndarray, level: float) -> int:
    """Return how many separate stretches of `curve` lie at or above `level`."""
    return int(series.true_runs(curve >= level)[0].size)


def _own_correlation(centred: numpy.ndarray) -> numpy.ndarray:
    """Return the autocorrelation of the zero-mean window `centred` at lags 0 to half its length, 1 at lag 0.

    Each lag is divided by the samples it overlaps, so a signal that repeats itself reads the same at every repeat.
    """
    width = centred.size
    spectrum = numpy.fft.rfft(centred, 2 * width)
    own = numpy.fft.irfft(spectrum * spectrum.conj(), 2 * width)[: width // 2 + 1]
    return numpy.asarray(own * width / (width - numpy.arange(own.size)) / own[0])


def window_lag(reference: numpy.ndarray, other: numpy.ndarray) -> float | None:
    """Return the lag, in samples, at which `other` best matches `reference`; None when the window is no evidence.

    A window is none when either series has no variation, when the reference window repeats itself (its own
    autocorrelation, to half its length, reaches `MAX_SIDELOBE_RATIO` at a second stretch of lags: its lag is then known
    only to a repeat, whatever the search range), when the best match is at either end of the search range (the true
    lag may lie beyond it), when its normalised correlation is under `MIN_CORRELATION`, or when the lags reaching
    `MAX_SIDELOBE_RATIO` of the best are more than one stretch: another peak, an alias, is as good.

    `other` is `reference`'s span widened by the search range either way, so its length less `reference`'s is twice
    the range. The lag is positive where `other` leads: `reference[i]` matches `other[i + lag]`.
    """
    centred = reference - reference.mean()
    energy = float(centred @ centred)
    width = reference.size
    reach = (other.size - width) // 2
    if energy <= 0.0 or _lobes(_own_correlation(centred), MAX_SIDELOBE_RATIO) != 1:
        return None
    cumulative = numpy.concatenate(([0.0], numpy.cumsum(other)))
    squares = numpy.concatenate(([0.0], numpy.cumsum(other * other)))
    total = cumulative[width:] - cumulative[:-width]
    spread = (squares[width:] - squares[:-width]) - total * total / width
    top = scipy_signal.correlate(other, centred, mode="valid", method="fft")
    similar = numpy.divide(
        top, numpy.sqrt(energy * numpy.maximum(spread, 0.0)), out=numpy.zeros_like(top), where=spread > 0
    )
    best = int(numpy.argmax(similar))
    if not 0 < best < similar.size - 1 or similar[best] < MIN_CORRELATION:
        return None
    if _lobes(similar, MAX_SIDELOBE_RATIO * similar[best]) != 1:
        return None
    before, here, after = similar[best - 1], similar[best], similar[best + 1]
    curve = before - 2.0 * here + after
    return best + (0.0 if curve == 0.0 else 0.5 * (before - after) / curve) - reach


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _one_channel(name: str, given: Any) -> None:  # noqa: ANN401 - a series
    if len(given.channels) != 1:
        raise UnsupportedInput(
            f"signal.synchronize reads one channel, {name} has {len(given.channels)}; "
            "take their mean with signal.channels"
        )


def _lags(reference: Any, other: Any, params: SynchronizeParams) -> tuple[list[float], list[float]]:  # noqa: ANN401
    """Return the centre time and the lag, in seconds, of each window of `reference` that holds signal."""
    rate = reference.sampling_rate
    width = math.floor(series.samples_in(params.window_s, rate))
    reach = math.floor(series.samples_in(params.max_offset_s, rate))
    frames = min(reference.frames, other.frames)
    starts = range(reach, frames - width - reach + 1, width)
    if width < MIN_WINDOW_SAMPLES or len(starts) < MIN_WINDOWS:
        raise UnsupportedInput(
            f"{frames} samples at {rate} Hz hold {len(starts)} windows of {params.window_s} s, each "
            f"{params.max_offset_s} s from the ends; a drift needs {MIN_WINDOWS}"
        )
    times, lags = [], []
    for first in starts:
        ref = series.samples_of(reference, series.ns_at(first, rate), series.ns_at(first + width, rate))[0]
        near = series.samples_of(other, series.ns_at(first - reach, rate), series.ns_at(first + width + reach, rate))[0]
        lag = window_lag(ref.astype(numpy.float64), near.astype(numpy.float64))
        if lag is not None:
            times.append((first + (width - 1) / 2) / rate)
            lags.append(lag / rate)
    return times, lags


def _work(inputs: Mapping[str, Any], params: SynchronizeParams) -> dict[str, Any]:
    reference, other = series.series_of(inputs["reference"]), series.series_of(inputs["other"])
    for name, given in (("reference", reference), ("other", other)):
        _one_channel(name, given)
    if reference.sampling_rate != other.sampling_rate:
        raise UnsupportedInput(
            f"the series are at {reference.sampling_rate} Hz and {other.sampling_rate} Hz; resample one first "
            "(signal.resample)"
        )
    times, lags = _lags(reference, other, params)
    if len(times) < MIN_WINDOWS:
        raise ContentFault(
            f"{len(times)} windows match in both series within max_offset_s ({params.max_offset_s} s) at a correlation "
            f"of {MIN_CORRELATION} or more with one best lag; a drift needs {MIN_WINDOWS}. Widen max_offset_s if the "
            "lag is larger, or the signal is too periodic to align by correlation"
        )
    slope, intercept = numpy.polyfit(times, lags, 1)
    spread = float(numpy.max(numpy.abs(numpy.asarray(lags) - (intercept + slope * numpy.asarray(times)))))
    scale = 1.0 + float(slope)
    timemap = TimeMap(
        source=series.clock_of(other),
        target=series.clock_of(reference),
        offset_ns=round(-float(intercept) / scale * NS_PER_S),
        drift_ppm=(1.0 / scale - 1.0) * 1e6,
        uncertainty_ns=max(series.step_ns(reference.sampling_rate), math.ceil(spread * NS_PER_S)),
    )
    return {"timemap": timemap}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"timemap": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, SynchronizeParams, _work)
