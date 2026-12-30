"""Measures of one channel's samples for `signal.qc`, one window at a time.

Each function takes one window of one channel, except `phase_correlation`, which takes one window
of several channels. Sample statistics accumulate in blocks of `BLOCK_FRAMES`; a function that
needs the whole window, or two passes over it, says so. A measure that is undefined on its
window (silence, a constant window, a single sample) returns NaN, never 0; a decibel measure
with no peak or noise reads `FLOOR_DBFS`.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy
from scipy import signal as scipy_signal

from senselab.signal.tasks.floor import FLOOR_AMPLITUDE, FLOOR_DBFS

__all__ = [
    "amplitude_interquartile_range",
    "amplitude_kurtosis",
    "amplitude_skew",
    "clipped_at_threshold_fraction",
    "crest_factor",
    "dynamic_range",
    "headroom",
    "mean_absolute",
    "mean_absolute_deviation",
    "modulation_depth",
    "SampleSettings",
    "phase_correlation",
    "phase_values",
    "peak_snr_db",
    "sample_measure",
    "rms",
    "shannon_entropy",
    "silence_at_beginning_fraction",
    "silence_at_end_fraction",
    "silent_fraction",
    "spectral_gating_snr_db",
    "variance",
    "zero_crossing_rate",
]

BLOCK_FRAMES = 1 << 20
"""Samples converted to float64 at once; it bounds memory and changes no value."""

MIN_SAMPLES = 2
"""The fewest samples a zero-crossing rate needs, and a phase correlation a pair of channels."""


def _blocks(size: int, block: int) -> Sequence[slice]:
    return [slice(a, min(a + block, size)) for a in range(0, size, block)]


def _mean(x: numpy.ndarray, block: int) -> float:
    """Return the mean of `x`, accumulated in blocks."""
    return float(sum(float(x[b].astype(numpy.float64).sum()) for b in _blocks(x.size, block)) / x.size)


def silent_fraction(x: numpy.ndarray, threshold: float, block: int = BLOCK_FRAMES) -> float:
    """Return the share of samples with absolute value below `threshold`."""
    if not x.size:
        return float("nan")
    silent = sum(
        int(numpy.count_nonzero(numpy.abs(x[b].astype(numpy.float64)) < threshold)) for b in _blocks(x.size, block)
    )
    return silent / x.size


def silence_at_beginning_fraction(x: numpy.ndarray, threshold: float, block: int = BLOCK_FRAMES) -> float:
    """Return the share of samples before the first with absolute value at or above `threshold`."""
    if not x.size:
        return float("nan")
    for b in _blocks(x.size, block):
        found = numpy.flatnonzero(numpy.abs(x[b].astype(numpy.float64)) >= threshold)
        if found.size:
            return float((b.start or 0) + int(found[0])) / x.size
    return 1.0


def silence_at_end_fraction(x: numpy.ndarray, threshold: float, block: int = BLOCK_FRAMES) -> float:
    """Return the share of samples after the last with absolute value at or above `threshold`."""
    if not x.size:
        return float("nan")
    for b in reversed(_blocks(x.size, block)):
        found = numpy.flatnonzero(numpy.abs(x[b].astype(numpy.float64)) >= threshold)
        if found.size:
            return (x.size - 1 - ((b.start or 0) + int(found[-1]))) / x.size
    return 1.0


def headroom(x: numpy.ndarray, low: float, high: float, block: int = BLOCK_FRAMES) -> float:
    """Return the nearer distance from the samples to `low` or `high`; negative past a bound."""
    if not x.size:
        return float("nan")
    top: float | None = None
    bottom: float | None = None
    for b in _blocks(x.size, block):
        values = x[b].astype(numpy.float64)
        top = float(values.max()) if top is None else max(top, float(values.max()))
        bottom = float(values.min()) if bottom is None else min(bottom, float(values.min()))
    assert top is not None and bottom is not None
    return float(min(high - top, bottom - low))


def clipped_at_threshold_fraction(x: numpy.ndarray, threshold: float, block: int = BLOCK_FRAMES) -> float:
    """Return the share of samples with absolute value at or above `threshold`."""
    if not x.size:
        return float("nan")
    clipped = sum(
        int(numpy.count_nonzero(numpy.abs(x[b].astype(numpy.float64)) >= threshold)) for b in _blocks(x.size, block)
    )
    return clipped / x.size


def rms(x: numpy.ndarray, block: int = BLOCK_FRAMES) -> float:
    """Return the square root of the mean square of the samples."""
    if not x.size:
        return float("nan")
    squares = sum(float((x[b].astype(numpy.float64) ** 2).sum()) for b in _blocks(x.size, block))
    return float(numpy.sqrt(squares / x.size))


def variance(x: numpy.ndarray, block: int = BLOCK_FRAMES) -> float:
    """Return the population variance of the samples, in two passes: the mean, then squared deviations."""
    if not x.size:
        return float("nan")
    mean = _mean(x, block)
    return float(sum(float(((x[b].astype(numpy.float64) - mean) ** 2).sum()) for b in _blocks(x.size, block)) / x.size)


def mean_absolute(x: numpy.ndarray, block: int = BLOCK_FRAMES) -> float:
    """Return the mean of the absolute values of the samples."""
    if not x.size:
        return float("nan")
    return float(sum(float(numpy.abs(x[b].astype(numpy.float64)).sum()) for b in _blocks(x.size, block)) / x.size)


def mean_absolute_deviation(x: numpy.ndarray, block: int = BLOCK_FRAMES) -> float:
    """Return the mean absolute deviation from the mean, in two passes: the mean, then the deviations."""
    if not x.size:
        return float("nan")
    mean = _mean(x, block)
    return float(
        sum(float(numpy.abs(x[b].astype(numpy.float64) - mean).sum()) for b in _blocks(x.size, block)) / x.size
    )


def dynamic_range(x: numpy.ndarray, block: int = BLOCK_FRAMES) -> float:
    """Return the maximum sample minus the minimum sample."""
    if not x.size:
        return float("nan")
    top: float | None = None
    bottom: float | None = None
    for b in _blocks(x.size, block):
        values = x[b].astype(numpy.float64)
        top = float(values.max()) if top is None else max(top, float(values.max()))
        bottom = float(values.min()) if bottom is None else min(bottom, float(values.min()))
    assert top is not None and bottom is not None
    return float(top - bottom)


def zero_crossing_rate(x: numpy.ndarray, block: int = BLOCK_FRAMES) -> float:
    """Return the number of sign changes between neighbours, over `n - 1` steps; a zero sample breaks the sign."""
    if x.size < MIN_SAMPLES:
        return float("nan")
    crossings, previous = 0, 0.0
    for b in _blocks(x.size, block):
        signs = numpy.sign(x[b].astype(numpy.float64))
        if signs.size:
            crossings += int(numpy.count_nonzero(signs[1:] * signs[:-1] < 0))
            if previous != 0.0 and signs[0] * previous < 0.0:
                crossings += 1
            previous = float(signs[-1])
    return crossings / (x.size - 1)


def crest_factor(x: numpy.ndarray, block: int = BLOCK_FRAMES) -> float:
    """Return the peak absolute sample over the RMS of the samples; NaN when the RMS is zero."""
    if not x.size:
        return float("nan")
    peak, squares = 0.0, 0.0
    for b in _blocks(x.size, block):
        values = x[b].astype(numpy.float64)
        peak, squares = max(peak, float(numpy.abs(values).max())), squares + float((values**2).sum())
    root = numpy.sqrt(squares / x.size)
    return float(peak / root) if root > 0.0 else float("nan")


def shannon_entropy(x: numpy.ndarray, num_bins: int, block: int = BLOCK_FRAMES) -> float:
    """Return the Shannon entropy in bits of the samples in `num_bins` bins over their range, in two passes.

    The first pass finds the range, the second accumulates the bin counts; a constant window has one bin.
    """
    if not x.size:
        return float("nan")
    low: float | None = None
    high: float | None = None
    for b in _blocks(x.size, block):
        values = x[b].astype(numpy.float64)
        low = float(values.min()) if low is None else min(low, float(values.min()))
        high = float(values.max()) if high is None else max(high, float(values.max()))
    assert low is not None and high is not None
    if low == high:
        return 0.0
    edges = numpy.linspace(low, high, num_bins + 1)
    counts = numpy.zeros(num_bins, dtype=numpy.int64)
    for b in _blocks(x.size, block):
        counts += numpy.histogram(x[b].astype(numpy.float64), bins=edges)[0]
    p = counts[counts > 0].astype(numpy.float64) / x.size
    return float(-numpy.sum(p * numpy.log2(p)))


def _central_moments(x: numpy.ndarray, block: int) -> tuple[float, float, float]:
    """Return the second, third and fourth central moments of `x`, in two passes: the mean, then the moments."""
    if not x.size:
        return 0.0, 0.0, 0.0
    mean = _mean(x, block)
    second = third = fourth = 0.0
    for b in _blocks(x.size, block):
        d = x[b].astype(numpy.float64) - mean
        second += float((d**2).sum())
        third += float((d**3).sum())
        fourth += float((d**4).sum())
    return second / x.size, third / x.size, fourth / x.size


def amplitude_skew(x: numpy.ndarray, block: int = BLOCK_FRAMES) -> float:
    """Return the population skewness `m3 / m2**1.5` of the samples; NaN when the variance is zero."""
    m2, m3, _ = _central_moments(x, block)
    return float(m3 / m2**1.5) if m2 > 0.0 else float("nan")


def amplitude_kurtosis(x: numpy.ndarray, block: int = BLOCK_FRAMES) -> float:
    """Return the excess population kurtosis `m4 / m2**2 - 3` of the samples; NaN when the variance is zero."""
    m2, _, m4 = _central_moments(x, block)
    return float(m4 / m2**2 - 3.0) if m2 > 0.0 else float("nan")


def amplitude_interquartile_range(x: numpy.ndarray) -> float:
    """Return the 75th percentile minus the 25th percentile, linear interpolation; needs the whole window."""
    if not x.size:
        return float("nan")
    low, high = numpy.percentile(x.astype(numpy.float64), [25.0, 75.0])
    return float(high - low)


def modulation_depth(x: numpy.ndarray) -> float:
    """Return `(max - min) / (max + min)` of the Hilbert magnitude of `x`; needs the whole window for the transform."""
    if not x.size:
        return float("nan")
    envelope = numpy.abs(scipy_signal.hilbert(x.astype(numpy.float64)))
    high, low = float(envelope.max()), float(envelope.min())
    return (high - low) / (high + low) if high + low > 0.0 else float("nan")


def _spectrogram(x: numpy.ndarray, frame: int, hop: int) -> numpy.ndarray:
    """Return the Hann-windowed magnitude spectrum of each frame of `x`, as `(frequency, frame)`.

    Frames start every `hop` samples and the last is zero-padded to `frame`; a window shorter than `frame`
    is one padded frame.
    """
    frame = max(1, frame)
    hop = max(1, hop)
    if not x.size:
        return numpy.empty((frame // 2 + 1, 0))
    window = scipy_signal.get_window("hann", frame, fftbins=True)
    columns = []
    for start in range(0, x.size, hop):
        chunk = numpy.zeros(frame, dtype=numpy.float64)
        part = x[start : start + frame].astype(numpy.float64)
        chunk[: part.size] = part
        columns.append(numpy.abs(numpy.fft.rfft(chunk * window)))
    return numpy.column_stack(columns)


def spectral_gating_snr_db(x: numpy.ndarray, frame: int, hop: int, percentile: float) -> float:
    """Return the mean over frequency bins of `10 log10(mean power / noise power)`, in dB.

    The noise power of a bin is the `percentile` of its frame magnitudes squared; bins whose noise is at
    or under float32's step are left out, and `FLOOR_DBFS` reads when no bin is left. Needs the whole
    window: the percentile is over all its frames.
    """
    mag = _spectrogram(x, frame, hop)
    if not mag.shape[1]:
        return FLOOR_DBFS
    noise = numpy.percentile(mag, percentile, axis=1)
    keep = noise > FLOOR_AMPLITUDE
    if not numpy.any(keep):
        return FLOOR_DBFS
    return float(numpy.mean(10.0 * numpy.log10((mag[keep] ** 2).mean(axis=1) / noise[keep] ** 2)))


def peak_snr_db(x: numpy.ndarray, frame: int, hop: int, percentile: float) -> float:
    """Return `20 log10` of the peak spectral magnitude over the RMS noise floor, in dB.

    The noise floor is the root mean square over frequency bins of the `percentile` of their frame
    magnitudes; `FLOOR_DBFS` reads when the peak or the noise floor is zero. Needs the whole window:
    the percentile is over all its frames.
    """
    mag = _spectrogram(x, frame, hop)
    if not mag.shape[1]:
        return FLOOR_DBFS
    peak, noise = float(mag.max()), numpy.percentile(mag, percentile, axis=1)
    floor = float(numpy.sqrt(numpy.mean(noise**2)))
    return float(20.0 * numpy.log10(peak / floor)) if peak > 0.0 and floor > 0.0 else FLOOR_DBFS


def phase_correlation(x: numpy.ndarray, frame: int, hop: int) -> float:
    """Return the mean zero-lag phase correlation of each pair of rows of `x` `(channels, samples)`.

    Each frame's cross-power spectrum is divided by its magnitude, so only phase remains; the value of a
    frame and pair is the real part of the mean of that unit-magnitude spectrum, over bins where both
    spectra are above float32's step and over frames where neither row is constant. NaN when there is no
    such frame or pair.
    """
    if x.ndim != MIN_SAMPLES or x.shape[0] < MIN_SAMPLES or not x.shape[1]:
        return float("nan")
    frame = max(1, min(frame, x.shape[1]))
    hop = max(1, hop)
    window = scipy_signal.get_window("hann", frame, fftbins=True)
    values: list[float] = []
    for start in range(0, x.shape[1] - frame + 1, hop):
        rows = x[:, start : start + frame].astype(numpy.float64)
        spectra = numpy.fft.rfft(rows * window, axis=1)
        for first in range(x.shape[0]):
            for second in range(first + 1, x.shape[0]):
                if numpy.var(rows[first]) == 0.0 or numpy.var(rows[second]) == 0.0:
                    continue
                cross = spectra[first] * numpy.conj(spectra[second])
                keep = (numpy.abs(spectra[first]) > FLOOR_AMPLITUDE) & (numpy.abs(spectra[second]) > FLOOR_AMPLITUDE)
                if numpy.any(keep):
                    values.append(float(numpy.real(numpy.mean(cross[keep] / numpy.abs(cross[keep])))))
    return float(numpy.mean(values)) if values else float("nan")


def phase_values(
    samples: numpy.ndarray, bounds: tuple[Sequence[int], Sequence[int]], frame: int, hop: int
) -> list[float]:
    """Return the phase correlation of each window of all `samples`, in frames of `frame` and hops of `hop`."""
    return [
        phase_correlation(samples[:, first:stop], frame, hop) for first, stop in zip(bounds[0], bounds[1], strict=True)
    ]


@dataclass(frozen=True)
class SampleSettings:
    """The settings a sample measure of one channel reads: its bounds, thresholds and spectral geometry."""

    low: float
    high: float
    silence_threshold: float | None
    clip_threshold: float | None
    spectral_frame: int
    spectral_hop: int
    percentile: float
    entropy_bins: int


def _required(value: float | None) -> float:
    """Return `value`, which a checked measure requires, or raise if the type has none."""
    assert value is not None
    return value


def sample_measure(name: str, window: numpy.ndarray, settings: SampleSettings) -> float:
    """Return the measure `name` of `window` under `settings`, from the functions above."""
    dispatch: dict[str, Any] = {  # noqa: ANN401 - one entry per sample measure, with its own signature
        "silent_fraction": lambda w: silent_fraction(w, _required(settings.silence_threshold)),
        "silence_at_beginning_fraction": lambda w: silence_at_beginning_fraction(
            w, _required(settings.silence_threshold)
        ),
        "silence_at_end_fraction": lambda w: silence_at_end_fraction(w, _required(settings.silence_threshold)),
        "headroom": lambda w: headroom(w, settings.low, settings.high),
        "clipped_at_threshold_fraction": lambda w: clipped_at_threshold_fraction(w, _required(settings.clip_threshold)),
        "spectral_gating_snr_db": lambda w: spectral_gating_snr_db(
            w, settings.spectral_frame, settings.spectral_hop, settings.percentile
        ),
        "peak_snr_db": lambda w: peak_snr_db(w, settings.spectral_frame, settings.spectral_hop, settings.percentile),
        "modulation_depth": modulation_depth,
        "rms": rms,
        "variance": variance,
        "dynamic_range": dynamic_range,
        "mean_absolute": mean_absolute,
        "mean_absolute_deviation": mean_absolute_deviation,
        "shannon_entropy": lambda w: shannon_entropy(w, settings.entropy_bins),
        "crest_factor": crest_factor,
        "amplitude_skew": amplitude_skew,
        "amplitude_kurtosis": amplitude_kurtosis,
        "amplitude_interquartile_range": amplitude_interquartile_range,
        "zero_crossing_rate": zero_crossing_rate,
    }
    return float(dispatch[name](window))
