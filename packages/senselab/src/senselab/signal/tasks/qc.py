"""`signal.qc`: where a regular series is broken, and how much of each window is, as intervals and measures.

The backend `numpy` and its worker (`load`, `handle`) are this module; the functions below it find one kind of fault in
one channel's samples. Bounds, minimum runs and frame lengths are per channel type in `data/qc.yaml` (`SETTINGS`).
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from importlib import resources
from typing import Any

import numpy
from pydantic import Field, model_validator
from scipy import signal as scipy_signal
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import ChannelInfo, RegularSeries
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import UnsupportedInput
from senselab_worker.units import frame_at

from senselab.signal.tasks import qc_measures, rescale, series
from senselab.signal.tasks.floor import FLOOR_AMPLITUDE, FLOOR_DBFS
from senselab.signal.tasks.windows import WindowsParams, windows_of

__all__ = ["SETTINGS", "QcMeasure", "QcParams", "clip_events", "discontinuities", "flat_runs"]
WORKER_MODULE = "senselab.signal.tasks.qc"
_SETTINGS_FILE = "signal/data/qc.yaml"
SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(_SETTINGS_FILE), "qc.yaml")
POSITIVE, NEGATIVE = 1.0, -1.0
"""The value of a clip event's `polarity` column: the run tracks the file's maximum or its minimum."""
NOT_MEASURED = Absent(cause_class="content", cause="not-measured")
"""The `clipping` of a series with a channel of a type that has no ClipDaT: not an empty set, which reads as none."""
BLOCK_FRAMES = 1 << 20
"""Samples converted to float64 at once; it bounds memory and changes no value."""


class QcMeasure(StrEnum):
    """What `signal.qc` measures of a window."""

    SNR_DB = "snr_db"
    SNR_FRAMES_LEFT_OUT = "snr_frames_left_out"
    LINE_NOISE_DB = "line_noise_db"
    CLIPPED_FRACTION = "clipped_fraction"
    OUT_OF_RANGE_FRACTION = "out_of_range_fraction"
    AT_RANGE_FRACTION = "at_range_fraction"
    SILENT_FRACTION = "silent_fraction"
    SILENCE_AT_BEGINNING_FRACTION = "silence_at_beginning_fraction"
    SILENCE_AT_END_FRACTION = "silence_at_end_fraction"
    HEADROOM = "headroom"
    SPECTRAL_GATING_SNR_DB = "spectral_gating_snr_db"
    CLIPPED_AT_THRESHOLD_FRACTION = "clipped_at_threshold_fraction"
    MODULATION_DEPTH = "modulation_depth"
    RMS = "rms"
    VARIANCE = "variance"
    DYNAMIC_RANGE = "dynamic_range"
    MEAN_ABSOLUTE = "mean_absolute"
    MEAN_ABSOLUTE_DEVIATION = "mean_absolute_deviation"
    SHANNON_ENTROPY = "shannon_entropy"
    CREST_FACTOR = "crest_factor"
    PEAK_SNR_DB = "peak_snr_db"
    AMPLITUDE_SKEW = "amplitude_skew"
    AMPLITUDE_KURTOSIS = "amplitude_kurtosis"
    AMPLITUDE_INTERQUARTILE_RANGE = "amplitude_interquartile_range"
    PHASE_CORRELATION = "phase_correlation"
    ZERO_CROSSING_RATE = "zero_crossing_rate"


UNITS = {
    QcMeasure.SNR_DB: "dB",
    QcMeasure.SNR_FRAMES_LEFT_OUT: "1",
    QcMeasure.LINE_NOISE_DB: "dB",
    QcMeasure.CLIPPED_FRACTION: "1",
    QcMeasure.OUT_OF_RANGE_FRACTION: "1",
    QcMeasure.AT_RANGE_FRACTION: "1",
    QcMeasure.SILENT_FRACTION: "1",
    QcMeasure.SILENCE_AT_BEGINNING_FRACTION: "1",
    QcMeasure.SILENCE_AT_END_FRACTION: "1",
    QcMeasure.SPECTRAL_GATING_SNR_DB: "dB",
    QcMeasure.CLIPPED_AT_THRESHOLD_FRACTION: "1",
    QcMeasure.MODULATION_DEPTH: "1",
    QcMeasure.SHANNON_ENTROPY: "bit",
    QcMeasure.CREST_FACTOR: "1",
    QcMeasure.PEAK_SNR_DB: "dB",
    QcMeasure.AMPLITUDE_SKEW: "1",
    QcMeasure.AMPLITUDE_KURTOSIS: "1",
    QcMeasure.PHASE_CORRELATION: "1",
    QcMeasure.ZERO_CROSSING_RATE: "1",
}
"""The unit of a measure that is not in the channel's own unit."""

_CHANNEL_UNIT_MEASURES = frozenset(
    {
        QcMeasure.HEADROOM,
        QcMeasure.RMS,
        QcMeasure.DYNAMIC_RANGE,
        QcMeasure.MEAN_ABSOLUTE,
        QcMeasure.MEAN_ABSOLUTE_DEVIATION,
        QcMeasure.AMPLITUDE_INTERQUARTILE_RANGE,
    }
)
"""Measures whose unit is the channel's own unit; `variance` is that unit squared."""


def _unit(measure: QcMeasure, channel: ChannelInfo) -> str:
    """Return the unit of `measure` for `channel`, in the channel's unit where the measure is a sample value."""
    if measure is QcMeasure.VARIANCE:
        return f"{channel.units}^2"
    return channel.units if measure in _CHANNEL_UNIT_MEASURES else UNITS[measure]


class QcParams(TaskParams):
    """Params of `signal.qc`: the per-window `measures`, their `window_s`, the mains `line_hz` and a device's bounds."""

    measures: tuple[QcMeasure, ...] = Field(
        default=(QcMeasure.OUT_OF_RANGE_FRACTION, QcMeasure.AT_RANGE_FRACTION),
        min_length=1,
        description="`snr_db`, `snr_frames_left_out` (the share of silent frames `snr_db` ignores), "
        "`line_noise_db` (needs `line_hz`), `clipped_fraction` (types with ClipDaT only), "
        "`out_of_range_fraction`, `at_range_fraction`, `silent_fraction`, "
        "`silence_at_beginning_fraction`, `silence_at_end_fraction` and `clipped_at_threshold_fraction` "
        "(types with a clip threshold in `data/qc.yaml` only), `headroom`, "
        "`spectral_gating_snr_db`, `peak_snr_db`, `modulation_depth`, `rms`, `variance`, `dynamic_range`, "
        "`mean_absolute`, `mean_absolute_deviation`, `shannon_entropy`, `crest_factor`, `amplitude_skew`, "
        "`amplitude_kurtosis`, `amplitude_interquartile_range`, `zero_crossing_rate` and "
        "`phase_correlation` (one column per window, not per channel).",
        examples=[["snr_db", "out_of_range_fraction"]],
    )
    window_s: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Window length in seconds, the windows tiling the recording with a short tail folded into the "
        "last; None is one window over the whole recording.",
        examples=[1.0],
    )
    line_hz: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="The mains frequency `line_noise_db` is read at, 50 or 60 by the region; required with it.",
        examples=[50.0],
    )
    valid_range: tuple[float, float] | None = Field(
        default=None,
        description="The sensor's `[low, high]` in the channels' own units; None takes the channel type's `range`.",
        examples=[[-8.0, 8.0]],
    )
    gap_min_s: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="The shortest run of zeros that is a gap; None takes the channel type's.",
        examples=[0.05],
    )
    flatline_min_s: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="The shortest run of one value that is a flatline; None takes the channel type's.",
        examples=[0.5],
    )

    @model_validator(mode="after")
    def _the_params_agree(self) -> "QcParams":
        if len(set(self.measures)) != len(self.measures):
            raise ValueError(f"measures repeat: {[str(m) for m in self.measures]}")
        if (QcMeasure.LINE_NOISE_DB in self.measures) != (self.line_hz is not None):
            raise ValueError("line_hz is given with the measure line_noise_db and only then")
        if self.valid_range is not None:
            low, high = self.valid_range
            if not (math.isfinite(low) and math.isfinite(high) and low < high):
                raise ValueError(f"valid_range must be finite with low below high, got {list(self.valid_range)}")
        return self


@task(
    name="signal.qc",
    version="2",
    kind="transform",
    data_sources=(_SETTINGS_FILE, "signal/data/units.yaml"),
    input_forms={"series": "senselab.signal.tasks.forms:faulted"},
)
class Qc:
    """Where each channel of a regularly sampled series is broken, and per window how much it is, with no verdict.

    `gaps` are runs of exact zeros, `flatline` runs of one non-zero value, each at least the minimum long (the channel
    type's, or `gap_min_s` and `flatline_min_s`); `clipping` are ClipDaT's runs held at the channel's own extreme, each
    ending at its last sample within the near threshold, with `polarity` (+1 or -1) as a value column; `discontinuities`
    are the steps between two samples that exceed the type's factor of the local variation either side. Each is an
    `Intervals` of sample ranges, labeled by the channel's index; the four overlap where one fault is another's (a
    clipped run is also flat). ClipDaT measures against zero, so only types with a `clip` entry in `data/qc.yaml`
    (`audio`) have it: `clipped_fraction` is refused on others and their `clipping` is `Absent` (`not-measured`), and
    `at_range_fraction` and `out_of_range_fraction` are their ceiling measures. `measures` is the windows with value
    columns `<channel>.<measure>`: `snr_db` is the mean frame variance over the `snr_noise_percentile` frame's,
    `snr_frames_left_out` the share of frames with no variance above float32's step, which `snr_db` ignores,
    `line_noise_db` the share of power within `line_half_width_hz` of `line_hz`, `clipped_fraction` the share of samples
    in a clip event, `out_of_range_fraction` the share beyond `valid_range` (the type's `range` by default) and
    `at_range_fraction` the share at or beyond it, to the type's `at_range_tolerance` (one int16 step on `FS`, else half
    a float32 step): a sensor that saturates reports its rail, not more. A window with no frame above float32's step
    reads `FLOOR_DBFS` for `snr_db`; so does one without line power for `line_noise_db`. The further measures are
    of the window's samples alone, per channel: `silent_fraction` the share below the type's `silence_threshold`,
    `silence_at_beginning_fraction` and `silence_at_end_fraction` the lead and tail before the first and after the
    last sample at or above it, `headroom` the nearer distance to `valid_range`, `clipped_at_threshold_fraction`
    the share at or above the type's `clip_threshold`, `spectral_gating_snr_db` the mean over the frequency
    bins above float32's step of the frame power over the `snr_noise_percentile` frame magnitude squared,
    `peak_snr_db` the peak spectral
    magnitude over the root mean square noise floor, `modulation_depth` the `(max - min) / (max + min)` of the
    Hilbert magnitude, `rms`, population `variance`, `dynamic_range`, `mean_absolute` and
    `mean_absolute_deviation`, `shannon_entropy` in `entropy_bins` bins over the window's range, `crest_factor`
    the peak over the RMS, population `amplitude_skew` and `amplitude_kurtosis`, `amplitude_interquartile_range`
    and `zero_crossing_rate` the sign changes over `n - 1` steps. `silent_fraction`, its lead and tail and
    `clipped_at_threshold_fraction` are refused on types without a threshold in `data/qc.yaml` (`audio` only).
    A measure undefined on a window, such as `crest_factor` of silence or `amplitude_kurtosis` of a constant
    window, reads NaN, and a spectral measure with no peak or noise reads `FLOOR_DBFS`.
    `phase_correlation` is the one exception to the per-channel columns: one column per window, the mean
    zero-lag phase correlation of each pair of channels over the type's spectral frames.
    """

    inputs = {"series": RegularSeries}
    outputs = {
        "clipping": Intervals,
        "gaps": Intervals,
        "flatline": Intervals,
        "discontinuities": Intervals,
        "measures": Intervals,
    }
    Params = QcParams


@series.host_backend(
    "signal.qc",
    WORKER_MODULE,
    requirements=("numpy", "pyyaml", "scipy"),
    data_sources=(_SETTINGS_FILE, "signal/data/units.yaml"),
    version="2",
)
class Numpy:
    """The fault finders and measures in numpy."""


def _blocks(size: int, block: int) -> Sequence[slice]:
    return [slice(a, min(a + block, size)) for a in range(0, size, block)]


def _held_runs(x: numpy.ndarray, value: float, minimum_run: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return the first sample and the one after the last of each run of at least `minimum_run` samples of `value`."""
    firsts, stops = series.true_runs(x == value)
    keep = stops - firsts >= minimum_run
    return firsts[keep], stops[keep]


def _short_of(x: numpy.ndarray, edge: float, above: bool) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return the runs of samples not at or past `edge` (`above`: at or above it; else at or below it)."""
    mask = numpy.empty(x.size, dtype=bool)
    for block in _blocks(x.size, BLOCK_FRAMES):
        values = x[block].astype(numpy.float64)
        mask[block] = values < edge if above else values > edge
    return series.true_runs(mask)


def clip_events(  # noqa: PLR0913 - ClipDaT's own constants and the full scale
    x: numpy.ndarray, near_threshold: float, leniency_samples: int, minimum_extreme: float, full_scale: float
) -> list[tuple[int, int, float]]:
    """Return ClipDaT's runs pinned at `x`'s own extreme as `(first, last, polarity)`, `last` inclusive.

    An extreme below `full_scale` is held by two or more samples in a row, one within one int16 step of it by one.
    A run extends while samples stay within `near_threshold` of the extreme, through at most `leniency_samples` short of
    it in a row, and ends at its last sample within it; an extreme under `minimum_extreme` in magnitude is not watched.
    """
    n = x.size
    if not n:
        return []
    full = full_scale * (1.0 - 1.0 / 32768.0)
    none = (numpy.empty(0, dtype=numpy.int64),) * 2
    extremes = {POSITIVE: float(x.max()), NEGATIVE: float(x.min())}
    held = {
        polarity: _held_runs(x, extreme, 1 if abs(extreme) >= full else 2) if abs(extreme) >= minimum_extreme else none
        for polarity, extreme in extremes.items()
    }
    short = {p: _short_of(x, near_threshold * extremes[p], p == POSITIVE) if held[p][0].size else none for p in held}
    closings = {p: short[p][0][short[p][1] - short[p][0] > leniency_samples] + leniency_samples for p in held}
    events: list[tuple[int, int, float]] = []
    i = 0
    while True:
        starts = {}
        for polarity, (firsts, stops) in held.items():
            at = int(numpy.searchsorted(stops, i, side="right"))
            if at < firsts.size:
                starts[polarity] = max(int(firsts[at]), i)
        if not starts:
            return events
        polarity = min(starts, key=lambda p: starts[p])
        i = starts[polarity]
        at = int(numpy.searchsorted(closings[polarity], i + 1 + leniency_samples))
        if at < closings[polarity].size:
            closing = int(closings[polarity][at])
            events.append((i, closing - leniency_samples - 1, polarity))
            i = closing + 1
        else:
            trailing = short[polarity][1].size > 0 and int(short[polarity][1][-1]) == n
            events.append((i, int(short[polarity][0][-1]) - 1 if trailing else n - 1, polarity))
            i = n


def flat_runs(x: numpy.ndarray, minimum_samples: int) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Return the first sample, the one after the last and the value of each run of `minimum_samples` equal samples."""
    firsts, stops = series.true_runs(x[1:] == x[:-1])
    stops = stops + 1
    long_enough = stops - firsts >= minimum_samples
    return firsts[long_enough], stops[long_enough], x[firsts[long_enough]]


def _deviation(sums: numpy.ndarray, squares: numpy.ndarray, first: numpy.ndarray, last: numpy.ndarray) -> numpy.ndarray:
    """Return the standard deviation of each run `[first, last)` from the cumulative sums and squares.

    A run of one sample has deviation 0, exactly: the cumulative-sum difference leaves a rounding
    residue that depends on where the block started.
    """
    count = last - first
    mean = (sums[last] - sums[first]) / count
    deviation = numpy.sqrt(numpy.maximum((squares[last] - squares[first]) / count - mean * mean, 0.0))
    return numpy.asarray(numpy.where(count == 1, 0.0, deviation))


def discontinuities(x: numpy.ndarray, window: int, factor: float, block: int = BLOCK_FRAMES) -> numpy.ndarray:
    """Return the index `i` of each step `x[i] -> x[i + 1]` larger than `factor` times the larger deviation either side.

    The deviation is the standard deviation of the `window` samples before the step and of the `window` after it,
    neither holding the step, so a step does not raise its own reference and a constant offset is not variation.
    Steps are found in blocks of `block`, each read with `window` samples either side, and give the same indices
    whatever the block.
    """
    n = x.size
    found: list[numpy.ndarray] = []
    for steps in _blocks(n - 1, block):
        low, high = max(steps.start + 1 - window, 0), min(steps.stop + window, n)
        v = x[low:high].astype(numpy.float64)
        sums, squares = (numpy.concatenate(([0.0], numpy.cumsum(a))) for a in (v, v * v))
        i = numpy.arange(steps.start, steps.stop)
        reference = numpy.maximum(
            _deviation(sums, squares, numpy.maximum(i + 1 - window, 0) - low, i + 1 - low),
            _deviation(sums, squares, i + 1 - low, numpy.minimum(i + 1 + window, n) - low),
        )
        found.append(i[numpy.abs(v[i + 1 - low] - v[i - low]) > factor * reference])
    return numpy.concatenate(found) if found else numpy.empty(0, dtype=numpy.int64)


def _frame_power(x: numpy.ndarray, frame: int) -> numpy.ndarray:
    """Return the variance of each whole frame of `x` (one frame of the whole window if it is shorter)."""
    count = max(1, x.size // frame)
    size = x.size if x.size < frame else frame
    rows = max(1, BLOCK_FRAMES // size)
    return numpy.concatenate(
        [
            x[first * size : min(first + rows, count) * size].astype(numpy.float64).reshape(-1, size).var(axis=1)
            for first in range(0, count, rows)
        ]
    )


def _measured_power(x: numpy.ndarray, frame: int) -> tuple[numpy.ndarray, int]:
    """Return the frame variances of `x` over float32's step squared, and the number of frames; the rest are silent."""
    power = _frame_power(x, frame)
    return power[power > FLOOR_AMPLITUDE**2], power.size


def snr_db(x: numpy.ndarray, frame: int, percentile: float) -> float:
    """Return `10 log10` of the mean frame variance of `x` over its `percentile` frame's; `FLOOR_DBFS` if unmeasured.

    A frame whose variance is at or under float32's step squared is unmeasured and is in neither.
    """
    power, _ = _measured_power(x, frame)
    if not power.size:
        return FLOOR_DBFS
    return float(10.0 * numpy.log10(float(power.mean()) / float(numpy.percentile(power, percentile))))


def snr_frames_left_out(x: numpy.ndarray, frame: int) -> float:
    """Return the share of the frames of `x` that `snr_db` leaves out as unmeasured."""
    measured, frames = _measured_power(x, frame)
    return 1.0 - measured.size / frames


def line_noise_db(x: numpy.ndarray, rate: float, line_hz: float, half_width_hz: float) -> float:
    """Return `10 log10` of the share of `x`'s power within `half_width_hz` of `line_hz`, `FLOOR_DBFS` if none."""
    v = x.astype(numpy.float64)
    power = numpy.abs(numpy.fft.rfft((v - v.mean()) * scipy_signal.get_window("hann", v.size, fftbins=True))) ** 2
    near = numpy.abs(numpy.fft.rfftfreq(v.size, 1.0 / rate) - line_hz) <= half_width_hz
    total, line = float(power.sum()), float(power[near].sum())
    return float(10.0 * numpy.log10(line / total)) if line > 0.0 and total > 0.0 else FLOOR_DBFS


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


@dataclass(frozen=True)
class _Settings:
    """One channel's table with the run's overrides: its bounds in its own units and its minimum runs."""

    table: Mapping[str, Any]
    scale: float
    low: float
    high: float
    gap_min_s: float
    flatline_min_s: float
    silence_threshold: float | None
    clip_threshold: float | None


def _settings(channel: ChannelInfo, params: QcParams) -> _Settings:
    if channel.type not in SETTINGS:
        raise UnsupportedInput(f"no qc bounds for channel type {channel.type!r}; data/qc.yaml has {sorted(SETTINGS)}")
    table = SETTINGS[channel.type]
    scale = 1.0 if table["units"] == channel.units else rescale.factor(table["units"], channel.units)
    low, high = params.valid_range or (float(table["range"][0]) * scale, float(table["range"][1]) * scale)
    return _Settings(
        table,
        scale,
        low,
        high,
        params.gap_min_s or float(table["gap_min_s"]),
        params.flatline_min_s or float(table["flatline_min_s"]),
        float(table["silence_threshold"]) * scale if "silence_threshold" in table else None,
        float(table["clip_threshold"]) * scale if "clip_threshold" in table else None,
    )


def _samples(seconds: float, rate: float, ceil: bool) -> int:
    exact = series.samples_in(seconds, rate)
    return max(1, math.ceil(exact) if ceil else math.floor(exact))


def _window_bounds(source: Any, params: QcParams) -> tuple[numpy.ndarray, numpy.ndarray]:  # noqa: ANN401
    if params.window_s is None:
        return numpy.array([0], dtype=numpy.int64), numpy.array(
            [series.ns_at(source.frames, source.sampling_rate)], dtype=numpy.int64
        )
    plan = WindowsParams(length_s=params.window_s, tail="fold", min_tail_s=params.window_s)
    starts, ends = windows_of(source.frames, source.sampling_rate, plan)
    return numpy.array(starts, dtype=numpy.int64), numpy.array(ends, dtype=numpy.int64)


def _channel_events(x: numpy.ndarray, rate: float, channel: ChannelInfo, params: QcParams) -> dict[str, Any]:
    settings = _settings(channel, params)
    table = settings.table
    clips = (
        clip_events(
            x,
            float(table["clip"]["near_threshold"]),
            int(table["clip"]["leniency_samples"]),
            float(table["clip"]["minimum_extreme"]) * settings.scale,
            max(abs(settings.low), abs(settings.high)),
        )
        if "clip" in table
        else []
    )
    zero_firsts, zero_stops = series.true_runs(x == 0.0)
    long_zeros = zero_stops - zero_firsts >= _samples(settings.gap_min_s, rate, ceil=True)
    flat_firsts, flat_stops, flat_values = flat_runs(x, _samples(settings.flatline_min_s, rate, ceil=True))
    steps = discontinuities(
        x, _samples(table["discontinuity_window_s"], rate, ceil=False), float(table["discontinuity_local_factor"])
    )
    return {
        "clipping": ([c[0] for c in clips], [c[1] + 1 for c in clips], [c[2] for c in clips]),
        "gaps": (zero_firsts[long_zeros].tolist(), zero_stops[long_zeros].tolist(), None),
        "flatline": (flat_firsts[flat_values != 0.0].tolist(), flat_stops[flat_values != 0.0].tolist(), None),
        "discontinuities": (steps.tolist(), (steps + 1).tolist(), None),
    }


def _covered(firsts: Sequence[int], stops: Sequence[int], at: numpy.ndarray) -> numpy.ndarray:
    """Return how many samples of the disjoint, sorted runs `[firsts[i], stops[i])` lie before each index in `at`."""
    begin, end = numpy.asarray(firsts, dtype=numpy.int64), numpy.asarray(stops, dtype=numpy.int64)
    if not begin.size:
        return numpy.zeros(at.shape, dtype=numpy.int64)
    whole = numpy.concatenate(([0], numpy.cumsum(end - begin)))
    started = numpy.searchsorted(begin, at, side="right")
    last = numpy.maximum(started - 1, 0)
    partial = numpy.minimum(end[last] - begin[last], at - begin[last])
    return numpy.where(started > 0, whole[last] + partial, 0)


def _outside(x: numpy.ndarray, low: float, high: float) -> numpy.ndarray:
    mask = numpy.empty(x.size, dtype=bool)
    for block in _blocks(x.size, BLOCK_FRAMES):
        values = x[block].astype(numpy.float64)
        mask[block] = (values < low) | (values > high)
    return mask


def _at_range(x: numpy.ndarray, settings: _Settings) -> numpy.ndarray:
    """Return the mask of samples at or beyond a bound, to the type's `at_range_tolerance` or half a float32 step."""
    low, high = settings.low, settings.high
    tolerance = settings.table.get("at_range_tolerance")
    slack_low, slack_high = (
        (float(tolerance) * settings.scale,) * 2
        if tolerance is not None
        else (float(numpy.spacing(numpy.float32(abs(b)))) / 2.0 for b in (low, high))
    )
    mask = numpy.empty(x.size, dtype=bool)
    for block in _blocks(x.size, BLOCK_FRAMES):
        values = x[block].astype(numpy.float64)
        mask[block] = (values <= low + slack_low) | (values >= high - slack_high)
    return mask


def _sample_measure(measure: QcMeasure, window: numpy.ndarray, settings: _Settings, rate: float) -> float:
    """Return a measure of `window` that reads only its samples, from `qc_measures`."""
    table = settings.table
    return qc_measures.sample_measure(
        str(measure),
        window,
        qc_measures.SampleSettings(
            settings.low,
            settings.high,
            settings.silence_threshold,
            settings.clip_threshold,
            _samples(table["spectral_frame_s"], rate, ceil=False),
            _samples(table["spectral_hop_s"], rate, ceil=False),
            float(table["snr_noise_percentile"]),
            int(table["entropy_bins"]),
        ),
    )


def _window_values(  # noqa: PLR0913 - the samples, their channel, rate and clip events, the windows and the params
    x: numpy.ndarray,
    rate: float,
    channel: ChannelInfo,
    clips: tuple[Sequence[int], Sequence[int]],
    bounds: tuple[Sequence[int], Sequence[int]],
    params: QcParams,
) -> list[list[float]]:
    settings = _settings(channel, params)
    table = settings.table
    firsts, stops = numpy.asarray(bounds[0], dtype=numpy.int64), numpy.asarray(bounds[1], dtype=numpy.int64)
    clipped = (_covered(*clips, stops) - _covered(*clips, firsts)) / numpy.maximum(stops - firsts, 1)
    outside = _outside(x, settings.low, settings.high) if QcMeasure.OUT_OF_RANGE_FRACTION in params.measures else None
    at_range = _at_range(x, settings) if QcMeasure.AT_RANGE_FRACTION in params.measures else None
    frame = _samples(table["snr_frame_s"], rate, ceil=False)
    rows: list[list[float]] = []
    for w, (first, stop) in enumerate(zip(firsts.tolist(), stops.tolist(), strict=True)):
        window = x[first:stop]
        row: list[float] = []
        for measure in params.measures:
            if measure is QcMeasure.PHASE_CORRELATION:
                continue
            elif measure is QcMeasure.SNR_DB:
                row.append(snr_db(window, frame, float(table["snr_noise_percentile"])))
            elif measure is QcMeasure.SNR_FRAMES_LEFT_OUT:
                row.append(snr_frames_left_out(window, frame))
            elif measure is QcMeasure.LINE_NOISE_DB:
                row.append(
                    line_noise_db(window, rate, float(params.line_hz or 0.0), float(table["line_half_width_hz"]))
                )
            elif measure is QcMeasure.CLIPPED_FRACTION:
                row.append(float(clipped[w]))
            elif measure is QcMeasure.OUT_OF_RANGE_FRACTION:
                assert outside is not None
                row.append(float(outside[first:stop].mean()))
            elif measure is QcMeasure.AT_RANGE_FRACTION:
                assert at_range is not None
                row.append(float(at_range[first:stop].mean()))
            else:
                row.append(_sample_measure(measure, window, settings, rate))
        rows.append(row)
    return rows


def _check(source: Any, params: QcParams) -> None:  # noqa: ANN401
    """Refuse a measure the series' channel types or rate cannot give.

    Raises:
        UnsupportedInput: if `clipped_fraction` is asked of a type without ClipDaT, a silence or
            clipped-at-threshold measure of a type without its threshold, or the mains band passes Nyquist.
    """
    silence_measures = {
        QcMeasure.SILENT_FRACTION,
        QcMeasure.SILENCE_AT_BEGINNING_FRACTION,
        QcMeasure.SILENCE_AT_END_FRACTION,
    }
    for channel in source.channels:
        settings = _settings(channel, params)
        if QcMeasure.CLIPPED_FRACTION in params.measures and "clip" not in settings.table:
            raise UnsupportedInput(
                f"clipped_fraction is ClipDaT, measured on {sorted(t for t, v in SETTINGS.items() if 'clip' in v)} "
                f"only, not on channel type {channel.type!r}; out_of_range_fraction is its ceiling measure"
            )
        if silence_measures & set(params.measures) and settings.silence_threshold is None:
            raise UnsupportedInput(
                f"silence measures need a silence_threshold in data/qc.yaml, which "
                f"{sorted(t for t, v in SETTINGS.items() if 'silence_threshold' in v)} have, "
                f"not channel type {channel.type!r}"
            )
        if QcMeasure.CLIPPED_AT_THRESHOLD_FRACTION in params.measures and settings.clip_threshold is None:
            raise UnsupportedInput(
                f"clipped_at_threshold_fraction needs a clip_threshold in data/qc.yaml, which "
                f"{sorted(t for t, v in SETTINGS.items() if 'clip_threshold' in v)} have, "
                f"not channel type {channel.type!r}; out_of_range_fraction is its ceiling measure"
            )
        if params.line_hz is not None:
            edge = params.line_hz + float(settings.table["line_half_width_hz"])
            if edge > source.sampling_rate / 2.0:
                raise UnsupportedInput(
                    f"the band around {params.line_hz} Hz reaches {edge} Hz, past Nyquist "
                    f"{source.sampling_rate / 2.0} Hz at {source.sampling_rate} Hz; line_noise_db needs a higher rate"
                )


def _work(inputs: Mapping[str, Any], params: QcParams) -> dict[str, Any]:
    source = series.series_of(inputs["series"])
    rate = float(source.sampling_rate)
    _check(source, params)
    samples = series.samples_of(source)
    starts, ends = _window_bounds(source, params)
    bounds = ([frame_at(int(s), rate) for s in starts], [frame_at(int(e), rate) for e in ends])
    found = [_channel_events(samples[k], rate, c, params) for k, c in enumerate(source.channels)]
    out: dict[str, Any] = {}
    for port in ("clipping", "gaps", "flatline", "discontinuities"):
        firsts = [f for events in found for f in events[port][0]]
        stops = [s for events in found for s in events[port][1]]
        labels = [k for k, events in enumerate(found) for _ in events[port][0]]
        polarity = [p for events in found for p in (events[port][2] or [])]
        columns = [("polarity", "1")] if port == "clipping" else []
        out[port] = series.intervals_of(
            source,
            firsts,
            stops,
            labels,
            columns=columns,
            values=numpy.array(polarity, dtype=numpy.float64).reshape(-1, 1) if columns else None,
        )
    if any("clip" not in _settings(c, params).table for c in source.channels):
        out["clipping"] = NOT_MEASURED
    names = [f"{c.name}.{m}" for c in source.channels for m in params.measures if m is not QcMeasure.PHASE_CORRELATION]
    units = [_unit(m, c) for c in source.channels for m in params.measures if m is not QcMeasure.PHASE_CORRELATION]
    per_channel = [
        _window_values(samples[k], rate, c, tuple(found[k]["clipping"][:2]), bounds, params)
        for k, c in enumerate(source.channels)
    ]
    blocks = [numpy.asarray(rows, dtype=numpy.float64) for rows in per_channel]
    if QcMeasure.PHASE_CORRELATION in params.measures:
        names.append("phase_correlation")
        units.append("1")
        table = _settings(source.channels[0], params).table
        phase = qc_measures.phase_values(
            samples,
            bounds,
            _samples(table["spectral_frame_s"], rate, ceil=False),
            _samples(table["spectral_hop_s"], rate, ceil=False),
        )
        blocks.append(numpy.asarray(phase, dtype=numpy.float64).reshape(-1, 1))
    out["measures"] = Intervals(
        start_ns=starts,
        end_ns=ends,
        label=numpy.arange(starts.size, dtype=numpy.int64),
        clock_id=series.clock_of(source),
        time_step_ns=series.step_ns(rate),
        value_names=tuple(names),
        value_units=tuple(units),
        values=numpy.column_stack(blocks),
    )
    return out


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {<port>: <wire form>}}` per item, or its error."""
    return series.run_items(items, params, QcParams, _work)
