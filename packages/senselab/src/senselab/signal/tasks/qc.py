"""`signal.qc`: where a regular series is broken, and how much of each window is, as intervals and measures.

The backend `numpy` and its worker (`load`, `handle`) are this module; the functions below it find one kind of fault in
one channel's samples. Bounds, minimum runs and frame lengths are per channel type in `data/qc.yaml` (`SETTINGS`).
"""

import math
from collections.abc import Mapping, Sequence
from enum import StrEnum
from fractions import Fraction
from importlib import resources
from typing import Any

import numpy
from pydantic import Field, model_validator
from scipy import signal as scipy_signal
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import ChannelInfo, RegularSeries, frame_at
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import UnsupportedInput
from senselab_worker.units import NS_PER_S

from senselab.signal.tasks import rescale, series
from senselab.signal.tasks.floor import FLOOR_AMPLITUDE, FLOOR_DBFS
from senselab.signal.tasks.windows import WindowsParams, windows_of

__all__ = ["SETTINGS", "QcMeasure", "QcParams", "clip_events", "discontinuities", "flat_runs"]
WORKER_MODULE = "senselab.signal.tasks.qc"
_SETTINGS_FILE = "signal/data/qc.yaml"
SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(_SETTINGS_FILE), "qc.yaml")
POSITIVE, NEGATIVE = 1.0, -1.0
"""The value of a clip event's `polarity` column: the run tracks the file's maximum or its minimum."""


class QcMeasure(StrEnum):
    """What `signal.qc` measures of a window."""

    SNR_DB = "snr_db"
    LINE_NOISE_DB = "line_noise_db"
    CLIPPED_FRACTION = "clipped_fraction"
    OUT_OF_RANGE_FRACTION = "out_of_range_fraction"


UNITS = {
    QcMeasure.SNR_DB: "dB",
    QcMeasure.LINE_NOISE_DB: "dB",
    QcMeasure.CLIPPED_FRACTION: "1",
    QcMeasure.OUT_OF_RANGE_FRACTION: "1",
}


class QcParams(TaskParams):
    """Params of `signal.qc`: the per-window `measures`, the `window_s` they are over and the mains `line_hz`."""

    measures: tuple[QcMeasure, ...] = Field(
        default=(QcMeasure.CLIPPED_FRACTION, QcMeasure.OUT_OF_RANGE_FRACTION),
        min_length=1,
        description="`snr_db`, `line_noise_db` (needs `line_hz`), `clipped_fraction` and `out_of_range_fraction`.",
        examples=[["snr_db", "clipped_fraction"]],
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

    @model_validator(mode="after")
    def _the_line_has_its_measure(self) -> "QcParams":
        if len(set(self.measures)) != len(self.measures):
            raise ValueError(f"measures repeat: {[str(m) for m in self.measures]}")
        if (QcMeasure.LINE_NOISE_DB in self.measures) != (self.line_hz is not None):
            raise ValueError("line_hz is given with the measure line_noise_db and only then")
        return self


@task(name="signal.qc", version="1", kind="transform", data_sources=(_SETTINGS_FILE, "signal/data/units.yaml"))
class Qc:
    """Where each channel of a regularly sampled series is broken, and per window how much it is, with no verdict.

    `gaps` are runs of exact zeros, `flatline` runs of one non-zero value, each at least the channel type's minimum
    long; `clipping` are ClipDaT's runs held at the channel's own extreme, with `polarity` (+1 or -1) as a value
    column; `discontinuities` are the steps between two samples that exceed the channel type's factor of the local
    variation either side. Each is an `Intervals` of sample ranges, labelled by the channel's index; the four
    overlap where one fault is another's (a clipped run is also flat). `measures` is the windows with value columns
    `<channel>.<measure>`: `snr_db` is the mean frame variance over the `snr_noise_percentile` frame's, `line_noise_db`
    the share of power within `line_half_width_hz` of `line_hz`, `clipped_fraction` the share of samples in a clip
    event and `out_of_range_fraction` the share beyond the type's `range`. A window without power reads 0 dB for
    `snr_db` and `FLOOR_DBFS` for `line_noise_db`.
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
)
class Numpy:
    """The fault finders and measures in numpy."""


def _held(x: numpy.ndarray, value: float, minimum_run: int) -> numpy.ndarray:
    """Return the mask of samples in runs of at least `minimum_run` consecutive `value`s."""
    equal = x == value
    if minimum_run <= 1:
        return numpy.asarray(equal)
    firsts, stops = series.true_runs(equal)
    keep = stops - firsts >= minimum_run
    edge = numpy.zeros(x.size + 1, dtype=numpy.int64)
    numpy.add.at(edge, firsts[keep], 1)
    numpy.add.at(edge, stops[keep], -1)
    return numpy.asarray(numpy.cumsum(edge[:-1]) > 0)


def _closings(within: numpy.ndarray, leniency: int) -> numpy.ndarray:
    """Return the indices at which `leniency + 1` samples in a row, the last at that index, are not `within`."""
    total = numpy.concatenate(([0], numpy.cumsum(~within)))
    ends = numpy.arange(leniency, within.size)
    return numpy.asarray(ends[total[ends + 1] - total[ends - leniency] == leniency + 1])


def clip_events(
    x: numpy.ndarray, near_threshold: float, leniency_samples: int, minimum_extreme: float, full_scale: float
) -> list[tuple[int, int, float]]:
    """Return ClipDaT's runs pinned at `x`'s own extreme as `(first, last, polarity)`, `last` inclusive.

    An extreme below `full_scale` is held by two or more samples in a row, one within one int16 step of it by one.
    A run extends while samples stay within `near_threshold` of the extreme, closing at the sample where
    more than `leniency_samples` in a row fell short; an extreme under `minimum_extreme` in magnitude is not watched.
    """
    n = x.size
    if not n:
        return []
    full = full_scale * (1.0 - 1.0 / 32768.0)
    extremes = {POSITIVE: float(x.max()), NEGATIVE: float(x.min())}
    held = {
        polarity: _held(x, extreme, 1 if abs(extreme) >= full else 2)
        if abs(extreme) >= minimum_extreme
        else numpy.zeros(n, dtype=bool)
        for polarity, extreme in extremes.items()
    }
    closings = {
        POSITIVE: _closings(x >= near_threshold * extremes[POSITIVE], leniency_samples),
        NEGATIVE: _closings(x <= near_threshold * extremes[NEGATIVE], leniency_samples),
    }
    candidates = numpy.flatnonzero(held[POSITIVE] | held[NEGATIVE])
    events: list[tuple[int, int, float]] = []
    i = 0
    while (at := int(numpy.searchsorted(candidates, i))) < candidates.size:
        i = int(candidates[at])
        polarity = POSITIVE if held[POSITIVE][i] else NEGATIVE
        later = closings[polarity][numpy.searchsorted(closings[polarity], i + 1 + leniency_samples) :]
        end = int(later[0]) if later.size else max(i, n - 1)
        events.append((i, end, polarity))
        i = end + 1
    return events


def flat_runs(x: numpy.ndarray, minimum_samples: int) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Return the first sample, the one after the last and the value of each run of `minimum_samples` equal samples."""
    firsts, stops = series.true_runs(x[1:] == x[:-1])
    stops = stops + 1
    long_enough = stops - firsts >= minimum_samples
    return firsts[long_enough], stops[long_enough], x[firsts[long_enough]]


def discontinuities(x: numpy.ndarray, window: int, factor: float) -> numpy.ndarray:
    """Return the index `i` of each step `x[i] -> x[i + 1]` larger than `factor` times the larger deviation either side.

    The deviation is the standard deviation of the `window` samples before the step and of the `window` after it,
    neither holding the step, so a step does not raise its own reference and a constant offset is not variation.
    """
    if x.size < 2:  # noqa: PLR2004 - a step needs two samples
        return numpy.empty(0, dtype=numpy.int64)
    sums, squares = (numpy.concatenate(([0.0], numpy.cumsum(v))) for v in (x, x * x))

    def deviation(low: numpy.ndarray, high: numpy.ndarray) -> numpy.ndarray:
        count = high - low
        mean = (sums[high] - sums[low]) / count
        return numpy.asarray(numpy.sqrt(numpy.maximum((squares[high] - squares[low]) / count - mean * mean, 0.0)))

    i = numpy.arange(x.size - 1)
    reference = numpy.maximum(
        deviation(numpy.maximum(i + 1 - window, 0), i + 1), deviation(i + 1, numpy.minimum(i + 1 + window, x.size))
    )
    return numpy.flatnonzero(numpy.abs(numpy.diff(x)) > factor * reference)


def snr_db(x: numpy.ndarray, frame: int, percentile: float) -> float:
    """Return `10 log10` of the mean frame variance of `x` over the `percentile` frame's, floored at float32's step."""
    count = max(1, x.size // frame)
    size = x.size if x.size < frame else frame
    power = x[: count * size].reshape(count, size).var(axis=1)
    floor = FLOOR_AMPLITUDE**2
    return float(
        10.0 * numpy.log10(max(float(power.mean()), floor) / max(float(numpy.percentile(power, percentile)), floor))
    )


def line_noise_db(x: numpy.ndarray, rate: float, line_hz: float, half_width_hz: float) -> float:
    """Return `10 log10` of the share of `x`'s power within `half_width_hz` of `line_hz`, `FLOOR_DBFS` if none."""
    power = numpy.abs(numpy.fft.rfft((x - x.mean()) * scipy_signal.get_window("hann", x.size, fftbins=True))) ** 2
    near = numpy.abs(numpy.fft.rfftfreq(x.size, 1.0 / rate) - line_hz) <= half_width_hz
    total, line = float(power.sum()), float(power[near].sum())
    return float(10.0 * numpy.log10(line / total)) if line > 0.0 and total > 0.0 else FLOOR_DBFS


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _table(channel: ChannelInfo) -> dict[str, Any]:
    if channel.type not in SETTINGS:
        raise UnsupportedInput(f"no qc bounds for channel type {channel.type!r}; data/qc.yaml has {sorted(SETTINGS)}")
    return dict(SETTINGS[channel.type])


def _in_units(value: float, table: Mapping[str, Any], units: str) -> float:
    """Return `value`, given in the table's units, in the channel's `units`."""
    return value if table["units"] == units else value * rescale.factor(table["units"], units)


def _samples(seconds: float, rate: float, ceil: bool) -> int:
    exact = Fraction(series.seconds_ns(seconds)) * Fraction(rate) / NS_PER_S
    return max(1, math.ceil(exact) if ceil else math.floor(exact))


def _mask(length: int, firsts: Sequence[int], stops: Sequence[int]) -> numpy.ndarray:
    edge = numpy.zeros(length + 1, dtype=numpy.int64)
    numpy.add.at(edge, numpy.asarray(firsts, dtype=numpy.int64), 1)
    numpy.add.at(edge, numpy.asarray(stops, dtype=numpy.int64), -1)
    return numpy.asarray(numpy.cumsum(edge[:-1]) > 0)


def _window_bounds(source: Any, params: QcParams) -> tuple[numpy.ndarray, numpy.ndarray]:  # noqa: ANN401
    if params.window_s is None:
        return numpy.array([0], dtype=numpy.int64), numpy.array(
            [series.ns_at(source.frames, source.sampling_rate)], dtype=numpy.int64
        )
    plan = WindowsParams(length_s=params.window_s, tail="fold", min_tail_s=params.window_s)
    starts, ends = windows_of(source.frames, source.sampling_rate, plan)
    return numpy.array(starts, dtype=numpy.int64), numpy.array(ends, dtype=numpy.int64)


def _channel_events(x: numpy.ndarray, rate: float, channel: ChannelInfo) -> dict[str, Any]:
    table = _table(channel)
    clips = clip_events(
        x,
        float(table["clip_near_threshold"]),
        int(table["clip_leniency_samples"]),
        _in_units(float(table["minimum_extreme"]), table, channel.units),
        _in_units(max(abs(float(v)) for v in table["range"]), table, channel.units),
    )
    gap_samples = _samples(table["gap_min_s"], rate, ceil=True)
    zero_firsts, zero_stops = series.true_runs(x == 0.0)
    long_zeros = zero_stops - zero_firsts >= gap_samples
    flat_firsts, flat_stops, flat_values = flat_runs(x, _samples(table["flatline_min_s"], rate, ceil=True))
    steps = discontinuities(
        x, _samples(table["discontinuity_window_s"], rate, ceil=False), float(table["discontinuity_local_factor"])
    )
    return {
        "clipping": ([c[0] for c in clips], [c[1] + 1 for c in clips], [c[2] for c in clips]),
        "gaps": (zero_firsts[long_zeros].tolist(), zero_stops[long_zeros].tolist(), None),
        "flatline": (flat_firsts[flat_values != 0.0].tolist(), flat_stops[flat_values != 0.0].tolist(), None),
        "discontinuities": (steps.tolist(), (steps + 1).tolist(), None),
    }


def _window_values(  # noqa: PLR0913 - the samples, their channel and rate, the clip mask, the windows and the params
    x: numpy.ndarray,
    rate: float,
    channel: ChannelInfo,
    clipped: numpy.ndarray,
    bounds: tuple[Sequence[int], Sequence[int]],
    params: QcParams,
) -> list[list[float]]:
    table = _table(channel)
    low, high = (_in_units(float(v), table, channel.units) for v in table["range"])
    outside = (x < low) | (x > high)
    frame = _samples(table["snr_frame_s"], rate, ceil=False)
    rows: list[list[float]] = []
    for first, stop in zip(*bounds, strict=True):
        window = x[first:stop]
        row: list[float] = []
        for measure in params.measures:
            if measure is QcMeasure.SNR_DB:
                row.append(snr_db(window, frame, float(table["snr_noise_percentile"])))
            elif measure is QcMeasure.LINE_NOISE_DB:
                row.append(
                    line_noise_db(window, rate, float(params.line_hz or 0.0), float(table["line_half_width_hz"]))
                )
            elif measure is QcMeasure.CLIPPED_FRACTION:
                row.append(float(clipped[first:stop].mean()))
            else:
                row.append(float(outside[first:stop].mean()))
        rows.append(row)
    return rows


def _check_line(source: Any, params: QcParams) -> None:  # noqa: ANN401
    if params.line_hz is None:
        return
    for channel in source.channels:
        edge = params.line_hz + float(_table(channel)["line_half_width_hz"])
        if edge > source.sampling_rate / 2.0:
            raise UnsupportedInput(
                f"the band around {params.line_hz} Hz reaches {edge} Hz, past Nyquist "
                f"{source.sampling_rate / 2.0} Hz at "
                f"{source.sampling_rate} Hz; line_noise_db needs a higher rate"
            )


def _work(inputs: Mapping[str, Any], params: QcParams) -> dict[str, Any]:
    source = series.series_of(inputs["series"])
    rate = float(source.sampling_rate)
    _check_line(source, params)
    samples = series.samples_of(source).astype(numpy.float64)
    starts, ends = _window_bounds(source, params)
    bounds = ([frame_at(int(s), rate) for s in starts], [frame_at(int(e), rate) for e in ends])
    found = [_channel_events(samples[k], rate, c) for k, c in enumerate(source.channels)]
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
    names = [f"{c.name}.{m}" for c in source.channels for m in params.measures]
    per_channel = [
        _window_values(samples[k], rate, c, _mask(samples.shape[1], *(found[k]["clipping"][:2])), bounds, params)
        for k, c in enumerate(source.channels)
    ]
    out["measures"] = Intervals(
        start_ns=starts,
        end_ns=ends,
        label=numpy.arange(starts.size, dtype=numpy.int64),
        clock_id=series.clock_of(source),
        time_step_ns=series.step_ns(rate),
        value_names=tuple(names),
        value_units=tuple(UNITS[m] for _ in source.channels for m in params.measures),
        values=numpy.column_stack([numpy.asarray(rows, dtype=numpy.float64) for rows in per_channel]),
    )
    return out


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {<port>: <wire form>}}` per item, or its error."""
    return series.run_items(items, params, QcParams, _work)
