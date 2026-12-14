"""`signal.spectrum`: spectral measures of each window of a regular series, one column per channel and measure.

The backend `numpy` and its worker (`load`, `handle`) are this module; the functions below it are the measures on one
channel. Transform sizes, band tables and the auditory filterbank are per channel type in `data/spectrum.yaml`
(`SETTINGS`).
"""

import math
from collections.abc import Iterator, Mapping, Sequence
from enum import StrEnum
from fractions import Fraction
from importlib import resources
from typing import Any, Literal

import numpy
from pydantic import Field, model_validator
from scipy import signal as scipy_signal
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import ChannelInfo, RegularSeries, frame_at
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import ContentFault, UnsupportedInput
from senselab_worker.units import NS_PER_S

from senselab.signal.tasks import series
from senselab.signal.tasks.envelope import envelope
from senselab.signal.tasks.floor import FLOOR_AMPLITUDE, FLOOR_DBFS

__all__ = ["FLOOR_DBFS", "SETTINGS", "SpectrumParams", "frame_continuity", "ltas_bands", "mean_power"]
WORKER_MODULE = "senselab.signal.tasks.spectrum"
_SETTINGS_FILE = "signal/data/spectrum.yaml"
SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(_SETTINGS_FILE), "spectrum.yaml")
Representation = Literal["welch", "ltas", "gammatone"]


class Measure(StrEnum):
    """What `signal.spectrum` measures of a window."""

    BAND_POWER = "band_power"
    SPECTRAL_ENTROPY = "spectral_entropy"
    DOMINANT_HZ = "dominant_hz"
    ROLLOFF_HZ = "rolloff_hz"
    CONTINUITY = "continuity"


MIN_SAMPLES = 2
"""The fewest samples a window holds for a spectrum: one sample is a level, not a frequency content."""
BLOCK_FRAMES = 4096
"""Frames transformed at once; it bounds memory and changes no value."""
ERB_RATE = 21.4
ERB_SCALE = 4.37e-3
"""The ERB-rate scale of Glasberg and Moore, `21.4 log10(4.37e-3 f + 1)` for `f` in Hz."""
Band = tuple[float, float]
UNITS = {
    Measure.BAND_POWER: "dB",
    Measure.ROLLOFF_HZ: "Hz",
    Measure.DOMINANT_HZ: "Hz",
    Measure.SPECTRAL_ENTROPY: "1",
    Measure.CONTINUITY: "1",
}


class SpectrumParams(TaskParams):
    """Params of `signal.spectrum`: the `representation`, the `measures` and, for `welch`, the `bands` of band power."""

    representation: Representation = Field(
        default="welch",
        description="`welch`: band power over `bands`; `ltas`: over log-spaced bands from the type's low edge to "
        "Nyquist; `gammatone`: the mean level of each ERB-spaced filterbank channel.",
        examples=["welch"],
    )
    measures: tuple[Measure, ...] = Field(
        default=(Measure.BAND_POWER,),
        min_length=1,
        description="`band_power` (dB per band), `rolloff_hz`, `spectral_entropy` (0 to 1), `dominant_hz` and "
        "`continuity` (mean frame-to-frame cosine similarity of the log spectrum, 0 to 1). `gammatone` has only "
        "`band_power`.",
        examples=[["band_power", "rolloff_hz"]],
    )
    bands: Mapping[str, Band] | None = Field(
        default=None,
        description="Named bands `[low, high)` in Hz for `welch` band power; None takes the channel type's table in "
        "`data/spectrum.yaml`.",
        examples=[{"tremor": [4.0, 12.0]}],
    )
    frame_s: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Transform length in seconds; None takes the channel type's.",
        examples=[0.02],
        json_schema_extra={"contract_probe": 0.1},
    )
    hop_s: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Hop between transforms in seconds; None takes the channel type's.",
        examples=[0.005],
        json_schema_extra={"contract_probe": 0.05},
    )

    @model_validator(mode="after")
    def _the_representation_measures_these(self) -> "SpectrumParams":
        if len(set(self.measures)) != len(self.measures):
            raise ValueError(f"measures repeat: {list(self.measures)}")
        if self.frame_s is not None and self.hop_s is not None and self.hop_s > self.frame_s:
            raise ValueError(f"hop_s {self.hop_s} exceeds frame_s {self.frame_s}: frames would skip samples")
        if self.representation == "gammatone" and self.measures != ("band_power",):
            raise ValueError("gammatone measures band_power only")
        if self.representation != "welch" and self.bands is not None:
            raise ValueError(f"bands are for welch; {self.representation} takes its bands from data/spectrum.yaml")
        if self.bands is not None:
            if not self.bands:
                raise ValueError("bands is empty; name at least one band or leave it None")
            for name, (low, high) in self.bands.items():
                if not 0 <= low < high < math.inf:
                    raise ValueError(f"band {name!r} must satisfy 0 <= low < high, got [{low}, {high})")
        return self


@task(name="signal.spectrum", version="3", kind="transform", data_sources=(_SETTINGS_FILE,))
class Spectrum:
    """Spectral measures of each window of a regularly sampled series, as value columns of the windows.

    Channels are not combined. `band_power` is `10 log10` of the mean one-sided power spectral density in a band, in dB
    re the samples' units squared per Hz, so it does not depend on the window, the transform length or the rate; a band
    with no bin or no power reads `FLOOR_DBFS`, and a band reaching past Nyquist is refused. `rolloff_hz`, `dominant_hz`
    and `spectral_entropy` read 0 where the window has no energy. The transform is a periodic Hann window
    on reflect-padded frames, its power averaged over the window's frames; a window shorter than the transform is one
    transform of its own length. The result is one `Intervals` of the windows. Its value columns are
    `<channel>.<measure>` or `<channel>.band_power.<band>`, by channel, then measure in the order of `measures`, then
    band, in dB, Hz or 1.
    """

    inputs = {"series": RegularSeries, "spans": Intervals}
    outputs = {"measures": Intervals}
    Params = SpectrumParams


@series.host_backend(
    "signal.spectrum",
    WORKER_MODULE,
    requirements=("numpy", "pyyaml", "scipy"),
    version="3",
    data_sources=(_SETTINGS_FILE,),
)
class Numpy:
    """The spectral measures in numpy and scipy."""


def _settings(channel: ChannelInfo) -> dict[str, Any]:
    if channel.type not in SETTINGS:
        raise UnsupportedInput(
            f"no spectrum settings for channel type {channel.type!r}; data/spectrum.yaml has {sorted(SETTINGS)}"
        )
    return dict(SETTINGS[channel.type])


def ltas_bands(channel_type: str, rate: float) -> dict[str, Band]:
    """Return the log-spaced bands of `channel_type`'s table from its low edge to Nyquist, named `ltas0`, `ltas1`, ...

    Raises:
        ContentFault: if the low edge is not below Nyquist.
    """
    table = SETTINGS[channel_type]
    low, high = float(table["ltas_low_hz"]), rate / 2.0
    if not 0.0 < low < high:
        raise ContentFault(f"the low edge {low} Hz is not below Nyquist {high} Hz at {rate} Hz")
    edges = numpy.geomspace(low, high, int(table["ltas_bands"]) + 1)
    return {f"ltas{k}": (float(edges[k]), float(edges[k + 1])) for k in range(len(edges) - 1)}


def erb_space(low_hz: float, high_hz: float, n_channels: int) -> numpy.ndarray:
    """Return `n_channels` centre frequencies equally spaced on the ERB-rate scale from `low_hz` to `high_hz`."""
    low, high = (ERB_RATE * numpy.log10(ERB_SCALE * f + 1.0) for f in (low_hz, high_hz))
    return numpy.asarray((10.0 ** (numpy.linspace(low, high, n_channels) / ERB_RATE) - 1.0) / ERB_SCALE)


def _bands(params: SpectrumParams, channel_type: str, rate: float) -> dict[str, Band]:
    """Return the named bands of `params` at `rate`.

    Raises:
        UnsupportedInput: if a band reaches past Nyquist.
    """
    if params.representation == "ltas":
        return ltas_bands(channel_type, rate)
    bands = (
        dict(params.bands)
        if params.bands is not None
        else {name: (float(lo), float(hi)) for name, (lo, hi) in SETTINGS[channel_type]["bands"].items()}
    )
    past = {name: edges for name, edges in bands.items() if edges[1] > rate / 2.0}
    if past:
        raise UnsupportedInput(
            f"bands {past} reach past Nyquist {rate / 2.0} Hz at {rate} Hz; pass `bands` that fit this rate"
        )
    return bands


def _gammatone_names(channel_type: str) -> list[str]:
    table = SETTINGS[channel_type].get("gammatone")
    if table is None:
        raise UnsupportedInput(
            f"no gammatone filterbank for channel type {channel_type!r}; "
            f"data/spectrum.yaml has one for {sorted(t for t, s in SETTINGS.items() if 'gammatone' in s)}"
        )
    centres = erb_space(table["low_hz"], table["high_hz"], int(table["n_channels"]))
    return [f"{c:.1f}Hz" for c in centres]


def _columns(channels: Sequence[ChannelInfo], rate: float, params: SpectrumParams) -> list[tuple[str, str]]:
    """Return the name and unit of each value column: `<channel>.<measure>` or `<channel>.band_power.<band>`.

    Raises:
        UnsupportedInput: if a channel's type has no table in `data/spectrum.yaml`, or none for `gammatone`.
    """
    columns: list[tuple[str, str]] = []
    for channel in channels:
        _settings(channel)
        for measure in params.measures:
            unit = UNITS[measure]
            if measure != "band_power":
                columns.append((f"{channel.name}.{measure}", unit))
            elif params.representation == "gammatone":
                columns.extend((f"{channel.name}.band_power.{b}", unit) for b in _gammatone_names(channel.type))
            else:
                columns.extend((f"{channel.name}.band_power.{b}", unit) for b in _bands(params, channel.type, rate))
    return columns


def _frames(x: numpy.ndarray, n_fft: int, hop: int, remove_mean: bool) -> Iterator[numpy.ndarray]:
    """Yield the spectra `(frames, bins)` of `x`'s `1 + n // hop` reflect-padded, periodic-Hann frames, in blocks."""
    pad = n_fft // 2
    padded = numpy.pad(x, pad, mode="reflect")
    count = 1 + x.size // hop
    view = numpy.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop][:count]
    taper = scipy_signal.get_window("hann", n_fft, fftbins=True)
    for first in range(0, count, BLOCK_FRAMES):
        block = view[first : first + BLOCK_FRAMES]
        if remove_mean:
            block = block - block.mean(axis=1, keepdims=True)
        yield numpy.fft.rfft(block * taper, axis=1)


def mean_power(x: numpy.ndarray, n_fft: int, hop: int, remove_mean: bool) -> numpy.ndarray:
    """Return the power per bin of `x`, averaged over its frames: `mean |STFT|^2`, `n_fft // 2 + 1` bins."""
    total = numpy.zeros(n_fft // 2 + 1)
    count = 0
    for spectra in _frames(x, n_fft, hop, remove_mean):
        total += (spectra.real**2 + spectra.imag**2).sum(axis=0)
        count += spectra.shape[0]
    return total / count


def frame_continuity(x: numpy.ndarray, n_fft: int, hop: int, remove_mean: bool) -> numpy.ndarray:
    """Return the cosine similarity of each frame's log-magnitude spectrum with the previous frame's, `[0, 1]`.

    A frame of no energy has similarity 0 with its neighbours, so silence is the least continuous reading.
    """
    out: list[numpy.ndarray] = []
    carry: numpy.ndarray | None = None
    for spectra in _frames(x, n_fft, hop, remove_mean):
        logs = numpy.log1p(numpy.abs(spectra))
        if carry is not None:
            logs = numpy.vstack([carry, logs])
        norms = numpy.linalg.norm(logs, axis=1) + 1e-12  # invariant: keeps 0 / 0 at 0 for two empty frames
        out.append(numpy.sum(logs[:-1] * logs[1:], axis=1) / (norms[:-1] * norms[1:]))
        carry = logs[-1:]
    return numpy.asarray(numpy.clip(numpy.concatenate(out), 0.0, 1.0))


def _db(power: float) -> float:
    return float(10.0 * numpy.log10(power)) if power > 0.0 else FLOOR_DBFS


def band_levels(power: numpy.ndarray, bin_hz: float, bands: Sequence[Band]) -> list[float]:
    """Return `10 log10` of the mean of `power` in each `[low, high)` band; `FLOOR_DBFS` if no bin or no power."""
    frequencies = numpy.arange(power.size) * bin_hz
    out = []
    for low, high in bands:
        inside = (frequencies >= low) & (frequencies < high)
        out.append(_db(float(power[inside].mean())) if inside.any() else FLOOR_DBFS)
    return out


def density(power: numpy.ndarray, n_fft: int, rate: float) -> numpy.ndarray:
    """Return `power` of an `n_fft`-point periodic Hann transform at `rate` Hz as a one-sided density, units^2 per Hz.

    Each bin is divided by `rate * sum(w^2)`; every bin but DC (and Nyquist for an even `n_fft`) is doubled for the
    negative frequencies.
    """
    taper = scipy_signal.get_window("hann", n_fft, fftbins=True)
    scale = numpy.full(power.size, 2.0 / (rate * float(numpy.sum(taper**2))))
    scale[0] /= 2.0
    if n_fft % 2 == 0:
        scale[-1] /= 2.0
    return numpy.asarray(power * scale)


def rolloff_hz(power: numpy.ndarray, bin_hz: float, quantile: float) -> float:
    """Return the frequency below which `quantile` of the energy sits, 0 if there is none."""
    total = float(power.sum())
    if total <= 0.0:
        return 0.0
    index = int(numpy.searchsorted(numpy.cumsum(power) / total, quantile))
    return float(min(index, power.size - 1) * bin_hz)


def dominant_hz(power: numpy.ndarray, bin_hz: float) -> float:
    """Return the frequency of the strongest bin above DC, 0 if there is no energy."""
    if power[1:].max(initial=0.0) <= 0.0:
        return 0.0
    return float((1 + int(numpy.argmax(power[1:]))) * bin_hz)


def spectral_entropy(power: numpy.ndarray) -> float:
    """Return the Shannon entropy of the bins above DC, as a share of its maximum: 0 for one line, 1 for white."""
    rest = power[1:]
    total = float(rest.sum())
    if total <= 0.0 or rest.size < 2:  # noqa: PLR2004 - one bin has no entropy to share
        return 0.0
    p = rest[rest > 0] / total
    return float(min(1.0, max(0.0, -(p * numpy.log(p)).sum() / math.log(rest.size))))


def gammatone_sos(centre: float, rate: float) -> numpy.ndarray:
    """Return the IIR gammatone filter of `centre` Hz at `rate` Hz as second-order sections.

    scipy's coefficients are four copies of one pole pair `r exp(+-j w)`, read from `a` and not found as roots of its
    degree-8 polynomial, whose roots depend on the host's LAPACK; the zeros are the roots of the degree-4 `b`.

    Raises:
        ContentFault: if `centre` is not below Nyquist.
    """
    try:
        b, a = scipy_signal.gammatone(centre, "iir", fs=rate)
    except ValueError as exc:
        raise ContentFault(f"gammatone channel {centre:.1f} Hz at {rate} Hz: {exc}") from exc
    radius = float(a[8]) ** (1.0 / 8.0)
    angle = math.acos(-float(a[1]) / (8.0 * radius))
    poles = numpy.array([radius * numpy.exp(1j * angle), radius * numpy.exp(-1j * angle)] * 4)
    return numpy.asarray(scipy_signal.zpk2sos(numpy.roots(b), poles, float(b[0])))


def gammatone_db(x: numpy.ndarray, rate: float, table: Mapping[str, Any]) -> numpy.ndarray:
    """Return the level in dB of each gammatone channel of `x` per hop of `table`, `(n_channels, n // hop)`.

    Raises:
        ContentFault: if a channel centre is not below Nyquist.
    """
    hop = _samples(rate, table["hop_s"])
    frames = x.size // hop
    n_channels = int(table["n_channels"])
    out = numpy.zeros((n_channels, frames))
    for k, centre in enumerate(erb_space(table["low_hz"], table["high_hz"], n_channels)):
        filtered = scipy_signal.sosfilt(gammatone_sos(centre, rate), x)
        magnitude = envelope(filtered[None], rate, "hilbert", None, "linear")[0]
        out[k] = magnitude[: frames * hop].reshape(frames, hop).mean(axis=1)
    return numpy.asarray(20.0 * numpy.log10(numpy.maximum(out, FLOOR_AMPLITUDE)))


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _samples(rate: float, seconds: float) -> int:
    return max(1, round(Fraction(rate) * Fraction(seconds)))


def _window_measures(
    x: numpy.ndarray, rate: float, channel_type: str, params: SpectrumParams, bands: Sequence[Band]
) -> list[float]:
    """Return one channel's value for each of its columns over one window `x`."""
    table = SETTINGS[channel_type]
    if x.size < MIN_SAMPLES:
        raise ContentFault(f"a window of {x.size} sample has no spectrum; it needs at least {MIN_SAMPLES}")
    n_fft = min(_samples(rate, params.frame_s or table["frame_s"]), x.size)
    hop = min(_samples(rate, params.hop_s or table["hop_s"]), n_fft)
    remove_mean = bool(table["remove_mean"])
    power = mean_power(x, n_fft, hop, remove_mean)
    bin_hz = rate / n_fft
    values: list[float] = []
    for measure in params.measures:
        if measure == "band_power":
            values.extend(band_levels(density(power, n_fft, rate), bin_hz, bands))
        elif measure == "rolloff_hz":
            values.append(rolloff_hz(power, bin_hz, float(table["rolloff_quantile"])))
        elif measure == "dominant_hz":
            values.append(dominant_hz(power, bin_hz))
        elif measure == "spectral_entropy":
            values.append(spectral_entropy(power))
        else:
            values.append(float(frame_continuity(x, n_fft, hop, remove_mean).mean()))
    return values


def _gammatone_windows(
    row: numpy.ndarray, rate: float, channel_type: str, firsts: list[int], stops: list[int]
) -> list[list[float]]:
    """Return each window's mean level per gammatone channel, over the frames the window holds whole."""
    table = SETTINGS[channel_type]["gammatone"]
    hop = _samples(rate, table["hop_s"])
    levels = gammatone_db(row, rate, table)
    out = []
    for first, stop in zip(firsts, stops, strict=True):
        low, high = -(-first // hop), min(stop // hop, levels.shape[1])
        if high <= low:
            raise ContentFault(f"a window of samples [{first}, {stop}) holds no whole {hop}-sample frame")
        out.append(levels[:, low:high].mean(axis=1).tolist())
    return out


def _check_spans(source: Any, spans: Intervals) -> tuple[list[int], list[int]]:  # noqa: ANN401
    clocks = series.clocks_of(source)
    if clocks and spans.clock_id not in clocks:
        raise ContentFault(f"windows are on clock {spans.clock_id!r}, the series on {sorted(clocks)}")
    duration = Fraction(source.frames) * NS_PER_S / Fraction(source.sampling_rate)
    for i, (start, end) in enumerate(zip(spans.start_ns.tolist(), spans.end_ns.tolist(), strict=True)):
        if start < 0 or end > duration:
            raise ContentFault(f"window {i}, [{start}, {end}) ns, is outside the series, [0, {float(duration)}) ns")
    firsts = [frame_at(s, source.sampling_rate) for s in spans.start_ns.tolist()]
    stops = [frame_at(e, source.sampling_rate) for e in spans.end_ns.tolist()]
    return firsts, stops


def _work(inputs: Mapping[str, Any], params: SpectrumParams) -> dict[str, Any]:
    source = series.series_of(inputs["series"])
    spans = series.series_of(inputs["spans"])
    rate = float(source.sampling_rate)
    columns = _columns(source.channels, rate, params)
    firsts, stops = _check_spans(source, spans)
    if params.representation == "gammatone":
        whole = series.samples_of(source).astype(numpy.float64)
        per_channel = [
            _gammatone_windows(whole[row], rate, channel.type, firsts, stops)
            for row, channel in enumerate(source.channels)
        ]
    else:
        bands = [list(_bands(params, channel.type, rate).values()) for channel in source.channels]
        per_channel = [[] for _ in source.channels]
        for start, end in zip(spans.start_ns.tolist(), spans.end_ns.tolist(), strict=True):
            block = series.samples_of(source, start, end).astype(numpy.float64)
            for row, channel in enumerate(source.channels):
                per_channel[row].append(_window_measures(block[row], rate, channel.type, params, bands[row]))
    parts: list[numpy.ndarray] = []
    for channel, per_window in zip(source.channels, per_channel, strict=True):
        width = len(_columns([channel], rate, params))
        parts.extend(numpy.asarray(per_window, dtype=numpy.float64).reshape(len(per_window), width).T)
    return {
        "measures": Intervals(
            start_ns=spans.start_ns,
            end_ns=spans.end_ns,
            label=spans.label,
            clock_id=spans.clock_id,
            time_step_ns=spans.time_step_ns,
            value_names=tuple(name for name, _ in columns),
            value_units=tuple(unit for _, unit in columns),
            values=numpy.column_stack(parts),
        )
    }


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"measures": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, SpectrumParams, _work)
