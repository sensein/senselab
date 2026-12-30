"""`signal.spectrogram`: power spectra of each centred frame of a regular series, linear, mel or MFCC.

The backend `numpy` and its worker (`load`, `handle`) are this module; `stft_power`, `mel_filter_bank` and
`mfcc_from_mel` are the transforms on one channel's samples. `signal.mel_filter_bank` reuses `mel_filter_bank`.
"""

from collections.abc import Mapping
from typing import Any, Literal

import numpy
from pydantic import Field, model_validator
from scipy import signal as scipy_signal
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import ChannelInfo, RegularSeries
from senselab_worker.faults import ContentFault, UnsupportedInput
from senselab_worker.notes import validation

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.signal.tasks.spectrogram"
Scale = Literal["linear", "mel", "mfcc"]
DEFAULT_N_FFT = 1024
"""The FFT length of the `linear` and `mel` scales when `frame_s` is not given, in samples."""
MFCC_DEFAULT_N_FFT = 400
"""The FFT length of the `mfcc` scale when `frame_s` is not given, in samples."""
DB_FLOOR = 1e-10
"""The lowest mel power the MFCC decibel step takes, before `10 log10`."""
TOP_DB = 80.0
"""How far below its highest value a mel power may fall in decibels before the MFCC step floors it."""
BLOCK_FRAMES = 4096
"""Frames transformed at once; it bounds memory and changes no value."""
EMPTY_BANDS = {"empty_mel_bands": "mel bands that hold no FFT bin and are zero in every frame"}
"""The count `signal.spectrogram` and `signal.mel_filter_bank` give in their notes."""


class SpectrogramParams(TaskParams):
    """Params of `signal.spectrogram`: `scale`, the frame in seconds, `n_mels` and `n_mfcc`."""

    scale: Scale = Field(
        default="linear",
        description="`linear`: power per FFT bin; `mel`: power per HTK mel band; `mfcc`: MFCC coefficients, in dB, "
        "from the mel bands.",
        examples=["linear"],
    )
    frame_s: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="FFT length in seconds, to the nearest sample and rounded up to even. None is 1024 samples, "
        "or 400 for `mfcc`.",
        examples=[0.064],
        json_schema_extra={"contract_probe": 0.064},
    )
    win_s: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Window length in seconds, to the nearest sample; None is `frame_s`. It must not exceed "
        "`frame_s`: the window is zero-padded to the FFT length.",
        examples=[0.064],
    )
    hop_s: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Seconds between frame centres, to the nearest sample; None is half of the window.",
        examples=[0.032],
        json_schema_extra={"contract_probe": 0.032},
    )
    n_mels: int = Field(
        default=128,
        ge=1,
        description="Number of mel bands for `mel` and `mfcc`, below the number of FFT bins. A band that holds no "
        "bin is zeros; fewer bands or a longer `frame_s` fills it.",
        examples=[128],
    )
    n_mfcc: int = Field(
        default=40,
        ge=1,
        description="Number of MFCC coefficients for `mfcc`; at most `n_mels`.",
        examples=[40],
    )

    @model_validator(mode="after")
    def _window_and_coefficients_fit(self) -> "SpectrogramParams":
        if self.win_s is not None and self.frame_s is not None and self.win_s > self.frame_s:
            raise ValueError(
                f"win_s {self.win_s} exceeds frame_s {self.frame_s}: use a shorter window or a longer frame"
            )
        if self.scale == "mfcc" and self.n_mfcc > self.n_mels:
            raise ValueError(f"n_mfcc {self.n_mfcc} exceeds n_mels {self.n_mels}: one coefficient per band at most")
        return self


@task(name="signal.spectrogram", version="1", kind="transform", other_counts=EMPTY_BANDS)
class Spectrogram:
    """Power spectra of each centred frame of a regular series, as value columns of the frames.

    Each frame is a periodic Hann window of `win_s` centred on a sample `hop_s` after the last, reflected at the
    ends of the series, zero-padded to `frame_s` and transformed by a real FFT; the value is the power, `|X|^2`,
    with no normalization. `linear` gives one column per bin, `mel` weights the bins into HTK mel bands from 0 Hz to
    Nyquist with no band normalization (a band holding no bin is zeros, counted as `empty_mel_bands`), and `mfcc`
    takes the mel power to decibels (`10 log10`, floored at 1e-10 and 80 dB below the highest mel power in its
    channel) and a DCT-II with orthonormal scaling. Channels are not combined. Each row is a hop-wide cell centred
    on its frame's centre, clipped to the series, on the input's clock; the window itself reaches half of `win_s` either
    side of the centre. A series too short to reflect the window is refused.
    """

    inputs = {"series": RegularSeries}
    outputs = {"spectrogram": Intervals}
    Params = SpectrogramParams


@series.host_backend("signal.spectrogram", WORKER_MODULE, requirements=("numpy", "scipy"), version="1")
class Numpy:
    """The spectrogram in numpy and scipy."""


def _samples(rate: float, seconds: float) -> int:
    """Return `seconds` at `rate` Hz, to the nearest sample and at least one."""
    return max(1, round(series.samples_in(seconds, rate)))


def _resolve(params: SpectrogramParams, rate: float) -> tuple[int, int, int]:
    """Return `(n_fft, win_length, hop)` in samples at `rate` for `params`.

    Raises:
        ContentFault: if the window is longer than the FFT.
    """
    if params.frame_s is not None:
        n_fft = _samples(rate, params.frame_s)
    else:
        n_fft = MFCC_DEFAULT_N_FFT if params.scale == "mfcc" else DEFAULT_N_FFT
    n_fft += n_fft % 2  # invariant: even
    win_length = _samples(rate, params.win_s) if params.win_s is not None else n_fft
    if win_length > n_fft:
        raise ContentFault(f"win_length {win_length} exceeds n_fft {n_fft}: use a shorter window or a longer frame")
    hop = _samples(rate, params.hop_s) if params.hop_s is not None else max(1, win_length // 2)
    return n_fft, win_length, hop


def _reflected(x: numpy.ndarray, left: int, right: int) -> numpy.ndarray:
    """Return `x` with `left` samples reflected before it and `right` after, without repeating an endpoint."""
    period = 2 * (x.size - 1)
    position = numpy.arange(-left, x.size + right) % period
    return x[numpy.where(position > x.size - 1, period - position, position)]


def stft_power(x: numpy.ndarray, n_fft: int, win_length: int, hop: int) -> numpy.ndarray:
    """Return the power of each frame of `x` `(frames, n_fft // 2 + 1)`, float64, in the samples' units squared.

    Frames are centred on samples `0, hop, 2 * hop, ...`, windowed with a periodic Hann window of `win_length`,
    zero-padded to `n_fft`, centred in it, and transformed by a real FFT; the edges are reflected. There are
    `1 + len(x) // hop` frames.

    Raises:
        ContentFault: if `x` is empty, or too short to reflect the padding the window needs.
    """
    if x.size == 0:
        raise ContentFault("a series without samples has no spectrogram")
    if win_length > n_fft:
        raise ContentFault(f"win_length {win_length} exceeds n_fft {n_fft}: use a shorter window or a longer frame")
    pad = win_length // 2 + 1
    if x.size <= pad:
        raise ContentFault(
            f"a series of {x.size} samples is too short for a window of {win_length} samples: reflection needs "
            f"at least {pad + 1} samples; use a shorter window or a longer series"
        )
    count = 1 + x.size // hop
    padded = _reflected(x, (win_length + 1) // 2, pad)
    view = numpy.lib.stride_tricks.sliding_window_view(padded, win_length)[::hop][:count]
    taper = scipy_signal.get_window("hann", win_length, fftbins=True)
    offset = (n_fft - win_length) // 2
    out = numpy.empty((count, n_fft // 2 + 1), dtype=numpy.float64)
    for first in range(0, count, BLOCK_FRAMES):
        block = view[first : first + BLOCK_FRAMES] * taper
        if offset or win_length < n_fft:
            buffered = numpy.zeros((block.shape[0], n_fft), dtype=numpy.float64)
            buffered[:, offset : offset + win_length] = block
            block = buffered
        spectra = numpy.fft.rfft(block, axis=1)
        out[first : first + block.shape[0]] = spectra.real**2 + spectra.imag**2
    return out


def _hz_to_mel(frequency: float) -> float:
    """Return the HTK mel value of `frequency` in Hz."""
    return float(2595.0 * numpy.log10(1.0 + frequency / 700.0))


def mel_points(rate: float, n_mels: int) -> numpy.ndarray:
    """Return the `n_mels + 2` edges of the mel bands at `rate` Hz in Hz, from 0 to Nyquist, uniform in mel."""
    mel = numpy.linspace(0.0, _hz_to_mel(rate / 2.0), n_mels + 2)
    return numpy.asarray(700.0 * (10.0 ** (mel / 2595.0) - 1.0))


def mel_filter_bank(rate: float, n_mels: int, n_fft: int) -> numpy.ndarray:
    """Return the triangular mel filter bank `(n_mels, n_fft // 2 + 1)`, unnormalized, at `rate` Hz.

    The bands are HTK mel, from 0 Hz to Nyquist; each filter rises linearly in Hz from its left edge to its
    centre and falls to its right edge, and is 0 outside. A band that holds no bin is a row of zeros.

    Raises:
        UnsupportedInput: if `n_mels` is at least the number of bins.
    """
    n_stft = n_fft // 2 + 1
    if n_mels >= n_stft:
        raise UnsupportedInput(
            f"n_mels {n_mels} is at least the {n_stft} bins of n_fft {n_fft}: use fewer bands, or a longer frame"
        )
    points = mel_points(rate, n_mels)
    frequencies = numpy.linspace(0.0, rate / 2.0, n_stft)
    bank = numpy.zeros((n_mels, n_stft))
    for band in range(n_mels):
        left, centre, right = points[band : band + 3]
        bank[band] = numpy.where(
            frequencies < centre,
            numpy.clip((frequencies - left) / (centre - left), 0.0, 1.0),
            numpy.clip((right - frequencies) / (right - centre), 0.0, 1.0),
        )
    return numpy.asarray(bank)


def empty_bands_note(backend: str, bank: numpy.ndarray) -> list[dict[str, Any]]:
    """Return the note counting the bands of `bank` that hold no bin, when there are any."""
    empty = int((~bank.any(axis=1)).sum())
    return [validation(backend, {"empty_mel_bands": empty})] if empty else []


def mel_power(power: numpy.ndarray, bank: numpy.ndarray) -> numpy.ndarray:
    """Return `power` `(..., bins)` weighted into mel bands `(..., n_mels)` by `bank`."""
    return numpy.asarray(power @ bank.T)


def mfcc_from_mel(mel: numpy.ndarray, n_mfcc: int) -> numpy.ndarray:
    """Return the first `n_mfcc` DCT-II coefficients of `mel` `(..., n_mels)`, orthonormal scaling.

    The mel power is taken to decibels with `10 log10`, floored at 1e-10 and at 80 dB below its highest value
    over all frames of the input, before the transform.
    """
    db = numpy.asarray(10.0 * numpy.log10(numpy.maximum(mel, DB_FLOOR)))
    db = numpy.maximum(db, db.max() - TOP_DB)
    n_mels = mel.shape[-1]
    k = numpy.arange(n_mfcc)[:, None]
    n = numpy.arange(n_mels)[None, :]
    basis = numpy.cos(numpy.pi * k * (2 * n + 1) / (2 * n_mels))
    scale = numpy.where(k[:, 0] == 0, numpy.sqrt(1.0 / n_mels), numpy.sqrt(2.0 / n_mels))[:, None]
    return numpy.asarray(db @ (basis * scale).T)


def _columns(channels: tuple[ChannelInfo, ...], params: SpectrogramParams, width: int) -> list[tuple[str, str]]:
    """Return the name and unit of each value column: `<channel>.bin<k>`, `.mel<k>` or `.mfcc<k>`."""
    kind = {"linear": "bin", "mel": "mel", "mfcc": "mfcc"}[params.scale]
    return [
        (f"{channel.name}.{kind}{k}", "1" if params.scale == "mfcc" else f"{channel.units}^2")
        for channel in channels
        for k in range(width)
    ]


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _notes(inputs: Mapping[str, Any], params: SpectrogramParams) -> list[dict[str, Any]]:
    """Return the note counting the empty mel bands of an item, when it has any."""
    if params.scale == "linear":
        return []
    rate = float(series.series_of(inputs["series"]).sampling_rate)
    bank = mel_filter_bank(rate, params.n_mels, _resolve(params, rate)[0])
    return empty_bands_note("signal.spectrogram", bank)


def _work(inputs: Mapping[str, Any], params: SpectrogramParams) -> dict[str, Any]:
    source = series.series_of(inputs["series"])
    x = series.samples_of(source).astype(numpy.float64)
    if x.shape[1] == 0:
        raise ContentFault("a series without samples has no spectrogram")
    rate = float(source.sampling_rate)
    n_fft, win_length, hop = _resolve(params, rate)
    bank = mel_filter_bank(rate, params.n_mels, n_fft) if params.scale != "linear" else None
    per_channel = []
    for row in x:
        power = stft_power(row, n_fft, win_length, hop)
        if bank is None:
            per_channel.append(power)
        elif params.scale == "mel":
            per_channel.append(mel_power(power, bank))
        else:
            per_channel.append(mfcc_from_mel(mel_power(power, bank), params.n_mfcc))
    width = {"linear": n_fft // 2 + 1, "mel": params.n_mels, "mfcc": params.n_mfcc}[params.scale]
    count = per_channel[0].shape[0]
    centres = range(0, count * hop, hop)
    starts = [max(0, centre - hop // 2) for centre in centres]
    stops = [min(x.shape[1], centre + hop - hop // 2) for centre in centres]
    columns = _columns(source.channels, params, width)
    values = numpy.concatenate(per_channel, axis=1)
    return {
        "spectrogram": Intervals(
            start_ns=numpy.array([series.ns_at(start, rate) for start in starts], dtype=numpy.int64),
            end_ns=numpy.array([series.ns_at(stop, rate) for stop in stops], dtype=numpy.int64),
            label=numpy.arange(count, dtype=numpy.int64),
            clock_id=series.clock_of(source),
            time_step_ns=max(1, series.ns_at(hop, rate)),
            value_names=tuple(name for name, _ in columns),
            value_units=tuple(unit for _, unit in columns),
            values=numpy.asarray(values, dtype=numpy.float64),
        )
    }


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"spectrogram": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, SpectrogramParams, _work, _notes)
