"""`audio.augment`: one named change to a recording, seeded, with the values applied said in `applied`.

The backend `numpy` and its worker (`load`, `handle`) are this module; `augment_samples` is the change on samples.
The transforms are `add_noise`, `reverberate`, `gain`, `polarity`, `clip` and `shift`. Each takes only its own
settings. Time stretch and pitch shift are not offered: no correct method fits in a short numpy and scipy
implementation, and resampling changes pitch and duration together.
"""

from collections.abc import Mapping
from typing import Any, Literal

import numpy
from pydantic import Field, field_validator, model_validator
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_worker.faults import ContentFault

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.audio.tasks.augment"
Transform = Literal["add_noise", "reverberate", "gain", "polarity", "clip", "shift"]
Color = Literal["white", "pink", "brown", "blue", "violet"]
"""The noise colors, by power spectrum proportional to `f` to the power: `white` 0, `pink` -1, `brown` -2, `blue` 1,
`violet` 2."""

APPLIED_COLUMNS: tuple[tuple[str, str], ...] = (
    ("gain_db", "dB"),
    ("snr_db", "dB"),
    ("clip_share", "1"),
    ("shift_samples", "samples"),
    ("polarity", "1"),
    ("impulse_length", "samples"),
)
"""The columns of `applied`, one row over the whole output, NaN where a transform does not set one."""


class AugmentParams(TaskParams):
    """Params of `audio.augment`: the `transform` and only the settings it takes, plus the `seed` of its draws."""

    transform: Transform = Field(
        default="gain",
        description="The change to make: `add_noise`, `reverberate`, `gain`, `polarity`, `clip` or `shift`.",
        examples=["add_noise"],
        json_schema_extra={"contract_probe": "gain"},
    )
    color: Color = Field(
        default="white",
        description="The color of `add_noise`: `white`, `pink`, `brown`, `blue` or `violet`.",
        examples=["pink"],
    )
    snr_db: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="Signal-to-noise ratio of `add_noise` in dB, over the whole recording.",
        examples=[5.0],
    )
    seed: int = Field(
        default=0,
        ge=0,
        description="The seed of `add_noise`; the same seed gives the same noise on every computer.",
        examples=[42],
    )
    impulse_response: tuple[float, ...] | None = Field(
        default=None,
        min_length=1,
        description="The impulse response `reverberate` convolves with; None is `[1.0]`, no change.",
        examples=[[0.5, 1.0]],
    )
    gain_db: float = Field(
        default=0.0,
        allow_inf_nan=False,
        description="Gain of `gain` in dB; 0 leaves the samples as they are.",
        examples=[6.0],
        json_schema_extra={"contract_probe": 6.0},
    )
    clip_share: float | None = Field(
        default=None,
        ge=0.0,
        lt=1.0,
        allow_inf_nan=False,
        description="Share of samples `clip` moves to the rail, a quantile of the absolute values.",
        examples=[0.2],
    )
    shift_s: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="Seconds `shift` moves the content by: positive later, negative earlier, zeros fill the gap.",
        examples=[0.01],
    )

    @field_validator("impulse_response")
    @classmethod
    def _finite_response(cls, value: tuple[float, ...] | None) -> tuple[float, ...] | None:
        if value is not None and not all(numpy.isfinite(value)):
            raise ValueError("impulse_response must be finite")
        return value

    @model_validator(mode="after")
    def _only_its_settings(self) -> "AugmentParams":
        """Require the transform's own settings and refuse the settings of another transform."""
        others = {
            "add_noise": ("impulse_response", "clip_share", "shift_s"),
            "reverberate": ("snr_db", "clip_share", "shift_s"),
            "gain": ("snr_db", "impulse_response", "clip_share", "shift_s"),
            "polarity": ("snr_db", "impulse_response", "clip_share", "shift_s"),
            "clip": ("snr_db", "impulse_response", "shift_s"),
            "shift": ("snr_db", "impulse_response", "clip_share"),
        }[self.transform]
        given = [name for name in others if getattr(self, name) is not None]
        if self.transform != "gain" and self.gain_db != 0.0:
            given.append("gain_db")
        if self.transform != "add_noise" and self.color != "white":
            given.append("color")
        if given:
            raise ValueError(
                f"{', '.join(given)} {'are' if len(given) > 1 else 'is'} settings of another transform "
                f"than {self.transform!r}"
            )
        if self.transform == "add_noise" and self.snr_db is None:
            raise ValueError("add_noise takes snr_db")
        if self.transform == "clip" and self.clip_share is None:
            raise ValueError("clip takes clip_share")
        if self.transform == "shift" and self.shift_s is None:
            raise ValueError("shift takes shift_s")
        return self


@task(name="audio.augment", version="1", kind="transform")
class Augment:
    """Change a recording one way, named by `transform`, keeping its channels, rate and clock.

    `add_noise` adds independent noise of `color` to each channel, scaled so the signal-to-noise ratio over the
    whole recording is `snr_db`; silence, which has no ratio, is refused. `reverberate` convolves each channel with
    the given `impulse_response`, so the result is longer by `len(impulse_response) - 1` samples, and an impulse
    response of `[1.0]` changes nothing. `gain` multiplies by `10 ** (gain_db / 20)`, `polarity` negates, `clip`
    holds the samples above one rail at the rail, the rail a quantile of the whole recording, and `shift` moves the
    content by `shift_s` seconds with zeros filling the gap, the length unchanged. The result is float and is never
    scaled down or cut off: sound above full scale stays so, and `write_audio` refuses it until told to scale or
    clip it. `applied` has one row
    over the whole result, labeled with the transform, with the values used: the gain, the ratio achieved, the share
    clipped, the shift in samples, the polarity, or the impulse response's length; NaN where a transform sets no
    such value. `seed` draws `add_noise` and changes nothing else.
    """

    inputs = {"audio": Audio}
    outputs = {"audio": Audio, "applied": Intervals}
    Params = AugmentParams


@series.host_backend("audio.augment", WORKER_MODULE, requirements=("numpy",))
class Numpy:
    """The changes in numpy, in float64."""


def _colored(rng: numpy.random.Generator, shape: tuple[int, int], color: Color) -> numpy.ndarray:
    """Return noise of `shape` shaped to `color`'s spectrum: amplitude `f ** exponent`, zero at DC, except `white`."""
    if color == "white":
        return rng.standard_normal(shape)
    exponent = {"pink": -0.5, "brown": -1.0, "blue": 0.5, "violet": 1.0}[color]
    freqs = numpy.fft.rfftfreq(shape[1])
    amplitude = numpy.zeros(freqs.size)
    amplitude[1:] = freqs[1:] ** exponent
    return numpy.fft.irfft(numpy.fft.rfft(rng.standard_normal(shape), axis=1) * amplitude, shape[1], axis=1)


def _with_noise(x: numpy.ndarray, params: AugmentParams) -> tuple[numpy.ndarray, dict[str, float]]:
    """Return `x` plus seeded noise of `params.color` at `params.snr_db` over the whole recording."""
    signal_power = float(numpy.mean(x**2))
    if not numpy.isfinite(signal_power):
        raise ContentFault("add_noise takes finite samples")
    if signal_power <= 0.0:
        raise ContentFault("silence has no signal-to-noise ratio; add_noise refuses a recording of all zeros")
    noise = _colored(numpy.random.default_rng(params.seed), x.shape, params.color)
    noise_power = float(numpy.mean(noise**2))
    if not numpy.isfinite(noise_power) or noise_power <= 0.0:
        raise ContentFault(f"{params.color} noise has no power in {x.shape[1]} samples; give more than one sample")
    assert params.snr_db is not None, "add_noise takes snr_db"
    try:
        scale = float(numpy.sqrt(signal_power / noise_power) * 10.0 ** (-params.snr_db / 20))
    except OverflowError:
        raise ContentFault(f"snr_db {params.snr_db} gives a noise scale that is not finite and positive") from None
    if not numpy.isfinite(scale) or scale <= 0.0:
        raise ContentFault(f"snr_db {params.snr_db} gives a noise scale that is not finite and positive")
    added = noise * scale
    added_power = float(numpy.mean(added**2))
    if not numpy.isfinite(added_power) or added_power <= 0.0:
        raise ContentFault(f"snr_db {params.snr_db} gives added noise with no power")
    achieved = 10 * numpy.log10(signal_power / added_power)
    return x + added, {"snr_db": float(achieved)}


def _convolve(x: numpy.ndarray, impulse: numpy.ndarray) -> numpy.ndarray:
    """Return each row of `x` convolved with `impulse`, full length, by FFT in float64; one sample scales."""
    if impulse.size == 1:
        return x * float(impulse[0])
    size = 1 << (x.shape[1] + impulse.size - 2).bit_length()
    return numpy.fft.irfft(numpy.fft.rfft(x, size, axis=1) * numpy.fft.rfft(impulse, size), size)[
        :, : x.shape[1] + impulse.size - 1
    ]


def _shifted(x: numpy.ndarray, by: int) -> numpy.ndarray:
    """Return `x` moved by `by` samples, positive later, zeros filling the gap at the far end."""
    out = numpy.zeros_like(x)
    if by >= 0:
        if by < x.shape[1]:
            out[:, by:] = x[:, : x.shape[1] - by]
    elif -by < x.shape[1]:
        out[:, : x.shape[1] + by] = x[:, -by:]
    return out


def augment_samples(x: numpy.ndarray, rate: float, params: AugmentParams) -> tuple[numpy.ndarray, dict[str, float]]:
    """Return `x` `(channels, samples)` changed by `params.transform`, in float64, and the values applied.

    Raises:
        ContentFault: `x` has no samples, `add_noise` is asked of silence, or the change is not finite.
    """
    if x.shape[1] == 0:
        raise ContentFault("a recording without samples cannot be augmented")
    if params.transform == "add_noise":
        out, applied = _with_noise(x, params)
    elif params.transform == "reverberate":
        impulse = numpy.array([1.0] if params.impulse_response is None else params.impulse_response)
        out, applied = _convolve(x, impulse), {"impulse_length": float(impulse.size)}
    elif params.transform == "gain":
        try:
            factor = 10.0 ** (params.gain_db / 20)
        except OverflowError:
            raise ContentFault(f"gain_db {params.gain_db} gives a factor that is not finite and positive") from None
        if factor <= 0.0:
            raise ContentFault(f"gain_db {params.gain_db} gives a factor that is not finite and positive")
        out, applied = x * factor, {"gain_db": params.gain_db}
    elif params.transform == "polarity":
        out, applied = -x, {"polarity": -1.0}
    elif params.transform == "clip":
        assert params.clip_share is not None, "clip takes clip_share"
        rail = float(numpy.quantile(numpy.abs(x), 1.0 - params.clip_share))
        out = numpy.clip(x, -rail, rail)
        applied = {"clip_share": float(numpy.mean(numpy.abs(x) > rail))}
    else:
        assert params.shift_s is not None, "shift takes shift_s"
        shift = int(round(series.samples_in(float(params.shift_s), rate)))
        out, applied = _shifted(x, shift), {"shift_samples": float(shift)}
    if not numpy.isfinite(out).all():
        raise ContentFault(f"{params.transform} gives a sample that is not finite")
    return out, applied


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: AugmentParams) -> dict[str, Any]:
    source = series.series_of(inputs["audio"])
    out, applied = augment_samples(series.samples_of(source).astype(numpy.float64), source.sampling_rate, params)
    made = series.like_series(source, source.channels, source.sampling_rate, out)
    values = numpy.full((1, len(APPLIED_COLUMNS)), numpy.nan)
    for column, (name, _) in enumerate(APPLIED_COLUMNS):
        if name in applied:
            values[0, column] = applied[name]
    applied_intervals = Intervals(
        start_ns=numpy.array([0], dtype=numpy.int64),
        end_ns=numpy.array([series.ns_at(made.frames, source.sampling_rate)], dtype=numpy.int64),
        label=numpy.array([params.transform]),
        clock_id=series.clock_of(made),
        time_step_ns=series.step_ns(source.sampling_rate),
        value_names=tuple(name for name, _ in APPLIED_COLUMNS),
        value_units=tuple(unit for _, unit in APPLIED_COLUMNS),
        values=values,
    )
    return {"audio": made, "applied": applied_intervals}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"audio": <wire form>, "applied": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, AugmentParams, _work)
