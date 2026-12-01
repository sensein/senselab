"""`signal.resample`: rational-ratio resampling of a regularly sampled series by torchaudio's `kaiser_best` kernel.

The backend `numpy-sinc` and its worker (`load`, `handle`) are this module. Kernel parameters and the bounds the
kernel is held to are in `data/resample.yaml` (`KERNEL`); `design_bounds` returns the pass-band ripple and
stop-band attenuation, `passband_edge` the highest frequency the ripple bound covers, and `resample_array` is the
filter, in numpy alone.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from importlib import resources
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.declare import Env, TaskParams, backend, task
from senselab_core.kernel.signals import RegularSeries
from senselab_core.runtime.audio_io import READER
from senselab_core.runtime.config import load_yaml
from senselab_worker.fake import injected, without_fault
from senselab_worker.faults import ContentFault

WORKER_MODULE = "senselab.signal.tasks.resample"
KERNEL: dict[str, Any] = load_yaml(resources.files("senselab").joinpath("signal/data/resample.yaml"), "resample.yaml")
_WIDTH: int = int(KERNEL["lowpass_filter_width"])
_ROLLOFF: float = float(KERNEL["rolloff"])
_BETA: float = float(KERNEL["beta"])
_MAX_BLOCK: int = int(KERNEL["max_block_elements"])
_FILTER_CACHE: int = int(KERNEL["filter_cache_entries"])
_INIT_KEYS = frozenset({"array_dir", "device", "model"})


class ResampleParams(TaskParams):
    """Params of `signal.resample`: `target_rate` in Hz."""

    target_rate: int = Field(
        gt=0,
        description="The sampling rate to resample to, in Hz.",
        examples=[16_000],
        json_schema_extra={"contract_probe": 16_000},
    )


@task(name="signal.resample", version="3", kind="transform", like={"series": "series"})
class Resample:
    """Resample a regularly sampled series to `target_rate`, keeping its channels and gain.

    The sum is computed in float64, whatever the input's dtype, and the output is float32.
    """

    inputs = {"series": RegularSeries}
    outputs = {"series": RegularSeries}
    Params = ResampleParams


@backend(
    task="signal.resample",
    name="numpy-sinc",
    version="3",
    stack="dsp",
    worker=WORKER_MODULE,
    load_stub={},
    batch_invariant=True,
    devices=("cpu",),
    env=Env.host(),
    requirements=("numpy", "pyyaml"),
)
class NumpySinc:
    """The `kaiser_best` windowed sinc over the reduced ratio `target / rate`, in numpy alone."""


@dataclass(frozen=True)
class Design:
    """A designed lowpass: `taps` at the upsampled rate (DC gain `up`), group delay `delay` in them, Kaiser `beta`."""

    taps: numpy.ndarray
    delay: int
    beta: float


def design_bounds() -> tuple[float, float]:
    """Return `(passband_ripple_db, stopband_db)`: the kernel's pass-band deviation and stop-band floor, as measured.

    The pass band is held to unit gain within `passband_ripple_db` dB up to `passband_edge`. The stop band is held
    only above `(2 - passband_edge_fraction)` times the lower Nyquist frequency, where it lies at least `stopband_db`
    dB below the pass band; it is not bounded at the Nyquist frequency itself.
    """
    return float(KERNEL["passband_ripple_db"]), float(KERNEL["stopband_attenuation_db"])


def passband_edge(rate: float, target: float) -> float:
    """Return the highest frequency, in Hz, the kernel holds within `design_bounds()`."""
    return float(KERNEL["passband_edge_fraction"]) * 0.5 * min(rate, target)


@lru_cache(maxsize=_FILTER_CACHE)
def design(up: int, down: int) -> Design:
    """Return the lowpass for resampling by `up / down`, sampled at the input rate times `up`.

    The taps are the kernel's `sinc(u)` times its Kaiser window, `u = rolloff * n / max(up, down)` for tap `n` from
    the centre, over `|u| < lowpass_filter_width`, scaled to a gain of `up` at DC.
    """
    big = max(up, down)
    half = int(_WIDTH * big / _ROLLOFF)
    u = _ROLLOFF * numpy.arange(-half, half + 1, dtype=numpy.float64) / big
    window = numpy.i0(_BETA * numpy.sqrt(numpy.maximum(0.0, 1.0 - (u / _WIDTH) ** 2))) / numpy.i0(_BETA)
    taps = _ROLLOFF * min(up, down) / down * numpy.sinc(u) * window
    taps.flags.writeable = False
    return Design(taps, half, _BETA)


def resample_array(x: numpy.ndarray, rate: int, target: int) -> numpy.ndarray:
    """Return `x` `(channels, samples)` resampled from `rate` to `target` Hz, in float64, zero outside the signal.

    The output has `ceil(samples * target / rate)` samples, sample `m` at `m / target` seconds.
    """
    ratio = Fraction(target, rate)
    up, down = ratio.numerator, ratio.denominator
    channels, n = x.shape
    n_out = -(-n * up // down)
    if up == down:
        return x.astype(numpy.float64)
    d = design(up, down)
    q = -(-len(d.taps) // up)
    padded = numpy.zeros(q * up)
    padded[: len(d.taps)] = d.taps
    phases = padded.reshape(q, up).T
    t = numpy.arange(n_out, dtype=numpy.int64) * down + d.delay
    base, phase = t // up, t % up
    xpad = numpy.zeros((channels, q + int(base[-1]) + 1))
    xpad[:, q : q + n] = x
    back = numpy.arange(q)
    out = numpy.empty((channels, n_out))
    block = max(1, _MAX_BLOCK // (channels * q))
    for s in range(0, n_out, block):
        sl = slice(s, s + block)
        gathered = xpad[:, (base[sl, None] - back[None, :]) + q]
        out[:, sl] = numpy.einsum("cbq,bq->cb", gathered, phases[phase[sl]])
    return out


def _series(value: object) -> tuple[list[dict[str, Any]], float, numpy.ndarray]:
    """Return `(channels, sampling_rate, samples)` of a kernel series or its wire form."""
    if isinstance(value, dict):
        form: dict[str, Any] = value
        if "groups" in form:
            (form,) = form["groups"].values()
        return list(form["channels"]), float(form["sampling_rate"]), numpy.asarray(form["data"])
    return [c.model_dump() for c in value.channels], float(value.sampling_rate), value.read(reader=READER)  # type: ignore[attr-defined]


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    unknown = sorted(init.keys() - _INIT_KEYS)
    if unknown:
        raise ValueError(f"numpy-sinc init takes only {sorted(_INIT_KEYS)}, got {unknown}")


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"series": <regular-group@3.0 wire form>}}` per item, or its error."""
    target = ResampleParams.model_validate(
        {k: v for k, v in without_fault(params).items() if k != "backend_params"}
    ).target_rate
    faults = injected(params)
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            if item["id"] in faults.fail_items:
                raise ContentFault(f"injected failure for item {item['id']}")
            results.append({"outputs": {"series": _resampled(item["inputs"]["series"], target)}})
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's error
            results.append({"error": exc})
    return results


def _resampled(value: object, target: int) -> dict[str, Any]:
    channels, rate, samples = _series(value)
    if rate != int(rate):
        raise ContentFault(f"sampling rate {rate} Hz is not a whole number of Hz")
    out = resample_array(samples, int(rate), target)
    return {
        "format": "regular-group@3.0",
        "channels": channels,
        "sampling_rate": float(target),
        "data": out.astype(numpy.float32),
        "source": None,
        "source_stamp": None,
    }
