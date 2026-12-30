"""`signal.loudness`: integrated loudness in LUFS, after ITU-R BS.1770-4.

The backend `numpy` and its worker (`load`, `handle`) are this module. `k_weighting` is the filter and
`integrated_lufs` the gated measure on samples.
"""

import math
from collections.abc import Mapping
from typing import Any, Final

import numpy
from pydantic import Field, field_validator
from scipy import signal as scipy_signal
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_worker.faults import UnsupportedInput

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.signal.tasks.loudness"
# invariant: ITU-R BS.1770-4. The standard prints its two filters at 48 kHz only; these analog prototypes give those
# coefficients at 48 kHz and nearly the same response at other rates (as in libebur128).
SHELF_HZ: Final = 1681.974450955533
SHELF_DB: Final = 3.999843853973347
SHELF_Q: Final = 0.7071752369554196
SHELF_BAND_EXPONENT: Final = 0.4996667741545416
HIGHPASS_HZ: Final = 38.13547087602444
HIGHPASS_Q: Final = 0.5003270373238773
BLOCK_S: Final = 0.4  # invariant: BS.1770-4 gating block
HOP_S: Final = 0.1  # invariant: BS.1770-4, blocks overlap by 75%
ABSOLUTE_GATE_LUFS: Final = -70.0  # invariant: BS.1770-4
RELATIVE_GATE_LU: Final = -10.0  # invariant: BS.1770-4
OFFSET_LUFS: Final = -0.691  # invariant: BS.1770-4
UNWEIGHTED_CHANNELS: Final = 3  # invariant: BS.1770-4 weighs left, right, and centre 1


class LoudnessParams(TaskParams):
    """Params of `signal.loudness`: the weight of each channel."""

    channel_weights: list[float] | None = Field(
        default=None,
        description="The weight of each channel's power, in channel order. None weighs one to three channels 1 each; "
        "more channels need weights. BS.1770-4 weighs surrounds 1.41 and leaves out the LFE: for 5.1 in the order "
        "L, R, C, LFE, Ls, Rs give [1, 1, 1, 0, 1.41, 1.41].",
        examples=[[1.0, 1.0, 1.0, 0.0, 1.41, 1.41]],
    )

    @field_validator("channel_weights")
    @classmethod
    def _weights_are_not_negative(cls, given: list[float] | None) -> list[float] | None:
        if given is not None and not all(math.isfinite(w) and w >= 0 for w in given):
            raise ValueError("channel_weights must be finite and at least 0")
        return given


@task(name="signal.loudness", version="1", kind="transform")
class Loudness:
    """The integrated loudness of a whole recording in LUFS, after ITU-R BS.1770-4.

    Every channel is K-weighted (a 4 dB shelf near 1.7 kHz, then a high-pass near 38 Hz), and the mean squares of
    400 ms blocks every 100 ms are summed over channels with `channel_weights`. Blocks at or under -70 LUFS are left
    out, and then blocks at or under 10 LU below the loudness of those that remain. `loudness` has one row over the
    whole recording. A recording shorter than 400 ms, or with no block over -70 LUFS, such as silence, has no
    loudness: the row reads NaN. Sound after the last whole block is not counted.
    """

    inputs = {"audio": Audio}
    outputs = {"loudness": Intervals}
    Params = LoudnessParams


@series.host_backend("signal.loudness", WORKER_MODULE, requirements=("numpy", "scipy"))
class Numpy:
    """The K-weighted, gated measure in numpy and scipy."""


def k_weighting(rate: float) -> numpy.ndarray:
    """Return the two K-weighting filters at `rate` Hz as second-order sections `(2, 6)`: the shelf, the high-pass.

    Raises:
        UnsupportedInput: `rate` is not above twice the shelf frequency.
    """
    if rate <= 2.0 * SHELF_HZ:
        raise UnsupportedInput(
            f"loudness needs a sampling rate above {2 * SHELF_HZ:.0f} Hz, got {rate}; use signal.resample"
        )
    k = math.tan(math.pi * SHELF_HZ / rate)
    gain = 10.0 ** (SHELF_DB / 20.0)
    band = gain**SHELF_BAND_EXPONENT
    a0 = 1.0 + k / SHELF_Q + k * k
    shelf = [
        (gain + band * k / SHELF_Q + k * k) / a0,
        2.0 * (k * k - gain) / a0,
        (gain - band * k / SHELF_Q + k * k) / a0,
        1.0,
        2.0 * (k * k - 1.0) / a0,
        (1.0 - k / SHELF_Q + k * k) / a0,
    ]
    k = math.tan(math.pi * HIGHPASS_HZ / rate)
    a0 = 1.0 + k / HIGHPASS_Q + k * k
    highpass = [1.0, -2.0, 1.0, 1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / HIGHPASS_Q + k * k) / a0]
    return numpy.array([shelf, highpass])


def _weights(channels: int, given: list[float] | None) -> numpy.ndarray:
    if given is None:
        if channels > UNWEIGHTED_CHANNELS:
            raise UnsupportedInput(f"{channels} channels have no standard order: give channel_weights, one per channel")
        return numpy.ones(channels)
    if len(given) != channels:
        raise UnsupportedInput(f"channel_weights has {len(given)} values for {channels} channels")
    return numpy.array(given)


def _lufs(power: numpy.ndarray) -> numpy.ndarray:
    with numpy.errstate(divide="ignore"):
        return numpy.asarray(OFFSET_LUFS + 10.0 * numpy.log10(power))


def integrated_lufs(samples: numpy.ndarray, rate: float, channel_weights: list[float] | None = None) -> float:
    """Return the integrated loudness of `samples` `(channels, samples)` at `rate` Hz in LUFS; NaN when it has none.

    Raises:
        UnsupportedInput: `rate` is too low, or `channel_weights` does not fit the channels.
    """
    weights = _weights(len(samples), channel_weights)
    filters = k_weighting(rate)
    block, hop = round(BLOCK_S * rate), round(HOP_S * rate)
    if samples.shape[1] < block:
        return math.nan
    weighted = scipy_signal.sosfilt(filters, samples.astype(numpy.float64), axis=-1)
    powers = numpy.array(
        [
            weights @ numpy.mean(weighted[:, start : start + block] ** 2, axis=1)
            for start in range(0, samples.shape[1] - block + 1, hop)
        ]
    )
    powers = powers[_lufs(powers) > ABSOLUTE_GATE_LUFS]
    if not powers.size:
        return math.nan
    relative = _lufs(numpy.asarray(powers.mean())) + RELATIVE_GATE_LU
    return float(_lufs(numpy.asarray(powers[_lufs(powers) > relative].mean())))


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: LoudnessParams) -> dict[str, Any]:
    source = series.series_of(inputs["audio"])
    value = integrated_lufs(series.samples_of(source), source.sampling_rate, params.channel_weights)
    row = series.intervals_of(
        source, [0], [source.frames], columns=[("loudness", "LUFS")], values=numpy.array([[value]])
    )
    return {"loudness": row}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"loudness": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, LoudnessParams, _work)
