"""`signal.envelope`: the amplitude envelope of each channel of a regular series, linear or in dBFS.

The backend `numpy` and its worker (`load`, `handle`) are this module; `envelope` is the function on samples.
"""

from collections.abc import Mapping
from typing import Any, Literal

import numpy
from pydantic import Field, model_validator
from scipy import ndimage
from scipy import signal as scipy_signal
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.signals import (
    AUDIO_UNITS,
    ChannelInfo,
    Recording,
    RegularGroup,
    RegularRecording,
    RegularSeries,
)
from senselab_core.kernel.time import TimeAnchor
from senselab_worker.faults import ContentFault, UnsupportedInput

from senselab.signal.tasks import series
from senselab.signal.tasks.floor import FLOOR_AMPLITUDE
from senselab.signal.tasks.window_sums import window_sums

WORKER_MODULE = "senselab.signal.tasks.envelope"
Method = Literal["hilbert", "rms"]
Units = Literal["linear", "dbfs"]
DBFS_UNITS = "dBFS"


class EnvelopeParams(TaskParams):
    """Params of `signal.envelope`: the `method`, its `smooth_s` window and the `units` of the result."""

    method: Method = Field(
        default="hilbert",
        description="`hilbert`: the magnitude of the analytic signal; `rms`: the root mean square over `smooth_s`.",
        examples=["hilbert"],
    )
    smooth_s: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Window in seconds: a sliding median of the Hilbert magnitude, or the RMS window. None leaves a "
        "Hilbert magnitude unsmoothed; RMS needs one.",
        examples=[0.02],
    )
    units: Units = Field(
        default="linear",
        description="`linear`: in the samples' units; `dbfs`: 20 log10 of the amplitude, for full-scale samples.",
        examples=["linear"],
    )

    @model_validator(mode="after")
    def _rms_has_a_window(self) -> "EnvelopeParams":
        if self.method == "rms" and self.smooth_s is None:
            raise ValueError("method rms needs smooth_s, the window the mean square is over")
        return self


@task(name="signal.envelope", version="4", kind="transform")
class Envelope:
    """The amplitude envelope of every channel of a regularly sampled series, at its rate and on its clock.

    `hilbert` is `|hilbert(x)|`, smoothed by a sliding median of `smooth_s` when given (its
    ends padded with the nearest sample). `rms` is the square root of the mean square over a window of `smooth_s`.
    `dbfs` is `20 log10` of the envelope for full-scale (`FS`) samples; an envelope at or under float32 spacing at
    full scale has no decibel value and reads `FLOOR_DBFS`. Channels are not combined: take their mean with
    `signal.channels` first. The result is a `RegularRecording`, not a sound: tasks for sound refuse it.
    """

    inputs = {"series": RegularSeries}
    outputs = {"envelope": RegularRecording}
    Params = EnvelopeParams


@series.host_backend("signal.envelope", WORKER_MODULE, requirements=("numpy", "scipy"), version="4")
class Numpy:
    """The envelope in numpy and scipy."""


def _window(smooth_s: float, rate: float) -> int:
    return max(1, round(smooth_s * rate))


def envelope(x: numpy.ndarray, rate: float, method: str, smooth_s: float | None, units: str) -> numpy.ndarray:
    """Return the envelope of each row of `x` `(channels, samples)` at sampling rate `rate`, in float64.

    Raises:
        ContentFault: if `x` has no samples.
    """
    if x.shape[1] == 0:
        raise ContentFault("a series without samples has no envelope")
    if method == "rms":
        assert smooth_s is not None
        width = _window(smooth_s, rate)
        around = (width // 2, width - 1 - width // 2)
        powers = (numpy.pad(row * row, around, mode="symmetric") for row in x)
        out = numpy.sqrt(numpy.stack([window_sums(power, width) for power in powers]) / width)
    else:
        out = numpy.abs(scipy_signal.hilbert(x, axis=-1))
        if smooth_s is not None:
            kernel = _window(smooth_s, rate) | 1
            out = ndimage.median_filter(out, size=(1, kernel), mode="nearest")
    if units == "linear":
        return numpy.asarray(out)
    return numpy.asarray(20.0 * numpy.log10(numpy.maximum(out, FLOOR_AMPLITUDE)))


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: EnvelopeParams) -> dict[str, Any]:
    source = series.series_of(inputs["series"])
    channels = source.channels
    if params.units == "dbfs":
        if any(c.units != AUDIO_UNITS for c in channels):
            raise UnsupportedInput(
                f"dbfs is for full-scale ({AUDIO_UNITS}) samples; these are in {sorted({c.units for c in channels})}"
            )
        channels = tuple(ChannelInfo.model_validate({**c.model_dump(), "units": DBFS_UNITS}) for c in channels)
    x = series.samples_of(source).astype(numpy.float64)
    out = envelope(x, source.sampling_rate, params.method, params.smooth_s, params.units)
    try:
        held = RegularGroup(channels=channels, sampling_rate=source.sampling_rate, data=out.astype(numpy.float32))
    except ValueError as exc:
        raise ContentFault(f"the envelope is not a series: {exc}") from exc
    clock = series.clock_of(source)
    anchor = source.anchor if isinstance(source, Recording) else TimeAnchor(clock_id=clock, absolute_start_ns=None)
    return {"envelope": series.recording_of(RegularRecording, held, anchor)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"envelope": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, EnvelopeParams, _work)
