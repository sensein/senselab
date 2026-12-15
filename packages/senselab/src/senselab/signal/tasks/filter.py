"""`signal.filter`: zero-phase Butterworth low-, high-, band-pass and -stop filters, a notch and a polynomial detrend.

The backend `numpy` and its worker (`load`, `handle`) are this module; `filtered` is the filter on samples. Orders and
the notch width are in `data/filter.yaml` (`DESIGN`).
"""

import math
from collections.abc import Mapping
from importlib import resources
from typing import Any, Literal

import numpy
from pydantic import Field, model_validator
from scipy import signal as scipy_signal
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.signals import RegularSeries
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import ContentFault

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.signal.tasks.filter"
_DESIGN_FILE = "signal/data/filter.yaml"
DESIGN: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(_DESIGN_FILE), "filter.yaml")
Kind = Literal["lowpass", "highpass", "bandpass", "bandstop", "notch", "detrend"]
CUTOFFS: dict[str, int] = {"lowpass": 1, "highpass": 1, "bandpass": 2, "bandstop": 2, "notch": 1, "detrend": 0}
"""How many cutoff frequencies each kind takes: the band edges, the notch frequency, or none."""
_FIRST_PROBE = 1024
"""The length of the first impulse response `settle_samples` looks at; it doubles until the response has died."""
BAND_TYPE = {"lowpass": "lowpass", "highpass": "highpass", "bandpass": "bandpass", "bandstop": "bandstop"}
"""The Butterworth design of each kind that is a plain filter."""


def default_order(kind: str) -> int:
    """Return the order a call of `kind` takes when it gives none."""
    return int(DESIGN["default_order"][kind])


class FilterParams(TaskParams):
    """Params of `signal.filter`: the `kind`, its `cutoff_hz` and its `order`."""

    kind: Kind = Field(
        description="The filter, or `detrend` to remove a polynomial.",
        examples=["lowpass"],
        json_schema_extra={"contract_probe": "lowpass"},
    )
    cutoff_hz: tuple[float, ...] = Field(
        description="Cutoff in Hz: one for lowpass, highpass and notch, two ascending band edges for bandpass and "
        "bandstop, none for detrend.",
        examples=[[100.0]],
        json_schema_extra={"contract_probe": [100.0]},
    )
    order: int | None = Field(
        default=None,
        description="Butterworth order, or the polynomial degree of detrend; None takes `data/filter.yaml`'s.",
        examples=[4],
    )

    @model_validator(mode="after")
    def _kind_takes_these(self) -> "FilterParams":
        if len(self.cutoff_hz) != CUTOFFS[self.kind]:
            raise ValueError(f"{self.kind} takes {CUTOFFS[self.kind]} cutoff_hz, got {len(self.cutoff_hz)}")
        if any(not math.isfinite(c) or c <= 0 for c in self.cutoff_hz) or list(self.cutoff_hz) != sorted(
            set(self.cutoff_hz)
        ):
            raise ValueError(f"cutoff_hz must be positive and strictly ascending, got {list(self.cutoff_hz)}")
        floor = 0 if self.kind == "detrend" else 1
        if self.order is not None and self.order < floor:
            raise ValueError(f"{self.kind} takes an order of at least {floor}, got {self.order}")
        return self


@task(name="signal.filter", version="1", kind="transform", like={"filtered": "series"}, data_sources=(_DESIGN_FILE,))
class Filter:
    """Filter each channel of a regularly sampled series, in zero phase, keeping its rate and class.

    A Butterworth filter in second-order sections runs forward and backward (`sosfiltfilt`), so its gain is the
    square of the design's and a feature stays at its sample. The notch is a band-stop of half-width
    `notch_half_width` times its frequency. `detrend` subtracts a least-squares polynomial of degree `order`.
    """

    inputs = {"series": RegularSeries}
    outputs = {"filtered": RegularSeries}
    Params = FilterParams


@series.host_backend(
    "signal.filter", WORKER_MODULE, requirements=("numpy", "pyyaml", "scipy"), data_sources=(_DESIGN_FILE,)
)
class Numpy:
    """The filters in scipy's second-order sections."""


def _band(kind: str, cutoff_hz: tuple[float, ...]) -> tuple[str, tuple[float, ...]]:
    if kind != "notch":
        return BAND_TYPE[kind], cutoff_hz
    half = float(DESIGN["notch_half_width"]) * cutoff_hz[0]
    return "bandstop", (cutoff_hz[0] - half, cutoff_hz[0] + half)


def _detrended(x: numpy.ndarray, degree: int) -> numpy.ndarray:
    t = numpy.arange(x.shape[1], dtype=numpy.float64)
    return numpy.stack([row - numpy.polynomial.Polynomial.fit(t, row, degree)(t) for row in x])


def _design(rate: float, kind: str, cutoff_hz: tuple[float, ...], order: int | None) -> tuple[numpy.ndarray, int]:
    """Return the second-order sections of the Butterworth filter of `kind` and its order.

    Raises:
        ContentFault: a cutoff is not below the Nyquist frequency.
    """
    n = default_order(kind) if order is None else order
    btype, edges = _band(kind, cutoff_hz)
    if max(edges) >= rate / 2:
        raise ContentFault(f"cutoff {max(edges)} Hz is not below the Nyquist frequency {rate / 2} Hz of this series")
    return scipy_signal.butter(n, edges if len(edges) > 1 else edges[0], btype=btype, fs=rate, output="sos"), n


def settle_samples(rate: float, kind: str, cutoff_hz: tuple[float, ...], order: int | None, limit: int) -> int:
    """Return how many samples either side of a sample `filtered` reads, to float64's resolution, at most `limit`.

    A sample of the zero-phase result is changed by no sample further than this: the impulse response of one pass of
    the filter is below `eps` of float64 times its peak beyond it.
    """
    sos, _ = _design(rate, kind, cutoff_hz, order)
    eps = float(numpy.finfo(numpy.float64).eps)
    length = _FIRST_PROBE
    while True:
        length = min(length, limit)
        impulse = numpy.zeros(length)
        impulse[0] = 1.0
        response = numpy.abs(scipy_signal.sosfilt(sos, impulse))
        reach = int(numpy.flatnonzero(response > eps * response.max())[-1]) + 1
        if reach < length or length >= limit:
            return min(reach, limit)
        length *= 2


def filtered(
    x: numpy.ndarray, rate: float, kind: str, cutoff_hz: tuple[float, ...], order: int | None
) -> numpy.ndarray:
    """Return `x` `(channels, samples)` filtered by `kind` at sampling rate `rate`, in float64.

    Raises:
        ContentFault: a cutoff is not below the Nyquist frequency, or `x` is not longer than the filter's padding.
    """
    if kind == "detrend":
        return _detrended(x, default_order(kind) if order is None else order)
    sos, n = _design(rate, kind, cutoff_hz, order)
    padding = 3 * (2 * sos.shape[0] + 1)
    if x.shape[1] <= padding:
        raise ContentFault(f"{x.shape[1]} samples are too few to filter at order {n}; it needs more than {padding}")
    return numpy.asarray(scipy_signal.sosfiltfilt(sos, x, axis=-1, padlen=padding))


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: FilterParams) -> dict[str, Any]:
    source = series.series_of(inputs["series"])
    x = series.samples_of(source).astype(numpy.float64)
    out = filtered(x, source.sampling_rate, params.kind, params.cutoff_hz, params.order)
    return {"filtered": series.like_series(source, source.channels, source.sampling_rate, out)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"filtered": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, FilterParams, _work)
