"""`signal.activity`: the spans where a one-channel track is up, as intervals on its clock.

The backend `numpy` and its worker (`load`, `handle`) are this module; `active_runs` is the detector on samples.
"""

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

import numpy
from pydantic import Field, model_validator
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import RegularSeries
from senselab_worker.faults import ContentFault, UnsupportedInput
from senselab_worker.units import NS_PER_S

from senselab.signal.tasks import series
from senselab.signal.tasks.envelope import DBFS_UNITS
from senselab.signal.tasks.floor import FLOOR_DBFS

WORKER_MODULE = "senselab.signal.tasks.activity"
RELATIVE_UNITS = "dB"


class ActivityParams(TaskParams):
    """Params of `signal.activity`: the `on_level` and `off_level` of the hysteresis and the rules for short spans."""

    on_level: float = Field(
        allow_inf_nan=False,
        description="A span opens at a sample at or above this level, in the track's units.",
        examples=[12.0],
        json_schema_extra={"contract_probe": 1.0},
    )
    off_level: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="A span holds while the track stays at or above this level; None is `on_level`.",
        examples=[8.0],
    )
    relative: bool = Field(
        default=False,
        description="Both levels are offsets above the track's floor (`floor_percentile`) and the span's `peak` is "
        "above it.",
        examples=[True],
    )
    floor_percentile: float | None = Field(
        default=None,
        ge=0,
        le=100,
        allow_inf_nan=False,
        description="The percentile of the track that is its floor; required with `relative`, refused without.",
        examples=[10.0],
    )
    min_duration_s: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
        description="Spans shorter than this are dropped, after merging.",
        examples=[0.15],
    )
    min_gap_s: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
        description="Spans apart by less than this merge into one.",
        examples=[0.1],
    )

    @model_validator(mode="after")
    def _levels_and_floor_agree(self) -> "ActivityParams":
        if self.off_level is not None and self.off_level > self.on_level:
            raise ValueError(f"off_level {self.off_level} is above on_level {self.on_level}")
        if self.relative != (self.floor_percentile is not None):
            raise ValueError("floor_percentile is given with relative and only then")
        return self


@task(name="signal.activity", version="1", kind="transform")
class Activity:
    """The spans where a one-channel regularly sampled track is up, with hysteresis.

    A span is a maximal run of samples at or above `off_level` that holds one at or above `on_level`; spans apart by
    less than `min_gap_s` merge, and spans shorter than `min_duration_s` are dropped. With `relative` the levels are
    offsets above the track's `floor_percentile`. Times are integer nanoseconds from the series' first sample, a span
    ending at the first sample after its run. The result is one `Intervals` with a value column `peak`, the track's
    largest value in the span (dB above the floor for a `dBFS` track read `relative`). A `dBFS` sample at
    `FLOOR_DBFS` is unmeasured: it is outside every span and out of the floor, and a track with none measurable is
    refused. A track of several channels is refused; take their mean with `signal.channels` first.
    """

    inputs = {"series": RegularSeries}
    outputs = {"spans": Intervals}
    Params = ActivityParams


@series.host_backend("signal.activity", WORKER_MODULE, requirements=("numpy", "scipy"))
class Numpy:
    """The hysteresis detector in numpy."""


def _samples(seconds: float, rate: float) -> Fraction:
    """Return how many samples at `rate` Hz last `seconds`, taken to the nearest ns."""
    return Fraction(series.seconds_ns(seconds)) * Fraction(rate) / NS_PER_S


def active_runs(
    level: numpy.ndarray, rate: float, params: ActivityParams
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Return the first sample, the sample after the last and the peak of each span of `level` at `rate` Hz.

    `-inf` marks an unmeasured sample. The comparisons with the gap and the duration are exact in samples.
    """
    on_level = params.on_level
    off_level = on_level if params.off_level is None else params.off_level
    firsts, stops = series.true_runs(level >= off_level)
    if not firsts.size:
        return firsts, stops, numpy.empty(0)
    peaks = numpy.maximum.reduceat(level, firsts)
    reach = peaks >= on_level
    firsts, stops, peaks = firsts[reach], stops[reach], peaks[reach]
    if not firsts.size:
        return firsts, stops, peaks
    limit = math.ceil(_samples(params.min_gap_s, rate)) - 1
    opens = numpy.concatenate(([True], firsts[1:] - stops[:-1] > limit))
    heads = numpy.flatnonzero(opens)
    firsts, stops, peaks = (
        firsts[heads],
        stops[numpy.append(heads[1:] - 1, firsts.size - 1)],
        numpy.maximum.reduceat(peaks, heads),
    )
    long_enough = stops - firsts >= math.ceil(_samples(params.min_duration_s, rate))
    return firsts[long_enough], stops[long_enough], peaks[long_enough]


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _levels(x: numpy.ndarray, units: str, params: ActivityParams) -> numpy.ndarray:
    """Return `x` as float64 levels, offsets above the floor when `relative`, `-inf` where it is unmeasured.

    Raises:
        ContentFault: if `relative` and no sample is measurable.
    """
    level = x.astype(numpy.float64)
    unmeasured = (x == numpy.float32(FLOOR_DBFS)) if units == DBFS_UNITS else numpy.zeros(x.shape, dtype=bool)
    if params.relative:
        if unmeasured.all():
            raise ContentFault(
                f"no sample of the track is measurable (all read FLOOR_DBFS {FLOOR_DBFS:.2f}); it has no floor"
            )
        level -= float(numpy.percentile(level[~unmeasured], float(params.floor_percentile or 0.0)))
    level[unmeasured] = -numpy.inf
    return level


def _work(inputs: Mapping[str, Any], params: ActivityParams) -> dict[str, Any]:
    source = series.series_of(inputs["series"])
    if len(source.channels) != 1:
        raise UnsupportedInput(
            f"signal.activity reads one channel, the series has {len(source.channels)}; "
            "take their mean with signal.channels"
        )
    unit = source.channels[0].units
    level = _levels(series.samples_of(source)[0], unit, params)
    firsts, stops, peaks = active_runs(level, source.sampling_rate, params)
    peak_unit = RELATIVE_UNITS if params.relative and unit == DBFS_UNITS else unit
    return {
        "spans": series.intervals_of(
            source, firsts.tolist(), stops.tolist(), columns=[("peak", peak_unit)], values=peaks.reshape(-1, 1)
        )
    }


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"spans": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, ActivityParams, _work)
