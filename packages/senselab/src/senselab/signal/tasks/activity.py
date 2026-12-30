"""`signal.activity`: the spans where a one-channel track is up, as intervals on its clock.

The backend `numpy` and its worker (`load`, `handle`) are this module; `active_runs` is the detector on samples.
"""

import math
from collections.abc import Mapping
from importlib import resources
from typing import Any

import numpy
from pydantic import Field, model_validator
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import RegularSeries
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import ContentFault, UnsupportedInput

from senselab.signal.tasks import series
from senselab.signal.tasks.columns import LEVEL_UNITS, RELATIVE_UNITS
from senselab.signal.tasks.envelope import DBFS_UNITS
from senselab.signal.tasks.floor import FLOOR_DBFS, unmeasured

WORKER_MODULE = "senselab.signal.tasks.activity"
RISE, SECONDS = "rise_s", "s"
"""The column with the time a span takes to its peak, and its unit."""
_SETTINGS_FILE = "signal/data/activity.yaml"
RISE_BELOW_PEAK_DB: float = load_yaml(resources.files("senselab").joinpath(_SETTINGS_FILE), "activity.yaml")[
    "rise_below_peak_db"
]
"""How far below its peak a level may be where its rise ends."""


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
        description="Both levels are offsets above the floor (`floor_percentile`) and the span's `peak` is above it.",
        examples=[True],
        json_schema_extra={"contract_probe": True},
    )
    floor_percentile: float | None = Field(
        default=None,
        ge=0,
        le=100,
        allow_inf_nan=False,
        description="The percentile of the track, or of the input `floor`, that is the floor; required with "
        "`relative`, refused without.",
        examples=[10.0],
        json_schema_extra={"contract_probe": 10.0},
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
        description="Spans apart by at most this merge into one; the rule of `signal.spans` `merge_gaps`.",
        examples=[0.1],
    )

    @model_validator(mode="after")
    def _levels_and_floor_agree(self) -> "ActivityParams":
        if self.off_level is not None and self.off_level > self.on_level:
            raise ValueError(f"off_level {self.off_level} is above on_level {self.on_level}")
        if self.relative != (self.floor_percentile is not None):
            raise ValueError("floor_percentile is given with relative and only then")
        return self


@task(name="signal.activity", version="5", kind="transform", data_sources=(_SETTINGS_FILE,))
class Activity:
    """The spans where a one-channel regularly sampled track is up, with hysteresis.

    A span is a maximal run of samples at or above `off_level` that holds one at or above `on_level`; spans apart by at
    most `min_gap_s` merge, and spans shorter than `min_duration_s` are dropped. With `relative` the levels are offsets
    above the `floor_percentile` of the track, or of `floor` when it is given: a track in the same units, such as the
    level of the whole recording for a part of it, or a group of channels for each of them, whose channels give one
    floor together. A `floor` without `relative` is refused. Times are integer nanoseconds from the series' first
    sample, a span ending at the first sample after its run. The result is one `Intervals` with two value columns:
    `peak`, the track's largest value in the span (dB above the floor for a `dBFS` track read `relative`), and `rise_s`,
    the seconds from the span's start to its first sample within `RISE_BELOW_PEAK_DB` of the peak on a `dB` or `dBFS`
    track, and at the peak on any other. It is NaN for a span that begins with the track, whose start is not known. A
    `dB` or `dBFS` sample at `FLOOR_DBFS` is unmeasured: it is outside every span and out of the floor, and a floor from
    a track with none measurable is refused. A track of several channels is refused; take their mean with
    `signal.channels` first. The sound itself (`Audio`) is refused: `signal.envelope` gives its level.
    """

    inputs = {"series": RegularSeries, "floor": RegularSeries | None}
    outputs = {"spans": Intervals}
    Params = ActivityParams


@series.host_backend(
    "signal.activity", WORKER_MODULE, requirements=("numpy", "scipy"), version="5", data_sources=(_SETTINGS_FILE,)
)
class Numpy:
    """The hysteresis detector in numpy."""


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
    firsts, stops, heads = series.merge_runs(firsts, stops, math.floor(series.samples_in(params.min_gap_s, rate)))
    peaks = numpy.maximum.reduceat(peaks, heads)
    long_enough = stops - firsts >= math.ceil(series.samples_in(params.min_duration_s, rate))
    return firsts[long_enough], stops[long_enough], peaks[long_enough]


def _rises(
    level: numpy.ndarray, firsts: numpy.ndarray, stops: numpy.ndarray, peaks: numpy.ndarray, below: float
) -> numpy.ndarray:
    """Return the samples from each span's first to its first within `below` of its peak, NaN from sample 0."""
    samples = [(level[a:b] >= peak - below).argmax() for a, b, peak in zip(firsts, stops, peaks, strict=True)]
    return numpy.where(firsts == 0, numpy.nan, numpy.array(samples, dtype=numpy.float64))


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _silent(x: numpy.ndarray, units: str) -> numpy.ndarray:
    """Return which samples of `x`, a track in `units`, are unmeasured."""
    return unmeasured(x) if units in LEVEL_UNITS else numpy.zeros(x.shape, dtype=bool)


def _floor_samples(source: Any, samples: numpy.ndarray, given: object, params: ActivityParams) -> numpy.ndarray:  # noqa: ANN401
    """Return the samples the floor of `source` is taken from: its own `samples`, or those of every channel of `given`.

    Raises:
        UnsupportedInput: `given` is not in the units of `source`, or `params` are not relative to a floor.
    """
    if given is None:
        return samples
    if not params.relative:
        raise UnsupportedInput("a floor is given and the levels are not relative to one: set relative, or leave it out")
    floor = series.track_of(given)
    units, wanted = sorted({channel.units for channel in floor.channels}), source.channels[0].units
    if units != [wanted]:
        raise UnsupportedInput(f"the floor is in {units} and the series in {wanted!r}: give both in one unit")
    return series.samples_of(floor)


def _levels(x: numpy.ndarray, units: str, params: ActivityParams, floor: numpy.ndarray) -> numpy.ndarray:
    """Return `x` as float64 levels, offsets above that of `floor` when `relative`, `-inf` where it is unmeasured.

    Raises:
        ContentFault: if `relative` and no sample of `floor` is measurable.
    """
    level, silent = x.astype(numpy.float64), _silent(x, units)
    if params.relative:
        measured = floor[~_silent(floor, units)].astype(numpy.float64)
        if not measured.size:
            raise ContentFault(
                "no sample of the track the floor is taken from is measurable "
                f"(all read FLOOR_DBFS {FLOOR_DBFS:.2f}); it has no floor"
            )
        level -= float(numpy.percentile(measured, float(params.floor_percentile or 0.0)))
    level[silent] = -numpy.inf
    return level


def _work(inputs: Mapping[str, Any], params: ActivityParams) -> dict[str, Any]:
    source = series.track_of(inputs["series"])
    if len(source.channels) != 1:
        raise UnsupportedInput(
            f"signal.activity reads one channel, the series has {len(source.channels)}; "
            "take their mean with signal.channels"
        )
    unit = source.channels[0].units
    samples = series.samples_of(source)[0]
    level = _levels(samples, unit, params, _floor_samples(source, samples, inputs["floor"], params))
    firsts, stops, peaks = active_runs(level, source.sampling_rate, params)
    peak_unit = RELATIVE_UNITS if params.relative and unit == DBFS_UNITS else unit
    rises = _rises(level, firsts, stops, peaks, RISE_BELOW_PEAK_DB if unit in LEVEL_UNITS else 0.0)
    return {
        "spans": series.intervals_of(
            source,
            firsts.tolist(),
            stops.tolist(),
            columns=[("peak", peak_unit), (RISE, SECONDS)],
            values=numpy.column_stack([peaks, rises / source.sampling_rate]),
        )
    }


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"spans": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, ActivityParams, _work)
