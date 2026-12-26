"""`signal.regularize`: an irregularly timed recording on a regular grid, and the stretches no sample covered.

The backend `numpy` and its worker (`load`, `handle`) are this module; `grid_ns` is the times of the grid.
"""

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import (
    Accelerometry,
    Audio,
    IrregularGroup,
    Recording,
    RegularGroup,
    RegularRecording,
    RegularSeries,
)
from senselab_core.kernel.time import TimeMap
from senselab_worker.faults import ContentFault, UnsupportedInput
from senselab_worker.units import NS_PER_S

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.signal.tasks.regularize"
INT64_LIMIT = 2**63


class RegularizeParams(TaskParams):
    """Params of `signal.regularize`: the `rate` of the grid and the longest stretch with no sample that is no gap."""

    rate: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="The sampling rate of the regular series, in Hz.",
        examples=[50.0],
        json_schema_extra={"contract_probe": 100.0},
    )
    max_gap_s: float = Field(
        ge=0,
        allow_inf_nan=False,
        description="The longest stretch between two samples of a channel that is interpolated without being a gap, "
        "in seconds.",
        examples=[0.5],
        json_schema_extra={"contract_probe": 0.5},
    )


@task(
    name="signal.regularize",
    version="2",
    kind="transform",
    input_forms={"recording": "senselab.signal.tasks.forms:with_gap"},
)
class Regularize:
    """The one irregular group of a recording, linearly interpolated onto a grid at `rate` from its first timestamp.

    Grid sample `k` is at the first timestamp plus `k / rate` (floored to ns) and the grid ends at the last timestamp.
    `regular` is a recording of the channels' type (accelerometry or audio; others are refused) on a clock of its own,
    whose zero is the first timestamp and whose absolute start is the recording's plus it; `timemap` maps that clock to
    the recording's, so the result is placed in time.
    A channel's NaN is a missing sample and is not read. A channel that has no sample at all is refused. A stretch
    longer than `max_gap_s` between two samples of a channel, or between the grid's start or end and the channel's
    first or last sample, is an interval of `gaps`, on the clock of `regular` (whose zero
    is the first timestamp), labelled by the channel's index; the samples there are the line across the stretch, or
    the edge sample's value, and carry no information, so a consumer reads `gaps`. Nothing is zero-filled.
    """

    inputs = {"recording": Recording}
    outputs = {"regular": RegularSeries, "gaps": Intervals, "timemap": TimeMap}
    Params = RegularizeParams


@series.host_backend("signal.regularize", WORKER_MODULE, requirements=("numpy",))
class Numpy:
    """The interpolation in numpy."""


def grid_ns(count: int, rate: float) -> numpy.ndarray:
    """Return the times, in integer ns from the first sample, of the first `count` samples at `rate` Hz, floored.

    Raises:
        ContentFault: the grid runs past int64 nanoseconds in the arithmetic.
    """
    ratio = Fraction(rate)
    scale = NS_PER_S * ratio.denominator
    if count * scale >= INT64_LIMIT:
        raise ContentFault(f"{count} samples at {rate} Hz are too many for integer nanosecond times")
    return numpy.arange(count, dtype=numpy.int64) * scale // ratio.numerator


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _group(recording: Recording) -> IrregularGroup:
    found = list(recording.groups.values())
    if len(found) != 1 or not isinstance(found[0], IrregularGroup):
        raise UnsupportedInput(
            f"signal.regularize reads a recording of one irregular group, this holds {sorted(recording.groups)}"
        )
    return found[0]


def _kind_of(group: RegularGroup) -> type[RegularRecording]:
    """Return the regular recording type that holds `group`.

    Raises:
        UnsupportedInput: no type holds its channels.
    """
    for kind in (Accelerometry, Audio):
        try:
            kind.check_group(group)
        except ValueError:
            continue
        return kind
    types = sorted({c.type for c in group.channels})
    raise UnsupportedInput(f"no regular recording type holds channels of type {types}; accelerometry and audio do")


def _gaps_of(times: numpy.ndarray, end: int, longest: int) -> list[tuple[int, int]]:
    """Return the stretches over `longest` ns among `0`, the sample `times` and `end`, in ns from the first."""
    edges = numpy.concatenate(([0], times, [end]))
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:], strict=True) if b - a > longest]


def _work(inputs: Mapping[str, Any], params: RegularizeParams) -> dict[str, Any]:
    recording = series.series_of(inputs["recording"])
    group = _group(recording)
    first = int(group.timestamps_ns[0])
    relative = group.timestamps_ns - first
    end = int(relative[-1])
    grid = grid_ns(math.floor(Fraction(end) * Fraction(params.rate) / NS_PER_S) + 1, params.rate)
    longest = series.seconds_ns(params.max_gap_s)
    samples = numpy.empty((len(group.channels), grid.size), dtype=numpy.float64)
    found: list[tuple[int, int, int]] = []
    for index, channel in enumerate(group.channels):
        valid = ~numpy.isnan(group.data[index])
        if not valid.any():
            raise ContentFault(f"channel {channel.name!r} has no sample")
        samples[index] = numpy.interp(
            grid.astype(numpy.float64), relative[valid].astype(numpy.float64), group.data[index][valid]
        )
        found += [(a, b, index) for a, b in _gaps_of(relative[valid], end, longest)]
    held = RegularGroup(channels=group.channels, sampling_rate=params.rate, data=samples.astype(numpy.float32))
    regular = series.recording_of(_kind_of(held), held, recording.anchor, first)
    gaps = Intervals(
        start_ns=numpy.array([a for a, _, _ in found], dtype=numpy.int64),
        end_ns=numpy.array([b for _, b, _ in found], dtype=numpy.int64),
        label=numpy.array([c for _, _, c in found], dtype=numpy.int64),
        clock_id=series.clock_of(regular),
        time_step_ns=series.step_ns(params.rate),
    )
    timemap = TimeMap(source=series.clock_of(regular), target=recording.anchor.clock_id, offset_ns=first)
    return {"regular": regular, "gaps": gaps, "timemap": timemap}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"regular": <wire form>, "gaps": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, RegularizeParams, _work)
