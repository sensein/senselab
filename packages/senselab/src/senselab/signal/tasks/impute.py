"""`signal.impute`: the samples of a series inside its gaps, filled from their neighbours, and what was filled.

The backend `numpy` and its worker (`load`, `handle`) are this module; `fill` is the fill of one channel.
"""

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any, Literal

import numpy
from pydantic import Field
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import RegularSeries
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S, frame_at

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.signal.tasks.impute"
Method = Literal["linear", "hold"]


class ImputeParams(TaskParams):
    """Params of `signal.impute`: the `method`, the longest gap filled, and whether a gap's label names its channel."""

    method: Method = Field(
        description="`linear` joins the samples either side of a gap by a line; `hold` repeats the one before it.",
        examples=["linear"],
        json_schema_extra={"contract_probe": "linear"},
    )
    max_gap_s: float = Field(
        ge=0,
        allow_inf_nan=False,
        description="The longest gap filled, in seconds; a gap of at most this is filled, a longer one is left.",
        examples=[0.5],
        json_schema_extra={"contract_probe": 0.1},
    )
    by_channel: bool = Field(
        default=False,
        description="A gap's label is the index of the channel it is in (as `signal.qc` labels them); otherwise a "
        "gap is in every channel.",
        examples=[True],
    )


@task(name="signal.impute", version="1", kind="transform", like={"imputed": "series"})
class Impute:
    """A series with its samples inside `gaps` filled, and an `Intervals` of the gaps that were.

    A gap holds the samples at or after its start and before its end; gaps of one channel that touch or overlap are
    one gap. A gap of at most `max_gap_s` is filled by `method`, which needs the sample before it (`hold`) or both
    neighbours (`linear`): a gap at the start or end of the series, or one a method cannot read, and a longer gap,
    are left as they are and are not in `filled`. `filled` has one interval per gap filled, on the series' clock,
    labelled by its channel, whose extent is the gap's samples. The gaps are on the series' clock, and the result is
    of the series' class.
    """

    inputs = {"series": RegularSeries, "gaps": Intervals}
    outputs = {"imputed": RegularSeries, "filled": Intervals}
    Params = ImputeParams


@series.host_backend("signal.impute", WORKER_MODULE, requirements=("numpy",))
class Numpy:
    """The fill in numpy."""


def fill(x: numpy.ndarray, firsts: numpy.ndarray, stops: numpy.ndarray, method: Method) -> numpy.ndarray:
    """Return which of the sample ranges `[firsts[i], stops[i])` of channel `x` were filled, in place, by `method`.

    The ranges are disjoint and sorted, none touching another.
    """
    done = numpy.zeros(firsts.size, dtype=bool)
    for i, (first, stop) in enumerate(zip(firsts.tolist(), stops.tolist(), strict=True)):
        if first == 0 or (method == "linear" and stop == x.size):
            continue
        before = x[first - 1]
        x[first:stop] = before if method == "hold" else numpy.linspace(before, x[stop], stop - first + 2)[1:-1]
        done[i] = True
    return done


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _runs(gaps: Intervals, source: Any, by_channel: bool) -> dict[int, tuple[numpy.ndarray, numpy.ndarray]]:  # noqa: ANN401
    """Return each channel's gaps as joined sample ranges, `[first, stop)`, by channel index.

    Raises:
        ContentFault: the gaps are on another clock than `source`'s, or run beyond it, or a label names no channel.
    """
    clocks = series.clocks_of(source)
    if clocks and gaps.clock_id not in clocks:
        raise ContentFault(f"gaps are on clock {gaps.clock_id!r}, the series on {sorted(clocks)}")
    rate, channels = source.sampling_rate, len(source.channels)
    duration_ns = Fraction(source.frames) * NS_PER_S / Fraction(rate)
    if gaps.start_ns.size and (gaps.start_ns.min() < 0 or gaps.end_ns.max() > duration_ns):
        raise ContentFault("gaps start before the series or end after its last sample")
    firsts = numpy.array([frame_at(int(t), rate) for t in gaps.start_ns], dtype=numpy.int64)
    stops = numpy.array([frame_at(int(t), rate) for t in gaps.end_ns], dtype=numpy.int64)
    if by_channel:
        labels = gaps.label
        if labels.dtype.kind not in "iu" or (labels.size and (labels.min() < 0 or labels.max() >= channels)):
            raise ContentFault(f"gap labels name no channel of {channels}; with by_channel they are channel indices")
    else:
        labels = numpy.zeros(firsts.size, dtype=numpy.int64)
    found = {}
    for channel in sorted(set(labels.tolist())):
        mine = labels == channel
        keep = stops[mine] > firsts[mine]
        s, e, _ = series.merge_runs(firsts[mine][keep], stops[mine][keep], 0)
        found[channel] = (s, e)
    return found


def _work(inputs: Mapping[str, Any], params: ImputeParams) -> dict[str, Any]:
    source, gaps = series.series_of(inputs["series"]), series.series_of(inputs["gaps"])
    rate = source.sampling_rate
    longest = math.floor(series.samples_in(params.max_gap_s, rate))
    samples = series.samples_of(source).astype(numpy.float32, copy=True)
    runs = _runs(gaps, source, params.by_channel)
    firsts_out, stops_out, labels_out = [], [], []
    for channel, (all_firsts, all_stops) in runs.items():
        short = all_stops - all_firsts <= longest
        firsts, stops = all_firsts[short], all_stops[short]
        targets = range(samples.shape[0]) if not params.by_channel else (channel,)
        done = numpy.ones(firsts.size, dtype=bool)
        for row in targets:
            done &= fill(samples[row], firsts, stops, params.method)
        firsts_out += firsts[done].tolist()
        stops_out += stops[done].tolist()
        labels_out += [channel] * int(done.sum())
    filled = series.intervals_of(source, firsts_out, stops_out, labels_out if params.by_channel else None)
    return {"imputed": series.like_series(source, source.channels, rate, samples), "filled": filled}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"imputed": <wire form>, "filled": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, ImputeParams, _work)
