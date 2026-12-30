"""`signal.background_level`: the level of the quietest stretch of each channel of a level track.

The backend `numpy` and its worker (`load`, `handle`) are this module; `quietest` finds the stretch in one channel.
"""

from collections.abc import Mapping
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.declare import InputsAgree, TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import RegularSeries
from senselab_worker.faults import UnsupportedInput

from senselab.signal.tasks import series
from senselab.signal.tasks.columns import LEVEL_UNITS
from senselab.signal.tasks.floor import unmeasured
from senselab.signal.tasks.inside import inside
from senselab.signal.tasks.window_sums import window_sums

WORKER_MODULE = "senselab.signal.tasks.background_level"


class BackgroundLevelParams(TaskParams):
    """Params of `signal.background_level`: `window_s`, the length of the stretch."""

    window_s: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="Length of the stretch in seconds, to the nearest sample and at least one: shorter than the pauses "
        "of the recording, and long enough that one quiet moment is not taken for the background.",
        examples=[0.5],
        json_schema_extra={"contract_probe": 0.1},
    )


@task(
    name="signal.background_level",
    version="2",
    kind="transform",
    constraints=(InputsAgree(ports=("series", "leave_out"), property="clock_id"),),
)
class BackgroundLevel:
    """How loud a recording is when nothing happens: the quietest stretch of `window_s` in each channel of its level.

    The input is a level track, such as `signal.envelope` with `rms` and `dbfs` gives, so the caller chooses how the
    level is measured. The result has a row per channel, labeled by its index: the stretch, for listening to it, its
    mean `level` in the track's units, and `measured_s`, its length. The mean of a track in decibels is a mean of
    decibels, which is at or below the level of the mean power. Of equally quiet stretches the first is taken.

    A `dB` or `dBFS` sample at `FLOOR_DBFS` has no level, and no stretch holds one. On a linear
    track digital silence reads 0.0 and does count as background. A channel without a stretch, as in digital silence or
    a track shorter than `window_s`, has a `level` of NaN, a `measured_s` of 0 and the whole track as its row. Channels
    in several units are refused.
    The sound itself (`Audio`) is refused: `signal.envelope` gives its level.

    With `leave_out`, spans on the track's clock such as those of speech, no stretch holds a sample inside one of them.
    For the background of each pause, cut the level at the pauses with `signal.crop`, measure each clip, and put the
    rows back with `signal.place`.
    """

    inputs = {"series": RegularSeries, "leave_out": Intervals | None}
    outputs = {"background": Intervals}
    Params = BackgroundLevelParams


@series.host_backend("signal.background_level", WORKER_MODULE, requirements=("numpy",), version="2")
class Numpy:
    """The quietest stretch in numpy."""


def quietest(values: numpy.ndarray, width: int) -> tuple[int, float] | None:
    """Return the first sample and the mean of the stretch of `width` samples of `values` whose mean is smallest.

    A sample of `inf` is in no stretch. The result is None when every stretch holds one or there is none.
    """
    sums = window_sums(values, width)
    first = int(numpy.argmin(sums)) if sums.size else 0
    return (first, float(sums[first]) / width) if sums.size and sums[first] < numpy.inf else None


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: BackgroundLevelParams) -> dict[str, Any]:
    source, leave_out = series.track_of(inputs["series"]), inputs["leave_out"]
    units = sorted({channel.units for channel in source.channels})
    if len(units) != 1:
        raise UnsupportedInput(f"the channels are in {units}; give one unit, or one channel with signal.channels")
    width = max(1, round(series.samples_in(params.window_s, source.sampling_rate)))
    left_out = numpy.zeros(source.frames, dtype=bool)
    if leave_out is not None:
        times = [series.ns_at(i, source.sampling_rate) for i in range(source.frames)]
        left_out = inside(numpy.array(times, dtype=numpy.int64), series.series_of(leave_out))
    firsts, stops, values = [], [], []
    for samples in series.samples_of(source):
        level = samples.astype(numpy.float64)
        if units[0] in LEVEL_UNITS:
            level[unmeasured(samples)] = numpy.inf
        level[left_out] = numpy.inf
        found = quietest(level, width)
        first, mean = found or (0, numpy.nan)
        firsts.append(first)
        stops.append(first + width if found else source.frames)
        values.append((mean, width / source.sampling_rate if found else 0.0))
    columns = [("level", units[0]), ("measured_s", "s")]
    return {"background": series.intervals_of(source, firsts, stops, columns=columns, values=numpy.array(values))}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"background": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, BackgroundLevelParams, _work)
