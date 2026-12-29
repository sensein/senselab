"""`signal.above_background`: how far each sample of a track is above the background around it.

The backend `numpy` and its worker (`load`, `handle`) are this module; `running_background` finds the background of one
channel at the steps of `grid`.
"""

from collections.abc import Mapping
from importlib import resources
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.declare import InputsAgree, TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import AUDIO_DTYPE, ChannelInfo, RegularSeries
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import ContentFault

from senselab.signal.tasks import series
from senselab.signal.tasks.columns import LEVEL_UNITS, RELATIVE_UNITS
from senselab.signal.tasks.envelope import DBFS_UNITS
from senselab.signal.tasks.floor import FLOOR_DBFS, unmeasured

WORKER_MODULE = "senselab.signal.tasks.above_background"
_SETTINGS_FILE = "signal/data/above_background.yaml"
WINDOW_POINTS: int = load_yaml(resources.files("senselab").joinpath(_SETTINGS_FILE), "above_background.yaml")[
    "window_points"
]
"""The points of a window its percentile is taken over, where it has more samples."""
GOLDEN = (5**0.5 - 1) / 2
"""The fraction whose multiples, less their whole part, fill 0 to 1 most evenly."""
BLOCK_WINDOWS = 4096
"""The windows sorted at once, so that memory does not grow with their number."""
BLOCK_SAMPLES = 1 << 20
"""The samples the background is drawn through at once."""


class AboveBackgroundParams(TaskParams):
    """Params of `signal.above_background`: the `window_s` and the `percentile` of the background."""

    window_s: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="Length in seconds of the window around each sample that its background is taken from: several "
        "times the length of what is to stand out, and shorter than the time in which the background changes.",
        examples=[4.0],
        json_schema_extra={"contract_probe": 0.1},
    )
    percentile: float = Field(
        ge=0,
        le=100,
        allow_inf_nan=False,
        description="The percentile of the window that is its background: 50 for sounds that fill well under half of "
        "it; a lower one when they fill more.",
        examples=[50.0],
        json_schema_extra={"contract_probe": 50.0},
    )


@task(
    name="signal.above_background",
    version="2",
    kind="transform",
    like={"above": "series"},
    constraints=(InputsAgree(ports=("series", "within"), property="clock_id"),),
    data_sources=(_SETTINGS_FILE,),
)
class AboveBackground:
    """A track less its own running background: at each sample, the `percentile` of the track in the window around it.

    `above` has the rate, length, channels, and clock of the track, in `dB` for a level in `dBFS` and else in its units.
    The background is read inside the spans `within` alone: the whole recording, or what is left of it without the
    events whose height is asked for. Where no sample around is inside them, as in an event longer than the window, the
    background is between the nearest ones before and after. At the ends of the track the window has only the samples
    there are.

    A `dB` or `dBFS` sample at `FLOOR_DBFS` has no level: it is in no background and stays at `FLOOR_DBFS`. A channel
    with a level but none inside `within` is refused.
    The sound itself (`Audio`) is refused: `signal.envelope` gives its level.

    A window of more than `WINDOW_POINTS` samples is read at that many of them, at uneven steps, and the background is
    found once in each step and is a straight line in between. A span of `within` shorter than a step can be missed.
    """

    inputs = {"series": RegularSeries, "within": Intervals}
    outputs = {"above": RegularSeries}
    Params = AboveBackgroundParams


@series.host_backend(
    "signal.above_background", WORKER_MODULE, requirements=("numpy",), version="2", data_sources=(_SETTINGS_FILE,)
)
class Numpy:
    """The running percentile in numpy."""


def _percentiles(windows: numpy.ndarray, percentile: float) -> numpy.ndarray:
    """Return the `percentile` of each row of `windows` without its NaN, interpolated; NaN in a row of nothing else."""
    ordered = numpy.sort(windows, axis=1)  # a NaN sorts last
    counts = ordered.shape[1] - numpy.isnan(ordered).sum(axis=1)
    place = percentile / 100 * numpy.maximum(counts - 1, 0)
    below = place.astype(numpy.int64)
    above = numpy.minimum(below + 1, numpy.maximum(counts - 1, 0))
    low, high = (numpy.take_along_axis(ordered, at[:, None], axis=1)[:, 0] for at in (below, above))
    return numpy.asarray(low + (place - below) * (high - low))


def grid(frames: int, width: float) -> tuple[numpy.ndarray, numpy.ndarray, int]:
    """Return how a track of `frames` samples is read for windows of `width` samples.

    These are the sample read in each step, the middle of each step in samples, and the steps in half a window. A window
    of twice the track holds all of it around every sample, so a longer one is read as that.
    """
    width = min(width, 2.0 * frames)
    step = max(1.0, width / WINDOW_POINTS)
    count = max(1, int(frames / step))
    shift = numpy.arange(count) * GOLDEN % 1 if step > 1 else 0.0
    read = numpy.minimum(((numpy.arange(count) + shift) * step).astype(numpy.int64), frames - 1)
    return read, (numpy.arange(count) + 0.5) * step - 0.5, max(1, round(width / 2 / step))


def running_background(points: numpy.ndarray, half: int, percentile: float) -> numpy.ndarray:
    """Return the `percentile` of `points` in the window of `half` of them on both sides of each.

    A NaN is no value; where a window holds nothing else, the background is NaN.
    """
    padded = numpy.pad(points, half, constant_values=numpy.nan)
    windows = numpy.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1)
    blocks = (windows[i : i + BLOCK_WINDOWS] for i in range(0, points.size, BLOCK_WINDOWS))
    return numpy.concatenate([_percentiles(block, percentile) for block in blocks])


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _inside(times: numpy.ndarray, spans: Intervals) -> numpy.ndarray:
    """Return which of the ascending `times` are in one of `spans`."""
    edges = numpy.zeros(times.size + 1, dtype=numpy.int64)
    numpy.add.at(edges, numpy.searchsorted(times, spans.start_ns), 1)
    numpy.add.at(edges, numpy.searchsorted(times, spans.end_ns), -1)
    return numpy.asarray(numpy.cumsum(edges[:-1]) > 0)


def _work(inputs: Mapping[str, Any], params: AboveBackgroundParams) -> dict[str, Any]:
    source, within = series.track_of(inputs["series"]), series.series_of(inputs["within"])
    rate = source.sampling_rate
    read, middles, half = grid(source.frames, float(series.samples_in(params.window_s, rate)))
    inside = _inside(numpy.array([series.ns_at(i, rate) for i in read.tolist()], dtype=numpy.int64), within)
    above = numpy.array(series.samples_of(source), dtype=AUDIO_DTYPE)
    channels = []
    for channel, row in zip(source.channels, above, strict=True):
        silent = unmeasured(row) if channel.units in LEVEL_UNITS else numpy.zeros(row.size, dtype=bool)
        points = numpy.where(inside & ~silent[read], row[read].astype(numpy.float64), numpy.nan)
        background = running_background(points, half, params.percentile)
        has = ~numpy.isnan(background)
        if has.any():
            for at in range(0, row.size, BLOCK_SAMPLES):
                part = row[at : at + BLOCK_SAMPLES]
                part -= numpy.interp(numpy.arange(at, at + part.size), middles[has], background[has])
            row[silent] = FLOOR_DBFS
        elif not silent.all():
            raise ContentFault(
                f"no value of channel {channel.name!r} was read inside the spans of `within`: they hold none, or are "
                f"shorter than the steps in which a window_s of {params.window_s} is read; give longer spans or a "
                "shorter window_s"
            )
        units = RELATIVE_UNITS if channel.units == DBFS_UNITS else channel.units
        channels.append(ChannelInfo.model_validate({**channel.model_dump(), "units": units}))
    return {"above": series.like_series(source, tuple(channels), rate, above)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"above": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, AboveBackgroundParams, _work)
