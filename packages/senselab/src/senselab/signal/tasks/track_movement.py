"""`signal.track_movement`: how a track, such as a pitch or a level, moves within each of some spans.

The backend `numpy` and its worker (`load`, `handle`) are this module; `movement` measures the readings of one span.
"""

from collections.abc import Mapping
from typing import Any, Literal

import numpy
from pydantic import Field
from senselab_core.kernel.declare import InputsAgree, TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Recording, RegularGroup
from senselab_worker.faults import ContentFault, UnsupportedInput

from senselab.signal.tasks import series
from senselab.signal.tasks.columns import LEVEL_UNITS
from senselab.signal.tasks.floor import unmeasured
from senselab.signal.tasks.regularize import grid_ns

WORKER_MODULE = "senselab.signal.tasks.track_movement"
HERTZ = "Hz"
SEMITONES = "semitone"
SEMITONES_PER_OCTAVE = 12  # invariant: equal temperament
BLOCK_READINGS = 1 << 12  # invariant: readings smoothed at a time, so memory does not grow with the track


class TrackMovementParams(TaskParams):
    """Params of `signal.track_movement`: the `channel`, the `scale` of a movement, `smooth_s`, and `max_step`."""

    channel: str | None = Field(
        default=None,
        min_length=1,
        description="The name of the channel measured; None: the only one.",
        examples=["f0_hz"],
    )
    scale: Literal["linear", "semitones"] = Field(
        default="linear",
        description="`linear`: a movement is a difference, in the track's units; `semitones`: 12 log2 of a ratio, for "
        "a track in Hz.",
        examples=["semitones"],
    )
    smooth_s: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Window in seconds of a running median over the readings of a span, centered on each; None: no "
        "smoothing. It takes out errors shorter than half of it, and movements that are as short.",
        examples=[0.05],
    )
    max_step: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="A step from one reading to the next over this, in the unit of `scale`, is counted in `jumps` and "
        "left out of `rise` and `fall`, also when it goes across a gap; the movements before and after it add up. "
        "None: no step is left out.",
        examples=[6.0],
    )


@task(
    name="signal.track_movement",
    version="2",
    kind="transform",
    constraints=(InputsAgree(ports=("track", "spans"), property="clock_id"),),
)
class TrackMovement:
    """How far one channel of a track moves up and down within each span, and between which values.

    Both outputs have the rows of `spans`, with their times and labels. A reading belongs to a span when its time is
    in `[start, end)`. A NaN, and a `dB` or `dBFS` value at `FLOOR_DBFS`, is no reading, and the readings on both sides
    of a gap follow one another.

    `movement` has `median`, `lowest`, and `highest` in the track's units, and in the unit of `scale` `rise`, the
    largest movement from a reading up to a later one, `fall`, the largest down to a later one, and `largest_step`, the
    largest from one reading to the next, whichever way. All are of the smoothed readings when `smooth_s` is given, and
    NaN in a span without a reading. With `max_step`, a step over it is left out and the movements on both sides of it
    add up, so `rise` and `fall` can be more than `highest` less `lowest`. `readings` says what they rest on:
    `measured`, the share of the track's times in the span that have a reading (NaN when it holds no time), and with
    `max_step` also `jumps`, the steps over it.

    The sound itself (`Audio`) is refused: `signal.envelope` gives its level, and `audio.voice_features` its pitch.
    """

    inputs = {"track": Recording, "spans": Intervals}
    outputs = {"movement": Intervals, "readings": Intervals}
    Params = TrackMovementParams


@series.host_backend("signal.track_movement", WORKER_MODULE, requirements=("numpy",), version="2")
class Numpy:
    """The movements in numpy."""


def smoothed(times: numpy.ndarray, values: numpy.ndarray, window_ns: int) -> numpy.ndarray:
    """Return the median of the `values` within half of `window_ns` of each of the ascending `times`, no value NaN."""
    firsts = numpy.searchsorted(times, times - window_ns // 2, side="left")
    stops = numpy.searchsorted(times, times + window_ns // 2, side="right")
    out = numpy.empty(values.size)
    for at in range(0, values.size, BLOCK_READINGS):
        first, stop = firsts[at : at + BLOCK_READINGS, None], stops[at : at + BLOCK_READINGS, None]
        index = first + numpy.arange((stop - first).max())
        held = numpy.where(index < stop, values[numpy.minimum(index, values.size - 1)], numpy.nan)
        out[at : at + BLOCK_READINGS] = numpy.nanmedian(held, axis=1)
    return out


def movement(values: numpy.ndarray, max_step: float | None = None) -> tuple[float, float, float, int]:
    """Return the rise, the fall, the largest step, and the number of steps over `max_step` of `values`.

    There is at least one value, and none is NaN.
    """
    steps = numpy.diff(values)
    sizes = numpy.abs(steps)
    over = sizes > (numpy.inf if max_step is None else max_step)
    path = numpy.concatenate(([0.0], numpy.cumsum(numpy.where(over, 0.0, steps))))
    rise = float((path - numpy.minimum.accumulate(path)).max())
    fall = float((numpy.maximum.accumulate(path) - path).max())
    return rise, fall, float(sizes.max(initial=0.0)), int(over.sum())


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _channel(track: Recording, name: str | None) -> tuple[numpy.ndarray, numpy.ndarray, str]:
    """Return the times in ns, the values with NaN for no reading, and the units of the channel `name` of `track`.

    Raises:
        UnsupportedInput: not exactly one channel has that name, or `name` is None and there are several.
    """
    held = [(group, i, c) for group in track.groups.values() for i, c in enumerate(group.channels)]
    found = [h for h in held if name in (None, h[2].name)]
    if len(found) != 1:
        wanted = "name one with `channel`" if name is None else f"not exactly one is {name!r}"
        raise UnsupportedInput(f"the track has the channels {[c.name for _, _, c in held]}; {wanted}")
    [(group, index, channel)] = found
    if isinstance(group, RegularGroup):
        times, samples = grid_ns(group.frames, group.sampling_rate), series.samples_of(group)[index]
    else:
        times, samples = group.timestamps_ns, group.data[index]
    values = samples.astype(numpy.float64)
    if channel.units in LEVEL_UNITS:
        values[unmeasured(samples)] = numpy.nan
    return times, values, channel.units


def _measured(times: numpy.ndarray, values: numpy.ndarray, params: TrackMovementParams) -> tuple[list[float], float]:
    """Return the `movement` row of the readings among `values` and their jumps, all NaN when there is none."""
    has = ~numpy.isnan(values)
    if not has.any():
        return [numpy.nan] * 6, numpy.nan
    held = values[has]
    if params.smooth_s is not None:
        held = smoothed(times[has], held, series.seconds_ns(params.smooth_s))
    scaled = held if params.scale == "linear" else SEMITONES_PER_OCTAVE * numpy.log2(held)
    *moved, jumps = movement(scaled, params.max_step)
    return [float(numpy.median(held)), float(held.min()), float(held.max()), *moved], jumps


def _on(spans: Intervals, columns: Mapping[str, str], rows: list[list[float]]) -> Intervals:
    """Return the rows of `spans` with the value `columns`, name to unit, of `rows`."""
    held = numpy.array(rows, dtype=numpy.float64).reshape(-1, len(columns))
    given = {"value_names": tuple(columns), "value_units": tuple(columns.values()), "values": held}
    return Intervals.model_validate(dict(spans) | given)


def _work(inputs: Mapping[str, Any], params: TrackMovementParams) -> dict[str, Any]:
    track = series.track_of(inputs["track"], ", or its pitch, from audio.voice_features with output='track'")
    spans = series.series_of(inputs["spans"])
    if spans.clock_id != track.anchor.clock_id:
        raise ContentFault(f"the spans are on clock {spans.clock_id!r}, the track on {track.anchor.clock_id!r}")
    times, values, units = _channel(track, params.channel)
    if params.scale == "semitones":
        if units != HERTZ:
            raise UnsupportedInput(f"semitones are of a track in {HERTZ}; this one is in {units!r}")
        if (values <= 0).any():
            raise ContentFault("semitones are of values above 0; a frame without a pitch is NaN, not 0")
    moved: list[list[float]] = []
    rest: list[list[float]] = []
    for start, end in zip(spans.start_ns.tolist(), spans.end_ns.tolist(), strict=True):
        first, stop = numpy.searchsorted(times, (start, end))
        inside = values[first:stop]
        row, jumps = _measured(times[first:stop], inside, params)
        share = float((~numpy.isnan(inside)).mean()) if inside.size else numpy.nan
        moved.append(row)
        rest.append([share] if params.max_step is None else [share, jumps])
    unit = units if params.scale == "linear" else SEMITONES
    places = dict.fromkeys(("median", "lowest", "highest"), units)
    counts = {"measured": "1"} if params.max_step is None else {"measured": "1", "jumps": "1"}
    return {
        "movement": _on(spans, places | dict.fromkeys(("rise", "fall", "largest_step"), unit), moved),
        "readings": _on(spans, counts, rest),
    }


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"movement": <wire form>, "readings": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, TrackMovementParams, _work)
