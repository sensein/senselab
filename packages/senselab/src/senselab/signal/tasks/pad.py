"""`signal.pad`: zeros added to one end of a regularly sampled series to reach a length, and where they are.

The backend `numpy` and its worker (`load`, `handle`) are this module; `pad_series` is the padding of a series.
"""

from collections.abc import Mapping
from typing import Any, Literal

import numpy
from pydantic import Field
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import RegularSeries

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.signal.tasks.pad"
Side = Literal["right", "left"]


class PadParams(TaskParams):
    """Params of `signal.pad`: the length `length_s` to reach, and the `side` the zeros go on."""

    length_s: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="The length to reach, in seconds, to the nearest sample. A series at least this long is unchanged.",
        examples=[10.0],
        json_schema_extra={"contract_probe": 1.0},
    )
    side: Side = Field(
        default="right",
        description="The end the zeros go on: `right`, after the samples, or `left`, before them.",
        examples=["left"],
    )


@task(name="signal.pad", version="1", kind="transform", like={"padded": "series"})
class Pad:
    """A regularly sampled series with zeros added at one end to last `length_s`, and an `Intervals` of the zeros.

    `added` is on the clock of `padded` and has one interval, or none when the series is at least `length_s` long and
    so unchanged. With `side="right"` a recording's result keeps the input's clock, as every sample keeps its time.
    With `left` the samples move, so the result is on a clock of its own, its zero the first added sample; the input
    starts where `added` ends. The result has the input's class, channels and rate, in float32.
    """

    inputs = {"series": RegularSeries}
    outputs = {"padded": RegularSeries, "added": Intervals}
    Params = PadParams


@series.host_backend("signal.pad", WORKER_MODULE, requirements=("numpy",))
class Numpy:
    """The zero padding in numpy."""


def pad_series(source: Any, length_s: float, side: Side) -> tuple[Any, Intervals]:  # noqa: ANN401 - a `RegularSeries`
    """Return `source` with zeros at its `side` to last `length_s`, and the interval of the zeros on its clock."""
    rate, frames = source.sampling_rate, source.frames
    missing = max(0, round(series.samples_in(length_s, rate)) - frames)
    before = missing if side == "left" else 0
    samples = numpy.pad(series.samples_of(source), ((0, 0), (before, missing - before)))
    start_ns = -series.ns_at(before, rate) if before else None
    padded = series.like_series(source, source.channels, rate, samples, start_ns=start_ns)
    first = 0 if before else frames
    return padded, series.intervals_of(padded, [first] * bool(missing), [first + missing] * bool(missing))


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: PadParams) -> dict[str, Any]:
    padded, added = pad_series(series.series_of(inputs["series"]), params.length_s, params.side)
    return {"padded": padded, "added": added}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"padded": <wire form>, "added": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, PadParams, _work)
