"""`signal.channels`: select, average, take the vector magnitude of, or re-reference the channels of a regular series.

The backend `numpy` and its worker (`load`, `handle`) are this module; `combine` is the operation on samples.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy
from pydantic import Field
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.signals import ChannelInfo, RegularSeries
from senselab_worker.faults import ContentFault

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.signal.tasks.channels"
MEAN_NAME = "mean"
"""The name of the channel `mean` gives."""
MAGNITUDE_NAME = "magnitude"
"""The name of the channel `vector_magnitude` gives."""


class ChannelsParams(TaskParams):
    """Params of `signal.channels`: the operation `op` over the channels named in `channels`."""

    op: Literal["select", "vector_magnitude", "mean", "rereference"] = Field(
        description="select: keep `channels` in that order; vector_magnitude: their Euclidean norm; mean: their "
        "average; rereference: every channel minus the mean of `channels`.",
        examples=["mean"],
        json_schema_extra={"contract_probe": "mean"},
    )
    channels: tuple[str, ...] = Field(
        default=(),
        description="Channel names; empty means every channel, except for `select`, which needs at least one.",
        examples=[["ch0"]],
    )


@task(name="signal.channels", version="1", kind="transform", like={"channels": "series"})
class Channels:
    """Apply a channel operation to a regularly sampled series, keeping its rate and class.

    `mean` and `vector_magnitude` give one channel, named `mean` and `magnitude`, of the type and units of the
    channels combined; they refuse channels that differ in either. `mean` refuses channels that cancel each other to
    silence; what cancels in part is not noticed. `rereference` keeps every channel and records the
    reference on each. The sum is in float64 and the output float32.
    """

    inputs = {"series": RegularSeries}
    outputs = {"channels": RegularSeries}
    Params = ChannelsParams


@series.host_backend("signal.channels", WORKER_MODULE, requirements=("numpy",), version="2")
class Numpy:
    """The channel operations in numpy."""


def _indices(channels: Sequence[ChannelInfo], names: Sequence[str]) -> list[int]:
    """Return the rows of `names` in `channels`, every row when `names` is empty."""
    known = [c.name for c in channels]
    if not names:
        return list(range(len(known)))
    if len(set(names)) != len(names):
        raise ContentFault(f"channel names {list(names)} name a channel twice")
    missing = [n for n in names if n not in known]
    if missing:
        raise ContentFault(f"no channel named {missing}; the series has {known}")
    return [known.index(n) for n in names]


def _common(chosen: Sequence[ChannelInfo], op: str) -> tuple[str, str]:
    kinds, units = {c.type for c in chosen}, {c.units for c in chosen}
    if len(kinds) != 1 or len(units) != 1:
        raise ContentFault(f"{op} combines channels of one type and one unit, got {sorted(kinds)} in {sorted(units)}")
    return kinds.pop(), units.pop()


def combine(
    op: str, channels: Sequence[ChannelInfo], samples: numpy.ndarray, names: Sequence[str]
) -> tuple[tuple[ChannelInfo, ...], numpy.ndarray]:
    """Return `(channels, samples)` of `op` over the channels `names` of `samples` `(channels, frames)`, in float64.

    Raises:
        ContentFault: a name is unknown or repeated, `select` names none, or `mean` or `vector_magnitude` combines
            channels of different types or units, or `mean` gives silence of channels that are not.
    """
    rows = _indices(channels, names)
    if op == "select":
        if not names:
            raise ContentFault("select names no channel")
        return tuple(channels[i] for i in rows), samples[rows]
    chosen = [channels[i] for i in rows]
    kind, units = _common(channels if op == "rereference" else chosen, op)
    if op == "rereference":
        reference = f"mean({','.join(c.name for c in chosen)})"
        return tuple(c.model_copy(update={"reference": reference}) for c in channels), samples - samples[rows].mean(
            axis=0
        )
    if op == "mean":
        mean = samples[rows].mean(axis=0, keepdims=True)
        if not mean.any() and samples[rows].any():
            raise ContentFault(
                "the channels cancel each other, so their mean is silence: one is the other with its sign turned. "
                "Take one with select instead"
            )
        return (ChannelInfo(name=MEAN_NAME, type=kind, units=units),), mean
    root = numpy.sqrt(numpy.square(samples[rows]).sum(axis=0, keepdims=True))
    return (ChannelInfo(name=MAGNITUDE_NAME, type=kind, units=units),), root


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: ChannelsParams) -> dict[str, Any]:
    source = series.series_of(inputs["series"])
    chosen, out = combine(params.op, source.channels, series.samples_of(source).astype(numpy.float64), params.channels)
    return {"channels": series.like_series(source, chosen, source.sampling_rate, out)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"channels": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, ChannelsParams, _work)
