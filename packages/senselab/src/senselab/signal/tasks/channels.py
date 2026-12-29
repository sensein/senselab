"""`signal.channels`: select, average, take the vector magnitude of, or re-reference the channels of a regular series.

The backend `numpy` and its worker (`load`, `handle`) are this module; `combine` is the operation on samples,
and `data/channels.yaml` holds what counts as silence.
"""

from collections.abc import Mapping, Sequence
from importlib import resources
from typing import Any, Literal

import numpy
from pydantic import Field
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.signals import ChannelInfo, RegularSeries
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import ContentFault, UnsupportedInput

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.signal.tasks.channels"
_SETTINGS_FILE = "signal/data/channels.yaml"
SETTINGS: dict[str, float] = load_yaml(resources.files("senselab").joinpath(_SETTINGS_FILE), "channels.yaml")
FULL_SCALE = "FS"
"""The units of sound, whose peaks the settings are of."""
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


@task(
    name="signal.channels", version="2", kind="transform", like={"channels": "series"}, data_sources=(_SETTINGS_FILE,)
)
class Channels:
    """Apply a channel operation to a regularly sampled series, keeping its rate and class.

    `mean` and `vector_magnitude` give one channel, named `mean` and `magnitude`, of the type and units of the
    channels combined; they refuse channels that differ in either. `vector_magnitude` refuses sound:
    `signal.envelope` gives its level. `mean` refuses channels that cancel each other to silence; what cancels in
    part is not noticed. `rereference` keeps every channel and records the
    reference on each. The sum is in float64 and the output float32.
    """

    inputs = {"series": RegularSeries}
    outputs = {"channels": RegularSeries}
    Params = ChannelsParams


@series.host_backend(
    "signal.channels", WORKER_MODULE, requirements=("numpy",), version="3", data_sources=(_SETTINGS_FILE,)
)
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


def _cancelled(mean: numpy.ndarray, samples: numpy.ndarray, units: str) -> bool:
    """Whether `mean`, that of the channels `samples`, is silence and they are not; not of sound, silence is exact."""
    silence, sound = (SETTINGS["silence_peak_fs"], SETTINGS["sound_peak_fs"]) if units == FULL_SCALE else (0.0, 0.0)
    peaks = [float(numpy.abs(held).max(initial=0.0)) for held in (mean, samples)]
    return peaks[0] <= silence and peaks[1] > sound * len(samples)


def combine(
    op: str, channels: Sequence[ChannelInfo], samples: numpy.ndarray, names: Sequence[str]
) -> tuple[tuple[ChannelInfo, ...], numpy.ndarray]:
    """Return `(channels, samples)` of `op` over the channels `names` of `samples` `(channels, frames)`, in float64.

    Raises:
        ContentFault: a name is unknown or repeated, `select` names none, or `mean` or `vector_magnitude` combines
            channels of different types or units, or `mean` gives silence of channels that are not.
        UnsupportedInput: `vector_magnitude` is asked of sound.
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
        if _cancelled(mean, samples[rows], units):
            raise ContentFault(
                "the channels cancel each other, so their mean is silence: one is the other with its sign turned. "
                "Take one with select instead"
            )
        return (ChannelInfo(name=MEAN_NAME, type=kind, units=units),), mean
    if kind == "audio":
        raise UnsupportedInput(
            "the magnitude of sound over its channels is no sound; use `signal.envelope` for its level"
        )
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
