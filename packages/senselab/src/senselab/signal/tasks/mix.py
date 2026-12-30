"""`signal.mix`: regularly sampled series of one channel each, times their gains, summed into one channel.

The backend `numpy` and its worker (`load`, `handle`) are this module; `mix` is the operation on series.
"""

from collections.abc import Mapping, Sequence
from typing import Annotated, Any

import numpy
from pydantic import Field
from senselab_core.kernel.declare import InputsAgree, TaskParams, task
from senselab_core.kernel.signals import ChannelInfo, RegularSeries
from senselab_worker.faults import ContentFault, UnsupportedInput

from senselab.signal.tasks import combine, series

WORKER_MODULE = "senselab.signal.tasks.mix"
MIX_NAME = "mix"
"""The name of the channel `signal.mix` gives."""


class MixParams(TaskParams):
    """Params of `signal.mix`: the `gains`, one for each series."""

    gains: tuple[Annotated[float, Field(allow_inf_nan=False)], ...] | None = Field(
        default=None,
        description="The factor each series is multiplied by before the sum, one for each in the order of the list. "
        "0.5 is 6 dB lower, and a negative factor turns the sign. None is 1 for each.",
        examples=[[1.0, 0.5]],
    )


@task(
    name="signal.mix",
    version="1",
    kind="transform",
    like={"mixed": "series"},
    by_position=("series",),
    constraints=(InputsAgree(ports=("series", "series"), property="start"),),
)
class Mix:
    """Regularly sampled series, each times its gain, summed into one channel, for example a voice and a noise.

    The result has the class, rate and clock of the first series and one channel named `mix`, whose `reference` names
    the channels summed by their position in the list: `mix(0:ch0,1:ch0)`. The sum is in float64 and the result
    float32. It is never scaled down or cut off, so sound can be above full scale. Sample 0 of every series is taken
    as one instant. Series at other rates, of other lengths, or whose known absolute starts are more than half a
    sample apart are refused, as are series of several channels or of another type or other units than the first.
    """

    inputs = {"series": list[RegularSeries]}
    outputs = {"mixed": RegularSeries}
    Params = MixParams


@series.host_backend("signal.mix", WORKER_MODULE, requirements=("numpy",))
class Numpy:
    """The sum in numpy."""


def _require_one_channel_each(sources: Sequence[Any]) -> None:
    first = sources[0].channels[0]
    for i, source in enumerate(sources):
        if len(source.channels) != 1:
            raise UnsupportedInput(
                f"signal.mix takes series of one channel, and series {i} has {len(source.channels)}; take their mean, "
                "or one of them, with signal.channels"
            )
        [channel] = source.channels
        if (channel.type, channel.units) != (first.type, first.units):
            raise ContentFault(
                f"series {i} is {channel.type} in {channel.units} and series 0 {first.type} in {first.units}, which "
                "have no sum"
            )


def mix(sources: Sequence[Any], gains: Sequence[float] | None) -> Any:  # noqa: ANN401 - a `RegularSeries`
    """Return the sum of `sources`, each times its gain, as one channel of a series like the first.

    Raises:
        ContentFault: as `combine.require_one_length`, or a type or units differ, or `gains` is not one for each.
        UnsupportedInput: a series has several channels.
    """
    combine.require_one_length(sources)
    _require_one_channel_each(sources)
    factors = [1.0] * len(sources) if gains is None else gains
    if len(factors) != len(sources):
        raise ContentFault(
            f"gains has {len(factors)} value{'s' * (len(factors) != 1)} for {len(sources)} series; give one for each"
        )
    total = numpy.zeros((1, sources[0].frames))
    for source, factor in zip(sources, factors, strict=True):
        total += factor * series.samples_of(source).astype(numpy.float64)
    [first] = sources[0].channels
    made_of = ",".join(f"{i}:{source.channels[0].name}" for i, source in enumerate(sources))
    channel = ChannelInfo(name=MIX_NAME, type=first.type, units=first.units, reference=f"mix({made_of})")
    return series.like_series(sources[0], (channel,), sources[0].sampling_rate, total)


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: MixParams) -> dict[str, Any]:
    return {"mixed": mix([series.series_of(s) for s in inputs["series"]], params.gains)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"mixed": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, MixParams, _work)
