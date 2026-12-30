"""`signal.stack`: regularly sampled series recorded together as the channels of one series.

The backend `numpy` and its worker (`load`, `handle`) are this module; `stack` is the operation on series.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy
from senselab_core.kernel.declare import InputsAgree, TaskParams, task
from senselab_core.kernel.signals import RegularSeries

from senselab.signal.tasks import combine, series

WORKER_MODULE = "senselab.signal.tasks.stack"


class StackParams(TaskParams):
    """Params of `signal.stack`: none; the order of `series` is the order of the channels."""


@task(
    name="signal.stack",
    version="1",
    kind="transform",
    like={"stacked": "series"},
    by_position=("series",),
    constraints=(InputsAgree(ports=("series", "series"), property="start"),),
)
class Stack:
    """Regularly sampled series as the channels of one series, for example one microphone for each speaker.

    The result has the class, rate and clock of the first series, and all channels of all series in list order. A
    channel is named `<position>:<name>`: `1:ch0` is the channel `ch0` of the second series of the list. It keeps its
    type and units. Sample 0 of every series is taken as one instant. Series at other rates, of other lengths, or
    whose known absolute starts are more than half a sample apart are refused, as is a result that the class of the
    first series cannot hold, such as six channels of `Accelerometry`. The samples are float32.
    """

    inputs = {"series": list[RegularSeries]}
    outputs = {"stacked": RegularSeries}
    Params = StackParams


@series.host_backend("signal.stack", WORKER_MODULE, requirements=("numpy",))
class Numpy:
    """The stack in numpy."""


def stack(sources: Sequence[Any]) -> Any:  # noqa: ANN401 - a `RegularSeries`
    """Return the channels of all `sources` as one series like the first.

    Raises:
        ContentFault: as `combine.require_one_length`, or the class of the first cannot hold the channels.
    """
    combine.require_one_length(sources)
    channels = tuple(
        c.model_copy(update={"name": f"{i}:{c.name}"}) for i, source in enumerate(sources) for c in source.channels
    )
    samples = numpy.concatenate([series.samples_of(source) for source in sources])
    return series.like_series(sources[0], channels, sources[0].sampling_rate, samples)


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: StackParams) -> dict[str, Any]:  # noqa: ARG001 - a `Work`
    return {"stacked": stack([series.series_of(s) for s in inputs["series"]])}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"stacked": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, StackParams, _work)
