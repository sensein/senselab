"""`signal.concatenate`: regularly sampled series joined in time, in list order, and where each one is in the join.

The backend `numpy` and its worker (`load`, `handle`) are this module; `concatenate` is the join.
"""

import itertools
from collections.abc import Mapping, Sequence
from typing import Any

import numpy
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import RegularRecording, RegularSeries
from senselab_core.kernel.time import TimeAnchor
from senselab_worker.faults import ContentFault

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.signal.tasks.concatenate"


class ConcatenateParams(TaskParams):
    """Params of `signal.concatenate`: none; the order of `series` is the order of the join."""


@task(name="signal.concatenate", version="1", kind="transform", like={"joined": "series"}, by_position=("series",))
class Concatenate:
    """Regularly sampled series joined in time in the order of the list, and an `Intervals` of where each one is.

    Each series follows the last sample of the one before it, whatever time passed between them: no gap is kept or
    filled. The result has the class of the first series, on a clock of its own whose zero is its first sample; its
    absolute start is not known, as its parts may have been recorded at any time. `extents` is on that clock and has
    one interval for each series, labeled with its position in the list from 0; that of a series without samples has
    no length. A time in `joined` minus the start of the extent that holds it is the time from the first sample of
    that series. A series at another sampling rate or with other channels than the first is refused. The samples are
    float32.
    """

    inputs = {"series": list[RegularSeries]}
    outputs = {"joined": RegularSeries, "extents": Intervals}
    Params = ConcatenateParams


@series.host_backend("signal.concatenate", WORKER_MODULE, requirements=("numpy",))
class Numpy:
    """The join in numpy."""


def concatenate(sources: Sequence[Any]) -> tuple[Any, Intervals]:
    """Return the series `sources` joined in order, like the first of them, and the extent of each in the join.

    Raises:
        ContentFault: there is no series, or one has another sampling rate or other channels than the first.
    """
    if not sources:
        raise ContentFault("no series to join; give at least one")
    first = sources[0]
    for i, source in enumerate(sources):
        if source.sampling_rate != first.sampling_rate:
            raise ContentFault(
                f"series {i} is at {source.sampling_rate} Hz and series 0 at {first.sampling_rate} Hz; bring them to "
                "one rate with signal.resample"
            )
        if source.channels != first.channels:
            raise ContentFault(
                f"series {i} has channels {[(c.name, c.type, c.units) for c in source.channels]} and series 0 "
                f"{[(c.name, c.type, c.units) for c in first.channels]}; only series with the same channels are joined"
            )
    if isinstance(first, RegularRecording):
        first = first.model_copy(update={"anchor": TimeAnchor(clock_id=first.anchor.clock_id, absolute_start_ns=None)})
    samples = numpy.concatenate([series.samples_of(s) for s in sources], axis=1)
    joined = series.like_series(first, first.channels, first.sampling_rate, samples, start_ns=0)
    edges = [0, *itertools.accumulate(s.frames for s in sources)]
    return joined, series.intervals_of(joined, edges[:-1], edges[1:])


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: ConcatenateParams) -> dict[str, Any]:  # noqa: ARG001 - a `Work`
    joined, extents = concatenate([series.series_of(s) for s in inputs["series"]])
    return {"joined": joined, "extents": extents}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"joined": <wire form>, "extents": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, ConcatenateParams, _work)
