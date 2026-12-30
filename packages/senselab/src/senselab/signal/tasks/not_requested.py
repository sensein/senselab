"""`signal.not_requested`: rows that are absent because a pipeline was told not to look for them.

The backend `numpy` and its worker (`load`, `handle`) are this module.
"""

from collections.abc import Mapping
from typing import Any

from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Recording

from senselab.item_faults import NOT_REQUESTED
from senselab.signal.tasks import series

WORKER_MODULE = "senselab.signal.tasks.not_requested"


@task(name="signal.not_requested", version="1", kind="transform")
class NotRequested:
    """Give rows that are absent, with the cause `not-requested`, for a recording nobody looked for them in.

    A pipeline that leaves out a step can still name the step's output, and a reader sees that nothing was looked for.
    An empty list would say that nothing was found.
    """

    inputs = {"recording": Recording}
    outputs = {"rows": Intervals}
    Params = TaskParams


@series.host_backend("signal.not_requested", WORKER_MODULE, requirements=("numpy",))
class Numpy:
    """The absent rows."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: TaskParams) -> dict[str, Any]:  # noqa: ARG001 - the same for each item
    return {"rows": NOT_REQUESTED}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"rows": <absent wire form>}}` per item, or its error."""
    return series.run_items(items, params, TaskParams, _work)
