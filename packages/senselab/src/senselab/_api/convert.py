"""`convert=True`: the recordings of a task brought to the channels and rate its backend takes, before it."""

import logging
from collections.abc import Callable, Iterable

from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.kernel.refused import Refused
from senselab_core.runtime.audio_form import Form, OtherForm, Taken, audio_taken
from senselab_core.runtime.call import packaged
from senselab_core.runtime.planner import Plan

logger = logging.getLogger("senselab")

SPLIT = 'sl.signal.Channels(op="select", channels=("ch0",))'
"""The step that keeps one channel of a recording."""


class CannotConvert(ValueError, Refused):
    """`convert=True` cannot bring a recording to the form a task's backend takes."""


def _does(taken: Taken) -> str:
    """Return what `convert=True` does for a backend that takes `taken`."""
    steps = ["averages the channels"] if taken.channels == 1 else []
    steps += [f"resamples to {taken.rate:g} Hz"] if taken.rate is not None else []
    return " and ".join(steps)


def _cannot(taken: Taken, forms: Iterable[Form] = ()) -> str | None:
    """Return why `convert=True` cannot bring recordings of `forms` to what is `taken`, or None if it can."""
    if taken.channels not in (None, 1) and any(channels != taken.channels for channels, _ in forms):
        return (
            f"It needs one speaker in each of its {taken.channels} channels, which convert=True cannot make; "
            "sl.signal.MaskByLabel makes them from a recording and its turns"
        )
    if not taken.rate_known:
        return (
            f"convert=True cannot be used: the catalogue states no rate for the model of {taken.task}; "
            "use sl.signal.Channels and sl.signal.Resample before it"
        )
    return None


def _steps(graph: Graph, taken: Taken) -> Graph:
    """Return the one-node `graph` with the steps to `taken` between its input and its node."""
    registry = packaged().registry
    steps: list[tuple[str, str, dict[str, object]]] = []
    if taken.channels == 1:
        steps.append((f"{taken.name}_mono", "signal.channels", {"op": "mean"}))
    if taken.rate is not None:
        steps.append((f"{taken.name}_rate", "signal.resample", {"target_rate": int(taken.rate)}))
    [given] = [e for e in graph.edges if e.source == f"input.{taken.name}"]
    nodes: list[TaskNode] = []
    edges: list[Edge] = []
    source, kind = given.source, given.kind
    for name, task, params in steps:
        spec = registry.spec(task)
        nodes.append(TaskNode(id=name, task=task, task_version=spec.version, params=params))
        edges.append(Edge(source=source, target=f"{name}.{next(iter(spec.inputs))}", kind=kind))
        source, kind = f"{name}.{next(iter(spec.outputs))}", "plain"
    edges.append(Edge(source=source, target=given.target, kind=kind))
    edges += [e for e in graph.edges if e is not given]
    return Graph(inputs=graph.inputs, nodes=(*nodes, *graph.nodes), edges=tuple(edges), outputs=graph.outputs)


def plan_task(graph: Graph, plan: Callable[[Graph], Plan], *, convert: bool) -> Plan:
    """Return `plan(graph)` of a one-node graph; with `convert`, recordings in another form go through steps first.

    When every recording has the form the task's backend takes, nothing is added. When one has not, all recordings go
    through the same steps, and a line is logged that says so.

    Raises:
        OtherForm: a recording has another form and `convert` is False, or `convert` cannot give the form taken; its
            `forms` are then those it cannot be given from.
        CannotConvert: `convert` is True and the rate the model takes is not known.
    """
    try:
        found = plan(graph)
    except OtherForm as other:
        taken, cannot = other.taken, _cannot(other.taken, other.forms)
        if convert and cannot:
            left = {form: ids for form, ids in other.forms.items() if _cannot(taken, [form])}
            raise OtherForm(taken, left, other.total, other.found, cannot) from None
        if not convert:
            way = f"convert=True {_does(taken)}, for all recordings, so results without it are not reused"
            way += f". If each channel holds one speaker, split them: {SPLIT}" if taken.channels == 1 else ""
            raise other.going(way) from None
        converted = plan(_steps(graph, taken))
        logger.warning(
            "convert=True %s: %d of %d recordings needed it, and all %d go through it",
            _does(taken),
            sum(map(len, other.forms.values())),
            other.total,
            other.total,
        )
        return converted
    if convert:
        parts, logical = packaged(), found.logical
        for taken in audio_taken(logical.graph, found.placement.nodes, logical.models, parts.registry, parts.catalogue):
            if cannot := _cannot(taken):
                raise CannotConvert(f"{taken}. {cannot}")
    return found
