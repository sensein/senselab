"""Which job gave each `Absent` a job of a graph runner reads: `absents_read`, `propagated`, along the job's own edges.

An `Absent` that jobs of equal inputs share carries the source of the first of them, so its producer is found by
following the reads of the one job, through the nodes, merges, pipelines and loops between, as pydra resolves them.
"""

import itertools
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from senselab_core.runtime.execution.compiler import is_merge
from senselab_core.runtime.execution.nodes import output_port
from senselab_core.vendor.pydra.engine.absent import Absent as PydraAbsent
from senselab_core.vendor.pydra.engine.job import Job
from senselab_core.vendor.pydra.engine.lazy import LazyField, LazyInField
from senselab_core.vendor.pydra.engine.partial import ALL, GroupRead
from senselab_core.vendor.pydra.engine.runner import GraphRunner, NodeExecution
from senselab_core.vendor.pydra.utils.general import get_fields

Frame = Any
"""A graph runner's expansion of one workflow job (`_Frame`)."""


@dataclass(frozen=True)
class Origin:
    """An `Absent` and the job whose output `port` it is; `job` None when no job gave it, as its source then says."""

    absent: PydraAbsent
    job: Job | None = None
    port: str = ""


def absents_read(graph: GraphRunner, job: Job, field: str) -> Iterator[Origin]:
    """Yield each `Absent` that input `field` of `job` read, before any was dropped, in the order it was read.

    It can be called while `GraphRunner.upstream` names the job's readers.

    Raises:
        LookupError: the runner has released a job on the way, which it does with a loop's older rounds.
    """
    return _read(_frame(graph, job), graph, job, field)


def propagated(graph: GraphRunner, job: Job) -> Origin:
    """Return where the `Absent` that `job`, or the workflow job it is in, completed with without running is from.

    Raises:
        LookupError: as `absents_read`, or `job` did not complete so.
    """
    return _propagated(_frame(graph, job), graph, job)


def _frame(graph: GraphRunner, job: Job) -> Frame:
    return graph._frame_of.get(job) or (graph._child[job].parent if job in graph._child else graph._root)


def _node(frame: Frame, job: Job) -> tuple[NodeExecution, Any]:
    """Return the node of `job` in `frame`, and the job's index in it."""
    node = frame.graph.node(job.name)
    return node, job.state_key if node.is_partial else job.state_index


def _lazy(frame: Frame, job: Job, field: str) -> list[tuple[LazyField, Any]]:
    """Return each lazy field input or gate `field` of `job` is read by, in order, and the index it is read at."""
    node, index = _node(frame, job)
    entries = node.node.entries
    return [(lazy, at) for n, lazy, at in node._lazy_reads(index) if (entries[n][0] if n in entries else n) == field]


def _read(frame: Frame, graph: GraphRunner, job: Job, field: str) -> Iterator[Origin]:
    """Yield each `Absent` of input or gate `field` of `job`, of `frame`.

    pydra builds a pipeline or a loop's round with its inputs' values, so those are followed by the names of the inputs
    (`compiler._passed`; a loop gives its own to each round by name).
    """
    lazies = _lazy(frame, job, field)
    outer = None if frame.job is None else type(frame.job.task)
    passed = getattr(outer, "senselab_passed", {}).get((job.name, field))
    if passed is None and frame.loop is not None and not lazies and hasattr(frame.job.task, field):
        passed = (field,)
    lazy = iter(lazies)
    for name in passed or ():
        if name is not None:
            yield from _read(frame.parent, graph, frame.job, name)
        else:
            yield from _value(frame, graph, *next(lazy))
    for read, at in lazy:
        yield from _value(frame, graph, read, at)


def _value(frame: Frame, graph: GraphRunner, lazy: LazyField, at: object) -> Iterator[Origin]:
    """Yield each `Absent` that `lazy` holds in `frame`, read at `at`."""
    if isinstance(lazy, LazyInField):
        yield from _read(frame.parent, graph, frame.job, lazy._field)
        return
    node = frame.graph.node(lazy._node.name)
    reads = [node._read_indices(at)]
    if reads == [ALL] and node._partial.spec.group_paths:
        reads = [GroupRead(group) for group in sorted(node._partial.groups)]
    for read in reads:
        record = node._partial._absent_record(read.key) if isinstance(read, GroupRead) else None
        if record is not None:
            yield from _block(frame, graph, node, record)
            continue
        for index in node._read_elements(read):
            yield from _output(frame, graph, node.job(index), lazy._field)


def _block(frame: Frame, graph: GraphRunner, node: NodeExecution, record: object) -> Iterator[Origin]:
    """Yield the `Absent` list that left a group of partial `node` without elements, by pydra's `record` of it."""
    partial = node._partial
    for block, held in partial.absent_blocks.items():
        if held is record:
            at = dict(zip(partial.spec.sources, block, strict=False))
            found = (o for lazy in partial.spec.inner.values() for o in _value(frame, graph, lazy, at[lazy._node.name]))
            yield from itertools.islice(found, 1)
            return
    for source in partial.sources():
        if source.is_partial and any(held is record for _, _, held in source._partial.absent):
            yield from _block(frame, graph, source, record)
            return


def _output(frame: Frame, graph: GraphRunner, job: Job, field: str) -> Iterator[Origin]:
    """Yield each `Absent` that output `field` of `job`, of `frame`, is or holds."""
    value = job.result().get_output_field(field)
    if not isinstance(value, PydraAbsent) and not (
        isinstance(value, list) and any(isinstance(v, PydraAbsent) for v in value)
    ):
        return
    if job._propagated_absent is not None:
        yield _propagated(frame, graph, job)
    elif job in graph._child:
        inner = graph._child[job]
        outputs = inner.workflow.outputs if inner.loop is None else inner.loop.last.node.lzout
        name = inner.loop.spec.until if inner.loop is not None and field == "converged" else field
        yield from _value(inner, graph, getattr(outputs, name), None)
    elif is_merge(job.task):
        yield from _merged(frame, graph, job, value)
    else:
        yield Origin(value, job, output_port(field))


def _merged(frame: Frame, graph: GraphRunner, job: Job, value: object) -> Iterator[Origin]:
    """Yield each `Absent` a `select` gives: of the gate that decides, or of its case; its own when no case is taken."""
    for k in range(sum(f.name.startswith("when_") for f in get_fields(job.task))):
        gate = getattr(job.task, f"when_{k}")
        if gate is not False:
            yield from _read(frame, graph, job, f"when_{k}" if isinstance(gate, PydraAbsent) else f"value_{k}")
            return
    yield Origin(value)


def _propagated(frame: Frame, graph: GraphRunner, job: Job) -> Origin:
    """Return the first `Absent` pydra completes `job` with: of its gates in order, else of its propagating inputs."""
    if job._gated:
        return Origin(job._propagated_absent)
    node, _ = _node(frame, job)
    gates = sorted(node.node.gates, key=lambda name: name == "_when")
    for name in gates:
        for origin in _read(frame, graph, job, name):
            return origin
    for field in get_fields(job.task):
        if field.absent in ("accept", "fill") or (field.absent == "drop" and not _whole(frame, job, field.name)):
            continue
        for origin in _read(frame, graph, job, field.name):
            return origin
        if isinstance(given := getattr(node.node._task, field.name), PydraAbsent):
            return Origin(given)
    raise LookupError(f"job {job.name!r} read no Absent it propagates")


def _whole(frame: Frame, job: Job, field: str) -> bool:
    """Whether `job` read one `Absent` on `field`, which propagates though it drops the absent members of a list."""
    node, _ = _node(frame, job)
    listed = isinstance(getattr(node.node._task, field), list)
    combined = any(node._reads_combined(lazy, at) for lazy, at in _lazy(frame, job, field))
    return not listed and not combined and isinstance(getattr(job.task, field), PydraAbsent)
