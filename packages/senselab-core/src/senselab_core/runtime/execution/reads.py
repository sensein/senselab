"""What a job reads of upstream results, as pydra resolved each input: `upstream_reads`, `dropped_reads`."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field

from senselab_core.kernel.declare import TaskSpec
from senselab_core.kernel.identity import IdentityPolicy
from senselab_core.kernel.time import ClockFrame
from senselab_core.runtime.execution.absence import absent_read, from_pydra
from senselab_core.runtime.execution.compiler import feeds
from senselab_core.runtime.execution.executor import (
    ElementRef,
    EntryAddress,
    FaultRecord,
    JobRef,
    Producer,
    Read,
    ResultRef,
    UpstreamRef,
)
from senselab_core.runtime.execution.fragments import absent_source, upstream_ref
from senselab_core.runtime.execution.lineage import DroppedRead
from senselab_core.runtime.execution.nodes import port_input
from senselab_core.runtime.planner import Plan
from senselab_core.vendor.pydra.engine.absent import WHOLE
from senselab_core.vendor.pydra.engine.absent import Absent as PydraAbsent
from senselab_core.vendor.pydra.engine.job import Job
from senselab_core.vendor.pydra.engine.runner import GraphRunner


@dataclass
class Given:
    """What a run's jobs gave: each result by its entry and job, and the output port that gave each absent port.

    `absences` is by the source its pydra `Absent` names (`absent_source`), which pydra carries through every merge,
    nested workflow and propagating job.
    """

    entries: dict[EntryAddress, dict[JobRef, ResultRef]] = field(default_factory=dict)
    absences: dict[str, Producer] = field(default_factory=dict)

    def add(self, ref: ResultRef) -> None:
        """Hold `ref`, unless it failed."""
        if ref.entry is None:
            return
        self.entries.setdefault(ref.entry, {})[ref.job] = ref
        for port in ref.absent:
            self.absences[absent_source(ref.job, port)] = upstream_ref(ref, port, None).producer


def upstream_reads(  # noqa: PLR0913 - the plan and node, the runner, the jobs and the results they read
    placed: Plan,
    node: str,
    graph: GraphRunner,
    jobs: Mapping[tuple[int, ...], Job],
    refs: Mapping[Job, ResultRef],
    given: Given,
    policy: IdentityPolicy,
) -> dict[tuple[int, ...], dict[str, list[Read]]]:
    """Return what each of `node`'s `jobs` reads of each upstream-fed port, as pydra resolved it.

    The results are those `refs` holds of the jobs `GraphRunner.upstream` names for the port's input, in its order,
    each read at the port and item of the reference it resolved to (a list's in order), on that job's own clock frame.
    An input pydra reads through a nested workflow (a pipeline's input or output, or a route's merged output), or whose
    absent members its mode dropped, reads the result `given` holds of each reference's entry, on the frames of
    every job that gave it merged (`read_given`). An accepted `Absent` is read as itself, its
    identity under `policy`, naming the output port that stored it when a job did (`absent_read`).
    """
    ports = sorted({f.port for f in feeds(placed, node) if f.source != "input"})
    found: dict[tuple[int, ...], dict[str, list[Read]]] = {}
    for element, job in jobs.items():
        upstream = graph.upstream(job) if ports else {}
        read: dict[str, list[Read]] = {}
        for port in ports:
            field = port_input(port)
            resolved = getattr(job.task, field)
            held = resolved if isinstance(resolved, list) else [resolved]
            named = upstream.get(field) or []
            paired = len(named) == len(held) and all(j in refs for j, _ in named)
            read[port] = [
                absent_read(r, policy, given.absences.get(r.source))
                if isinstance(r, PydraAbsent)
                else upstream_ref(refs[named[i][0]], r.port, _item(r))
                if paired
                else read_given(given.entries[r.entry], r.port, _item(r))
                for i, r in enumerate(held)
            ]
        found[element] = read
    return found


def dropped_reads(spec: TaskSpec, graph: GraphRunner, job: Job, given: Given) -> tuple[DroppedRead, ...]:
    """Return the absent members each port of `job`, of task `spec`, dropped from its list, by port and position.

    It can be called while `GraphRunner.upstream` names the job's readers.
    """
    found: list[DroppedRead] = []
    for port in sorted(p for p, mode in spec.absent.items() if mode == "drop"):
        field = port_input(port)
        dropped = [(index, cause) for name, index, cause in job._accepted_absent if name == field]
        if dropped:
            found += dropped_members(port, dropped, list(_absents(graph, job, field)), given.absences)
    return tuple(found)


def dropped_members(
    port: str, dropped: Sequence[tuple[int, str]], held: Sequence[PydraAbsent], absences: Mapping[str, Producer]
) -> Iterator[DroppedRead]:
    """Yield the member of `port` at each position and with each cause of `dropped`, as pydra names them.

    `held` is what the list held there before, whose sources `absences` gives the producers of. When it is not what
    was dropped, the members are `unnamed`.
    """
    known = [a.cause for a in held] == [cause for _, cause in dropped]
    for at, (index, cause) in enumerate(dropped):
        source = held[at].source if known else None
        absent = from_pydra(PydraAbsent(cause=cause, source=source))
        yield DroppedRead(
            port=port,
            position=None if index == WHOLE else index,
            cause_class=absent.cause_class,
            cause=absent.cause,
            producer=None if source is None else absences.get(source),
            unnamed=source is None,
        )


def _absents(graph: GraphRunner, job: Job, field: str) -> Iterator[PydraAbsent]:
    """Yield each `Absent` the lists `job`'s input `field` reads held before any was dropped, in order."""
    frame = graph._frame_of.get(job) or (graph._child[job].parent if job in graph._child else graph._root)
    node = frame.graph.node(job.name)
    for name, lazy, index in node._lazy_reads(job.state_key if node.is_partial else job.state_index):
        entry = node.node.entries.get(name)
        if (name if entry is None else entry[0]) != field:
            continue
        value = lazy._get_value(workflow=node.workflow, graph=node.graph, state_index=index)
        held = [value] if isinstance(value, PydraAbsent) else value if isinstance(value, list) else ()
        yield from (v for v in held if isinstance(v, PydraAbsent))


def failed_read(
    placed: Plan, node: str, graph: GraphRunner, job: Job, refs: Mapping[Job, ResultRef]
) -> FaultRecord | None:
    """Return the failure of an upstream job `job` of `node` reads, as pydra named them, or None when none failed.

    pydra hands out no reader of a job it knows failed; a twin settled failed after its readers were handed out is one.
    """
    if not any(f.source != "input" for f in feeds(placed, node)):
        return None
    named = (j for jobs in graph.upstream(job).values() for j, _ in jobs)
    return next((r.failure for j in named if (r := refs.get(j)) is not None and r.failure is not None), None)


def read_given(given: Mapping[JobRef, ResultRef], port: str, item: int | None) -> UpstreamRef:
    """Return the read of port `port`, or its item `item`, of one entry that the jobs `given` gave.

    pydra resolves a value through a nested workflow without naming the job that gave it, so the read is on the frames
    of every such job merged: a clock they bind differently is unbound, never one job's.
    """
    found = list(given.values())
    frames = [r.port(port).clocks if item is None else r.element(port, item).clocks for r in found]
    frame, dropped = ClockFrame.merged(frames)
    return upstream_ref(found[0], port, item, frame, tuple(sorted(dropped)))


def _item(resolved: object) -> int | None:
    """Return the item a resolved reference reads: an `ElementRef`'s index, else None for the whole port."""
    return resolved.index if isinstance(resolved, ElementRef) else None
