"""What a job reads of upstream results, as pydra resolved each input: `upstream_reads`, `dropped_reads`, `given_by`."""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field

from senselab_core.kernel.declare import TaskSpec
from senselab_core.kernel.identity import IdentityPolicy
from senselab_core.kernel.time import ClockFrame
from senselab_core.runtime.execution.absence import absent_read, from_pydra
from senselab_core.runtime.execution.absent_origins import Origin, absents_read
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
from senselab_core.runtime.execution.fragments import MergedFrames, absent_source, upstream_ref
from senselab_core.runtime.execution.lineage import DroppedRead
from senselab_core.runtime.execution.nodes import joined_ports, port_input
from senselab_core.runtime.planner import Plan
from senselab_core.vendor.pydra.engine.absent import WHOLE
from senselab_core.vendor.pydra.engine.absent import Absent as PydraAbsent
from senselab_core.vendor.pydra.engine.job import Job
from senselab_core.vendor.pydra.engine.runner import GraphRunner


@dataclass
class Given:
    """What a run's jobs gave: each result by its entry and job."""

    entries: dict[EntryAddress, dict[JobRef, ResultRef]] = field(default_factory=dict)

    def add(self, ref: ResultRef) -> None:
        """Hold `ref`, unless it failed."""
        if ref.entry is None:
            return
        self.entries.setdefault(ref.entry, {})[ref.job] = ref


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
    joined = joined_ports(placed.graph, node)
    found: dict[tuple[int, ...], dict[str, list[Read]]] = {}
    for element, job in jobs.items():
        named = _named(graph, job, joined) if ports else {}
        read: dict[str, list[Read]] = {}
        for port in ports:
            field = port_input(port)
            resolved = getattr(job.task, field)
            held = resolved if isinstance(resolved, list) else [resolved]
            givers = [None if other is None else refs.get(other) for other in named.get(field, ())]
            if len(givers) != len(held):
                givers = [None] * len(held)
            absent = iter(_absents(graph, job, field, refs, [r.cause for r in held if isinstance(r, PydraAbsent)]))
            read[port] = [
                absent_read(*next(absent), policy)
                if isinstance(r, PydraAbsent)
                else read_given(given.entries[r.entry], r.port, _item(r))
                if giver is None
                else upstream_ref(giver, r.port, _item(r))
                for r, giver in zip(held, givers, strict=True)
            ]
        found[element] = read
    return found


def _named(graph: GraphRunner, job: Job, joined: Collection[str]) -> dict[str, list[Job | None]]:
    """Return, by input field, the jobs whose results `job` reads, as `GraphRunner.upstream` names them.

    A port of `joined` (`joined_ports`) reads one merge per record, which stands for the jobs its list is of; for a
    record's `Absent`, one member that no result is given for, it stands for None.
    """
    found: dict[str, list[Job | None]] = {}
    fields = {port_input(port) for port in joined}
    for name, reads in graph.upstream(job).items():
        jobs: list[Job | None] = [other for other, _ in reads]
        if name in fields:
            jobs = [other for merge in jobs if merge is not None for other in _merged(graph, merge)]
        found[name] = jobs
    return found


def _merged(graph: GraphRunner, merge: Job) -> list[Job | None]:
    if isinstance(merge.result().get_output_field("out"), PydraAbsent):
        return [None]
    return [job for job, _ in graph.upstream(merge).get("value_0", ())]


def dropped_reads(
    spec: TaskSpec, graph: GraphRunner, job: Job, refs: Mapping[Job, ResultRef]
) -> tuple[DroppedRead, ...]:
    """Return the absent members each port of `job`, of task `spec`, dropped from its list, by port and position.

    It can be called while `GraphRunner.upstream` names the job's readers, whose results `refs` holds.
    """
    found: list[DroppedRead] = []
    for port in sorted(p for p, mode in spec.absent.items() if mode == "drop"):
        field = port_input(port)
        dropped = [(index, cause) for name, index, cause in job._accepted_absent if name == field]
        held = _absents(graph, job, field, refs, [cause for _, cause in dropped]) if dropped else []
        for (index, _), (value, producer) in zip(dropped, held, strict=True):
            absent = from_pydra(value)
            found.append(
                DroppedRead(
                    port=port,
                    position=None if index == WHOLE else index,
                    cause_class=absent.cause_class,
                    cause=absent.cause,
                    producer=producer,
                    unnamed=value.source is None,
                )
            )
    return tuple(found)


def given_by(origin: Origin, refs: Mapping[Job, ResultRef]) -> tuple[PydraAbsent, Producer | None]:
    """Return the `Absent` of `origin`, its source the job that gave it, and the output port that stored it, if any."""
    if origin.job is None:
        return origin.absent, None
    ref = refs[origin.job]
    named = PydraAbsent(cause=origin.absent.cause, source=absent_source(ref.job, origin.port))
    return named, upstream_ref(ref, origin.port, None).producer


def _absents(
    graph: GraphRunner, job: Job, field: str, refs: Mapping[Job, ResultRef], causes: Sequence[str]
) -> list[tuple[PydraAbsent, Producer | None]]:
    """Return each `Absent` that `job` read on input `field`, of `causes` in order, as `given_by`.

    When what is found upstream is not that, each is of no source.
    """
    found = [given_by(origin, refs) for origin in absents_read(graph, job, field)] if causes else []
    known = [value.cause for value, _ in found] == list(causes)
    return found if known else [(PydraAbsent(cause=cause, source=None), None) for cause in causes]


def failed_read(
    placed: Plan, node: str, graph: GraphRunner, job: Job, refs: Mapping[Job, ResultRef]
) -> FaultRecord | None:
    """Return the failure of an upstream job `job` of `node` reads, as pydra named them, or None when none failed.

    pydra hands out no reader of a job it knows failed; a twin settled failed after its readers were handed out is one.
    """
    if not any(f.source != "input" for f in feeds(placed, node)):
        return None
    named = _named(graph, job, joined_ports(placed.graph, node))
    read = (refs.get(j) for jobs in named.values() for j in jobs if j is not None)
    return next((r.failure for r in read if r is not None and r.failure is not None), None)


def read_given(given: Mapping[JobRef, ResultRef], port: str, item: int | None) -> UpstreamRef:
    """Return the read of port `port`, or its item `item`, of one entry that the jobs `given` gave.

    pydra resolves a value through a nested workflow without naming the job that gave it, so the read is on the frames
    of every such job merged: a clock they bind differently is unbound, never one job's.
    """
    found = list(given.values())
    frames = [r.port(port).clocks if item is None else r.element(port, item).clocks for r in found]
    frame, dropped = ClockFrame.merged(frames)
    members = zip(*(r.element_frames.get(port, ()) for r in found), strict=True) if item is None else ()
    merged = [ClockFrame.merged(one) for one in members]
    unbound = dropped.union(*(d for _, d in merged))
    return upstream_ref(found[0], port, item, MergedFrames(frame, tuple(f for f, _ in merged), tuple(sorted(unbound))))


def _item(resolved: object) -> int | None:
    """Return the item a resolved reference reads: an `ElementRef`'s index, else None for the whole port."""
    return resolved.index if isinstance(resolved, ElementRef) else None
