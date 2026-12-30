"""What a job reads of upstream results, as pydra resolved each input: `upstream_reads`, `dropped_reads`, `given_by`."""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field

from senselab_core.kernel.declare import TaskSpec
from senselab_core.kernel.graph import INPUT
from senselab_core.kernel.identity import IdentityPolicy
from senselab_core.kernel.time import ClockFrame
from senselab_core.runtime.execution.absence import absent_read, from_pydra
from senselab_core.runtime.execution.absent_origins import Origin, absents_read
from senselab_core.runtime.execution.compiler import feeds, passes
from senselab_core.runtime.execution.executor import (
    ElementRef,
    EntryAddress,
    FaultRecord,
    GivenRead,
    InputRef,
    JobRef,
    Producer,
    Read,
    ResultRef,
    UpstreamRef,
)
from senselab_core.runtime.execution.fragments import MergedFrames, absent_source, formed_ports, upstream_ref
from senselab_core.runtime.execution.lineage import DroppedRead
from senselab_core.runtime.execution.nodes import RECORDS, InputRefs, joined_ports, port_input
from senselab_core.runtime.execution.stored_inputs import read_by, record_of
from senselab_core.runtime.planner import Plan
from senselab_core.vendor.pydra.engine.absent import WHOLE
from senselab_core.vendor.pydra.engine.absent import Absent as PydraAbsent
from senselab_core.vendor.pydra.engine.job import Job
from senselab_core.vendor.pydra.engine.runner import GraphRunner


@dataclass
class Given:
    """What a run's jobs gave, each result by its entry and job, and the keys of the graph's `inputs`."""

    inputs: InputRefs = field(default_factory=dict)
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
    every job that gave it merged (`read_given`). A graph input in a list is read as itself (`GivenRead`), or where an
    earlier run stored it. An accepted `Absent` is read as itself, its
    identity under `policy`, naming the output port that stored it when a job did (`absent_read`).
    """
    ports = sorted(formed_ports(placed, node))
    joined = joined_ports(placed.graph, node)
    found: dict[tuple[int, ...], dict[str, list[Read]]] = {}
    for element, job in jobs.items():
        named = _named(graph, job, joined) if ports else {}
        read: dict[str, list[Read]] = {}
        for port in ports:
            field = port_input(port)
            resolved = getattr(job.task, field)
            held = list(resolved) if isinstance(resolved, list) else [resolved]
            members = [m for m in named.get(field, ()) if m[0] is None or m[0].name != RECORDS]
            made = [i for i, r in enumerate(held) if not isinstance(r, InputRef)]
            givers: list[ResultRef | None] = [None] * len(held)
            if len(members) == len(made):
                for i, (other, own) in zip(made, members, strict=True):
                    held[i] = held[i] if own is None else own
                    givers[i] = None if other is None else refs.get(other)
            fed = _given_reads(placed, node, element, port, given.inputs)
            absent = iter(_absents(graph, job, field, refs, [r.cause for r in held if isinstance(r, PydraAbsent)]))
            read[port] = [
                absent_read(*next(absent), policy)
                if isinstance(r, PydraAbsent)
                else fed.pop([key for key, _ in fed].index(r))[1]
                if isinstance(r, InputRef)
                else read_given(given.entries[r.entry], r.port, _item(r))
                if giver is None
                else upstream_ref(giver, r.port, _item(r))
                for r, giver in zip(held, givers, strict=True)
            ]
        found[element] = read
    return found


def _given_reads(
    placed: Plan, node: str, element: tuple[int, ...], port: str, inputs: InputRefs
) -> list[tuple[object, Read]]:
    """Return the key and the read of each graph input fed to `port` by `node`'s job at `element`, in position order."""
    found: list[tuple[object, Read]] = []
    for source, name in formed_ports(placed, node)[port]:
        if source == INPUT:
            held = placed.manifest.rows[record_of(placed, node, element)].inputs
            stored = read_by(placed, node, element, name)
            read = GivenRead(port_identity=held[name]) if stored is None else stored.ref
            found.append((inputs[held[name]], read))
    return found


def _named(graph: GraphRunner, job: Job, joined: Collection[str]) -> dict[str, list[tuple[Job | None, object]]]:
    """Return, by input field, the jobs whose results `job` reads, as `GraphRunner.upstream` names them.

    With each is the reference read of it when another job gives that on (`_passed_on`), else None.

    A port of `joined` (`joined_ports`) reads one merge per record, which stands for the jobs its list is of; for a
    record's `Absent`, one member that no result is given for, it stands for None.
    """
    found: dict[str, list[tuple[Job | None, object]]] = {}
    fields = {port_input(port) for port in joined}
    for name, reads in graph.upstream(job).items():
        jobs = [other for other, _ in reads]
        if name in fields:
            found[name] = [(other, None) for merge in jobs for other in _merged(graph, merge)]
        else:
            found[name] = [_passed_on(graph, other) if passes(other.name) else (other, None) for other in jobs]
    return found


def _passed_on(graph: GraphRunner, job: Job) -> tuple[Job | None, object]:
    """Return the job whose value `job` gives on (`compiler.passes`), None when no job gave it, and that value.

    pydra serves equal values from one job, so what a reader of `job` is given may be another job's equal value.
    """
    return next((other for other, _ in graph.upstream(job).get("value_0", ())), None), job.task.value_0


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
    read = (refs.get(j) for jobs in named.values() for j, _ in jobs if j is not None)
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
