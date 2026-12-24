"""What a job reads of upstream results, as pydra resolved each input: `upstream_reads`."""

from collections.abc import Mapping

from senselab_core.kernel.identity import IdentityPolicy
from senselab_core.kernel.time import ClockFrame
from senselab_core.runtime.execution.absence import absent_read
from senselab_core.runtime.execution.compiler import feeds
from senselab_core.runtime.execution.executor import (
    ElementRef,
    EntryAddress,
    FaultRecord,
    JobRef,
    Read,
    ResultRef,
    UpstreamRef,
)
from senselab_core.runtime.execution.fragments import upstream_ref
from senselab_core.runtime.execution.nodes import port_input
from senselab_core.runtime.planner import Plan
from senselab_core.vendor.pydra.engine.absent import Absent as PydraAbsent
from senselab_core.vendor.pydra.engine.job import Job
from senselab_core.vendor.pydra.engine.runner import GraphRunner


def upstream_reads(  # noqa: PLR0913 - the plan and node, the runner, the jobs and the results they read
    placed: Plan,
    node: str,
    graph: GraphRunner,
    jobs: Mapping[tuple[int, ...], Job],
    refs: Mapping[Job, ResultRef],
    entries: Mapping[EntryAddress, Mapping[JobRef, ResultRef]],
    policy: IdentityPolicy,
) -> dict[tuple[int, ...], dict[str, list[Read]]]:
    """Return what each of `node`'s `jobs` reads of each upstream-fed port, as pydra resolved it.

    The results are those `refs` holds of the jobs `GraphRunner.upstream` names for the port's input, in its order,
    each read at the port and item of the reference it resolved to (a list's in order), on that job's own clock frame.
    An input pydra reads through a nested workflow (a pipeline's input or output, or a route's merged output), or whose
    absent members its mode dropped, reads the result `entries` holds of each reference's entry, on the frames of
    every job that gave it merged (`read_given`). An accepted `Absent` is read as itself, its
    identity under `policy`, naming the output identity of the job that gave it when one did (`absent_read`).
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
                absent_read(r, policy, refs[named[i][0]].output_identity if paired else None)
                if isinstance(r, PydraAbsent)
                else upstream_ref(refs[named[i][0]], r.port, _item(r))
                if paired
                else read_given(entries[r.entry], r.port, _item(r))
                for i, r in enumerate(held)
            ]
        found[element] = read
    return found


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
