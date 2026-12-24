"""What a job reads of upstream results, as pydra resolved each input: `upstream_reads`."""

from collections.abc import Mapping, Sequence

from senselab_core.kernel.identity import IdentityPolicy
from senselab_core.kernel.time import ClockFrame
from senselab_core.runtime.execution.absence import absent_read
from senselab_core.runtime.execution.compiler import feeds
from senselab_core.runtime.execution.executor import ElementRef, EntryAddress, JobRef, Read, ResultRef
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
    absent members its mode dropped, reads the result `entries` holds of each reference's entry, on the frame of the
    one job that gave it in the reading job's record (`_read_frame`). An accepted `Absent` is read as itself, its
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
                else _unpaired(entries[r.entry], r.port, _item(r), element)
                for i, r in enumerate(held)
            ]
        found[element] = read
    return found


def _unpaired(given: Mapping[JobRef, ResultRef], port: str, item: int | None, element: tuple[int, ...]) -> Read:
    """Return the read of a result `given` by the jobs of one entry, framed by `_read_frame`."""
    found = list(given.values())
    return upstream_ref(found[0], port, item, _read_frame(found, port, item, element))


def _read_frame(found: Sequence[ResultRef], port: str, item: int | None, element: tuple[int, ...]) -> ClockFrame:
    """Return the frame a reader at `element` reads a value of one entry on: that of the job in its record that gave it.

    With no one such job, the givers' frames merged: a clock they bind differently is unbound, never the first's.
    """
    same = [r for r in found if r.job.element[:1] == element[:1]]
    givers = same if len(same) == 1 else found
    frames = (r.port(port).clocks if item is None else r.element(port, item).clocks for r in givers)
    return ClockFrame.merged(frames)[0]


def _item(resolved: object) -> int | None:
    """Return the item a resolved reference reads: an `ElementRef`'s index, else None for the whole port."""
    return resolved.index if isinstance(resolved, ElementRef) else None
