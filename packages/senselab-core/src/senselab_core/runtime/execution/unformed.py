"""Why pydra never formed a job that a record needs: `why_unformed`."""

from collections.abc import Collection, Mapping

from senselab_core.runtime.execution.compiler import feeds, record_elements
from senselab_core.runtime.execution.executor import FaultRecord, ResultRef
from senselab_core.runtime.planner import Plan

EMPTY_LIST = FaultRecord.gap_of(
    "EmptyList",
    "a list it joins is empty here, and joining what a second step gave for each item of an empty list is not run yet",
)
NOT_FORMED = FaultRecord.gap_of(
    "NotFormed", "the run ended without this job, though nothing it reads failed; this is a fault of senselab"
)


def why_unformed(
    placed: Plan,
    node: str,
    element: tuple[int, ...],
    results: Mapping[str, Mapping[tuple[int, ...], ResultRef]],
    blocked: Mapping[str, Collection[tuple[int, ...]]],
) -> tuple[str, ...] | FaultRecord:
    """Return the upstream nodes that failed or were blocked for a record of the job, else why it did not run.

    `results` and `blocked` hold what each node gave, by element, of the jobs before this one.
    """
    jobs = record_elements(placed)
    rows = set(jobs[node, element])

    def of_rows(source: str, held: Collection[tuple[int, ...]]) -> bool:
        return any(rows.intersection(jobs.get((source, e), e[:1])) for e in held)

    read = {f.source: f.edge.kind for f in feeds(placed, node) if f.source in placed.placement.nodes}
    failed = {n: [e for e, r in results.get(n, {}).items() if r.failure is not None] for n in read}
    if stopped := sorted(n for n in read if of_rows(n, [*failed[n], *blocked.get(n, ())])):
        return tuple(stopped)
    empty = any(kind == "gather" and not of_rows(n, results.get(n, {})) for n, kind in read.items())
    return EMPTY_LIST if empty else NOT_FORMED
