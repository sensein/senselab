"""An external driver of the vendored pydra's `GraphRunner` for the pydra probes: each handed-out job runs here."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

from senselab_core.vendor.pydra.engine.job import Job
from senselab_core.vendor.pydra.engine.runner import (
    AbsentNode,
    Failed,
    GraphRunner,
    LoopClosed,
    Outcome,
    Round,
    Settled,
    Unrunnable,
)
from senselab_core.vendor.pydra.engine.store import ResultStore
from senselab_core.vendor.pydra.engine.submitter import Submitter

READY_CALLS = 512
"""The most `ready` calls a probe graph takes: an invariant far above any probe's rounds, so a runner that never ends
fails its probe instead of hanging it."""

Index = int | tuple[Any, ...] | None
"""A job's element: its `state_key` on a partial node, else its `state_index`."""


def index_of(job: Job) -> Index:
    """Return `job`'s element: its `state_key` on a partial node, else its `state_index`."""
    return cast(Index, job.state_key if job.state_key is not None else job.state_index)


@dataclass
class Driven:
    """One driven run: the runner, each round it gave, each job run here with its outcome and what it read."""

    graph: GraphRunner
    rounds: list[Round] = field(default_factory=list)
    ran: list[tuple[Job, Outcome]] = field(default_factory=list)
    reads: dict[tuple[str, Index], dict[str, list[tuple[str, Index]]]] = field(default_factory=dict)

    @property
    def settled(self) -> list[Settled]:
        """Every job the runner settled itself."""
        return [s for r in self.rounds for s in r.settled]

    @property
    def unrunnable(self) -> list[Unrunnable]:
        """Every element the runner marked unrunnable."""
        return [u for r in self.rounds for u in r.unrunnable]

    @property
    def loops(self) -> list[LoopClosed]:
        """Every loop that ended."""
        return [c for r in self.rounds for c in r.loops]

    @property
    def absent_nodes(self) -> list[AbsentNode]:
        """Every node found absent as a whole."""
        return [a for r in self.rounds for a in r.absent_nodes]

    @property
    def reported(self) -> list[Job]:
        """The jobs this driver reported failed."""
        return [j for j, o in self.ran if isinstance(o, Failed) or getattr(o, "errored", False)]

    def outputs(self, name: str) -> dict[Index, Any]:
        """Return each run job of node `name` by element: its outputs."""
        return {index_of(j): o.outputs for j, o in self.ran if j.name == name and not isinstance(o, Failed)}


def _inline(submitter: Submitter, job: Job) -> Outcome:
    try:
        return submitter.worker.run(job, rerun=job.rerun)
    except Exception as exc:  # noqa: BLE001 - a raise is the job's failure, as an executor reports it
        return Failed(exc)


def drive(
    task: Any,  # noqa: ANN401 - a pydra workflow task
    store: ResultStore,
    *,
    lookup: bool = False,
    stop_after: int | None = None,
    run: Callable[[Submitter, Job], Outcome] = _inline,
) -> Driven:
    """Drive `task`'s `GraphRunner` over `store` on this thread until it is done; `run` gives each job's outcome.

    `lookup` is the runner's `lookup_before_dispatch`. With `stop_after`, the run is abandoned once that many jobs
    have run, as a killed coordinator leaves it.

    Raises:
        RuntimeError: nothing can progress, or the run is not done within `READY_CALLS` rounds.
    """
    with Submitter(worker="debug", store=store, telemetry=False) as submitter:
        graph = GraphRunner(task, store, on_error="raise_at_end", lookup_before_dispatch=lookup, submitter=submitter)
        driven = Driven(graph)
        try:
            for _ in range(READY_CALLS):
                if graph.done:
                    return driven
                rnd = graph.ready()
                driven.rounds.append(rnd)
                for job in rnd.dispatch:
                    if stop_after is not None and len(driven.ran) >= stop_after:
                        return driven
                    upstream = graph.upstream(job)
                    driven.reads[(job.name, index_of(job))] = {
                        port: [(j.name, i) for j, i in found] for port, found in upstream.items()
                    }
                    outcome = run(submitter, job)
                    driven.ran.append((job, outcome))
                    graph.complete(job, outcome)
                progressed = rnd.dispatch or rnd.settled or rnd.unrunnable or rnd.absent_nodes or rnd.loops
                if not progressed and not graph.done and rnd.retry_after is None:
                    raise RuntimeError(graph.stuck() or "nothing can progress")
            raise RuntimeError(f"the run is not done after {READY_CALLS} rounds")
        finally:
            graph.close()
