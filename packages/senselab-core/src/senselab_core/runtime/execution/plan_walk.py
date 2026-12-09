"""What a placed plan's jobs would do over the run's store, read by pydra's `GraphRunner.plan` (`store_counts`).

The plan's workflow (`compile_plan`) is driven over a `SenselabStore` whose `expected_hits` asks the run's
`PortableStore` of each job (`PortableStore.verdict`) in the context it would run in. A served job whose entry the
store names is settled with that entry's context and `scalar_`/`elements_` members, so its readers' keys are known and
asked in turn. Nothing is served, recorded, built or started, and no `port_` member is read.
"""

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from senselab_core.kernel.graph import PATH_SEPARATOR
from senselab_core.kernel.identity import InputIdentity
from senselab_core.runtime.call import RunConfig, packaged
from senselab_core.runtime.execution.batching import BucketGrid
from senselab_core.runtime.execution.compiler import compile_plan, graph_node
from senselab_core.runtime.execution.executor import EntryAddress, JobRef, ResultRef
from senselab_core.runtime.execution.fragments import awaiting, fragment_jobs, node_call, node_fragment
from senselab_core.runtime.execution.nodes import NODE_NAME, NodeOutputs, row_inputs
from senselab_core.runtime.execution.plan_reads import carried_tasks
from senselab_core.runtime.execution.providers import SenselabHost, SenselabWorker
from senselab_core.runtime.execution.runner import (
    SenselabStore,
    element_of,
    graph_result,
    job_element,
    stored_ref,
    summary_of,
    upstream_reads,
)
from senselab_core.runtime.planner import Plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.units import EnvStates, Unresolved
from senselab_core.vendor.pydra.engine.job import Job
from senselab_core.vendor.pydra.engine.plan import Plan as PydraPlan
from senselab_core.vendor.pydra.engine.portable.reuse import Candidate, Verdict
from senselab_core.vendor.pydra.engine.portable.store import PortableStore
from senselab_core.vendor.pydra.engine.runner import GraphRunner, Round
from senselab_core.vendor.pydra.engine.submitter import Submitter


@dataclass(frozen=True)
class StoreCounts:
    """What a resource class's jobs will do, as pydra's `GraphRunner.plan` reads them over the run's store.

    `servable` jobs the store would serve (`PortableStore.verdict`), `computed` the rest; `undetermined` jobs cannot
    be asked before a worker starts, for the reasons in `why`. `deferred` names the nodes some of whose jobs wait on a
    result no store entry gives, or on a split or loop not yet run. `gated` and `absent` are pydra's counts.
    """

    servable: int = 0
    computed: int = 0
    undetermined: int = 0
    why: tuple[str, ...] = ()
    deferred: tuple[str, ...] = ()
    gated: int = 0
    absent: int = 0


@dataclass(frozen=True)
class _Asked:
    """One job's answer: the store's verdict and candidate for its carried task, or why it cannot be asked."""

    verdict: Verdict | None = None
    candidate: Candidate | None = None
    task: Any = None
    why: str | None = None


class _Walk:
    """A placed plan's `GraphRunner` driven over a `SenselabStore` whose `expected_hits` asks the run's store."""

    def __init__(  # noqa: PLR0913 - the plan and its values, the store and run, the profile and the env reads
        self,
        placed: Plan,
        values: Mapping[InputIdentity, object],
        store: PortableStore,
        work: Path,
        run: RunConfig,
        profile: ExecutionProfile,
        envs: EnvStates,
    ) -> None:
        self.placed, self.values, self.store, self.work, self.run = placed, values, store, work, run
        self.profile, self.envs = profile, envs
        self.grid = BucketGrid.load_default()
        self.entries: dict[EntryAddress, ResultRef] = {}
        self.readers = set(awaiting(placed))
        self.asked: dict[tuple[str, tuple[int, ...]], _Asked] = {}
        self.refs: dict[Job, ResultRef] = {}
        self.first: dict[str, ResultRef] = {}
        self.graph: GraphRunner | None = None
        self.submitter: Submitter | None = None

    def served(self, jobs: Sequence[Job]) -> int:
        """Return how many of the graph runner's `jobs` the store would serve, asking each one not asked yet.

        A job reading an upstream node is asked when it is handed out (`settle`), where pydra names what it reads.
        """
        keyed = [(_node_of(j), job_element(j), j) for j in jobs]
        self._ask_each([(n, e, j) for n, e, j in keyed if n is not None and n not in self.readers])
        found = (self.asked.get((n, e)) for n, e, _ in keyed if n is not None)
        return sum(a is not None and a.verdict is Verdict.SERVE for a in found)

    def _ask_each(self, keyed: Sequence[tuple[str, tuple[int, ...], Job]]) -> None:
        """Ask the store of each job not asked yet, one batch per node."""
        pending: dict[str, dict[tuple[int, ...], Job]] = {}
        for node, element, job in keyed:
            if (node, element) not in self.asked:
                pending.setdefault(node, {}).setdefault(element, job)
        for node, held in pending.items():
            self._ask(node, held)

    def _ask(self, node: str, jobs: Mapping[tuple[int, ...], Job]) -> None:
        """Ask the store of each of `node`'s `jobs` in the context it would run in, or record why it cannot be."""
        assert self.graph is not None
        reads = upstream_reads(self.placed, node, self.graph, jobs, self.refs, self.entries)
        made, placement = fragment_jobs(
            node_fragment(self.placed, node, reads=reads, elements=list(jobs)), self.placed, self.values
        )
        env = self.envs.get(placement.backend, placement.device)
        refusal = next((getattr(type(j.task), "senselab_refusal", None) for j in jobs.values()), None)
        if isinstance(env, Unresolved) or refusal is not None:
            why = env.reason if isinstance(env, Unresolved) else str(refusal)
            self.asked.update({(node, e): _Asked(why=why) for e in jobs})
            return
        carried = carried_tasks(
            made,
            [j.task for j in jobs.values()],
            placement,
            env,
            profile=self.profile,
            run=self.run,
            grid=self.grid,
            roots=(Path(self.store.path), self.work),
        )
        asking = [Job(task, self.submitter, name=NODE_NAME) for task in carried]
        with ThreadPoolExecutor(max_workers=self.profile.pool.admit_threads) as pool:
            answers = list(pool.map(self.store.verdict, asking))
        for element, task, (verdict, candidate) in zip(jobs, carried, answers, strict=True):
            self.asked[(node, element)] = _Asked(verdict, candidate, task)

    def settle(self, rnd: Round) -> bool:
        """Settle a round's records jobs, its twins of settled jobs and its served jobs; return whether any was."""
        assert self.graph is not None
        moved = False
        for settled in rnd.settled:
            ref = self.first.get(settled.job.checksum)
            if ref is not None:
                self.refs[settled.job] = ref
                moved = True
        handed = [(_node_of(j), job_element(j), j) for j in rnd.dispatch]
        self._ask_each([(n, e, j) for n, e, j in handed if n is not None])
        for node, element, job in handed:
            if node is None:
                self.graph.complete(
                    job, graph_result(self.graph.store, job, row_inputs(self.placed, int(job.task.row)))
                )
                moved = True
            else:
                moved = self._chase(node, element, job) or moved
        return moved

    def _chase(self, node: str, element: tuple[int, ...], job: Job) -> bool:
        """Settle `job` with the entry the store serves it, read for its context and summary outputs alone."""
        assert self.graph is not None
        asked = self.asked.get((node, element))
        if asked is None or asked.verdict is not Verdict.SERVE or asked.candidate is None:
            return False
        entry = asked.candidate.entry
        try:
            read = self.store.read(entry, asked.task, outputs=summary_of(asked.task))
        except (OSError, ValueError, LookupError):
            return False
        at = JobRef(plan_hash=self.placed.hash, node=node, element=element)
        ref = stored_ref(at, job.checksum, read, entry.fingerprint, asked.candidate.admitted_by)
        if ref.failure is not None:
            return False
        self.refs[job] = ref
        self.first.setdefault(job.checksum, ref)
        if ref.entry is not None:
            self.entries.setdefault(ref.entry, ref)
        outputs = NodeOutputs.of(node_call(self.placed, node, packaged().registry).task).of_result(ref)
        self.graph.complete(job, graph_result(self.graph.store, job, outputs))
        return True

    def counts(self, planned: PydraPlan) -> dict[str, StoreCounts]:
        """Return each resource class's counts: every job asked, and the nodes `planned` holds jobs of not asked."""
        counts: dict[str, StoreCounts] = {}
        for (node, _), asked in self.asked.items():
            name = self.placed.placement.nodes[node].resource_class
            held = counts.get(name, StoreCounts())
            if asked.why is not None:
                why = held.why if asked.why in held.why else (*held.why, asked.why)
                counts[name] = replace(held, undetermined=held.undetermined + 1, why=why)
            else:
                served = asked.verdict is Verdict.SERVE
                counts[name] = replace(held, servable=held.servable + served, computed=held.computed + (not served))
        for entry in planned.nodes:
            enclosing = [name for name, _ in entry.element_path]
            found = graph_node([*enclosing, entry.path.rsplit(PATH_SEPARATOR, 1)[-1]])
            if found is None:
                continue
            outer = tuple(i for _, index in entry.element_path for i in element_of(index))
            known = (
                entry.elements
                if entry.state in ("pending", "absent") and found in self.placed.placement.nodes
                else None
            )
            for node in self._leaves(found):
                name = self.placed.placement.nodes[node].resource_class
                held = counts.get(name, StoreCounts())
                seen = sum(n == node and e[: len(outer)] == outer for n, e in self.asked)
                later = known is None or known - entry.gated - entry.absent > seen
                counts[name] = replace(
                    held,
                    deferred=(*held.deferred, node) if later and node not in held.deferred else held.deferred,
                    gated=held.gated + entry.gated,
                    absent=held.absent + entry.absent,
                )
        return counts

    def _leaves(self, node: str) -> list[str]:
        """Return `node` if it is a task node of the plan, else the task nodes of the pipeline it is."""
        if node in self.placed.placement.nodes:
            return [node]
        return [n for n in self.placed.placement.nodes if n.startswith(node + PATH_SEPARATOR)]


def store_counts(  # noqa: PLR0913 - the plan and its values, the store and run, the profile and the env reads
    placed: Plan,
    values: Mapping[InputIdentity, object],
    *,
    store: PortableStore,
    work: Path,
    run: RunConfig,
    profile: ExecutionProfile,
    envs: EnvStates | None = None,
) -> dict[str, StoreCounts]:
    """Return, per resource class, what `placed`'s jobs would do over `store` under `run`, as `GraphRunner.plan` reads.

    Each job is asked on up to `pool.admit_threads` threads; `work` is the work root its carry names. A job whose env
    is not built or readable, or whose context is not knowable before a worker starts (a slurm node), is undetermined
    and its readers deferred. The walk runs on a thread of its own, so the caller's event loop is left alone.

    Raises:
        StoreUnavailable: as `PortableStore.verdict`.
        ValueError: as `compile_plan` or `fragment_jobs`; `service_of` as well.
    """
    walk = _Walk(placed, values, store, work, run, profile, envs if envs is not None else EnvStates(profile))

    def walked() -> dict[str, StoreCounts]:
        held = SenselabStore(work / "plan", served=walk.served)
        providers = [SenselabWorker(), SenselabHost()]
        with (
            Submitter(worker="debug", store=held, providers=providers, telemetry=False) as on_graph,
            Submitter(worker="debug", store=store, providers=providers, telemetry=False) as on_store,
        ):
            walk.submitter = on_store
            walk.graph = graph = GraphRunner(
                compile_plan(placed), held, on_error="raise_at_end", lookup_before_dispatch=False, submitter=on_graph
            )
            try:
                while True:
                    planned = graph.plan()
                    if not walk.settle(graph.ready()):
                        return walk.counts(planned)
            finally:
                graph.close()

    with ThreadPoolExecutor(max_workers=1) as own:
        return own.submit(walked).result()


def _node_of(job: Job) -> str | None:
    """Return the graph node a graph runner's job is of (its class's `senselab_node`), None for a `records` job."""
    return getattr(type(job.task), "senselab_node", None)
