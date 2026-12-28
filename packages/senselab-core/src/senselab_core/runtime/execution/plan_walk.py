"""What a placed plan's jobs would do over the run's store, read by pydra's `GraphRunner.plan` (`store_counts`).

The plan's workflow (`compile_plan`) is driven over a `SenselabStore` whose `expected_hits` asks the run's
`PortableStore` of each job (`PortableStore.verdict`) in the context it would run in. A served job whose entry the
store names is settled with that entry's context and `scalar_`/`elements_` members, so its readers' keys are known and
asked in turn. Nothing is served, recorded, built or started, and no `port_` member is read.
"""

import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from senselab_core.kernel.graph import INPUT, PATH_SEPARATOR, LoopNode, node_splits, order, split
from senselab_core.kernel.identity import InputIdentity
from senselab_core.kernel.rounds import round_of
from senselab_core.runtime.call import RunConfig, packaged
from senselab_core.runtime.execution.absence import ABSENT_SETTLED, refuse_absent_nodes
from senselab_core.runtime.execution.batching import BucketGrid
from senselab_core.runtime.execution.compiler import compile_plan, graph_node, hoisted_paths, job_node, own_outputs
from senselab_core.runtime.execution.executor import JobRef, ResultRef
from senselab_core.runtime.execution.fragments import fragment_jobs, node_call, node_fragment, waits
from senselab_core.runtime.execution.nodes import NODE_NAME, NodeOutputs, input_refs
from senselab_core.runtime.execution.outcomes import stored_ref, summary_of
from senselab_core.runtime.execution.plan_reads import carried_tasks
from senselab_core.runtime.execution.portable import open_store, ruled_out
from senselab_core.runtime.execution.providers import SenselabHost, SenselabWorker
from senselab_core.runtime.execution.reads import Given, upstream_reads
from senselab_core.runtime.execution.runner import (
    SenselabStore,
    closed_loop,
    graph_result,
    job_element,
    settled_leaves,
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

Outcome = Literal["servable", "computed", "absent", "undetermined"]
"""What a counted job will do: be served by the store, be computed, complete absent unsent, or not be told before a
worker starts."""


@dataclass(frozen=True)
class StoreCounts:
    """What a resource class's jobs will do, as pydra's `GraphRunner.plan` reads them over the run's store.

    `jobs` holds each counted job's node, element and outcome: `servable` when the store would serve it
    (`PortableStore.verdict`) or it shares its key with a job counted before it, `absent` when pydra completes it
    absent, `computed` otherwise, `undetermined` when it cannot be asked before a worker starts or its entry cannot be
    read, for the reasons in `why`. `deferred` names the nodes some of whose jobs are not counted: they wait on a
    result no store entry gives; a loop body's node is deferred while a loop element may run another round. `gated`
    is pydra's count. `ruled_out` is how many counted jobs a stored result would serve but for the identity rules.
    """

    jobs: tuple[tuple[str, tuple[int, ...], Outcome], ...] = ()
    why: tuple[str, ...] = ()
    deferred: tuple[str, ...] = ()
    gated: int = 0
    ruled_out: int = 0

    @property
    def absent(self) -> int:
        """How many counted jobs pydra completes absent."""
        return sum(o == "absent" for _, _, o in self.jobs)

    @property
    def servable(self) -> int:
        """How many counted jobs the store would serve."""
        return sum(o == "servable" for _, _, o in self.jobs)

    @property
    def computed(self) -> int:
        """How many counted jobs would be computed."""
        return sum(o == "computed" for _, _, o in self.jobs)

    @property
    def undetermined(self) -> int:
        """How many counted jobs cannot be told."""
        return sum(o == "undetermined" for _, _, o in self.jobs)


@dataclass(frozen=True)
class _Asked:
    """One job's answer: the store's verdict and candidate for its carried task, or why it cannot be asked or read.

    A `twin` shares its key with a job asked before it, whose result the run reuses; an `absent` job pydra completed
    absent, never asked. `ruled_out` is whether the identity rules alone keep a stored result from it.
    """

    verdict: Verdict | None = None
    candidate: Candidate | None = None
    task: Any = None
    why: str | None = None
    twin: bool = False
    ruled_out: bool = False
    absent: bool = False

    @property
    def outcome(self) -> Outcome:
        """What the job will do."""
        if self.why is not None:
            return "undetermined"
        if self.absent:
            return "absent"
        return "servable" if self.twin or self.verdict is Verdict.SERVE else "computed"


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
        self.graph_inputs = input_refs(placed, values)
        self.grid = BucketGrid.load_default()
        self.given = Given()
        self.readers: dict[str, bool] = {}
        self.hoisted = hoisted_paths(placed)
        self.asked: dict[tuple[str, tuple[int, ...]], _Asked] = {}
        self.keys: dict[str, tuple[str, tuple[int, ...]]] = {}
        self.settled: set[tuple[str, tuple[int, ...]]] = set()
        self.closed: dict[str, set[tuple[int, ...]]] = {}
        self.refs: dict[Job, ResultRef] = {}
        self.first: dict[str, ResultRef] = {}
        self.graph: GraphRunner | None = None
        self.submitter: Submitter | None = None

    def served(self, jobs: Sequence[Job]) -> int:
        """Return how many of the graph runner's `jobs` the store would serve, asking each one not asked yet.

        A job sharing its key with a job asked before it is its twin. A job reading an upstream node is asked when it
        is handed out (`settle`), where pydra names what it reads.
        """
        keyed = [(n, job_element(j), j) for j in jobs if (n := job_node(j)) is not None]
        self._twins(keyed)
        self._ask_each([(n, e, j) for n, e, j in keyed if not self._reads(n)])
        found = (self.asked.get((n, e)) for n, e, _ in keyed)
        return sum(a is not None and a.outcome == "servable" for a in found)

    def _reads(self, node: str) -> bool:
        """Whether `node` (a loop round's too) reads an upstream node or is gated (`waits`), asked once per node."""
        if node not in self.readers:
            self.readers[node] = waits(self.placed, node)
        return self.readers[node]

    def _twins(self, keyed: Sequence[tuple[str, tuple[int, ...], Job]]) -> None:
        """Count as a twin each job not asked whose key a job of another node or element was asked under."""
        for node, element, job in keyed:
            first = self.keys.get(job.checksum)
            if (node, element) not in self.asked and first is not None and first != (node, element):
                self.asked[(node, element)] = _Asked(twin=True)

    def _ask_each(self, keyed: Sequence[tuple[str, tuple[int, ...], Job]]) -> None:
        """Ask the store of each job not asked yet, one batch per node; a later job of a key is the first's twin."""
        self._twins(keyed)
        pending: dict[str, dict[tuple[int, ...], Job]] = {}
        for node, element, job in keyed:
            if (node, element) in self.asked:
                continue
            if self.keys.setdefault(job.checksum, (node, element)) == (node, element):
                pending.setdefault(node, {}).setdefault(element, job)
            else:
                self.asked[(node, element)] = _Asked(twin=True)
        for node, held in pending.items():
            self._ask(node, held)

    def _ask(self, node: str, jobs: Mapping[tuple[int, ...], Job]) -> None:
        """Ask the store of each of `node`'s `jobs` in the context it would run in, or record why it cannot be."""
        assert self.graph is not None
        reads = upstream_reads(self.placed, node, self.graph, jobs, self.refs, self.given, self.run.identity_policy)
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
            answers = list(pool.map(self._answer, asking))
        for element, answer in zip(jobs, answers, strict=True):
            self.asked[(node, element)] = answer

    def _answer(self, job: Job) -> _Asked:
        """Return the store's answer for a carried job."""
        verdict, candidate = self.store.verdict(job)
        out = ruled_out(job.task) and verdict is not Verdict.SERVE
        return _Asked(verdict, candidate, job.task, ruled_out=out)

    def settle(self, rnd: Round) -> bool:
        """Settle a round's records and select jobs, its absent jobs, its twins of settled jobs and its served jobs.

        Return whether any was. Each loop element that ended is held in `closed`.
        """
        assert self.graph is not None
        refuse_absent_nodes(rnd)
        moved = False
        for loop, element in map(closed_loop, rnd.loops):
            self.closed.setdefault(loop, set()).add(element)
        for settled in rnd.settled:
            if settled.how in ABSENT_SETTLED:
                for found in settled_leaves(settled.job, self.placed.graph, self.hoisted):
                    self.asked[found] = _Asked(absent=True)
                    self.settled.add(found)
                    moved = True
                continue
            ref = self.first.get(settled.job.checksum)
            node = job_node(settled.job)
            if ref is not None and node is not None:
                self.refs[settled.job] = ref
                element = job_element(settled.job)
                self.asked.setdefault((node, element), _Asked(twin=True))
                self.settled.add((node, element))
                moved = True
        handed = [(job_node(j), job_element(j), j) for j in rnd.dispatch]
        self._ask_each([(n, e, j) for n, e, j in handed if n is not None])
        for node, element, job in handed:
            if node is None:
                self.graph.complete(
                    job, graph_result(self.graph.store, job, own_outputs(self.placed, job.task, self.graph_inputs))
                )
                moved = True
            else:
                moved = self._chase(node, element, job) or moved
        return moved

    def _chase(self, node: str, element: tuple[int, ...], job: Job) -> bool:
        """Settle `job` with the entry the store serves it, read for its context and summary outputs alone.

        An entry that cannot be read, or records no result, leaves the job undetermined.
        """
        assert self.graph is not None
        asked = self.asked.get((node, element))
        if asked is None or asked.verdict is not Verdict.SERVE or asked.candidate is None:
            return False
        entry = asked.candidate.entry
        at = JobRef(plan_hash=self.placed.hash, node=node, element=element)
        try:
            read = self.store.read(entry, asked.task, outputs=summary_of(asked.task))
        except (OSError, ValueError, LookupError) as err:
            self.asked[(node, element)] = _Asked(why=f"the entry of {node} {element} cannot be read: {err}")
            return False
        ref = stored_ref(at, job.checksum, read, entry.fingerprint, asked.candidate.admitted_by)
        if ref.failure is not None:
            why = f"the entry of {node} {element} cannot be read: {ref.failure.message}"
            self.asked[(node, element)] = _Asked(why=why)
            return False
        self.refs[job] = ref
        self.settled.add((node, element))
        self.first.setdefault(job.checksum, ref)
        self.given.add(ref)
        outputs = NodeOutputs.of(node_call(self.placed, node, packaged().registry).task).of_result(ref)
        self.graph.complete(job, graph_result(self.graph.store, job, outputs))
        return True

    def counts(self, planned: PydraPlan) -> dict[str, StoreCounts]:
        """Return each resource class's counts: every job counted, `planned`'s gated jobs, the deferred nodes."""
        self._twin_elements()
        graph, placement = self.placed.graph, self.placed.placement.nodes
        counts: dict[str, StoreCounts] = {}
        for (node, element), asked in sorted(self.asked.items()):
            name = placement[round_of(graph, node)[0]].resource_class
            held = counts.get(name, StoreCounts())
            why = held.why if asked.why is None or asked.why in held.why else (*held.why, asked.why)
            out = held.ruled_out + asked.ruled_out
            counts[name] = replace(held, jobs=(*held.jobs, (node, element, asked.outcome)), why=why, ruled_out=out)
        pending: dict[str, int | None] = {}
        for entry in planned.nodes:
            enclosing = [name for name, _ in entry.element_path]
            found = graph_node([*enclosing, entry.path.rsplit(PATH_SEPARATOR, 1)[-1]])
            leaf = None if found is None else round_of(graph, found)[0]
            if leaf is not None and leaf not in placement:
                before = pending.get(leaf, 0)
                pending[leaf] = None if before is None or entry.elements is None else before + entry.elements
            elif leaf is not None and entry.gated:
                name = placement[leaf].resource_class
                held = counts.get(name, StoreCounts())
                counts[name] = replace(held, gated=held.gated + entry.gated)
        for node in self._deferred(pending):
            name = self.placed.placement.nodes[node].resource_class
            held = counts.get(name, StoreCounts())
            counts[name] = replace(held, deferred=(*held.deferred, node))
        return counts

    def _twin_elements(self) -> None:
        """Count each job of a pipeline element that is the twin of an earlier one as the twin of that one's job.

        A pipeline reading a job not settled is skipped: pydra cannot form its elements, and `_deferred` defers it.
        """
        assert self.graph is not None and self.graph.exec_graph is not None
        waiting = {n for n, e in self.asked if (n, e) not in self.settled}
        edges = [(split(e.source)[0], split(e.target)[0]) for e in self.placed.graph.edges]
        for execution in self.graph.exec_graph.nodes:
            pipeline = graph_node([execution.name])
            if pipeline is None or pipeline in self.placed.placement.nodes or not execution.started:
                continue
            prefix = pipeline + PATH_SEPARATOR
            outside = {s for s, n in edges if n.startswith(prefix) and (not s.startswith(prefix) or s in self.hoisted)}
            if outside & waiting:
                continue
            first: dict[str, tuple[int, ...]] = {}
            for job in execution.tasks:
                element = job_element(job)
                held = first.setdefault(job.checksum, element)
                inner = [
                    (n, e) for n, e in self.asked if n.startswith(pipeline + PATH_SEPARATOR) and e[: len(held)] == held
                ]
                for node, at in inner if held != element else ():
                    self.asked.setdefault((node, element + at[len(held) :]), _Asked(twin=True))

    def _open_rounds(self, loop: str) -> set[tuple[int, ...]]:
        """Return the elements of `loop` whose newest counted round may be followed: not ended nor at `max_rounds`."""
        node = next(n for n in self.placed.logical.graph.nodes if n.id == loop)
        assert isinstance(node, LoopNode)
        newest: dict[tuple[int, ...], int] = {}
        for path, element in self.asked:
            leaf, k = round_of(self.placed.graph, path)
            if k is not None and leaf.startswith(loop + PATH_SEPARATOR):
                newest[element] = max(k, newest.get(element, 0))
        last = None if node.max_rounds is None else node.max_rounds - 1
        return {e for e, k in newest.items() if e not in self.closed.get(loop, set()) and k != last}

    def _deferred(self, pipelines: Mapping[str, int | None]) -> list[str]:
        """Return the task nodes, in order, some of whose jobs are not counted.

        Such a node reads, or is gated on, a deferred node or one with a job not settled. A pipeline's or loop's node
        also waits on every node its pipeline reads, the nodes run beside it (`hoisted_paths`) included, and on each
        element of its pipeline still to expand (`pipelines` holds how many elements each pipeline pydra plans has,
        None when not known), or of its loop that may run another round (`_open_rounds`).
        """
        graph = self.placed.graph
        gates = {n.id: {split(g)[0] for g in n.gates} for n in graph.nodes}
        reads = {
            n: {split(e.source)[0] for e in graph.edges if split(e.target)[0] == n} | gates[n] for n in order(graph)
        }
        reads = {n: sources - {INPUT} for n, sources in reads.items()}
        hoisted = hoisted_paths(self.placed)
        axes = node_splits(self.placed.logical.graph)
        waiting = {round_of(graph, n)[0] for n, e in self.asked if (n, e) not in self.settled}
        unexpanded: set[str] = set()
        for node in [n for n in reads if PATH_SEPARATOR in n and n not in hoisted]:
            pipeline = node.split(PATH_SEPARATOR, 1)[0]
            prefix = pipeline + PATH_SEPARATOR
            held = [n for n in reads if n.startswith(prefix) and n not in hoisted]
            reads[node] |= {s for n in held for s in reads[n] if not s.startswith(prefix) or s in hoisted}
            if pipeline in graph.loops:
                if self._open_rounds(pipeline):
                    unexpanded.add(node)
                continue
            expanded = {e[: len(axes[pipeline])] for n, e in self.asked if n == node}
            planned = pipelines.get(pipeline, len(expanded))
            if planned is None or len(expanded) < planned:
                unexpanded.add(node)
        deferred: list[str] = []
        for node in order(graph):
            if node in unexpanded or reads[node] & waiting:
                waiting.add(node)
                deferred.append(node)
        return deferred


def nodes_to_compute(
    placed: Plan,
    values: Mapping[InputIdentity, object],
    root: Path,
    run_root: Path | None,
    profile: ExecutionProfile,
) -> frozenset[str]:
    """Return the task nodes of `placed` with a job that the store at `root` does not serve, or that cannot be told.

    It writes nothing beside the store's layout.

    Raises:
        As `store_counts`.
    """
    with tempfile.TemporaryDirectory() as work:
        counts = store_counts(
            placed,
            values,
            store=open_store(root, Path(work), run_root=run_root),
            work=Path(work),
            run=placed.config if placed.config is not None else RunConfig(),
            profile=profile,
        ).values()
    jobs = {round_of(placed.graph, n)[0] for c in counts for n, _, o in c.jobs if o in ("computed", "undetermined")}
    return frozenset(jobs.union(*(c.deferred for c in counts)))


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
                compile_plan(placed, walk.graph_inputs),
                held,
                on_error="raise_at_end",
                lookup_before_dispatch=False,
                submitter=on_graph,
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
