"""The plan runner: a placed plan compiled to a pydra workflow, its jobs run on a warm pool (`PydraRunner`).

The plan is compiled to a pydra workflow (`compiler.compile_plan`). The runner drives pydra's `GraphRunner` from outside
(RFC 0002 §3.5) on one thread: each round's ready jobs are formed (`prepare`) and each becomes its pool job, the graph
runner's job of the same checksum (`PoolSession.job`), carrying references to its inputs and no value; the driver looks
each up in the session's store (`PortableStore.find`) when it knows the context the job would run in, serves a hit, and
submits the rest to the session's `WarmPool` in one `submit`, so a store hit starts no worker. The pool's follower hands
each outcome, a job's `Committed` entry, to the driver thread through a queue, and the driver alone calls the
`GraphRunner`. The coordinator reads an entry's context and its `scalar_<p>` and `elements_<p>` outputs alone
(`ref_of`), never a port's value. A job pydra settles as the twin of another job of its key is served the entry that job
committed, as an exact reuse. The `GraphRunner`'s store is `SenselabStore`, the run's completion records in memory;
results live in the session's store. Each attempt has a pydra root of its own, `<work dir>/<attempt>`, which also holds
each graph input once (`HeldInputs`).
"""

import contextlib
import json
import queue
import re
import sys
import threading
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

from senselab_worker.codec import to_wire

from senselab_core.kernel.absent import Absent
from senselab_core.kernel.graph import (
    PATH_SEPARATOR,
    LeafGraph,
    element_axis,
    group_key,
    node_splits,
    order,
)
from senselab_core.kernel.identity import InputIdentity, ReusePolicy
from senselab_core.kernel.rounds import at_round, loop_round, round_of
from senselab_core.runtime.call import RunConfig, packaged
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.absence import (
    ABSENT_SETTLED,
    from_pydra,
    refuse_absent_nodes,
)
from senselab_core.runtime.execution.absent_origins import propagated
from senselab_core.runtime.execution.batching import BucketGrid, keyed_formation
from senselab_core.runtime.execution.compiler import (
    compile_plan,
    graph_node,
    hoisted_paths,
    job_node,
    own_outputs,
)
from senselab_core.runtime.execution.events import EventKind, EventLog, LoopEnd, run_dir_of
from senselab_core.runtime.execution.executor import (
    EntryAddress,
    FaultRecord,
    JobRef,
    PlanFragment,
    QueueHeld,
    ResultRef,
    RunCancelled,
    Unplaced,
    WorkerSpec,
)
from senselab_core.runtime.execution.fragments import (
    UNIT_KINDS,
    fragment_jobs,
    job_units,
    node_call,
    node_fragment,
)
from senselab_core.runtime.execution.job import job_context, job_decoder, licenses_of, read_held_input, stale
from senselab_core.runtime.execution.lineage import DroppedRead, read_records
from senselab_core.runtime.execution.nodes import (
    ENVIRONMENT,
    KeyedLockUnreadable,
    NodeOutputs,
    input_refs,
    plan_config,
    plan_keys,
)
from senselab_core.runtime.execution.outcomes import RuledOutTally, ref_of
from senselab_core.runtime.execution.outputs import HELD_VALUE, JobClocks, framed, held_form
from senselab_core.runtime.execution.portable import (
    CarriedJob,
    JobCarry,
    KeyedLockMismatch,
    keyed_mismatch,
    read_context,
    record_reuse,
    records,
    ruled_out,
    stored_context,
)
from senselab_core.runtime.execution.providers import Loader
from senselab_core.runtime.execution.reads import Given, dropped_reads, failed_read, given_by, upstream_reads
from senselab_core.runtime.execution.records import record_loop_end
from senselab_core.runtime.execution.run import PYDRA_DIR
from senselab_core.runtime.execution.warm import PoolSession, fault_jobs, read_held
from senselab_core.runtime.execution.workers import service_of
from senselab_core.runtime.keys import request_components
from senselab_core.runtime.licenses import LicenseRefused
from senselab_core.runtime.planner import OtherProfile, Plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.revision import attempt_scope
from senselab_core.runtime.storage import PRIVATE_DIR, StorageDir, private_dir
from senselab_core.vendor.pydra.compose.workflow import WorkflowTask
from senselab_core.vendor.pydra.engine.context import job_context as pydra_context
from senselab_core.vendor.pydra.engine.job import Job
from senselab_core.vendor.pydra.engine.lease import Lease
from senselab_core.vendor.pydra.engine.partial import Block
from senselab_core.vendor.pydra.engine.portable.store import Committed
from senselab_core.vendor.pydra.engine.result import Result
from senselab_core.vendor.pydra.engine.runner import (
    Failed,
    GraphRunner,
    JobErrorEntry,
    LoopClosed,
    NotRun,
    Round,
    Unrunnable,
    element_label,
    find_before_dispatch,
)
from senselab_core.vendor.pydra.engine.store import ResultStore, context_key
from senselab_core.vendor.pydra.engine.submitter import Submitter, WorkflowError


class ElementFailed(RuntimeError):
    """An element the executor failed; `failure` is its record."""

    def __init__(self, failure: FaultRecord) -> None:
        """Hold the failure and name it in the message."""
        super().__init__(f"{failure.type} ({failure.fault}): {failure.message}")
        self.failure = failure


@dataclass(frozen=True)
class RunOutcome:
    """A finished run: each node's results, the elements a failed upstream blocked, and each absent element's `Absent`.

    An absent element is one pydra completed absent; it was never sent. Each is in element order. A loop round's node
    is `<loop>/r<k>/<node>`; `loops` holds how each element of each loop ended.
    """

    plan_hash: str
    results: Mapping[str, tuple[ResultRef, ...]]
    blocked: Mapping[str, tuple[tuple[int, ...], ...]]
    absent: Mapping[str, Mapping[tuple[int, ...], Absent]]
    loops: Mapping[str, Mapping[tuple[int, ...], LoopEnd]] = field(default_factory=dict)

    @property
    def done(self) -> bool:
        """Whether every job of the plan completed."""
        failed = any(r.failure is not None for refs in self.results.values() for r in refs)
        return not failed and not any(self.blocked.values())


class _EpochLease:
    """pydra's lease of a job, held without a lock file: the run's records are its own, in memory."""

    exclusive = True
    """No other taker exists: the records belong to this run alone."""

    def __init__(self, checksum: str, cache_dir: Path, lockfile: Path) -> None:
        """Name the job `checksum` whose directory is `cache_dir` and whose (unwritten) lock is `lockfile`."""
        self.checksum = checksum
        self.cache_dir = cache_dir
        self.lockfile = lockfile

    def __enter__(self) -> "_EpochLease":
        return self

    def __exit__(self, *_: object) -> None:
        return None

    async def __aenter__(self) -> "_EpochLease":
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    def try_take(self) -> float | None:
        """Return None: the lease is held at once, as entering it is."""
        return None


PLACED = "senselab_placed"
"""The context field of a node's job naming the env and device its worker is placed on (`PlacedContext`)."""


class PlacedContext:
    """The context a run's job is slotted by: pydra's, plus the env and device of its node's worker.

    The env and device are unkeyed inputs (`WorkerSpec`), so jobs of one checksum on two of them share a slot only
    when both are equal.
    """

    def context(self, job: Job, phase: str) -> dict[str, Any]:  # noqa: ARG002 - pydra's identity protocol
        """Return pydra's context of `job` with `PLACED`, the env and device of its worker, when it has one."""
        found = dict(pydra_context(job.task, job.environment))
        worker = getattr(job.task, "worker", None)
        if isinstance(worker, WorkerSpec):
            found[PLACED] = {"env": worker.env, "device": worker.device}
        return found


class SenselabStore(ResultStore):  # type: ignore[misc]  # pydra is untyped
    """pydra's `ResultStore` over one run: completion records in memory by checksum and context slot, never pickled.

    It holds what pydra reads to resolve a downstream input and to mark a job done; `lookup` returns a record of its
    own context's slot only. `cache_root` holds only the workflow job's own files; a lease writes nothing there. A job's
    context is `PlacedContext`'s.
    """

    identity = PlacedContext()

    def __init__(self, cache_root: Path, served: Callable[[Sequence[Job]], int] | None = None) -> None:
        """Hold the run's records under `cache_root`; `served` counts what the run's `PortableStore` would serve."""
        self.cache_root = Path(cache_root)
        self.served = served
        self._records: dict[str, dict[str, Result]] = {}

    def __getstate__(self) -> dict[str, Any]:
        """Return the state a pickled job carries: the root, never the records."""
        return {"cache_root": self.cache_root, "served": None, "_records": {}}

    def expected_hits(self, jobs: Sequence[Job]) -> int | None:
        """Return how many of `jobs` the run's `PortableStore` would serve (`served`); None when it is not asked."""
        return None if self.served is None else self.served(jobs)

    def cache_dir(self, checksum: str, context: Mapping[str, Any]) -> Path:
        """Return the directory of the job `checksum` in `context`."""
        return self.cache_root / checksum / str(context_key(context))

    def lookup(
        self,
        checksum: str,
        context: Mapping[str, Any],
        task: object,
        stored: list[tuple[Path, Mapping[str, Any]]] | None = None,  # noqa: ARG002
    ) -> Result | None:
        """Return the record of `checksum` in `context`'s slot, or None; None for a workflow job, which is expanded."""
        if isinstance(task, WorkflowTask):
            return None
        return self._records.get(checksum, {}).get(context_key(context))

    def stored_contexts(self, checksum: str) -> Iterator[tuple[Path, Mapping[str, Any]]]:
        """Yield the slot and context of each record of `checksum`."""
        for slot, result in sorted(self._records.get(checksum, {}).items()):
            yield self.cache_root / checksum / slot, result.context

    def lockfile(self, checksum: str, context: Mapping[str, Any]) -> Path:
        """Return the name pydra's `ResultStore` gives the lock of job `checksum` in `context`; nothing writes it."""
        return self.cache_root / f"{checksum}-{context_key(context)}.lock"

    def acquire(self, checksum: str, context: Mapping[str, Any], *, resumable: bool = False) -> Lease:  # noqa: ARG002
        """Return the lease of the job `checksum` in `context`: one that takes no lock (`_EpochLease`)."""
        return _EpochLease(checksum, self.cache_dir(checksum, context), self.lockfile(checksum, context))

    def commit(self, lease: Lease, result: Result, job: object = None) -> None:  # noqa: ARG002
        """Record `result` as the job's held under `lease`."""
        self.record(lease.checksum, result)

    def record(self, checksum: str, result: Result) -> None:
        """Record `result` for `checksum` in its own context's slot."""
        self._records.setdefault(checksum, {})[context_key(result.context)] = result

    def checksums(self) -> list[str]:
        """Return the checksum of every job recorded, sorted."""
        return sorted(self._records)


def _at(ref: ResultRef, node: str, element: tuple[int, ...]) -> ResultRef:
    """Return `ref` as the result of the job of `node` at `element`."""
    return ref.model_copy(update={"job": JobRef(plan_hash=ref.job.plan_hash, node=node, element=element)})


def _senselab(job: Job) -> tuple[str | None, tuple[int, ...]]:
    """Return the senselab node of a pydra job (`job_node`) and its element (`job_element`)."""
    return job_node(job), job_element(job)


def leaves(graph: LeafGraph, hoisted: Collection[str], node: str) -> list[str]:
    """Return the task nodes a job of graph node `node` is: itself, a pipeline's but `hoisted`, or a loop round's.

    A loop's job is its first round's, a round's job (`<loop>/r<k>`) each of that round's nodes.
    """
    nodes = [n.id for n in graph.nodes]
    if round_of(graph, node)[0] in nodes:
        return [node]
    k = loop_round(graph, node)
    if k is not None:
        loop = node.split(PATH_SEPARATOR, 1)[0]
        return [at_round(n, k) for n in nodes if n.startswith(loop + PATH_SEPARATOR)]
    prefix = node + PATH_SEPARATOR
    return [n for n in nodes if n.startswith(prefix) and n not in hoisted]


def settled_leaves(job: Job, graph: LeafGraph, hoisted: Collection[str]) -> list[tuple[str, tuple[int, ...]]]:
    """Return each task node and element a job pydra settled is (`leaves`); none for a gather's copy of a node."""
    node = graph_node([*(name for name, _ in job.workflow_elements), job.name])
    element = job_element(job)
    return [] if node is None else [(leaf, element) for leaf in leaves(graph, hoisted, node)]


def job_element(job: Job) -> tuple[int, ...]:
    """Return a pydra job's senselab element: its enclosing workflow jobs' elements, then its own.

    An element is a state key, `(row, item)` in an element split; else a row, or none.
    """
    outer = tuple(i for _, index in job.workflow_elements for i in element_of(index))
    return outer + element_of(job.state_key if job.state_key is not None else job.state_index)


def closed_loop(closed: LoopClosed) -> tuple[str, tuple[int, ...]]:
    """Return the loop node and element of a loop pydra reports ended (`Round.loops`)."""
    loop = graph_node([name for name, _ in closed.path])
    if loop is None:
        raise RuntimeError(f"pydra closed loop {closed.loop}, which is no graph node")
    return loop, tuple(i for _, index in closed.path for i in element_of(index))


def element_of(index: object) -> tuple[int, ...]:
    """Return pydra's index of an element as its senselab element: a key as is, a state index alone, None as `()`."""
    if isinstance(index, tuple):
        return tuple(int(i) for i in index)
    return () if index is None else (int(cast(int, index)),)


def graph_result(store: SenselabStore, job: Job, outputs: Mapping[str, object]) -> Result:
    """Return the graph runner's result of `job` holding `outputs`, recorded in `store`."""
    result = Result(
        outputs=job.task.Outputs(**outputs),
        runtime=None,
        errored=False,
        cache_dir=store.cache_dir(job.checksum, job.context),
        task=job.task,
        context=job.context,
    )
    store.record(job.checksum, result)
    return result


def _record_elements(placed: Plan) -> list[tuple[str, tuple[int, ...]]]:
    """Return the jobs known before any runs, in node order: one per record or group, or one.

    None is per element or of a loop's round.
    """
    graph = placed.graph
    axes = node_splits(graph)
    groups, rows = placed.groups, len(placed.manifest.rows)
    counts = {n: len(groups[k]) if (k := group_key(a)) is not None else rows for n, a in axes.items()}
    return [
        (n, (i,) if axes[n] else ())
        for n in order(graph)
        if not any(map(element_axis, axes[n])) and n.split(PATH_SEPARATOR, 1)[0] not in graph.loops
        for i in (range(counts[n]) if axes[n] else (0,))
    ]


def foreign_errors(
    entries: Sequence[JobErrorEntry], failed: Mapping[str, Collection[tuple[int, ...]]] | None = None
) -> list[JobErrorEntry]:
    """Return the entries of `GraphRunner.all_entries` the driver did not report.

    A nested workflow's `nodes` entry is not foreign, nor the entry of a pipeline element that holds a job the driver
    settled failed (`failed`, each node's failed elements), such as a twin of a failed job.
    """
    return [e for e in entries if not e.reported and e.phase != "nodes" and not _holds_failure(e, failed or {})]


def _holds_failure(entry: JobErrorEntry, failed: Mapping[str, Collection[tuple[int, ...]]]) -> bool:
    """Whether `entry` is of a pipeline element holding an element of `failed`."""
    node = graph_node([*(name for name, _ in entry.path), entry.job_name])
    if node is None:
        return False
    outer = tuple(i for _, index in entry.path for i in element_of(index))
    element = outer + element_of(entry.state_key if entry.state_key is not None else entry.state_index)
    prefix = node + PATH_SEPARATOR
    return any(n.startswith(prefix) and e[: len(element)] == element for n, held in failed.items() for e in held)


@dataclass(eq=False)
class _Batch:
    """The jobs of one node sent in one round: the pydra job of each element; `served` for jobs pydra settled as twins.

    A twin's result is senselab's reuse of another job's: it is logged and held, and never reported to pydra.
    """

    node: str
    jobs: dict[tuple[int, ...], Job]
    served: bool = False
    given: set[tuple[int, ...]] = field(default_factory=set)


Message = tuple[str, object, object]
"""What the pool's follower hands the driver: (`outcome`, the pool job, its outcome)."""


@dataclass(frozen=True)
class _Sent:
    """A pool job in flight: its batch, element, and what it carries."""

    batch: _Batch
    element: tuple[int, ...]
    carry: JobCarry


HELD_NAME = re.compile(re.escape(HELD_VALUE))
"""The one name a held input's directory publishes."""


class HeldInputs:
    """Each graph input of a run written once per identity under `root`, in a directory only this user reads.

    A value is the directory `<root>/<identity>`, the identity's colon a hyphen: `value.json`, its `held_form` as wire
    data, beside the `.npy` file of each array it holds (`senselab_worker.codec.to_wire`); `warm.read_held` reads it.
    An existing file is kept only when it holds the value of its identity (`job.read_held_input`), else replaced.
    """

    def __init__(self, root: Path) -> None:
        """Hold inputs under `root`, made `0o700` when absent."""
        self.root = root
        self._held: dict[str, Path] = {}

    def __call__(self, identity: str, value: object) -> Path:
        """Return the file holding the graph input of `identity`, writing `value` there the first time."""
        found = self._held.get(identity)
        if found is not None:
            return found
        held = self.root / identity.replace(":", "-")
        held.mkdir(mode=0o700, parents=True, exist_ok=True)
        found = held / HELD_VALUE
        try:
            read_held_input(read_held, found, identity)
        except (OSError, ValueError):
            # a file, not a wire line: no line bound applies
            data = json.dumps(to_wire(held_form(value), array_dir=held, at="inputs", limit=sys.maxsize))
            with StorageDir.open_root(held) as directory:
                directory.write_atomically(HELD_VALUE, data.encode(), grammar=HELD_NAME)
        self._held[identity] = found
        return found


class _Driver:
    """One run: the `GraphRunner` of a placed plan driven on this thread (RFC 0002 §3.5), its rounds sent to a pool.

    Every `GraphRunner` call is made here; the pool's follower only posts outcomes to `inbox`. A pool result is a pydra
    `Result` holding the job's `ResultRef`, or `Failed(ElementFailed)`. A node whose jobs cannot be formed is, for each
    of its jobs: `Failed` for a license refusal or any other exception (the latter raised after the run). A held job
    is `NotRun(held=True)`, and the run raises the hold after the loop. A cancelled job is `Failed(RunCancelled)`, so
    pydra marks its readers unrunnable. Each terminal event comes from a record: a result, a failure, a cancellation
    or pydra's `Unrunnable`; a job in flight when the run aborts gets none. While jobs are in the pool,
    `no_progress_s` with no outcome, no job sent and the pool not working for them (`PoolSession.working`) raises
    `NoProgress`; a poll of that with too little time left in the Slurm job raises `AllocationTooShort`.
    """

    def __init__(  # noqa: PLR0913 - the run's parts
        self,
        placed: Plan,
        values: Mapping[InputIdentity, object],
        session: PoolSession,
        run: RunConfig,
        store: "SenselabStore",
        events: EventLog,
        cancel: threading.Event,
        cancel_check_s: float,
        no_progress_s: float,
    ) -> None:
        """Run `placed` on `session`'s pool under `run`, its graph inputs `values`, logging to `events`."""
        self.placed, self.values, self.session, self.run = placed, values, session, run
        self.graph_inputs = input_refs(placed, values)
        self.store, self.events, self.cancel, self.cancel_check_s = store, events, cancel, cancel_check_s
        self.inputs = HeldInputs(store.cache_root / "inputs")
        self.no_progress_s, self.gone = no_progress_s, session.gone()
        registry = packaged().registry
        self.outputs = {n.id: NodeOutputs.of(registry.spec(n.task)) for n in placed.graph.nodes}
        self.hoisted = hoisted_paths(placed)
        self.moved = time.monotonic()
        self.inbox: queue.Queue[Message] = queue.Queue()
        self.results: dict[str, dict[tuple[int, ...], ResultRef]] = {}
        self.blocked: dict[str, set[tuple[int, ...]]] = {}
        self.absent: dict[str, dict[tuple[int, ...], Absent]] = {}
        self.loops: dict[str, dict[tuple[int, ...], LoopEnd]] = {}
        self.errors: list[BaseException] = []
        self.sent: dict[object, _Sent] = {}
        self.handles: list[Any] = []
        self.checksums: set[str] = set()
        self.refs: dict[Job, ResultRef] = {}
        self.given = Given()
        self.first: dict[tuple[str, str], ResultRef] = {}
        self.twins: dict[str, dict[tuple[int, ...], Job]] = {}
        self.held: list[tuple[str, str]] = []
        self.cancelled: RunCancelled | None = None
        self.withdrawn: set[tuple[str, str]] = set()
        self.ended_cancelled: set[tuple[str, tuple[int, ...]]] = set()
        self.ruled_out = RuledOutTally()
        self.completed = 0

    def drive(self, task: Any) -> None:  # noqa: ANN401 - a pydra workflow task
        """Drive `task`'s `GraphRunner` until no job can progress and no pool job is open.

        The pool's holds of the plan's resource classes are released first (`_release_holds`): a run is a fresh
        attempt, so a class an earlier run saw break is started again.

        Raises:
            Exception: the first error of the run that is no job's failure, or a cancellation.
            QueueHeld: the pool held jobs of the run; they have no terminal event.
            NoProgress: jobs were in the pool, and none gave an outcome, none was sent and the pool was not working
                for them, for `no_progress_s`.
            AllocationTooShort: as `NoProgress`, but this process's Slurm job has too little time for a new worker.
            WorkflowError: pydra holds an error the driver did not report (`foreign_errors`).
            RuntimeError: nothing can progress, but the run is not done; or pydra holds a job not run that was neither
                held nor cancelled.
        """
        pool = self.session.pool
        self._release_holds()
        pool.bind(self._report)
        with Submitter(
            worker="debug", store=self.store, telemetry=False, providers=list(self.session.providers)
        ) as submitter:
            graph = GraphRunner(
                task, self.store, on_error="raise_at_end", lookup_before_dispatch=False, submitter=submitter
            )
            try:
                self._loop(graph)
                failed = {n: [e for e, r in refs.items() if r.failure is not None] for n, refs in self.results.items()}
                foreign = foreign_errors(graph.all_entries, failed)
                unsettled = [element_label(j.name, j.state_index) for j, outcome in graph.not_run if not outcome.held]
            finally:
                if self.sent:
                    for handle in self.handles:
                        with contextlib.suppress(Exception):
                            pool.cancel(handle)
                pool.unbind(self._report)
                graph.close()
        if self.errors:
            raise self.errors[0]
        if self.held:
            resource_class, reason = self.held[0]
            faulted = fault_jobs(self.session.root / "pool", reason)
            own = bool(faulted) and faulted <= self.checksums
            raise QueueHeld(resource_class, sum(c == resource_class for c, _ in self.held), reason, own=own)
        if unsettled:
            raise RuntimeError(f"the pool did not run {', '.join(unsettled)}, which was neither held nor cancelled")
        if foreign:
            listed = "\n".join(
                f"{element_label(e.job_name, e.state_index, e.state_key)} ({e.phase}): {e.message}" for e in foreign
            )
            raise WorkflowError(
                f"pydra errored jobs no pool job failed:\n{listed}", [e.message for e in foreign], foreign
            )

    def _release_holds(self) -> None:
        """Release the holds of the plan's resource classes, looking every `pool.poll_s` while one stays.

        One stays while a worker or another run has a job of the held model. After `lease.stale_after_s`, by when the
        claim of a worker that died is free too, or once the run is cancelled, the run goes on with it.
        """
        profile = self.session.profile
        names = {p.resource_class for p in self.placed.placement.nodes.values()}
        deadline = time.monotonic() + profile.lease.stale_after_s
        while names := {n for n in sorted(names) if not self.session.pool.release_hold(n)}:
            if time.monotonic() >= deadline or self.cancel.wait(profile.pool.poll_s):
                return
        self.moved = time.monotonic()

    def _report(self, job: object, outcome: object) -> None:
        """The pool's report callable, called on its follower thread: hand the outcome to the driver."""
        self.inbox.put(("outcome", job, outcome))

    def _loop(self, graph: GraphRunner) -> None:
        while True:
            self._check_cancel()
            rnd = graph.ready()
            progressed = self._settle_round(graph, rnd)
            progressed = self._dispatch(graph, rnd.dispatch) or progressed
            if progressed:
                self.moved = time.monotonic()
                continue
            if not self.sent:
                if graph.done:
                    return
                if rnd.retry_after is None:
                    raise RuntimeError(graph.stuck() or "nothing can progress, but the run is not done")
            wait = self.cancel_check_s if rnd.retry_after is None else min(rnd.retry_after, self.cancel_check_s)
            if self._receive(graph, wait):
                self.moved = time.monotonic()
            elif self.sent and self.session.stalled(
                time.monotonic() - self.moved, self.no_progress_s, self._waiting(), self.gone
            ):
                self.moved = time.monotonic()

    def _waiting(self) -> dict[str, str]:
        """The resource class each of the run's open pool jobs was placed on, by the job's key."""
        return {s.carry.key_digest: s.carry.placement.resource_class for s in self.sent.values()}

    def _check_cancel(self) -> None:
        """Once `cancel` is set, record the run's cancellation and withdraw its jobs still open in the pool."""
        if self.cancel.is_set() and self.cancelled is None:
            self.cancelled = RunCancelled(f"run {self.placed.hash} was cancelled")
            self._record(self.cancelled)
            for handle in self.handles:
                with contextlib.suppress(Exception):
                    self.session.pool.cancel(handle)

    def _settle_round(self, graph: GraphRunner, rnd: Round) -> bool:
        """Take what pydra settled: twins, absent jobs and nodes, unrunnable elements and the loops that ended.

        A twin of a failed job fails, of a cancelled one is cancelled, else it is served with the round.
        """
        for closed in rnd.loops:
            loop, element = closed_loop(closed)
            end = LoopEnd(rounds=closed.rounds, stopped=closed.stopped)
            self.loops.setdefault(loop, {})[element] = end
            job = self._job_ref(loop, element)
            self.events.record("loop", loop, job=job, loop=end)
            record_loop_end(job, end, run_dir_of(self.placed.hash, self.session.run_root))
        for settled in rnd.settled:
            if settled.how == "shared":
                self._shared(graph, settled.job)
            elif settled.how in ABSENT_SETTLED:
                held = from_pydra(given_by(propagated(graph, settled.job), self.refs)[0])
                for leaf, element in settled_leaves(settled.job, self.placed.graph, self.hoisted):
                    if element not in self.absent.setdefault(leaf, {}):
                        self.absent[leaf][element] = held
                        self.log("absent", leaf, element, absent=held)
            else:
                raise RuntimeError(f"pydra settled {settled.job.name} as {settled.how}; the run's store serves none")
        refuse_absent_nodes(rnd)
        for unrunnable in rnd.unrunnable:
            self._unrunnable(unrunnable)
        return bool(rnd.settled or rnd.unrunnable)

    def _unrunnable(self, found: Unrunnable) -> None:
        """Log an element pydra marked unrunnable `cancelled` once cancelled, else `blocked`, naming its upstream.

        An unexpanded block (`Block`) is the element of the coordinates it fixes in the node; an element of a pipeline
        is that element of each of its nodes but those it runs beside (`hoisted_paths`); a gather's copy of a node is
        not a job of it.
        """
        enclosing = [name for name, _ in found.path]
        node = graph_node([*enclosing, found.node.rsplit(PATH_SEPARATOR, 1)[-1]])
        if node is None:
            return
        index = found.index
        outer = tuple(i for _, held in found.path for i in element_of(held))
        element = outer + element_of(tuple(c for _, c in index.fields) if isinstance(index, Block) else index)
        named = (graph_node([*enclosing, u.rsplit(PATH_SEPARATOR, 1)[-1]], copies=True) for u in found.upstream)
        upstream = tuple(sorted({u for u in named if u is not None}))
        for leaf in leaves(self.placed.graph, self.hoisted, node):
            self.blocked.setdefault(leaf, set()).add(element)
            if self.cancelled is None:
                self.log("blocked", leaf, element, upstream=upstream)
            else:
                self._cancelled(leaf, element, upstream)

    def _shared(self, graph: GraphRunner, job: Job) -> None:
        """Hold a twin pydra settled as shared as the first job's result on the twin's own clocks (`_own_clocks`).

        Its readers are formed from this reference, possibly before the twin's served batch. A twin that reads a
        failed result, or whose clocks refuse it, is settled failed, for pydra too, so it fails its own element alone.
        """
        node, element = _senselab(job)
        if node is None:
            return
        if job.slot in self.withdrawn:
            self._cancelled(node, element)
            return
        first = _at(self.first[job.slot], node, element)
        own = failed_read(self.placed, node, graph, job, self.refs) or self._own_clocks(graph, node, element, job)
        refused = isinstance(own, FaultRecord) and first.failure is None
        ref = (
            ResultRef(job=first.job, key_digest=first.key_digest, failure=own)
            if isinstance(own, FaultRecord)
            else framed(first, own)
        )
        self.refs[job] = ref
        self.given.add(ref)
        if element in self.results.get(node, {}) or element in self.twins.get(node, {}):
            return  # the same senselab job: a gather's copy of its node
        if ref.failure is None:
            self.twins.setdefault(node, {})[element] = job
            return
        self.settle(node, ref)
        if refused:
            graph.complete(job, Failed(ElementFailed(ref.failure)))

    def _own_clocks(self, graph: GraphRunner, node: str, element: tuple[int, ...], job: Job) -> JobClocks | FaultRecord:
        """Return the clocks of `job` (`fragment_jobs`), or the fault that refuses them (`job_clocks`)."""
        reads = upstream_reads(
            self.placed, node, graph, {element: job}, self.refs, self.given, self.run.identity_policy
        )
        fragment = node_fragment(self.placed, node, reads=reads, elements=[element])
        [formed], _ = fragment_jobs(fragment, self.placed, self.values)
        return formed.clocks

    def _dispatch(self, graph: GraphRunner, jobs: Sequence[Job]) -> bool:
        """Send `jobs` and the twins to serve as one round to the pool; return whether any job was settled here."""
        grouped: dict[str, dict[tuple[int, ...], Job]] = {}
        settled = False
        for job in jobs:
            node, element = _senselab(job)
            if node is None:
                graph.complete(
                    job, graph_result(self.store, job, own_outputs(self.placed, job.task, self.graph_inputs))
                )
            elif self._stopped():
                self._withdraw(graph, node, element, job)
            else:
                grouped.setdefault(node, {}).setdefault(element, job)
                continue
            settled = True
        before = self.completed
        twins, self.twins = self.twins, {}
        sends = [_Batch(n, js) for n, js in grouped.items()]
        if not self._stopped():
            sends += [_Batch(n, js, served=True) for n, js in twins.items()]
        elif self.cancelled is not None:
            for node, served in twins.items():
                for element in served:
                    self._cancelled(node, element)
        pool_jobs: list[Job] = []
        for batch in sends:
            pool_jobs += self._formed(graph, batch)
        if pool_jobs:
            self.checksums.update(job.checksum for job in pool_jobs)
            self.handles.append(self.session.pool.submit(pool_jobs))
            self.moved = time.monotonic()
        return settled or self.completed != before

    def _withdraw(self, graph: GraphRunner, node: str, element: tuple[int, ...], job: Job) -> None:
        """Give a job the run no longer sends its outcome: `Failed(RunCancelled)` logged `cancelled`, else held."""
        if self.cancelled is None:
            graph.complete(job, NotRun("the run was stopped before it was sent", held=True))
            return
        self.withdrawn.add(job.slot)
        graph.complete(job, Failed(self.cancelled))
        self._cancelled(node, element)

    def _cancelled(self, node: str, element: tuple[int, ...], upstream: tuple[str, ...] = ()) -> None:
        """Log the job of `node` at `element` `cancelled` once, however many pydra jobs (a gather's copy) it has."""
        if (node, element) not in self.ended_cancelled:
            self.ended_cancelled.add((node, element))
            self.log("cancelled", node, element, upstream=upstream)

    def _formed(self, graph: GraphRunner, batch: _Batch) -> list[object]:
        """Return the pool jobs of `batch`, each logged `queued` with its key; one that cannot be formed is settled."""
        refusal = next((getattr(type(j.task), "senselab_refusal", None) for j in batch.jobs.values()), None)
        if refusal is not None:
            self._unsent(graph, batch, list(batch.jobs), refusal)
            return []
        for element, job in list(batch.jobs.items()):
            failure = failed_read(self.placed, batch.node, graph, job, self.refs)
            if failure is not None:
                self._given(
                    graph,
                    batch,
                    ResultRef(job=self._job_ref(batch.node, element), key_digest=job.checksum, failure=failure),
                )
                del batch.jobs[element]
        if not batch.jobs:
            return []
        task = node_call(self.placed, batch.node, packaged().registry).task
        try:
            fragment = node_fragment(
                self.placed,
                batch.node,
                reads=upstream_reads(
                    self.placed, batch.node, graph, batch.jobs, self.refs, self.given, self.run.identity_policy
                ),
                elements=list(batch.jobs),
            )
            prepared = prepare(
                fragment,
                self.placed,
                self.values,
                self.run,
                self.session,
                self.events.attempt,
                list(batch.jobs.values()),
                self.inputs,
                [dropped_reads(task, graph, job, self.refs) for job in batch.jobs.values()],
            )
        except Exception as error:  # noqa: BLE001 - the batch's refusal
            self._unsent(graph, batch, list(batch.jobs), error)
            return []
        formed = []
        for (element, job), made in zip(batch.jobs.items(), prepared, strict=True):
            if isinstance(made, FaultRecord):
                self._given(
                    graph,
                    batch,
                    ResultRef(job=self._job_ref(batch.node, element), key_digest=job.checksum, failure=made),
                )
                continue
            carry, loader = made
            hit = self._twin(job, carry) if batch.served else None
            if hit is not None:
                self._given(graph, batch, hit)
                continue
            pool_job = self.session.job(job, carry, loader, batch.node)
            hit = None if batch.served else self._found(pool_job, carry)
            if hit is not None:
                self._given(graph, batch, hit)
                continue
            self.log("queued", batch.node, element, key=carry.key_digest)
            self.sent[pool_job] = _Sent(batch, element, carry)
            formed.append(pool_job)
        return formed

    def _found(self, pool_job: Job, carry: JobCarry) -> ResultRef | None:
        """Return the result the store serves `carry`'s job (`PortableStore.find`), or None to send it to the pool.

        The job is looked up only when the coordinator knows the context it would run in (`JobCarry.lookup`), reading
        a hit's context and summary outputs alone (`NodeOutputs.summary`); the verify or replace mark the lookup sets
        travels with the pool job. A store that cannot be read sends it unmarked.
        """
        if not carry.lookup:
            return None
        summary = self.outputs[self._leaf(carry.job.ref.node)].summary()
        found, complete = find_before_dispatch(self.session.store, pool_job, lookup=True, outputs=summary)
        result = pool_job.accept_found(found, complete=complete)
        self.ruled_out.add(carry.job.ref.node, carry.key_digest, ruled_out(pool_job.task) and result is None)
        return None if result is None else ref_of(pool_job, carry, result, self.session.store)

    def _twin(self, job: Job, carry: JobCarry) -> ResultRef | None:
        """Return the result of the run's first job of `job`'s slot (`Job.slot`) as this job's, served exact.

        The first job's entry is read for its context alone, for the reuse record; None when it no longer records the
        first job's output identity and lineage.
        """
        first = self.first.get(job.slot)
        if first is None or first.entry is None or first.output_identity is None:
            return None
        try:
            context = read_context(self.session.store, first.entry)
        except (OSError, ValueError, LookupError):
            return None
        if not records(context, first.output_identity, first.lineage):
            return None
        self._served(job, carry, context)
        served = first.model_copy(
            update={"job": carry.job.ref, "served": ReusePolicy.EXACT.value, "other_rules": False}
        )
        return framed(served, carry.job.clocks if isinstance(carry.job.clocks, JobClocks) else JobClocks())

    def _served(self, job: Job, carry: JobCarry, context: Mapping[str, Any]) -> None:
        """Record that `job` is served, exact, the entry whose recorded context is `context`."""
        stored = stored_context(context)
        record_reuse(CarriedJob(job.task, carry), context, ReusePolicy.EXACT, stored, self.session.run_root)

    def _stopped(self) -> bool:
        """Whether no job is sent any more: the run is cancelled, or the pool held its jobs."""
        return self.cancelled is not None or bool(self.held)

    def _record(self, error: Exception) -> None:
        """Hold `error` as one of the run's, a cancellation once."""
        cancelled = isinstance(error, RunCancelled) and any(isinstance(e, RunCancelled) for e in self.errors)
        if not cancelled and not any(e is error for e in self.errors):
            self.errors.append(error)

    def _receive(self, graph: GraphRunner, timeout: float | None) -> bool:
        """Apply the next outcome, waiting up to `timeout`, then every outcome waiting; return whether one came."""
        try:
            message = self.inbox.get(timeout=timeout)
        except queue.Empty:
            return False
        while True:
            self._apply(graph, message)
            try:
                message = self.inbox.get_nowait()
            except queue.Empty:
                return True

    def _apply(self, graph: GraphRunner, message: Message) -> None:
        _, pool_job, outcome = message
        sent = self.sent.pop(pool_job, None)
        if sent is None:
            return
        if isinstance(outcome, NotRun):
            self._not_run(graph, sent, outcome)
            return
        ref = ref_of(pool_job, sent.carry, outcome, self.session.store)
        if ref.entry is not None and isinstance(outcome, Committed) and not (outcome.won or outcome.served):
            try:
                self._served(pool_job, sent.carry, read_context(self.session.store, ref.entry))
            except (OSError, ValueError, LookupError) as err:
                gap = FaultRecord.gap_of("EntryUnreadable", str(err))
                ref = ResultRef(job=ref.job, key_digest=ref.key_digest, failure=gap)
        self.ruled_out.add(sent.batch.node, ref.key_digest, ref.other_rules)
        self._given(graph, sent.batch, ref)

    def _not_run(self, graph: GraphRunner, sent: _Sent, outcome: NotRun) -> None:
        """Give a job the pool did not run its outcome: a hold, raised after the run; a cancellation (`_withdraw`).

        Any other `NotRun` stays pydra's, which the run raises.
        """
        if outcome.held:
            self.held.append((sent.carry.placement.resource_class, str(outcome.reason)))
        job = sent.batch.jobs[sent.element]
        cancelled = self.cancelled is not None and not outcome.held
        if sent.batch.served:
            if cancelled:
                self._cancelled(sent.batch.node, sent.element)
        elif cancelled:
            self._withdraw(graph, sent.batch.node, sent.element, job)
        else:
            graph.complete(job, NotRun(str(outcome.reason), held=outcome.held))

    def _given(self, graph: GraphRunner, batch: _Batch, ref: ResultRef) -> None:
        """Settle an element's result; report it to pydra unless pydra settled the job as a twin."""
        self.completed += 1
        element = ref.job.element
        job = batch.jobs[element]
        batch.given.add(element)
        self.settle(batch.node, ref)
        self.first.setdefault(job.slot, ref)
        self.refs[job] = ref
        if batch.served:
            return
        if ref.failure is not None:
            graph.complete(job, Failed(ElementFailed(ref.failure)))
            return
        try:
            result = graph_result(self.store, job, self.outputs[self._leaf(batch.node)].of_result(ref))
        except Exception as error:  # noqa: BLE001 - the job's failure, which the run raises
            self._record(error)
            graph.complete(job, Failed(error))
            return
        graph.complete(job, result)

    def _unsent(
        self, graph: GraphRunner, batch: _Batch, elements: Sequence[tuple[int, ...]], error: BaseException
    ) -> None:
        """Give each job of `elements` its outcome for `error`, which kept it from the pool (`_Driver`)."""
        if not isinstance(error, Exception):
            raise error
        failure = FaultRecord.from_exception(error)
        self.completed += 1
        if not isinstance(error, (LicenseRefused, KeyedLockUnreadable)):
            self._record(error)
        for element in elements:
            job = batch.jobs[element]
            ref = ResultRef(job=self._job_ref(batch.node, element), key_digest=job.checksum, failure=failure)
            self.settle(batch.node, ref)
            self.first.setdefault(job.slot, ref)
            self.refs[job] = ref
            if not batch.served:
                graph.complete(job, Failed(error))

    def _leaf(self, node: str) -> str:
        """Return the task node of `node`, a node's path or a loop round's (`round_of`)."""
        return round_of(self.placed.graph, node)[0]

    def _job_ref(self, node: str, element: tuple[int, ...]) -> JobRef:
        return JobRef(plan_hash=self.placed.hash, node=node, element=element)

    def settle(self, node: str, ref: ResultRef) -> None:
        """Hold `ref` as its element's result and log it `failed`, `cache_hit` or `finished`."""
        self.results.setdefault(node, {})[ref.job.element] = ref
        self.given.add(ref)
        kind: EventKind = "failed" if ref.failure is not None else "cache_hit" if ref.served else "finished"
        self.log(
            kind,
            node,
            ref.job.element,
            key=ref.key_digest,
            failure=ref.failure,
            output=ref.output_identity,
            entry=ref.entry,
            served_on=ref if ref.entry else None,
            reuse=ref.served,
        )
        for note in ref.notes:
            self.log("unplaced", node, ref.job.element, key=ref.key_digest, unplaced=note)

    def log(  # noqa: PLR0913 - the fields of an event
        self,
        kind: EventKind,
        node: str,
        element: tuple[int, ...],
        *,
        key: str | None = None,
        failure: FaultRecord | None = None,
        output: str | None = None,
        entry: EntryAddress | None = None,
        served_on: ResultRef | None = None,
        reuse: str | None = None,
        upstream: tuple[str, ...] = (),
        absent: Absent | None = None,
        unplaced: Unplaced | None = None,
    ) -> None:
        """Append the event of `kind` for the job of `node` at `element`, with the node's placement and env."""
        placement = self.placed.placement.nodes[self._leaf(node)]
        self.events.record(
            kind,
            node,
            job=self._job_ref(node, element),
            key=key,
            placement_digest=placement.canonical_digest(),
            failure=failure,
            env=placement.env,
            output=output,
            entry=entry,
            served_on=served_on,
            reuse=reuse,
            upstream=upstream,
            absent=absent,
            unplaced=unplaced,
        )


def keyed_lock_fault(job: JobRef, task: object, env: EnvHandle) -> FaultRecord | None:
    """Return the fault of a job of a compiled node's `task` keyed by an env lock its env did not open at, or None."""
    keyed = getattr(task, ENVIRONMENT, None)
    if keyed is None or env.lock_sha == keyed.digest:
        return None
    return FaultRecord.from_exception(KeyedLockMismatch(keyed_mismatch(job, keyed.digest, env.lock_sha)))


def prepare(  # noqa: PLR0913 - the fragment and the run it is of
    fragment: PlanFragment,
    placed: Plan,
    values: Mapping[InputIdentity, object],
    run: RunConfig,
    session: PoolSession,
    attempt: str,
    nodes: Sequence[Job],
    inputs: HeldInputs,
    dropped: Sequence[tuple[DroppedRead, ...]],
) -> list[tuple[JobCarry, Loader] | FaultRecord]:
    """Return, per job of `fragment`, what its pool job carries and the loader of its model worker, or its failure.

    `nodes` are the graph runner's jobs of the compiled node, in the fragment's order, whose checksum each `JobCarry`
    names, and `dropped` what each dropped (`reads.dropped_reads`). No input is read: each job's graph inputs are held
    once per identity by `inputs` and located by port, and its upstream inputs are references. A job its clocks refuse
    (`job_clocks`) fails here, before any lookup. The
    backend's env is opened and its license checked once; each job's stamps are checked, its formation picked by its
    length and its lookup context built: the context of running it when the session's workers run on this host
    (`PoolSession.here`), else the declared one. The coordinator looks a job up
    (`JobCarry.lookup`) in the first case, or under a `tolerant` policy with no verify sampling, the one rule no
    measured numerics decide.

    Raises:
        LicenseRefused: the run's policy refuses the backend's env or the model.
        ValueError: as `fragment_jobs`.
    """
    profile = session.profile
    jobs, placement = fragment_jobs(fragment, placed, values)
    backend, call = placement.backend, jobs[0].call
    licensed = licenses_of(run, placement, call)
    try:
        env = packaged().open_env(backend, profile, placement.device)
    except Exception as error:
        error.from_load = True  # type: ignore[attr-defined]  # as a worker's failed load says it
        raise
    expected = service_of(backend, call.model)
    grid = BucketGrid.load_default()
    lookup = session.here or (ReusePolicy(run.reuse) is ReusePolicy.TOLERANT and run.verify == 0)
    made: list[tuple[JobCarry, Loader] | FaultRecord] = []
    for given, node, missing in zip(jobs, nodes, dropped, strict=True):
        job = replace(given, call=replace(given.call, service=expected))
        picked, unrecorded = keyed_formation(job, backend, grid)
        keyed = replace(placement, **request_components(backend, job.call.task, picked))
        gap = None if unrecorded is None else FaultRecord.gap_of(type(unrecorded).__name__, str(unrecorded))
        refused = job.clocks if isinstance(job.clocks, FaultRecord) else None
        failure = refused or gap or stale(job) or keyed_lock_fault(given.ref, node.task, env)
        if failure is not None:
            made.append(failure)
            continue
        decoder = job_decoder(job)
        context = job_context(keyed, env, expected, profile, job.call, decoder, *licensed, declared=not session.here)
        carry = JobCarry(
            job=replace(job, values={}),
            key_digest=node.checksum,
            placement=keyed,
            env=env,
            expected=expected,
            profile=profile,
            code_license=licensed[0],
            context=context,
            run=run,
            reads=read_records(job, missing, run.identity_policy),
            attempt=attempt,
            decoder=decoder,
            store=Path(session.store.path),
            work=session.work,
            inputs={port: inputs(job.call.inputs[port], value) for port, value in job.values.items()},
            lookup=lookup,
            units=next((u for kind in UNIT_KINDS if (u := job_units(job, kind)) is not None), None),
        )
        made.append((carry, Loader(backend, env, call.model, keyed.device, profile, expected)))
    return made


class PydraRunner:
    """Runs placed plans on a pool session: pydra's `GraphRunner` expands the graph and releases its jobs.

    `cancel_check_s` is how often the driver looks at a set cancel while it waits on the pool, and `no_progress_s` how
    long it waits on pool jobs that give no outcome (the profile's).
    """

    def __init__(self, *, profile: ExecutionProfile | None = None, work_dir: Path | None = None) -> None:
        """Run under `profile`, pydra's files under `work_dir` (`<run dir>/private/pydra`)."""
        self.profile = profile if profile is not None else ExecutionProfile.load()
        self.work_dir = work_dir

    def run_plan(  # noqa: PLR0913 - the plan and its session, then keyword-only run inputs
        self,
        placed: Plan,
        session: PoolSession,
        *,
        values: Mapping[InputIdentity, object],
        events: EventLog,
        store: SenselabStore | None = None,
        cancel: threading.Event | None = None,
    ) -> RunOutcome:
        """Run every job of `placed` on `session`'s pool, its graph inputs `values`, and return what became of each.

        Each job is first logged `queued` with its checksum when it is known before any job runs (`plan_keys`).

        A failed element fails only its descendants, which are reported `blocked`; every other element runs. A job
        sharing its key with another job of the run is that job's reuse, or its failure. A license refusal fails each
        job of its node and is not raised. Each job's `queued` (again when sent, with its key) and `finished`,
        `cache_hit` or `failed` event is appended to `events`. Once `cancel` is set no further job is sent, open jobs
        are withdrawn from the pool and logged `cancelled`, as are their readers, and the run raises `RunCancelled`.
        While it runs, `attempt_id()` is the attempt of `events`.

        Raises:
            ValueError: as `compile_plan`.
            OtherProfile: the plan was placed under another profile than the session's.
            RunCancelled: `cancel` was set before every job ran.
            QueueHeld: the pool held jobs of the run; they have no terminal event.
            NoProgress: the pool was not working for the run's open jobs for `pool.no_progress_s`.
            AllocationTooShort: the Slurm job this process runs in has too little time left to start a worker.
            WorkflowError: pydra errored a job no pool job failed.
            Exception: the first other error forming a node's jobs raised, after the run.
        """
        if placed.placement.profile_digest != session.profile.identity_digest():
            raise OtherProfile(placed.hash, "run it on a session of the profile it was placed under")
        with attempt_scope(events.attempt):
            return self._run_plan(placed, session, values, events, store, cancel)

    def _run_plan(  # noqa: PLR0913 - as `run_plan`
        self,
        placed: Plan,
        session: PoolSession,
        values: Mapping[InputIdentity, object],
        events: EventLog,
        store: SenselabStore | None,
        cancel: threading.Event | None,
    ) -> RunOutcome:
        run_dir = run_dir_of(placed.hash, session.run_root)
        if self.work_dir is None:
            private_dir(run_dir / PRIVATE_DIR)
        base = private_dir(self.work_dir if self.work_dir is not None else run_dir / PYDRA_DIR)
        root = private_dir(base / events.attempt)
        store = store if store is not None else SenselabStore(root)
        cancel = cancel if cancel is not None else threading.Event()
        pool = self.profile.pool
        driver = _Driver(
            placed, values, session, plan_config(placed), store, events, cancel, pool.cancel_check_s, pool.no_progress_s
        )
        keys = plan_keys(placed, driver.graph_inputs)
        for node, element in _record_elements(placed):
            driver.log("queued", node, element, key=keys.get((node, element)))
        with driver.ruled_out:
            driver.drive(compile_plan(placed, driver.graph_inputs))
        return _outcome(placed, driver)


def _outcome(placed: Plan, driver: _Driver) -> RunOutcome:
    """Return the run's outcome: each node's results, unrunnable and absent elements, in element order, and loops.

    A loop's nodes are those of the rounds it ran.
    """
    graph = placed.graph
    ran = {*driver.results, *driver.blocked, *driver.absent}
    nodes = [n.id for n in graph.nodes if n.id.split(PATH_SEPARATOR, 1)[0] not in graph.loops]
    nodes += sorted((n for n in ran if round_of(graph, n)[1] is not None), key=lambda n: (round_of(graph, n)[1], n))
    return RunOutcome(
        placed.hash,
        {n: tuple(r for _, r in sorted(driver.results.get(n, {}).items())) for n in nodes},
        {n: tuple(sorted(driver.blocked.get(n, ()))) for n in nodes},
        {n: dict(sorted(driver.absent.get(n, {}).items())) for n in nodes},
        {n: dict(sorted(ended.items())) for n, ended in sorted(driver.loops.items())},
    )


def run_plan(
    placed: Plan, session: PoolSession, *, values: Mapping[InputIdentity, object], events: EventLog
) -> RunOutcome:
    """Run `placed` on `session` with a `PydraRunner` under the plan's profile."""
    return PydraRunner(profile=placed.execution).run_plan(placed, session, values=values, events=events)
