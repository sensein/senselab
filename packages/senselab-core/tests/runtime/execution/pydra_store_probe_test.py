"""The vendored pydra's store, pool and bisection surfaces as senselab would call them.

Pool probes run one pydra `Worker` on a thread of this process against a `WarmPool` over a private `PortableStore`.
An entry "from elsewhere" is committed under an identity whose context names another host, so the pool's store
(reuse `any`) serves it across contexts. A probe pydra satisfies passes; one it lacks is a strict xfail naming its gap.
"""

import json
import os
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import attrs
import pytest
from senselab_core.testing.pools import POOL_PROFILE
from senselab_core.vendor.pydra.compose import python
from senselab_core.vendor.pydra.engine import job as job_module
from senselab_core.vendor.pydra.engine.job import Job
from senselab_core.vendor.pydra.engine.lease import LeaseSettings
from senselab_core.vendor.pydra.engine.portable.identity import PydraIdentityV2
from senselab_core.vendor.pydra.engine.portable.reuse import Hit
from senselab_core.vendor.pydra.engine.portable.store import Committed, PortableStore
from senselab_core.vendor.pydra.engine.submitter import Submitter
from senselab_core.vendor.pydra.utils.identity import task_record
from senselab_core.vendor.pydra.workers.pool import bisect as engine
from senselab_core.vendor.pydra.workers.pool import codec
from senselab_core.vendor.pydra.workers.pool.classes import WorkerClass
from senselab_core.vendor.pydra.workers.pool.faults import FaultRecord, attach, classify, fault_of
from senselab_core.vendor.pydra.workers.pool.pool import WarmPool
from senselab_core.vendor.pydra.workers.pool.settings import PoolSettings
from senselab_core.vendor.pydra.workers.pool.substrate import ExternalSubstrate
from senselab_core.vendor.pydra.workers.pool.worker import Worker

pytestmark = [pytest.mark.contract, pytest.mark.filterwarnings("ignore::UserWarning")]

REFUSE = "PYDRA_PROBE_REFUSE"
"""A marker path, set while the pool runs: `Plus` then writes it and raises for `SERVED`, so that job completes only
if it is served, and the marker shows whether it ran."""
SERVED = 1
"""The input whose entry the store holds before the pool runs."""
VALUES = (SERVED, 2, 3)


def _plus(x: int) -> int:
    marker = os.environ.get(REFUSE)
    if marker and x == SERVED:
        Path(marker).touch()
        raise RuntimeError(f"the job of {x} ran, and should have been served")
    return x + 1


def _plus_each(x: Sequence[int]) -> list[int]:
    return [_plus(v) for v in x]


Plus = python.define(_plus, version="1", name="Plus")
BatchedPlus = python.define(_plus, version="1", name="BatchedPlus", batched=_plus_each, batch=len(VALUES))


@attrs.frozen
class Elsewhere(PydraIdentityV2):  # type: ignore[misc]  # pydra is untyped
    """pydra's identity, with a context naming another host."""

    def context(self, job: Job, phase: Any) -> dict[str, Any]:  # noqa: ANN401 - a phase literal
        """Return pydra's context plus the other host's name."""
        return {**super().context(job, phase), "probe_host": "elsewhere"}


LEASE = LeaseSettings(
    stale_after=POOL_PROFILE.lease.stale_after_s,
    renew_fraction=POOL_PROFILE.lease.renew_fraction,
    attribute_delay=POOL_PROFILE.lease.attribute_delay_s,
    timeout=POOL_PROFILE.lease.wait_s,
)
"""The test pool profile's lease, for the store and the pool alike."""


def _store(root: Path, **given: Any) -> PortableStore:  # noqa: ANN401 - PortableStore's options
    """A private `PortableStore` at `root` under `LEASE`."""
    return PortableStore(root, trust="private", lease_settings=LEASE, **given)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A private store root."""
    where = tmp_path / "store"
    where.mkdir(mode=0o700)
    return where


def _commit(store: PortableStore, task: Any) -> Committed:  # noqa: ANN401 - a pydra task
    """Run `task` in this process into `store`; return what its commit published."""
    with Submitter(worker="debug", store=store, telemetry=False) as submitter:
        job = Job(task=task, submitter=submitter, name="plus")
        job.run()
        assert job.committed is not None
        return job.committed


def _ran_marker(root: Path) -> Path:
    """The file `Plus` writes beside `root` if it runs `SERVED` while the pool runs."""
    return root.parent / "served-job-ran"


def _pool_run(  # noqa: PLR0913 - the environment, roots, jobs and bound, then the reporting mode
    env: pytest.MonkeyPatch, root: Path, store: PortableStore, tasks: list[Any], hang_s: float, *, by_reference: bool
) -> dict[int, object]:
    """Submit `tasks` at once to a `WarmPool` beside `root` served by one worker thread; return outcomes by `x`.

    `Plus` refuses `SERVED` meanwhile.
    """
    env.setenv(REFUSE, str(_ran_marker(root)))
    settings = PoolSettings(lease=LEASE, poll_s=POOL_PROFILE.pool.poll_s, idle_polls=POOL_PROFILE.pool.idle_polls)
    cls = WorkerClass(name="cpu", device="cpu")
    pool = WarmPool(
        root.parent / "pool", [cls], ExternalSubstrate(), store=store, settings=settings, by_reference=by_reference
    )
    worker = Worker(pool.root, cls, settings=pool.settings)
    thread = threading.Thread(target=worker.run, name="probe-pool-worker")
    thread.start()
    outcomes: dict[int, object] = {}
    arrived = threading.Event()

    def report(job: Job, outcome: object) -> None:
        outcomes[job.task.x] = outcome
        if len(outcomes) == len(tasks):
            arrived.set()

    try:
        with Submitter(worker=pool, store=store, telemetry=False) as submitter:
            pool.bind(report)
            pool.submit([Job(task=t, submitter=submitter, name=f"plus{t.x}") for t in tasks])
            if not arrived.wait(hang_s):
                raise TimeoutError(f"the pool reported {sorted(outcomes)} of {len(tasks)} jobs")
            pool.unbind(report)
    finally:
        worker.stop.set()
        pool.close()
        thread.join(hang_s)
    return outcomes


def _value(outcome: object, store: PortableStore, task: Any) -> int | None:  # noqa: ANN401 - a pydra task
    """The `out` an outcome stands for: a `Committed` read through the store, a `Result` as given; None if errored."""
    if isinstance(outcome, Committed):
        with Submitter(worker="debug", store=store, telemetry=False) as submitter:
            result = store.read_committed(Job(task=task, submitter=submitter, name="plus"), outcome)
    else:
        result = outcome
    if result is None or getattr(result, "errored", True):
        return None
    return int(result.outputs.out)


def test_cross_context_entry_is_found_here(root: Path) -> None:
    """The coordinator's `find` serves an entry committed elsewhere, marked cross-context."""
    _commit(_store(root, identity=Elsewhere()), Plus(x=SERVED))
    store = _store(root, reuse="any")
    with Submitter(worker="debug", store=store, telemetry=False) as submitter:
        found = store.find(Job(task=Plus(x=SERVED), submitter=submitter, name="plus"))
    assert isinstance(found, Hit) and found.result.cross_context


@pytest.mark.parametrize("by_reference", [False, True])
def test_worker_serves_cross_context_entry_of_a_lone_job(
    monkeypatch: pytest.MonkeyPatch, root: Path, hang_s: float, *, by_reference: bool
) -> None:
    """A worker serves a lone job from an entry committed elsewhere, reported done, by reference or as a result."""
    _commit(_store(root, identity=Elsewhere()), Plus(x=SERVED))
    store = _store(root, reuse="any")
    outcomes = _pool_run(monkeypatch, root, store, [Plus(x=SERVED)], hang_s, by_reference=by_reference)
    assert not _ran_marker(root).exists()
    assert isinstance(outcomes[SERVED], Committed) is by_reference
    assert _value(outcomes[SERVED], store, Plus(x=SERVED)) == SERVED + 1


def test_worker_serves_own_context_entry_in_a_batched_call(
    monkeypatch: pytest.MonkeyPatch, root: Path, hang_s: float
) -> None:
    """A batched call serves a job whose entry its own context holds, and runs the others."""
    store = _store(root, reuse="any")
    _commit(store, BatchedPlus(x=SERVED))
    tasks = [BatchedPlus(x=x) for x in VALUES]
    outcomes = _pool_run(monkeypatch, root, store, tasks, hang_s, by_reference=True)
    assert not _ran_marker(root).exists()
    assert {x: _value(outcomes[x], store, BatchedPlus(x=x)) for x in VALUES} == {x: x + 1 for x in VALUES}


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="G-20: a batched cross-context serve reads as failed")
@pytest.mark.parametrize("by_reference", [False, True])
def test_worker_serves_cross_context_entry_in_a_batched_call(
    monkeypatch: pytest.MonkeyPatch, root: Path, hang_s: float, *, by_reference: bool
) -> None:
    """A batched call serves a job from an entry committed elsewhere, reported done with its value."""
    _commit(_store(root, identity=Elsewhere()), BatchedPlus(x=SERVED))
    store = _store(root, reuse="any")
    tasks = [BatchedPlus(x=x) for x in VALUES]
    outcomes = _pool_run(monkeypatch, root, store, tasks, hang_s, by_reference=by_reference)
    assert not _ran_marker(root).exists()
    assert {x: _value(outcomes[x], store, BatchedPlus(x=x)) for x in VALUES} == {x: x + 1 for x in VALUES}


@pytest.mark.xfail(strict=True, raises=TypeError, reason="G-18: find reads every member; no outputs=")
def test_find_reads_named_outputs_only(root: Path) -> None:
    """`find(job, outputs=())` serves a hit holding the context alone."""
    store = _store(root)
    _commit(store, Plus(x=SERVED))
    with Submitter(worker="debug", store=store, telemetry=False) as submitter:
        found = store.find(Job(task=Plus(x=SERVED), submitter=submitter, name="plus"), outputs=())
    assert isinstance(found, Hit)


@pytest.mark.xfail(strict=True, raises=TypeError, reason="G-19: read_committed reads whole; no outputs=")
def test_read_committed_reads_named_outputs_only(root: Path) -> None:
    """`read_committed(job, committed, outputs=())` reads the committed entry's context alone."""
    store = _store(root)
    committed = _commit(store, Plus(x=SERVED))
    with Submitter(worker="debug", store=store, telemetry=False) as submitter:
        store.read_committed(Job(task=Plus(x=SERVED), submitter=submitter, name="plus"), committed, outputs=())


@pytest.mark.xfail(strict=True, raises=AttributeError, reason="D-1: the store has no dry verdict")
def test_store_gives_a_dry_verdict(root: Path) -> None:
    """`verdict(job)` ranks the candidates as `find` does and records nothing."""
    store = _store(root)
    _commit(store, Plus(x=SERVED))
    with Submitter(worker="debug", store=store, telemetry=False) as submitter:
        store.verdict(Job(task=Plus(x=SERVED), submitter=submitter, name="plus"))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="G-21: no public job carriage without pickle")
def test_job_carriage_without_pickle_is_public() -> None:
    """The vendored pydra names how a job travels as JSON and how it moves to another submitter."""
    assert hasattr(codec, "job_fields") and hasattr(codec, "worker_job")
    assert hasattr(job_module.Job, "on")


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="E-5: a batched callable is recorded as py@1")
def test_batched_record_holds_no_py_digest() -> None:
    """A versioned task's batched callable enters its record by name and version, not as a `py@1` digest."""
    assert "py@1" not in json.dumps(task_record(BatchedPlus(x=SERVED)))


@pytest.mark.xfail(strict=True, raises=TypeError, reason="G-17: a worker class cannot require its memory")
def test_worker_class_can_require_memory() -> None:
    """A worker class can require its memory to be known at start."""
    WorkerClass(name="cpu", device="cpu", mem_required=True)


def _oom_call(resource: set[int], calls: list[list[int]]) -> Any:  # noqa: ANN401 - a call
    """A batched call over item ids: out of memory when it holds a `resource` item, else each id or its fault."""

    def call(items: list[int]) -> list[object]:
        calls.append(list(items))
        if resource & set(items):
            raise MemoryError(f"out of memory with {sorted(resource & set(items))}")
        return [ValueError(f"content {i}") if i < 0 else i for i in items]

    return call


def test_resource_fault_at_load_not_bisected() -> None:
    """A resource fault at a load inside a batched call is raised out after one call: nothing is split or retried."""
    calls: list[list[int]] = []

    def call(items: list[int]) -> list[object]:
        calls.append(list(items))
        error = MemoryError("out of memory loading the residency")
        raise attach(error, fault_of(error, "load", classify))

    with pytest.raises(MemoryError):
        engine.bisect([1, 2, 3, 4], call, classify=classify)
    assert calls == [[1, 2, 3, 4]]


def test_mixed_content_and_oom_request_resends_resource_items() -> None:
    """A call failing out of memory is halved until each resource item is alone; content and good items settle."""
    calls: list[list[int]] = []
    settled = engine.bisect([-1, 2, 3, 4], _oom_call({3}, calls), classify=classify)
    faults = [s.fault.kind if s.fault is not None else s.value for s in settled]
    assert faults == ["content", 2, "resource", 4]
    assert [s.fault for s in settled if s.fault is not None and s.fault.kind == "resource"] == [
        FaultRecord("resource", "MemoryError", "out of memory with [3]", "call", reason="oom")
    ]
    assert [3] in calls
