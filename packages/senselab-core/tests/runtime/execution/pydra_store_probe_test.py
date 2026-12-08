"""The vendored pydra's store, pool and bisection surfaces as senselab would call them.

Pools take senselab's settings and worker class for `POOL_PROFILE` (`warm.settings`, `warm.worker_classes`). A
thread pool runs one pydra `Worker` on a thread of this process; a process pool starts workers with
`LocalSubstrate`, so a worker can be killed or its call expired. An entry "from elsewhere" is committed under an
identity whose context names another host, so the pool's store (reuse `any`) serves it across contexts. A probe
pydra satisfies passes; one it lacks is a strict xfail naming its gap.
"""

import importlib
import json
import os
import signal
import sys
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any

import attrs
import pytest
from senselab_core.runtime.execution import warm
from senselab_core.testing.pools import POOL_PROFILE
from senselab_core.vendor.pydra.engine.job import Job
from senselab_core.vendor.pydra.engine.portable.identity import PydraIdentityV2
from senselab_core.vendor.pydra.engine.portable.reuse import Hit, Verdict
from senselab_core.vendor.pydra.engine.portable.store import Committed, PortableStore
from senselab_core.vendor.pydra.engine.result import Result
from senselab_core.vendor.pydra.engine.runner import Failed
from senselab_core.vendor.pydra.engine.submitter import Submitter
from senselab_core.vendor.pydra.utils.hash import TaskFunction, hash_function
from senselab_core.vendor.pydra.utils.identity import task_record
from senselab_core.vendor.pydra.utils.resources import ComputeResources
from senselab_core.vendor.pydra.workers.pool.classes import WorkerClass
from senselab_core.vendor.pydra.workers.pool.pool import PoolJobFailed, WarmPool
from senselab_core.vendor.pydra.workers.pool.substrate import ExternalSubstrate, LocalSubstrate
from senselab_core.vendor.pydra.workers.pool.worker import Worker

pytestmark = [pytest.mark.contract, pytest.mark.filterwarnings("ignore::UserWarning")]

MODULE = "pydra_store_probe_tasks"
CONTROL = "PYDRA_PROBE_DIR"
"""The directory, named in the environment, through which a test steers the probe tasks by marker files."""
TASKS = """
import json
import os
import time
from pathlib import Path

from senselab_core.vendor.pydra.compose import python
from senselab_core.vendor.pydra.engine.resident import Provided

SERVED = 1
OOM = 3
HOLD_POLL_S = 0.05  # how often a held call looks for its release; a stub's hold, never a wait of the test


def _control():
    return Path(os.environ["PYDRA_PROBE_DIR"])


def _log(kind, what):
    with open(_control() / "log.jsonl", "a") as log:
        log.write(json.dumps([kind, what]) + "\\n")


def _plus(x: int) -> int:
    d = _control()
    if (d / "refuse").exists() and x == SERVED:
        (d / "ran").touch()
        raise RuntimeError(f"the job of {x} ran, and should have been served")
    if (d / "hold").exists() and not (d / "started").exists():
        (d / "started").write_text(str(os.getpid()))
        while not (d / "release").exists():
            time.sleep(HOLD_POLL_S)
    return x + 1


def _plus_each(x):
    return [_plus(v) for v in x]


Plus = python.define(_plus, version="1", name="Plus")
BatchedPlus = python.define(_plus, version="1", name="BatchedPlus", batched=_plus_each, batch=3)


def _pair(x: int):
    return x, -x


Pair = python.define(_pair, version="1", name="Pair", outputs={"a": int, "b": int})


class Starved:
    name = "probe_starved"

    def load(self, spec, device):
        _log("load", spec)
        raise MemoryError("out of memory loading the residency")

    def close(self, obj):
        pass

    def footprint(self, spec):
        return None

    def measure(self, obj):
        return None

    def version(self):
        return "1"


class Fine(Starved):
    name = "probe_fine"

    def load(self, spec, device):
        _log("load", spec)
        return spec


def _one(x):
    if x < 0:
        raise ValueError(f"content {x}")
    return x + 1


def _each(worker, x):
    _log("call", list(x))
    if OOM in x:
        raise MemoryError(f"out of memory with {OOM}")
    return [ValueError(f"content {v}") if v < 0 else v + 1 for v in x]


def starved(worker: Provided[object, "probe_starved"], x: int) -> int:
    return _one(x)


def fine(worker: Provided[object, "probe_fine"], x: int) -> int:
    return _one(x)


Starving = python.define(starved, version="1", name="Starving", batched=_each, batch=4)
Mixed = python.define(fine, version="1", name="Mixed", batched=_each, batch=4)
"""
"""The probe tasks, importable here and in a process pool's workers."""
SETTINGS = warm.settings(POOL_PROFILE, 0.0)
CALL_S = 2
"""A held job's declared time: its call passes this deadline, since a hold ends only when the test releases it."""
GRACE_S = 1.0
"""Seconds past a deadline before the beater kills an expired call: short, so the taker runs within the probe."""
VALUES = (1, 2, 3)


@attrs.frozen
class Elsewhere(PydraIdentityV2):  # type: ignore[misc]  # pydra is untyped
    """pydra's identity, with a context naming another host."""

    def context(self, job: Job, phase: Any) -> dict[str, Any]:  # noqa: ANN401 - a phase literal
        """Return pydra's context plus the other host's name."""
        return {**super().context(job, phase), "probe_host": "elsewhere"}


@pytest.fixture
def control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The marker directory the probe tasks read, named in this process's and its workers' environment."""
    where = tmp_path / "control"
    where.mkdir()
    monkeypatch.setenv(CONTROL, str(where))
    return where


@pytest.fixture
def tasks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, control: Path) -> ModuleType:  # noqa: ARG001 - its env
    """The probe task module, importable here and in a process pool's workers."""
    where = tmp_path / "tasks"
    where.mkdir()
    (where / f"{MODULE}.py").write_text(TASKS)
    monkeypatch.syspath_prepend(str(where))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(where), *filter(None, [os.environ.get("PYTHONPATH")])]))
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    return importlib.import_module(MODULE)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A private store root."""
    where = tmp_path / "store"
    where.mkdir(mode=0o700)
    return where


def _store(root: Path, **given: Any) -> PortableStore:  # noqa: ANN401 - PortableStore's options
    """A private `PortableStore` at `root` under senselab's lease settings."""
    return PortableStore(root, trust="private", lease_settings=SETTINGS.lease, **given)


def _cpu() -> WorkerClass:
    return next(c for c in warm.worker_classes(POOL_PROFILE) if c.name == "cpu")


def _job(task: Any, submitter: Submitter, resources: ComputeResources | None = None) -> Job:  # noqa: ANN401
    """A job of `task`; every job of one task class shares a name, as a node's do, so they share tickets."""
    return Job(task=task, submitter=submitter, name=type(task).__name__, resources=resources)


def _commit(store: PortableStore, task: Any) -> Committed:  # noqa: ANN401 - a pydra task
    """Run `task` in this process into `store`; return what its commit published."""
    with Submitter(worker="debug", store=store, telemetry=False) as submitter:
        job = _job(task, submitter)
        job.run()
        assert job.committed is not None
        return job.committed


def _elsewhere(root: Path, *tasks: Any) -> None:  # noqa: ANN401 - pydra tasks
    """Commit each of `tasks` into `root` under the identity of another host."""
    for task in tasks:
        _commit(_store(root, identity=Elsewhere()), task)


@contextmanager
def _thread_pool(
    root: Path, store: PortableStore, hang_s: float, *, by_reference: bool, providers: tuple[str, ...] = ()
) -> Iterator[WarmPool]:
    """A `WarmPool` beside `root`, served by one worker on a thread of this process."""
    cls = _cpu()
    pool = WarmPool(
        root.parent / "pool",
        [cls],
        ExternalSubstrate(),
        store=store,
        settings=SETTINGS,
        by_reference=by_reference,
        providers=list(providers),
    )
    worker = Worker(pool.root, cls, settings=pool.settings, providers=providers)
    thread = threading.Thread(target=worker.run, name="probe-pool-worker")
    thread.start()
    try:
        yield pool
    finally:
        worker.stop.set()
        pool.close()
        thread.join(hang_s)
        assert not thread.is_alive(), "the pool worker did not stop"


@contextmanager
def _process_pool(root: Path, store: PortableStore, hang_s: float) -> Iterator[WarmPool]:
    """A `WarmPool` beside `root` reporting by reference, whose workers are processes; killed after."""
    substrate = LocalSubstrate()
    settings = attrs.evolve(SETTINGS, timeout_grace=GRACE_S)
    pool = WarmPool(root.parent / "pool", [_cpu()], substrate, store=store, settings=settings, by_reference=True)
    try:
        yield pool
    finally:
        pool.close()
        for handle in substrate.handles:
            if handle.process is not None and handle.process.poll() is None:
                handle.process.kill()
                handle.process.wait(hang_s)


def _submit(  # noqa: PLR0913 - the pool, store, jobs and bound, then the in-flight steps
    pool: WarmPool,
    store: PortableStore,
    tasks: list[Any],
    hang_s: float,
    *,
    resources: ComputeResources | None = None,
    providers: tuple[object, ...] = (),
    during: Callable[[], None] | None = None,
) -> dict[int, Any]:
    """Submit `tasks` at once, run `during` while they are in flight, and return each outcome by its `x`."""
    outcomes: dict[int, Any] = {}
    arrived = threading.Event()

    def report(job: Job, outcome: object) -> None:
        outcomes[job.task.x] = outcome
        if len(outcomes) == len(tasks):
            arrived.set()

    with Submitter(worker=pool, store=store, telemetry=False, providers=list(providers)) as submitter:
        pool.bind(report)
        pool.submit([_job(t, submitter, resources) for t in tasks])
        if during is not None:
            during()
        if not arrived.wait(hang_s):
            raise TimeoutError(f"the pool reported {sorted(outcomes)} of {len(tasks)} jobs")
        pool.unbind(report)
    return outcomes


def _value(outcome: object, store: PortableStore, task: Any) -> int | None:  # noqa: ANN401 - a pydra task
    """The `out` an outcome stands for: a `Committed` read through the store, a `Result` as given; None if errored.

    Raises:
        RuntimeError: the outcome is neither (a `Failed` from a lost commit or deadline race), so it says nothing of
            how a served job is reported.
    """
    if not isinstance(outcome, Committed | Result):
        raise RuntimeError(f"lost race: the pool reported {outcome!r}, not a result")
    if isinstance(outcome, Committed):
        with Submitter(worker="debug", store=store, telemetry=False) as submitter:
            result = store.read_committed(_job(task, submitter), outcome)
    else:
        result = outcome
    if result is None or getattr(result, "errored", True):
        return None
    return int(result.outputs.out)


def _values(outcomes: Mapping[int, object], store: PortableStore, task_class: Any) -> dict[int, int | None]:  # noqa: ANN401
    return {x: _value(o, store, task_class(x=x)) for x, o in outcomes.items()}


def _log(control: Path) -> list[list[Any]]:
    path = control / "log.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _wait_started(control: Path, hang_s: float) -> int:
    """The pid of the process whose held call started, once it has."""
    started = control / "started"
    done = threading.Event()
    for _ in range(int(hang_s / SETTINGS.poll_s)):
        if started.exists() and started.read_text():
            return int(started.read_text())
        done.wait(SETTINGS.poll_s)
    raise TimeoutError("the held call did not start")


def _once_started(control: Path, root: Path, hang_s: float, *tasks: Any) -> Callable[[], None]:  # noqa: ANN401
    """A step that waits for the held call to start, then commits `tasks` elsewhere."""

    def step() -> None:
        _wait_started(control, hang_s)
        _elsewhere(root, *tasks)

    return step


def test_cross_context_entry_is_found_here(tasks: ModuleType, root: Path) -> None:
    """The coordinator's `find` serves an entry committed elsewhere, marked cross-context."""
    _elsewhere(root, tasks.Plus(x=tasks.SERVED))
    store = _store(root, reuse="any")
    with Submitter(worker="debug", store=store, telemetry=False) as submitter:
        found = store.find(_job(tasks.Plus(x=tasks.SERVED), submitter))
    assert isinstance(found, Hit) and found.result.cross_context


@pytest.mark.parametrize("by_reference", [False, True])
def test_worker_serves_cross_context_entry_of_a_lone_job(
    tasks: ModuleType, control: Path, root: Path, hang_s: float, *, by_reference: bool
) -> None:
    """A lone job's normal run serves an entry committed elsewhere, reported done, by reference or as a result."""
    _elsewhere(root, tasks.Plus(x=tasks.SERVED))
    (control / "refuse").touch()
    store = _store(root, reuse="any")
    with _thread_pool(root, store, hang_s, by_reference=by_reference) as pool:
        outcomes = _submit(pool, store, [tasks.Plus(x=tasks.SERVED)], hang_s)
    assert not (control / "ran").exists()
    assert isinstance(outcomes[tasks.SERVED], Committed) is by_reference
    assert _values(outcomes, store, tasks.Plus) == {tasks.SERVED: tasks.SERVED + 1}


def test_worker_serves_own_context_entry_in_a_batched_call(
    tasks: ModuleType, control: Path, root: Path, hang_s: float
) -> None:
    """A batched call serves a job whose entry its own context holds, and runs the others."""
    store = _store(root, reuse="any")
    _commit(store, tasks.BatchedPlus(x=tasks.SERVED))
    (control / "refuse").touch()
    with _thread_pool(root, store, hang_s, by_reference=True) as pool:
        outcomes = _submit(pool, store, [tasks.BatchedPlus(x=x) for x in VALUES], hang_s)
    assert not (control / "ran").exists()
    assert _values(outcomes, store, tasks.BatchedPlus) == {x: x + 1 for x in VALUES}


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="G-20: a batched call's cross-context serve fails")
@pytest.mark.parametrize("by_reference", [False, True])
def test_worker_serves_cross_context_entry_in_a_batched_call(
    tasks: ModuleType, control: Path, root: Path, hang_s: float, *, by_reference: bool
) -> None:
    """A batched call serves a job from an entry committed elsewhere, reported done with its value."""
    _elsewhere(root, tasks.BatchedPlus(x=tasks.SERVED))
    (control / "refuse").touch()
    store = _store(root, reuse="any")
    with _thread_pool(root, store, hang_s, by_reference=by_reference) as pool:
        outcomes = _submit(pool, store, [tasks.BatchedPlus(x=x) for x in VALUES], hang_s)
    assert not (control / "ran").exists()
    assert _values(outcomes, store, tasks.BatchedPlus) == {x: x + 1 for x in VALUES}


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="G-20: a taker's cross-context serve after a loss fails")
def test_takeover_serves_cross_context_entry_of_a_lost_lone_job(
    tasks: ModuleType, control: Path, root: Path, hang_s: float
) -> None:
    """A lone job whose worker is killed mid-call is served, on takeover, from an entry committed elsewhere."""
    (control / "hold").touch()
    store = _store(root, reuse="any")

    def lose_the_holder() -> None:
        pid = _wait_started(control, hang_s)
        _elsewhere(root, tasks.Plus(x=tasks.SERVED))
        os.kill(pid, signal.SIGKILL)

    try:
        with _process_pool(root, store, hang_s) as pool:
            outcomes = _submit(pool, store, [tasks.Plus(x=tasks.SERVED)], hang_s, during=lose_the_holder)
    finally:
        (control / "release").touch()
    assert _values(outcomes, store, tasks.Plus) == {tasks.SERVED: tasks.SERVED + 1}


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="G-20: an expired lone job's cross-context serve fails")
def test_expired_lone_job_serves_cross_context_entry(
    tasks: ModuleType, control: Path, root: Path, hang_s: float
) -> None:
    """A lone job whose call passes its deadline is served from an entry committed elsewhere meanwhile."""
    (control / "hold").touch()
    store = _store(root, reuse="any")
    try:
        with _process_pool(root, store, hang_s) as pool:
            outcomes = _submit(
                pool,
                store,
                [tasks.Plus(x=tasks.SERVED)],
                hang_s,
                resources=ComputeResources(time=CALL_S),
                during=_once_started(control, root, hang_s, tasks.Plus(x=tasks.SERVED)),
            )
    finally:
        (control / "release").touch()
    assert _values(outcomes, store, tasks.Plus) == {tasks.SERVED: tasks.SERVED + 1}


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="G-20: an expired call's cross-context serves fail")
def test_expired_batched_call_serves_cross_context_entries(
    tasks: ModuleType, control: Path, root: Path, hang_s: float
) -> None:
    """Jobs of a batched call that passes its deadline are served from entries committed elsewhere meanwhile."""
    (control / "hold").touch()
    store = _store(root, reuse="any")
    pair = VALUES[:2]
    try:
        with _process_pool(root, store, hang_s) as pool:
            outcomes = _submit(
                pool,
                store,
                [tasks.BatchedPlus(x=x) for x in pair],
                hang_s,
                resources=ComputeResources(time=CALL_S),
                during=_once_started(control, root, hang_s, *(tasks.BatchedPlus(x=x) for x in pair)),
            )
    finally:
        (control / "release").touch()
    assert _values(outcomes, store, tasks.BatchedPlus) == {x: x + 1 for x in pair}


def _reads(monkeypatch: pytest.MonkeyPatch, store: PortableStore) -> list[frozenset[str] | None]:
    """Record the outputs each entry read of `store`'s format names (None: every output)."""
    seen: list[frozenset[str] | None] = []
    bound = type(store.format)
    original = bound.read

    def read(self: Any, *args: Any, outputs: Any = None, **kwargs: Any) -> Any:  # noqa: ANN401 - pydra's read
        seen.append(None if outputs is None else frozenset(outputs))
        return original(self, *args, outputs=outputs, **kwargs)

    monkeypatch.setattr(bound, "read", read)
    return seen


@pytest.mark.xfail(strict=True, raises=TypeError, reason="G-18: find reads every member; no outputs=")
def test_find_reads_named_outputs_only(tasks: ModuleType, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`find(job, outputs=())` serves a hit while opening no output member of the entry."""
    store = _store(root)
    _commit(store, tasks.Pair(x=tasks.SERVED))
    reads = _reads(monkeypatch, store)
    with Submitter(worker="debug", store=store, telemetry=False) as submitter:
        found = store.find(_job(tasks.Pair(x=tasks.SERVED), submitter), outputs=())
    assert isinstance(found, Hit)
    assert reads and set(reads) == {frozenset()}


@pytest.mark.xfail(strict=True, raises=TypeError, reason="G-19: read_committed reads whole; no outputs=")
def test_read_committed_reads_named_outputs_only(
    tasks: ModuleType, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`read_committed(job, committed, outputs=("a",))` opens and returns output `a` alone."""
    store = _store(root)
    committed = _commit(store, tasks.Pair(x=tasks.SERVED))
    reads = _reads(monkeypatch, store)
    with Submitter(worker="debug", store=store, telemetry=False) as submitter:
        result = store.read_committed(_job(tasks.Pair(x=tasks.SERVED), submitter), committed, outputs=("a",))
    assert reads and set(reads) == {frozenset({"a"})}
    assert result.outputs == {"a": tasks.SERVED}


def _tree(root: Path) -> dict[str, int]:
    return {str(p.relative_to(root)): p.stat().st_mtime_ns for p in sorted(root.rglob("*"))}


@pytest.mark.xfail(strict=True, raises=AttributeError, reason="D-1: the store has no dry verdict")
def test_store_gives_a_dry_verdict(tasks: ModuleType, root: Path) -> None:
    """`verdict(job)` answers `SERVE` with the stored candidate and writes nothing under the root."""
    store = _store(root)
    _commit(store, tasks.Plus(x=tasks.SERVED))
    before = _tree(root)
    with Submitter(worker="debug", store=store, telemetry=False) as submitter:
        verdict, candidate = store.verdict(_job(tasks.Plus(x=tasks.SERVED), submitter))
    assert verdict is Verdict.SERVE and candidate is not None
    assert _tree(root) == before


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="E-5: a batched callable is recorded as py@1, not as code"
)
def test_batched_record_names_the_callable(tasks: ModuleType) -> None:
    """A versioned task's batched callable is recorded as code: the hash of its `TaskFunction` under that version."""
    batched = task_record(tasks.BatchedPlus(x=tasks.SERVED))["task"]["batched"]
    assert batched == f"code@1:{hash_function(TaskFunction(tasks._plus_each, version='1'))}"


@pytest.mark.xfail(strict=True, raises=TypeError, reason="G-17: a worker class cannot require its memory")
def test_worker_class_can_require_memory() -> None:
    """A worker class can require its memory to be known at start."""
    assert attrs.evolve(_cpu(), mem_required=True).mem_required


def test_resource_fault_at_load_not_bisected(tasks: ModuleType, control: Path, root: Path, hang_s: float) -> None:
    """A batched class whose residency runs out of memory at load is loaded once, and every job fails on it."""
    store = _store(root)
    jobs = [tasks.Starving(worker="spec", x=x) for x in (1, 2, 4, 5)]
    with _thread_pool(root, store, hang_s, by_reference=False, providers=(f"{MODULE}:Starved",)) as pool:
        outcomes = _submit(pool, store, jobs, hang_s, providers=(tasks.Starved(),))
    assert _log(control) == [["load", "spec"]]
    faults = [o.error.fault for o in outcomes.values() if isinstance(getattr(o, "error", None), PoolJobFailed)]
    assert len(faults) == len(jobs)
    assert {(f["kind"], f["type"], f["phase"]) for f in faults} == {("resource", "Unplaceable", "load")}


def test_mixed_content_and_oom_request_resends_resource_items(
    tasks: ModuleType, control: Path, root: Path, hang_s: float
) -> None:
    """A batched call out of memory is halved until its resource item is alone; content and good items settle."""
    store = _store(root)
    xs = (-1, 2, tasks.OOM, 4)
    with _thread_pool(root, store, hang_s, by_reference=False, providers=(f"{MODULE}:Fine",)) as pool:
        outcomes = _submit(
            pool, store, [tasks.Mixed(worker="spec", x=x) for x in xs], hang_s, providers=(tasks.Fine(),)
        )
    assert [what for kind, what in _log(control) if kind == "call"] == [
        list(xs),
        [-1, 2],
        [tasks.OOM, 4],
        [tasks.OOM],
        [4],
    ]
    oom = outcomes[tasks.OOM]
    assert isinstance(getattr(oom, "error", None), PoolJobFailed)
    assert (oom.error.fault["kind"], oom.error.fault["type"]) == ("resource", "ResourceExhausted")
    assert getattr(outcomes[-1], "errored", False) is True
    assert {x: int(outcomes[x].outputs.out) for x in (2, 4)} == {2: 3, 4: 5}


def test_a_failed_outcome_is_an_error_not_a_missing_value(tasks: ModuleType, root: Path) -> None:
    """A `Failed` outcome (a lost race, a crash) raises instead of reading as an unserved job."""
    with pytest.raises(RuntimeError, match="lost race"):
        _value(Failed(PoolJobFailed("the call passed its deadline", {})), _store(root), tasks.Plus(x=tasks.SERVED))
