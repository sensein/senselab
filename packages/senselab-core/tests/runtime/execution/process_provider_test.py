# ruff: noqa: ANN401 - pydra types are imported at run time, so a handle and a group are typed Any
"""`senselab-worker@3` is pydra's `ProcessProvider`: the pool stops, measures and closes a worker's process group."""

import platform
import threading
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import senselab_core.runtime.fake_backend as fake
from lifecycle_probes_fixture import interpreter
from senselab_core.kernel.declare import Env
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution import warm
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.runtime.execution.providers import WORKER, Loader, Model, SenselabWorker, model_of
from senselab_core.runtime.execution.workers import WorkerLoadFailed
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.worker_client import WorkerClient, WorkerLost, WorkerOOMKilled
from senselab_core.testing.interpreter import source_tree_python
from senselab_worker.fake import FAULT_KEY

pytestmark = pytest.mark.contract

procgroup = pytest.importorskip("senselab_core.vendor.pydra.engine.procgroup")
resident = pytest.importorskip("senselab_core.vendor.pydra.engine.resident")
Worker = pytest.importorskip("senselab_core.vendor.pydra.workers.pool.worker").Worker
ProcessGroup, ProcessHandle = procgroup.ProcessGroup, procgroup.ProcessHandle
Device, Footprint, ResidentKey = resident.Device, resident.Footprint, resident.ResidentKey

REQUEST_S = 600.0
PROFILE = ExecutionProfile.load("laptop", {"devices": ["cpu"], "timeouts": {"request_s": REQUEST_S}})
ISOLATED = fake.FAKE.model_copy(update={"env": Env.isolated("fake")})
ENV = EnvHandle(source_tree_python(), platform.python_version(), "1" * 64, "2" * 64, None)
SPEC = Loader(ISOLATED, ENV, None, "cpu", PROFILE).spec
HANG = {FAULT_KEY: {"latency_s": 3600}}
"""Params that keep the fake worker in its request until its process is stopped."""
ITEM = [{"id": "a", "inputs": {}}]


@pytest.fixture
def stops(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Each `ProcessGroup.stop` call's group, in order; the stop itself runs."""
    called: list[Any] = []
    real = ProcessGroup.stop

    def recorded(self: Any, *args: float, **kwargs: float) -> None:
        called.append(self)
        real(self, *args, **kwargs)

    monkeypatch.setattr(ProcessGroup, "stop", recorded)
    return called


@pytest.fixture
def provider() -> SenselabWorker:
    """The worker provider."""
    return SenselabWorker()


@pytest.fixture
def handle(provider: SenselabWorker) -> Iterator[Any]:
    """The fake isolated backend loaded by the provider, resident in this process's set as a pool worker holds it."""
    rs = resident.process_set()
    key = ResidentKey("provider", WORKER, SPEC["id"])
    loaded = rs.get(key, lambda: provider.load(SPEC, Device()), close=provider.close, footprint=None)
    rs.release(key)
    yield loaded
    resident.close_process_set()
    assert loaded.group.members() == []


class _Pool:
    """The pool worker's call loop (`Worker._run_call`) and its stop (`Worker._stop_call`), over a stub claim."""

    _run_call = Worker._run_call
    _stop_call = Worker._stop_call
    _lost_claim = Worker._lost_claim

    def __init__(self, tmp_path: Path) -> None:
        self.settings = SimpleNamespace(lease=SimpleNamespace(renew_interval=0.05), drain_s=0.05)
        self._wake, self.stop = threading.Event(), threading.Event()
        self._lost: set[Path] = set()
        self._expired: set[Path] = set()
        self._warm: dict[object, object] = {}
        self.recycle: str | None = None
        self.claim = SimpleNamespace(lease=SimpleNamespace(token_dir=tmp_path, lost=None, prove=lambda: True))

    def _ping(self, interval: float) -> bool:  # noqa: ARG002 - no beater
        return False

    def _stop_warm_command(self) -> bool:
        return False

    def call(self, fn: Callable[[], object]) -> Any:  # noqa: ANN401 - pydra's private `_Call`
        return self._run_call(self.claim, SimpleNamespace(), fn=fn)


def test_load_returns_a_process_handle(handle: Any, provider: SenselabWorker) -> None:
    """`load` returns pydra's `ProcessHandle` over the worker's group; its client is the `Model` over that group."""
    assert isinstance(handle, ProcessHandle) and isinstance(handle.client, Model)
    assert isinstance(handle.client.worker, WorkerClient) and handle.client.worker.group is handle.group
    assert handle.group.members()
    [out] = handle.client.run(ITEM, {})
    assert "outputs" in out
    provider.close(handle)
    assert handle.group.members() == []


def test_lost_claim_stops_the_worker_process(handle: Any, stops: list[Any], tmp_path: Path) -> None:
    """A claim lost mid-call stops the worker's group through pydra's `_stop_call`, and the call ends `WorkerLost`."""
    pool = _Pool(tmp_path)
    pool.claim.lease.lost = "taken over"
    call = pool.call(lambda: handle.client.run(ITEM, HANG))
    assert call.lost and stops[0] is handle.group
    assert isinstance(call.error, WorkerLost) and handle.group.members() == []
    assert not any(isinstance(obj, ProcessHandle) for _, obj in resident.process_set().items())


def test_drain_stops_the_worker_process(handle: Any, stops: list[Any], tmp_path: Path) -> None:
    """At the end of a drain the pool stops the worker's group and abandons the call."""
    pool = _Pool(tmp_path)
    pool.stop.set()
    call = pool.call(lambda: handle.client.run(ITEM, HANG))
    assert call.abandoned and stops[0] is handle.group
    assert handle.group.members() == []


def test_measure_reports_device_bytes_by_pid(
    handle: Any, provider: SenselabWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`measure` sums the device bytes `gpu_memory_by_pid` reports for the group's own processes."""
    asked: list[list[int]] = []

    def held(pids: list[int]) -> dict[int, int]:
        asked.append(list(pids))
        return {pid: 2**20 for pid in pids}

    members = handle.group.members()
    with monkeypatch.context() as patched:
        patched.setattr(procgroup, "gpu_memory_by_pid", held)
        assert provider.measure(handle) == Footprint(device=len(members) * 2**20)
    assert asked == [members]


class _FakeTime:
    """`procgroup`'s `time`: a monotonic clock that moves only by `sleep`."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_close_waits_for_device_memory(
    handle: Any, provider: SenselabWorker, stops: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`close` stops the group, then polls the device until no stopped pid holds memory there."""
    known = set(handle.group.members())
    polls: list[tuple[int, set[int]]] = []

    def held(pids: list[int]) -> dict[int, int]:
        polls.append((len(stops), set(pids)))
        return {pids[0]: 1} if len(polls) < 3 else {}

    clock = _FakeTime()
    monkeypatch.setattr(procgroup, "gpu_memory_by_pid", held)
    monkeypatch.setattr(procgroup, "time", clock)
    provider.close(handle)
    assert len(polls) == 3 and all(stopped >= 1 and known <= pids for stopped, pids in polls)
    assert 0 < clock.now < provider.gpu_settle_timeout


def test_one_timer_bounds_a_call(handle: Any) -> None:
    """The client the provider builds has no request timeout: the pool's `call_timeout` alone bounds a call."""
    worker = model_of(handle).worker
    assert isinstance(worker, WorkerClient) and worker.request_timeout is None
    assert warm.settings(PROFILE, PROFILE.lease.attribute_delay_s).call_timeout == REQUEST_S


@pytest.mark.parametrize(("kills", "raised"), [(1, WorkerOOMKilled), (0, WorkerLost), (None, WorkerLost)])
def test_oom_read_from_the_handle(
    handle: Any, monkeypatch: pytest.MonkeyPatch, kills: int | None, raised: type[Exception]
) -> None:
    """A worker lost while the handle's `take_oom` counts a kill (of the process's baseline) is `WorkerOOMKilled`."""
    monkeypatch.setattr(procgroup, "process_baseline", lambda: SimpleNamespace(take=lambda: kills))
    with pytest.raises(raised):
        handle.client.run(ITEM, {FAULT_KEY: {"crash_after": 0}})


def _watching() -> bool:
    return any(t.name == "senselab-worker-exit" and t.is_alive() for t in threading.enumerate())


def test_close_stops_the_watcher_sends_the_stop_line_and_stops_within_the_profiles_graces(
    handle: Any, provider: SenselabWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`close` ends the exit watcher before any stop, sends the stop line, and stops the group in the profile's graces.

    The worker exits by itself (0), not by SIGTERM.
    """
    seen: list[tuple[bool, tuple[float, ...]]] = []
    real = ProcessGroup.stop

    def recorded(self: Any, *args: float) -> None:
        seen.append((_watching(), args))
        real(self, *args)

    monkeypatch.setattr(ProcessGroup, "stop", recorded)
    assert _watching()
    provider.close(handle)
    worker = PROFILE.worker
    [(watching, (term_s, kill_s)), *_] = seen
    assert not watching and term_s <= worker.stop_s and kill_s == worker.kill_s
    assert handle.group.proc.returncode == 0


def test_a_load_killed_for_memory_is_oom(
    tmp_path: Path, provider: SenselabWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker lost during its load while the OOM baseline counts a kill is `WorkerOOMKilled`, as its load's cause."""
    killed = iter([0, 1])
    monkeypatch.setattr(
        procgroup, "process_baseline", lambda: SimpleNamespace(take=lambda: next(killed, 0), reset=lambda: None)
    )
    dying = EnvHandle(str(interpreter(tmp_path, "exit 9")), platform.python_version(), "1" * 64, "2" * 64, None)
    with pytest.raises(WorkerLoadFailed) as failed:
        provider.load(Loader(ISOLATED, dying, None, "cpu", PROFILE).spec, Device())
    assert isinstance(failed.value.__cause__, WorkerOOMKilled)


DEAF = fake.FAKE.model_copy(update={"env": Env.isolated("fake"), "worker": "backends.deaf_to_stop_backend_fixture"})
"""The fake task's backend whose worker ignores its stop line until it is signalled."""
STOP_S = 1.0
"""A stop window short enough for a test to wait out in real time."""


def test_close_gives_a_worker_deaf_to_its_stop_line_its_stop_window(
    provider: SenselabWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A provider close sends the stop line and waits the worker's `stop_s` before the group's stop gets what is left.

    The worker ignores the line, so the stop window is spent and the group's term window is nothing.
    """
    profile = ExecutionProfile.load("laptop", {"devices": ["cpu"], "worker": {"stop_s": STOP_S}})
    env = EnvHandle(source_tree_python(), platform.python_version(), "1" * 64, "2" * 64, None)
    handle = provider.load(Loader(DEAF, env, None, "cpu", profile).spec, Device())
    assert not isinstance(handle, Model)
    seen: list[tuple[float, ...]] = []
    real = ProcessGroup.stop

    def recorded(self: Any, *args: float) -> None:
        seen.append(args)
        real(self, *args)

    monkeypatch.setattr(ProcessGroup, "stop", recorded)
    provider.close(handle)
    [(term_s, kill_s), *_] = seen
    assert term_s == 0.0 and kill_s == profile.worker.kill_s
    assert handle.group.members() == []


@pytest.mark.parametrize("fault", ["import", "interpreter"])
def test_a_worker_that_does_not_start_says_why_and_names_its_tool_and_env(
    fault: str, tmp_path: Path, provider: SenselabWorker
) -> None:
    """A module that cannot be imported, and an env whose Python is gone, whose folder is not shown."""
    backend, env = ISOLATED.model_copy(update={"worker": "no_such_module"}), ENV
    if fault == "interpreter":
        backend, env = ISOLATED, replace(ENV, python=str(tmp_path / "gone" / "python"))
    with pytest.raises(WorkerLoadFailed) as failed:
        provider.load(Loader(backend, env, None, "cpu", PROFILE).spec, Device())
    message = FaultRecord.from_pool(warm.classify(failed.value, "load").to_json(), "TaskError").message
    assert message.startswith(f"backend {ISOLATED.name!r} of {ISOLATED.task!r} in env 'fake': ")
    assert ("No module named 'no_such_module'" if fault == "import" else "FileNotFoundError") in message
    assert str(tmp_path) not in message
