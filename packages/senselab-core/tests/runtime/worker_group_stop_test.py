"""A worker's process group: its stop under interruption, concurrency and a deaf worker, its orphans, its exit."""

import gc
import json
import logging
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from lease_clock_fixture import Called, ManualClock
from senselab_core.runtime.execution.providers import SupervisedGroup, open_worker
from senselab_core.runtime.execution.supervisor import Supervisor
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.worker_client import ShutdownGraces, WorkerTimeout
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.processes import alive
from senselab_core.testing.waits import until
from senselab_worker.fake import FAULT_KEY

FAKE = "senselab_worker.fake"
PYTHON = source_tree_python()
ProcessGroup = pytest.importorskip("senselab_core.vendor.pydra.engine.procgroup").ProcessGroup
pytestmark = pytest.mark.usefixtures("no_leaked_processes")


def _interrupted_stops(monkeypatch: pytest.MonkeyPatch, times: int) -> None:
    """Make the first `times` stops of a process group raise `SystemExit` before stopping it, as a handler might."""
    real = ProcessGroup.stop
    calls = [0]

    def stop(group: object, *args: float) -> None:
        calls[0] += 1
        if calls[0] <= times:
            raise SystemExit(1)
        real(group, *args)

    monkeypatch.setattr(ProcessGroup, "stop", stop)


@pytest.mark.logic
@pytest.mark.xfail(
    strict=True,
    reason="upstream: pydra's ProcessGroup.stop marks the group stopped though interrupted (procgroup.py:247-254)",
)
def test_an_interruption_inside_the_groups_stop_still_reaps_its_leader(
    array_parent: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`SystemExit` inside the group's own stop: the client's finishing pass still reaps the leader."""
    client = open_worker(PYTHON, FAKE, init={}, array_parent=array_parent)
    real = ProcessGroup._wait_all_gone
    calls = [0]

    def interrupted(group: object, timeout: float) -> bool:
        calls[0] += 1
        if calls[0] == 1:
            raise SystemExit(1)
        return bool(real(group, timeout))

    monkeypatch.setattr(ProcessGroup, "_wait_all_gone", interrupted)
    with pytest.raises(SystemExit):
        client.close()
    assert calls[0] >= 1 and not client.array_dir.exists()
    assert client.returncode is not None


@pytest.mark.logic
def test_collecting_a_client_whose_shutdown_was_cut_short_finishes_it(
    array_parent: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A client whose close and finishing pass were both interrupted is finished when it is collected."""
    box = [open_worker(PYTHON, FAKE, init={}, array_parent=array_parent)]
    group, array_dir = box[0].group, box[0].array_dir
    _interrupted_stops(monkeypatch, times=2)
    monkeypatch.setattr(logging.getLogger("senselab_core.runtime.worker_client"), "disabled", True)
    with pytest.raises(SystemExit):
        box[0].close()
    assert array_dir.exists()
    monkeypatch.undo()
    box.clear()
    gc.collect()
    assert not array_dir.exists() and group.members() == [] and group.proc.returncode is not None


@pytest.mark.logic
def test_a_close_called_inside_close_returns(
    array_parent: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A `close()` on the thread already closing the client, as from a signal handler, returns at once.

    It takes no lock the outer close holds, so nothing waits out a bound and nothing is logged; the outer close ends.
    """
    client = open_worker(PYTHON, FAKE, init={}, array_parent=array_parent)
    real = ProcessGroup.stop
    nested: list[bool] = []

    def stop(group: object, *args: float) -> None:
        client.close()
        nested.append(client.array_dir.exists())
        real(group, *args)

    monkeypatch.setattr(ProcessGroup, "stop", stop)
    with caplog.at_level(logging.WARNING):
        client.close()
    assert nested == [True] and caplog.text == ""
    assert client.group.members() == [] and not client.array_dir.exists()


ESCAPING = "backends.escaping_backend_fixture"
"""A backend that leaves, per request, a forked member in its group and a `setsid` escapee whose parent has exited."""
SUBREAPER = sys.platform == "linux"
"""Whether the group's leader adopts an escapee (pydra's lifeline shim is a subreaper on Linux alone)."""


def _end(pids: list[int]) -> None:
    for pid in pids:
        if alive(pid):
            os.kill(pid, signal.SIGKILL)


@pytest.mark.contract
def test_a_workers_member_and_its_adopted_escapee_are_stopped_with_it(
    array_parent: Path, backends_importable: None
) -> None:
    """`close()` stops the worker's forked member and, where the leader adopts it, its `setsid` escapee."""
    client = open_worker(PYTHON, ESCAPING, init={}, array_parent=array_parent)
    member, escapee = client.run([{"id": "a", "inputs": {}}], {})[0]["outputs"]["pids"]
    try:
        client.close()
        assert not alive(member) and alive(escapee) is not SUBREAPER
    finally:
        _end([member, escapee])


_OWNER = """
import json, sys, time
from senselab_core.runtime.execution.providers import open_worker

client = open_worker(sys.argv[1], sys.argv[2], init={})
member, escapee = client.run([{"id": "a", "inputs": {}}], {})[0]["outputs"]["pids"]
print(json.dumps([client.group.pid, member, escapee]), flush=True)
time.sleep(3600)
"""


@pytest.mark.contract
def test_an_owner_sigkill_takes_the_workers_group_with_it(backends_importable: None, tier_bound: float) -> None:
    """A SIGKILL of the client's process ends the worker's group by its lifeline; where adopted, its escapee too."""
    owner = subprocess.Popen(
        [sys.executable, "-c", _OWNER, str(PYTHON), ESCAPING],
        stdout=subprocess.PIPE,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert owner.stdout is not None
    pids: list[int] = []
    try:
        leader, member, escapee = pids = json.loads(owner.stdout.readline())
        assert alive(leader) and alive(member)
        owner.kill()
        owner.wait()
        until(lambda: not alive(leader) and not alive(member), "the group is gone", poll_s=0.05, hang_s=tier_bound)
        assert alive(escapee) is not SUBREAPER
    finally:
        owner.kill()
        owner.wait()
        owner.stdout.close()
        _end(pids)


class _UnreadablePids:
    """Every read of a process's start time fails, as a starved `ps` or an unreadable `/proc` does."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.failed = 0
        real_popen, real_listdir, real_open = subprocess.Popen, os.listdir, open
        reads = self

        class Popen(real_popen):  # type: ignore[valid-type, misc]
            def __init__(self, args: Any, *rest: Any, **kwargs: Any) -> None:  # noqa: ANN401
                if isinstance(args, list | tuple) and args and Path(str(args[0])).name == "ps":
                    reads.failed += 1
                    raise OSError(11, "Resource temporarily unavailable")
                super().__init__(args, *rest, **kwargs)

        def listdir(path: Any = ".") -> list[str]:  # noqa: ANN401
            if str(path) == "/proc":
                reads.failed += 1
                raise OSError(11, "Resource temporarily unavailable")
            return real_listdir(path)

        def opened(path: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            name = str(path)
            if name.startswith("/proc/") and name.endswith("/stat") and name != "/proc/self/stat":
                reads.failed += 1
                raise OSError(11, "Resource temporarily unavailable")
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr(subprocess, "Popen", Popen)
        monkeypatch.setattr(os, "listdir", listdir)
        monkeypatch.setattr("builtins.open", opened)


QUICK_LOOKS = ExecutionProfile.packaged().worker.model_copy(update={"exit_poll_s": 0.01})
"""Worker settings that look for the worker's exit every hundredth of a second."""


@pytest.mark.logic
def test_a_failed_pid_read_does_not_end_a_live_request(array_parent: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """While every read of the worker's start time fails, a request still answers: unknown is not gone."""
    client = open_worker(PYTHON, FAKE, init={}, array_parent=array_parent, settings=QUICK_LOOKS)
    try:
        reads = _UnreadablePids(monkeypatch)
        [out] = client.run([{"id": "a", "inputs": {}}], {FAULT_KEY: {"latency_s": 0.5}})
        monkeypatch.undo()
        assert "outputs" in out and reads.failed > 0
    finally:
        monkeypatch.undo()
        client.close()


DEAF = "backends.deaf_to_stop_backend_fixture"
"""A backend whose worker ignores its stop line and end of file until it is signalled."""


@pytest.mark.logic
def test_close_of_a_worker_deaf_to_its_stop_line_keeps_within_bound(
    array_parent: Path,
    backends_importable: None,
    lease_clock: Callable[..., ManualClock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On the test clock: the stop line, the worker's whole `stop` window, then the group's stop with what is left.

    The group's term window is `stop` less the clock time spent before it, and the clock time with the term and kill
    windows stays within `bound`.
    """
    graces = ShutdownGraces(stop=8.0, kill=3.0, join=2.0)
    clock = lease_clock(spends="park")
    client = open_worker(PYTHON, DEAF, init={}, array_parent=array_parent, graces=graces, clock=clock)
    events: list[tuple[str, float, tuple[float, ...]]] = []
    real_wait, real_stop = clock.wait, ProcessGroup.stop

    def waited(event: threading.Event, timeout: float) -> bool:
        events.append(("wait", clock.now(), (timeout,)))
        return bool(real_wait(event, timeout))

    def stopped(group: object, *args: float) -> None:
        events.append(("stop", clock.now(), args))
        real_stop(group, *args)

    monkeypatch.setattr(clock, "wait", waited)
    monkeypatch.setattr(ProcessGroup, "stop", stopped)
    began = clock.now()
    call = Called(client.close, hang_s=clock.hang_s)
    clock.drive(call.thread, graces.join)
    call.result()
    kinds = [kind for kind, _, _ in events]
    first_stop = kinds.index("stop")
    assert kinds[0] == "wait" and events[0][2] == (graces.stop,) and first_stop > 0
    _, at, (term_s, kill_s) = events[first_stop]
    assert term_s == max(graces.stop - (at - began), 0.0) and kill_s == graces.kill
    assert (clock.now() - began) + term_s + kill_s <= graces.bound


@pytest.mark.contract
@pytest.mark.skipif(not SUBREAPER, reason="only an entered supervisor on Linux adopts another session's children")
def test_a_worker_group_is_refused_under_an_adopting_supervisor(array_parent: Path) -> None:
    """An entered, adopting supervisor would take a worker's group for an orphan; starting one there is refused."""
    with Supervisor() as sup, pytest.raises(SupervisedGroup):
        assert sup.adopting
        open_worker(PYTHON, FAKE, init={}, array_parent=array_parent)


class _Announcing:
    """A lock that sets `entered` when thread `name` asks for it, before it waits for it."""

    def __init__(self, lock: Any, entered: threading.Event, name: str) -> None:  # noqa: ANN401 - the group's lock
        self._lock, self._entered, self._name = lock, entered, name

    def __enter__(self) -> object:
        if threading.current_thread().name == self._name:
            self._entered.set()
        return self._lock.__enter__()

    def __exit__(self, *exc: object) -> None:
        self._lock.__exit__(*exc)


@pytest.mark.logic
def test_concurrent_stops_of_one_group_run_one_stop_and_reap_its_leader(
    array_parent: Path, tier_bound: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two threads stopping one worker group run one stop at a time, and the leader is reaped.

    The second asks for the group's lock while the first holds it, then runs only after the first is done; pydra's stop
    never runs twice at once.
    """
    client = open_worker(PYTHON, FAKE, init={}, array_parent=array_parent)
    group: Any = client.group  # a `SerialGroup`, whose lock the test wraps
    entered = threading.Event()
    monkeypatch.setattr(group, "_serial", _Announcing(group._serial, entered, "second"))  # noqa: SLF001 - the lock seam
    inside: list[str] = []
    overlap: list[bool] = []
    first_in, release = threading.Event(), threading.Event()
    real = ProcessGroup.stop

    def recorded(self: object, *args: float) -> None:
        inside.append(threading.current_thread().name)
        overlap.append(len(inside) > 1)
        if threading.current_thread().name == "first":
            first_in.set()
            release.wait(tier_bound)
        try:
            real(self, *args)
        finally:
            inside.pop()

    monkeypatch.setattr(ProcessGroup, "stop", recorded)
    stops = [threading.Thread(target=group.stop, args=(1.0, 1.0), name=name) for name in ("first", "second")]
    stops[0].start()
    assert first_in.wait(tier_bound)
    stops[1].start()
    until(lambda: entered.is_set() or len(inside) > 1, "the second stop asks for the lock", poll_s=0.01)
    release.set()
    for thread in stops:
        thread.join(tier_bound)
    assert overlap == [False, False] and group.proc.returncode is not None
    client.close()


TIMEOUT_S = 6.0
"""A request timeout on the test clock, which the test reaches by advancing it."""


@pytest.mark.logic
def test_a_timed_out_call_gives_the_group_what_is_left_of_its_stop_window(
    array_parent: Path, lease_clock: Callable[..., ManualClock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A discard stop gives the group the stop window less the clock time spent before its stop: more than nothing.

    A discard sends no stop line and waits for no exit first.
    """
    graces = ShutdownGraces(stop=8.0, kill=3.0, join=2.0)
    clock = lease_clock(spends="park")
    client = open_worker(
        PYTHON, FAKE, init={}, array_parent=array_parent, request_timeout=TIMEOUT_S, graces=graces, clock=clock
    )
    stops: list[tuple[float, tuple[float, ...]]] = []
    real = ProcessGroup.stop

    def recorded(group: object, *args: float) -> None:
        stops.append((clock.now(), args))
        real(group, *args)

    monkeypatch.setattr(ProcessGroup, "stop", recorded)
    began = clock.now()
    call = Called(lambda: client.run([{"id": "a", "inputs": {}}], {FAULT_KEY: {"latency_s": 60}}), hang_s=clock.hang_s)
    assert clock.parked(call.thread)
    clock.advance(TIMEOUT_S)
    clock.drive(call.thread, graces.join / 4)
    with pytest.raises(WorkerTimeout):
        call.result()
    [(at, (term_s, kill_s)), *_] = stops
    spent = at - (began + TIMEOUT_S)
    assert term_s == pytest.approx(graces.stop - spent) and term_s > 0 and kill_s == graces.kill
    client.close()
