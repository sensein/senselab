"""The supervisor: the groups it launches and their orphans are adopted, reaped and killed with it, or by its keeper."""

import os
import signal
import stat
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from lease_clock_fixture import ManualClock
from senselab_core.runtime.execution.supervisor import (
    KEEPER,
    Keeper,
    Supervisor,
    adopting,
    packaged_settings,
    subreaper_supported,
)
from senselab_core.runtime.hardware import read_start_time

SETTLE_S = 10.0
SLEEPER = "import threading; threading.Event().wait()"
FORK_THEN_SLEEP = (
    "import os, sys, threading\nchild = os.fork()\nif child:\n    print(child, flush=True)\nthreading.Event().wait()\n"
)

linux_only = pytest.mark.skipif(not subreaper_supported(), reason="a subreaper and its children list are Linux-only")


def _not_my_child(pid: int) -> bool:
    try:
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except ChildProcessError:
        return True
    return False


@pytest.mark.contract
def test_leaving_a_supervisor_kills_its_groups(lease_clock: Callable[..., ManualClock]) -> None:
    """Every group launched through a supervisor, and not yet released, is SIGKILLed and reaped when it is left."""
    with Supervisor(subreaper=False, clock=lease_clock(spends=False)) as sup:
        leader = sup.popen([sys.executable, "-c", SLEEPER])
    assert leader.returncode == -signal.SIGKILL


def _exited(pid: int) -> bool:
    return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None


@linux_only
@pytest.mark.contract
def test_released_leader_keeps_its_exit_status(lease_clock: Callable[..., ManualClock]) -> None:
    """A leader released while the reaper runs is never reaped by it: its `Popen` reads -9."""
    clock = lease_clock(spends=False)
    with Supervisor(poll_s=0.001, clock=clock) as sup:
        for _ in range(20):
            leader = sup.popen([sys.executable, "-c", SLEEPER])
            leader.kill()
            clock.until(lambda: _exited(leader.pid), "the leader has exited")
            sup.released(leader.pid)
            sup.reap()
            assert leader.wait() == -signal.SIGKILL


@pytest.mark.contract
def test_keeper_kills_only_groups_it_still_owns() -> None:
    """At its end the keeper SIGKILLs a recorded group whose leader has the recorded start time, never another."""
    owned = subprocess.Popen([sys.executable, "-c", SLEEPER], start_new_session=True)
    reused = subprocess.Popen([sys.executable, "-c", SLEEPER], start_new_session=True)
    try:
        keeper = Keeper()
        keeper.record("+", "g", owned.pid, read_start_time(owned.pid, keeper.settings.start_time_probe_s))
        keeper.record("+", "g", reused.pid, start="another-start")
        keeper.stop(SETTLE_S)
        assert owned.wait(SETTLE_S) == -signal.SIGKILL
        assert reused.poll() is None
    finally:
        for proc in (owned, reused):
            proc.kill()
            proc.wait()


FAULTY_PS = {
    "missing": None,
    "failing": "#!/bin/sh\necho 'ps: cannot read the process table' >&2\nexit 1\n",
    "hung": f"#!{sys.executable}\nimport signal\nsignal.pause()\n",
}
"""A `ps` that is not on `PATH`, that fails, or that never answers."""


def _path_with_ps(tmp_path: Path, body: str | None) -> str:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    if body is not None:
        (bin_dir / "ps").write_text(body)
        (bin_dir / "ps").chmod(stat.S_IRWXU)
    return str(bin_dir)


@pytest.mark.skipif(sys.platform == "linux", reason="off Linux the keeper reads start times with ps")
@pytest.mark.contract
@pytest.mark.parametrize("fault", sorted(FAULTY_PS))
def test_a_start_time_the_keeper_cannot_read_never_kills(
    fault: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `ps` missing, failing or hung at the end, the keeper kills neither a recorded pid nor a recorded group."""
    settings = packaged_settings().model_copy()
    pid = subprocess.Popen([sys.executable, "-c", SLEEPER], start_new_session=True)
    group = subprocess.Popen([sys.executable, "-c", SLEEPER], start_new_session=True)
    starts = {p.pid: read_start_time(p.pid, settings.start_time_probe_s) for p in (pid, group)}
    monkeypatch.setenv("PATH", _path_with_ps(tmp_path, FAULTY_PS[fault]))
    try:
        keeper = Keeper(settings)
        keeper.record("+", "p", pid.pid, starts[pid.pid])
        keeper.record("+", "g", group.pid, starts[group.pid])
        keeper.stop(SETTLE_S + 2 * settings.start_time_probe_s)
        assert pid.poll() is None and group.poll() is None
    finally:
        for proc in (pid, group):
            proc.kill()
            proc.wait()


HIDE_PROC = [
    "unshare",
    "--user",
    "--map-root-user",
    "--mount",
    "sh",
    "-c",
    'mount -t tmpfs none /proc && exec "$@"',
    "sh",
]
"""Run a command in its own mount namespace with an empty `/proc`, as a host without a readable `/proc` is."""


def _proc_can_be_hidden() -> bool:
    if sys.platform != "linux":
        return False
    try:
        done = subprocess.run([*HIDE_PROC, "sh", "-c", "test ! -e /proc/self/stat"], capture_output=True, check=False)
    except OSError:
        return False
    return done.returncode == 0


REQUIRE_NAMESPACES = "SENSELAB_REQUIRE_NAMESPACES"
"""Set to `1` where unprivileged namespaces must work (CI), so the hidden-`/proc` test fails instead of skipping."""


@pytest.mark.contract
def test_a_keeper_without_a_readable_proc_never_kills() -> None:
    """With `/proc` unreadable, the keeper kills neither a pid nor a group, whatever start time was recorded."""
    if not _proc_can_be_hidden():
        reason = "needs Linux and an unprivileged user and mount namespace"
        if os.environ.get(REQUIRE_NAMESPACES) == "1":
            pytest.fail(f"{REQUIRE_NAMESPACES}=1 but the test cannot run: {reason}")
        pytest.skip(reason)
    probe_s = packaged_settings().start_time_probe_s
    pid = subprocess.Popen([sys.executable, "-c", SLEEPER], start_new_session=True)
    group = subprocess.Popen([sys.executable, "-c", SLEEPER], start_new_session=True)
    argv = [*HIDE_PROC, sys.executable, "-I", "-c", KEEPER, str(os.getpid()), repr(probe_s)]
    keeper = subprocess.Popen(argv, stdin=subprocess.PIPE)
    try:
        assert keeper.stdin is not None
        keeper.stdin.write(f"+p{pid.pid} {read_start_time(pid.pid, probe_s)}\n+g{group.pid} another-start\n".encode())
        keeper.stdin.close()
        assert keeper.wait(SETTLE_S) == 0
        assert pid.poll() is None and group.poll() is None
    finally:
        for proc in (pid, group, keeper):
            proc.kill()
            proc.wait()


@pytest.mark.contract
def test_keeper_leads_its_own_session(lease_clock: Callable[..., ManualClock]) -> None:
    """The keeper is a session leader, and stopping it tolerates a keeper already reaped."""
    keeper = Keeper()
    keeper.record("+", "p", os.getpid(), start="never")
    pid = keeper.pid
    assert pid is not None
    lease_clock(spends=False).until(lambda: os.getsid(pid) == pid, "the keeper leads its own session")
    assert os.getsid(pid) != os.getsid(0)
    keeper.stop(SETTLE_S)
    keeper.pid = pid
    keeper.stop(SETTLE_S)


@linux_only
@pytest.mark.contract
def test_an_adopting_outer_supervisor_counts_under_a_non_adopting_inner_one(
    lease_clock: Callable[..., ManualClock],
) -> None:
    """`adopting()` reads every entered supervisor: an outer subreaper adopts orphans though the innermost does not."""
    clock = lease_clock(spends=False)
    assert not adopting()
    with Supervisor(clock=clock), Supervisor(subreaper=False, clock=clock) as inner:
        assert not inner.adopting and adopting()
    assert not adopting()
