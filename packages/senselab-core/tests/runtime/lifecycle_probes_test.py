"""The liveness probes the lifecycle tests rely on, against real processes in each state they must tell apart."""

import os
import signal
import subprocess
import sys
from collections.abc import Callable, Iterator

import pytest
from lease_clock_fixture import ManualClock
from senselab_core.testing.processes import POLL_S, alive, can_run, group_alive, group_gone, state
from senselab_core.testing.waits import until

SLEEPER = "import time; time.sleep(3600)"
FORKER = "import os, time\nif os.fork() == 0:\n    time.sleep(3600)\nelse:\n    os._exit(0)"


@pytest.fixture
def leader() -> Iterator[subprocess.Popen[bytes]]:
    """A sleeping process that leads its own process group; its group is killed and it is reaped afterwards."""
    proc = subprocess.Popen([sys.executable, "-c", SLEEPER], start_new_session=True)
    yield proc
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    proc.wait()


@pytest.mark.contract
@pytest.mark.parametrize(
    ("stat", "runs"),
    [("S", True), ("Ss", True), ("R+", True), ("T", True), ("U", True), ("D", True), ("I", True)]
    + [("Z", False), ("Z+", False), ("X", False), ("", False), ("RE", False), ("SE", False), ("TE", False)],
)
def test_ps_states_read_as_runnable_unless_zombie_dead_or_exiting(stat: str, runs: bool) -> None:
    """Zombie, dead, gone and the macOS exiting flag `E` cannot run user code; every other state can."""
    assert can_run(stat) is runs


@pytest.mark.contract
def test_probes_follow_a_real_process_through_its_states(leader: subprocess.Popen[bytes]) -> None:
    """Sleeping and stopped read as alive; an unreaped zombie leader and a reaped one do not, nor does its group."""
    pid = leader.pid
    assert alive(pid) and group_alive(pid)
    os.kill(pid, signal.SIGSTOP)
    until(lambda: state(pid).startswith("T"), "the process never stopped", poll_s=POLL_S)
    assert alive(pid) and group_alive(pid)
    os.kill(pid, signal.SIGKILL)
    until(lambda: state(pid).startswith("Z"), "the process never became a zombie", poll_s=POLL_S)
    assert not alive(pid) and not group_alive(pid)
    leader.wait()
    assert not alive(pid) and not group_alive(pid)


@pytest.mark.contract
def test_group_with_a_zombie_leader_and_a_live_member_is_alive() -> None:
    """A live member keeps its group alive after the leader has exited unreaped."""
    proc = subprocess.Popen([sys.executable, "-c", FORKER], start_new_session=True)
    try:
        until(lambda: state(proc.pid).startswith("Z"), "the leader never exited", poll_s=POLL_S)
        assert not alive(proc.pid) and group_alive(proc.pid)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait()
    until(lambda: not group_alive(proc.pid), "the forked member outlived SIGKILL", poll_s=POLL_S)


@pytest.mark.contract
def test_group_gone_waits_out_its_timeout_on_the_clock(
    leader: subprocess.Popen[bytes], lease_clock: Callable[..., ManualClock]
) -> None:
    """A live group is polled until `timeout_s` has passed on the clock, then not gone; a gone one is gone at once."""
    clock = lease_clock()
    timeout_s = 8 * POLL_S
    assert not group_gone(leader.pid, timeout_s, clock)
    assert set(clock.slept) == {POLL_S} and sum(clock.slept[:-1]) <= timeout_s < sum(clock.slept)
    leader.kill()
    leader.wait()
    clock = lease_clock()
    assert group_gone(leader.pid, timeout_s, clock) and clock.slept == []
