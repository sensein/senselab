"""The runtime's leases are pydra's `DirectoryLease`, built by `runtime.locks` from a profile's `lease` section."""

import os
import signal
import subprocess
import sys
import textwrap
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from lease_clock_fixture import ManualClock
from senselab_core.runtime import locks
from senselab_core.runtime.clock import Clock, SystemClock
from senselab_core.runtime.execution_settings import JobLease, LeaseBoundError
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.storage import StorageDir

pytestmark = pytest.mark.logic

LEASE = {"stale_after_s": 4.0, "renew_fraction": 0.2, "attribute_delay_s": 0, "wait_s": 10.0}
"""A lease section whose beats outrun its stale bound, with stale_after short enough to step over by hand."""
JOB = ExecutionProfile.load("laptop", {"lease": LEASE}).lease
HOLDER = textwrap.dedent(
    """
    import sys, time
    from pathlib import Path
    from senselab_core.runtime import locks
    from senselab_core.runtime.execution_settings import JobLease

    job = JobLease.model_validate_json(sys.argv[2])
    with locks.lease(Path(sys.argv[1]), settings=locks.settings(job)):
        print("held", flush=True)
        time.sleep(float(sys.argv[3]))
    """
)
"""A holder in its own process: takes the lease, says so, and holds it until killed."""


PROBE_S = 5.0


DYING = textwrap.dedent(
    """
    import os, sys
    from pathlib import Path
    from senselab_core.runtime import locks
    from senselab_core.runtime.execution_settings import JobLease

    settings, probe_s = locks.settings(JobLease.model_validate_json(sys.argv[2])), float(sys.argv[3])
    held = locks.lease(Path(sys.argv[1]), settings=settings, process_probe_s=probe_s)
    held.__enter__()
    print(locks.process_name(probe_s), flush=True)
    os._exit(0)
    """
)
"""A holder in its own process: takes the lease, names itself, and ends without a release."""


def _left_by_a_dead_process(resource: Path) -> str:
    """Leave the lease on `resource` of a process that has ended; return its `process_name`."""
    argv = [sys.executable, "-c", DYING, str(resource), JOB.model_dump_json(), str(PROBE_S)]
    return subprocess.run(argv, capture_output=True, text=True, check=True, timeout=60).stdout.strip()


def test_a_named_process_has_ended_only_once_it_is_gone_from_this_host(tmp_path: Path) -> None:
    """Gone is no such pid, or a pid a later process has; another host, namespace or form is never judged gone."""
    mine = locks.process_name(PROBE_S)
    assert mine is not None and not locks.process_ended(mine, PROBE_S)
    host, namespace, pid, start = mine.split(":", 3)
    assert locks.process_ended(f"{host}:{namespace}:{pid}:an earlier {start}", PROBE_S), "a reused pid"
    gone = _left_by_a_dead_process(tmp_path / "resource")
    assert gone.startswith(f"{host}:{namespace}:") and locks.process_ended(gone, PROBE_S)
    rest = gone.split(":", 2)[2]
    for other in (f"another:{namespace}:{rest}", f"{host}:another:{rest}", "", "a name", f"{host}:{namespace}:x:y"):
        assert not locks.process_ended(other, PROBE_S), other


def test_a_process_that_cannot_be_read_has_not_ended(monkeypatch: pytest.MonkeyPatch) -> None:
    """A live process `/proc` does not show, and one whose start time cannot be read, are not gone."""
    mine = locks.process_name(PROBE_S)
    assert mine is not None

    def hidden(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 1, "", "")

    def unreadable(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        raise OSError("no ps")

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(subprocess, "run", hidden)
    assert not locks.process_ended(mine, PROBE_S)
    monkeypatch.setattr(subprocess, "run", unreadable)
    assert not locks.process_ended(mine, PROBE_S) and locks.process_name(PROBE_S) is None


@pytest.mark.parametrize("probe_s", [PROBE_S, None])
def test_a_lease_of_an_ended_process_is_free_at_once_where_asked(tmp_path: Path, probe_s: float | None) -> None:
    """Within its stale bound, a lease whose process is gone is not live and is taken over; without a probe it holds."""
    resource, settings = tmp_path / "resource", locks.settings(ExecutionProfile.packaged().lease)
    _left_by_a_dead_process(resource)
    assert locks.live(resource, settings, process_probe_s=probe_s) is (probe_s is None)
    try:
        with locks.lease(resource, settings=settings, max_wait=0.0, process_probe_s=probe_s):
            taken = True
    except locks.LeaseTimeout:
        taken = False
    assert taken is (probe_s is not None)


def _one_attempt(path: Path, clock: Clock) -> "locks.DirectoryLease | None":
    """Return the lease on `path` taken in one attempt on `clock`, None when a holder kept it."""
    try:
        with locks.lease(path, settings=locks.settings(JOB), max_wait=0.0, clock=clock) as held:
            return held
    except locks.LeaseTimeout:
        return None


def _pin_marks(lockfile: Path, clock: ManualClock) -> None:
    """Stamp every mark of the lease at `lockfile` with the clock's present."""
    for path in (lockfile, *lockfile.rglob("*")):
        clock.plant(path)


@pytest.fixture
def dead_holder(tmp_path: Path, hang_s: float) -> Iterator[Callable[..., None]]:
    """Take the lease on a path in a child process, then kill the child with SIGKILL, leaving its lease behind."""
    children: list[subprocess.Popen[str]] = []

    def kill_after_taking(path: Path, job: JobLease = JOB) -> None:
        child = subprocess.Popen(
            [sys.executable, "-c", HOLDER, str(path), job.model_dump_json(), str(hang_s)],
            stdout=subprocess.PIPE,
            text=True,
        )
        children.append(child)
        assert child.stdout is not None and child.stdout.readline().strip() == "held"
        child.send_signal(signal.SIGKILL)
        child.wait(hang_s)

    yield kill_after_taking
    for child in children:
        if child.poll() is None:
            child.kill()
            child.wait()


@pytest.mark.parametrize(
    ("keys", "named"),
    [
        ({"renew_fraction": 0.6}, "lease.renew_fraction"),
        ({"missed_beats": 4}, "lease.missed_beats"),
        ({"attribute_delay_s": 3.5}, "lease.attribute_delay_s"),
    ],
)
def test_profile_with_unbounded_beats_is_refused(keys: dict[str, float], named: str) -> None:
    """A lease section under which a live holder could be taken over is refused, naming the profile's keys."""
    job = ExecutionProfile.load("laptop", {"lease": {**LEASE, "wait_s": 20.0, **keys}}).lease
    with pytest.raises(LeaseBoundError, match=named.replace(".", r"\.")):
        locks.settings(job)


def test_settings_carry_every_lease_key_and_the_larger_delay() -> None:
    """Each `lease` key reaches pydra's settings once; the delay is the larger of the floor and the measured one."""
    floored = JOB.model_copy(update={"attribute_delay_s": 0.5})
    got = locks.settings(floored, measured_delay_s=0.25)
    assert (got.stale_after, got.renew_fraction, got.missed_beats, got.timeout) == (4.0, 0.2, 1, 10.0)
    assert (got.poll_min, got.attribute_delay, got.holder) == (JOB.poll_s, 0.5, "anonymous")
    assert locks.settings(floored, measured_delay_s=0.75).attribute_delay == 0.75
    assert locks.settings(JOB.model_copy(update={"stale_after_s": 9.0}), measured_delay_s=1.5).timeout == 10.5


def test_live_holder_is_not_taken_over_within_the_bound(
    tmp_path: Path, lease_clock: Callable[..., ManualClock]
) -> None:
    """While no more than `stale_after` passes on the storage clock since its last mark, a holder keeps its lease."""
    clock = lease_clock(storage_root=tmp_path)
    resource = tmp_path / "resource"
    with locks.lease(resource, settings=locks.settings(JOB), clock=clock) as holder:
        for _ in range(2):
            clock.advance(JOB.stale_after_s / 2)
            assert _one_attempt(resource, clock) is None
        assert holder.held and holder.prove()


def test_dead_holder_is_taken_over_after_stale_after(
    tmp_path: Path, lease_clock: Callable[..., ManualClock], dead_holder: Callable[..., None]
) -> None:
    """A holder killed with SIGKILL is taken over once its last mark is older than `stale_after`, and not before."""
    resource = tmp_path / "resource"
    dead_holder(resource)
    clock = lease_clock(storage_root=tmp_path)
    _pin_marks(locks.lockfile(resource), clock)
    clock.advance(JOB.stale_after_s)
    assert _one_attempt(resource, clock) is None
    clock.advance(JOB.poll_s)
    taker = _one_attempt(resource, clock)
    assert taker is not None and [b["age"] for b in taker.broke] == [pytest.approx(JOB.stale_after_s + JOB.poll_s)]


def test_lease_under_an_open_directory_ignores_a_swapped_symlink(tmp_path: Path) -> None:
    """A lease under an open directory is made in that directory after its path is renamed and a symlink planted."""
    real, elsewhere = tmp_path / "real", tmp_path / "elsewhere"
    real.mkdir()
    elsewhere.mkdir()
    with StorageDir.open_root(real) as directory:
        moved = tmp_path / "moved"
        real.rename(moved)
        real.symlink_to(elsewhere)
        with locks.lease(real / "resource", settings=locks.settings(JOB), directory=directory, mode=0o2770) as held:
            assert held.held
            assert (moved / "resource.lease").is_dir() and list(elsewhere.iterdir()) == []
            assert {oct(os.stat(p).st_mode & 0o7777) for p in (moved / "resource.lease").iterdir()} == {"0o2770"}
    assert list(moved.iterdir()) == [] and list(elsewhere.iterdir()) == []


def test_lease_under_a_directory_names_a_resource_in_it(tmp_path: Path) -> None:
    """A resource outside the open directory is refused before anything is made."""
    (tmp_path / "a").mkdir()
    with StorageDir.open_root(tmp_path / "a") as directory, pytest.raises(ValueError, match="not directly in"):
        with locks.lease(tmp_path / "b" / "resource", settings=locks.settings(JOB), directory=directory):
            pass


def test_live_is_pydras_judgement_honouring_the_holders_recorded_stale_after(
    tmp_path: Path, lease_clock: Callable[..., ManualClock], dead_holder: Callable[..., None]
) -> None:
    """A lease is live while its age is within the larger of the reader's and the holder's `stale_after`."""
    resource = tmp_path / "resource"
    clock = lease_clock(storage_root=tmp_path)
    settings = locks.settings(JOB)
    assert not locks.live(resource, settings, clock=clock)
    longer = JOB.model_copy(update={"stale_after_s": 2 * JOB.stale_after_s, "wait_s": 4 * JOB.stale_after_s})
    dead_holder(resource, longer)
    _pin_marks(locks.lockfile(resource), clock)
    clock.advance(1.5 * JOB.stale_after_s)
    assert locks.live(resource, settings, clock=clock)
    clock.advance(JOB.stale_after_s)
    assert not locks.live(resource, settings, clock=clock)


def test_the_system_clock_leaves_the_lease_on_pydras_storage_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dead_holder: Callable[..., None]
) -> None:
    """A lease taken with the system clock judges a holder on pydra's own storage clock."""
    pydra = pytest.importorskip("senselab_core.vendor.pydra.engine.lease")
    resource = tmp_path / "resource"
    dead_holder(resource)
    read: list[Path] = []
    real = pydra.storage_now

    def recorded(directory: Path) -> float:
        read.append(Path(directory))
        return float(real(directory))

    monkeypatch.setattr(pydra, "storage_now", recorded)
    assert _one_attempt(resource, SystemClock()) is None
    assert read and set(read) == {tmp_path}


def test_measured_delay_is_each_roots_own_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A root takes the delay measured on itself, probed once; a probed root above it does not stand in for it."""
    probes = pytest.importorskip("senselab_core.vendor.pydra.workers.pool.probe")
    delays = {tmp_path: 0.25, tmp_path / "a": 0.5}
    asked: list[Path] = []
    have = dict.fromkeys(probes.ProbeResult._PRIMITIVES, True)

    def probe(root: Path, **_: object) -> Any:  # noqa: ANN401 - pydra's ProbeResult
        asked.append(Path(root))
        return probes.ProbeResult(**have, mtime_delay=delays[Path(root)])

    monkeypatch.setattr(probes, "probe", probe)
    locks.probe(tmp_path, limit=JOB.stale_after_s)
    assert locks.measured_delay(tmp_path / "a", JOB.stale_after_s) == 0.5
    assert locks.measured_delay(tmp_path / "a", JOB.stale_after_s) == 0.5
    assert asked == [tmp_path, tmp_path / "a"]


def test_a_probe_in_progress_on_one_root_does_not_block_settings_on_another_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hang_s: float
) -> None:
    """While one root's probe runs, a lease on another root gets its settings, probing that root meanwhile."""
    probes = pytest.importorskip("senselab_core.vendor.pydra.workers.pool.probe")
    have = dict.fromkeys(probes.ProbeResult._PRIMITIVES, True)
    slow, quick = tmp_path / "slow", tmp_path / "quick"
    started, release = threading.Event(), threading.Event()

    def probe(root: Path, **_: object) -> Any:  # noqa: ANN401 - pydra's ProbeResult
        if Path(root) == slow:
            started.set()
            release.wait(hang_s)
        return probes.ProbeResult(**have, mtime_delay=0.0)

    monkeypatch.setattr(probes, "probe", probe)
    probing = threading.Thread(target=locks.probe, args=(slow,), kwargs={"limit": JOB.stale_after_s})
    probing.start()
    try:
        assert started.wait(hang_s)
        got: list[locks.LeaseSettings] = []
        settling = threading.Thread(target=lambda: got.append(locks.settings_on(JOB, quick)))
        settling.start()
        settling.join(hang_s)
        assert got and not release.is_set()
    finally:
        release.set()
        probing.join(hang_s)


def test_job_lease_has_no_key_pydra_does_not_take() -> None:
    """Every `lease` key maps to pydra's settings, the lease's mode, or a caller's retry count."""
    assert set(JobLease.model_fields) == {
        "stale_after_s",
        "renew_fraction",
        "attribute_delay_s",
        "missed_beats",
        "wait_s",
        "poll_s",
        "record_attempts",
        "dir_mode",
    }
