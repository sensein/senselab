"""A run whose Slurm job has too little time left for a worker to take work, on a clock the test holds."""

import contextlib
import datetime
import logging
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from pool_stack_fixture import packaged, planned, registry, scoring
from senselab_core.runtime.execution import warm
from senselab_core.runtime.execution.events import TERMINAL, read_events
from senselab_core.runtime.execution.executor import AllocationTooShort, RunCancelled
from senselab_core.runtime.execution.run import Run, start
from senselab_core.runtime.execution.warm import ClassTimeTooShort, HostWorkers, JobEnd, PoolSession
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.waits import until
from senselab_core.vendor.pydra.workers.pool.substrate import LocalSubstrate, WorkerHandle

pytestmark = pytest.mark.contract

TASK = scoring("short_allocation_test.score")
HOLDING = "backends.pool_backend_fixture"
"""The backend whose calls wait while the file `SENSELAB_TEST_HOLD` names exists; the default one's do not."""
QUANTUM_S, REQUEST_S = 60, 900
NO_PROGRESS_S = 250.0
"""Longer than a run here may take: a run that ends earlier did not end for want of progress."""
END = 10_000.0
HANG_S = 120
"""A run not ended by then hangs."""
CLUSTER = Path(__file__).resolve().parents[2] / "data/profiles/cluster.yaml"


def _ending(at: float) -> JobEnd:
    return JobEnd({"SLURM_JOB_END_TIME": str(at)})


def _profile(request_s: float | None = REQUEST_S) -> ExecutionProfile:
    return ExecutionProfile.load(
        "laptop",
        {
            "devices": ["cpu"],
            "resource_classes": {"cpu": {"device": "cpu", "mem_bytes": 2**30, "max_workers": 2}},
            "pool": {
                "poll_s": 0.05,
                "first_poll_s": 0.05,
                "quantum_s": QUANTUM_S,
                "no_progress_s": NO_PROGRESS_S,
            },
            "lease": {"stale_after_s": 4.0, "renew_fraction": 0.2, "attribute_delay_s": 0, "wait_s": 10.0},
            "timeouts": {"request_s": request_s},
        },
    )


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Return the number of workers of each start that reached the host's substrate, which starts none."""
    counts: list[int] = []

    def started(self: LocalSubstrate, cls: object, n: int) -> list[WorkerHandle]:
        counts.append(n)
        return []

    monkeypatch.setattr(LocalSubstrate, "start", started)
    return counts


@pytest.mark.parametrize(
    ("request_s", "left", "starts"),
    [
        (REQUEST_S, REQUEST_S, True),
        (REQUEST_S, REQUEST_S - 1, False),
        (None, QUANTUM_S, True),
        (None, QUANTUM_S - 1, False),
        (QUANTUM_S / 2, QUANTUM_S - 1, False),
    ],
)
def test_a_worker_starts_only_with_time_for_a_quantum_and_a_request(
    asked: list[int], request_s: float | None, left: float, starts: bool
) -> None:
    """The time left must hold the larger of `pool.quantum_s` and `timeouts.request_s`."""
    profile = _profile(request_s)
    workers = HostWorkers(profile, job=_ending(END), clock=lambda: END - left)
    workers.start(warm.worker_classes(profile)[0], 1)
    assert asked == ([1] if starts else [])
    assert (workers.too_short() is None) is starts


def test_no_slurm_job_is_no_limit(asked: list[int]) -> None:
    """A process outside a Slurm job starts its workers at any time."""
    profile = _profile()
    workers = HostWorkers(profile, job=JobEnd({}), clock=lambda: END)
    workers.start(warm.worker_classes(profile)[0], 2)
    assert asked == [2]


def test_the_laptop_substrate_ends_with_this_process_job(monkeypatch: pytest.MonkeyPatch) -> None:
    """The profile's local substrate reads the end of the Slurm job this process runs in."""
    monkeypatch.setenv("SLURM_JOB_END_TIME", "0")
    substrate = warm.substrate_of(_profile())
    assert isinstance(substrate, HostWorkers) and substrate.too_short() is not None


def test_a_run_in_a_job_that_is_too_short_ends_with_the_reason(tmp_path: Path, asked: list[int]) -> None:
    """No worker is started; the error names the time left, the time needed, the setting and the way on."""
    profile = _profile()
    workers = HostWorkers(profile, job=_ending(END), clock=lambda: END - 600)
    with (
        packaged(registry(TASK), tmp_path / "cache"),
        PoolSession(profile, tmp_path / "session", tmp_path / "store", substrate=workers) as session,
    ):
        placed, values = planned(TASK, profile, ["a"])
        run = start(placed, session, values=values)
        with pytest.raises(AllocationTooShort) as ended:
            run.wait(timeout=NO_PROGRESS_S / 2)
    assert asked == []
    assert not [e for e in read_events(run.run_dir) if e.kind in TERMINAL]
    said = str(ended.value)
    assert all(part in said for part in ("600 s", "900 s", "timeouts.request_s", "resume"))
    assert "died" not in said


class _Finishing(HostWorkers):
    """Workers of a job whose time ran short while one of them still works, for `looks` listings."""

    def __init__(self, profile: ExecutionProfile, looks: int) -> None:
        super().__init__(profile, job=_ending(END), clock=lambda: END - 600)
        self.looks = looks

    def live(self) -> list[WorkerHandle]:
        self.looks -= 1
        return [WorkerHandle("0" * 32, "cpu")] if self.looks >= 0 else []

    def stop(self, workers: Sequence[Any]) -> None:
        """No process was started."""


def test_a_run_whose_time_runs_short_waits_for_its_worker_at_work(tmp_path: Path, asked: list[int]) -> None:
    """The run ends once the worker that still works is gone, not before."""
    profile = _profile()
    workers = _Finishing(profile, looks=40)
    with (
        packaged(registry(TASK), tmp_path / "cache"),
        PoolSession(profile, tmp_path / "session", tmp_path / "store", substrate=workers) as session,
    ):
        placed, values = planned(TASK, profile, ["a"])
        with pytest.raises(AllocationTooShort):
            start(placed, session, values=values).wait(timeout=NO_PROGRESS_S / 2)
        assert workers.looks < 0
    assert asked == []


@pytest.mark.parametrize("ends_at", ["0", None])
def test_a_plan_in_a_job_that_is_too_short_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, ends_at: str | None
) -> None:
    """A plan made in a job that is already too short says so; one outside a Slurm job says nothing."""
    for name in ("SLURM_JOB_END_TIME", "SLURM_JOB_ID"):
        monkeypatch.delenv(name, raising=False)
    if ends_at is not None:
        monkeypatch.setenv("SLURM_JOB_END_TIME", ends_at)
    with packaged(registry(TASK), tmp_path / "cache"), caplog.at_level(logging.WARNING):
        planned(TASK, _profile(), ["a"])
    warned = [r for r in caplog.records if "timeouts.request_s" in r.getMessage()]
    assert len(warned) == (0 if ends_at is None else 1)


@pytest.fixture
def found_by_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Workers find the backends of the tests."""
    backends = str(Path(__file__).parents[1])
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([backends, *filter(None, [os.environ.get("PYTHONPATH")])]))


def _wait_for_a_call(run: Run, session: PoolSession, workers: HostWorkers) -> None:
    """Return once a worker is in a call; else fail with the run's events and the workers' logs."""

    def seen() -> bool:
        ended = any(e.kind in TERMINAL for e in run.events())
        return ended or any(session.pool.pool.in_flight(h.token) for h in workers.handles)

    with contextlib.suppress(AssertionError):
        until(seen, "no call began", poll_s=0.05)
    logs = [h.log.read_text()[-2000:] for h in workers.handles if h.log is not None and h.log.exists()]
    assert any(session.pool.pool.in_flight(h.token) for h in workers.handles), (
        f"no worker is in a call; events: {[e.kind for e in run.events()]}; worker logs: {logs}"
    )


@pytest.mark.usefixtures("found_by_workers")
def test_a_worker_that_died_in_a_call_is_named_when_the_time_is_short(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The time runs short while a worker is in a call, and the worker is killed: the reason names its end."""
    hold = tmp_path / "hold"
    hold.touch()
    monkeypatch.setenv("SENSELAB_TEST_HOLD", str(hold))
    profile, end = _profile(), time.time() + 10 * REQUEST_S
    late: list[bool] = []
    workers = HostWorkers(profile, job=_ending(end), clock=lambda: end - 600 if late else end - 5 * REQUEST_S)
    with (
        packaged(registry(TASK, worker=HOLDING), tmp_path / "cache"),
        PoolSession(profile, tmp_path / "session", tmp_path / "store", substrate=workers) as session,
    ):
        placed, values = planned(TASK, profile, ["a"])
        run = start(placed, session, values=values)
        _wait_for_a_call(run, session, workers)
        late.append(True)
        for handle in workers.live():
            handle.process.kill()
        with pytest.raises(AllocationTooShort, match=r"1 worker died in the middle of a call .*exit code -9.*resume"):
            run.wait(timeout=HANG_S)


@pytest.mark.usefixtures("found_by_workers")
def test_an_outcome_a_worker_left_is_waited_for(tmp_path: Path) -> None:
    """The last worker stored an outcome that the run does not have: the run waits for it, but not without an end."""
    profile, end = _profile(), time.time() + 10 * REQUEST_S
    late: list[bool] = []
    workers = HostWorkers(profile, job=_ending(end), clock=lambda: end - 600 if late else end - 5 * REQUEST_S)
    with (
        packaged(registry(TASK), tmp_path / "cache"),
        PoolSession(profile, tmp_path / "session", tmp_path / "store", substrate=workers) as session,
    ):
        placed, values = planned(TASK, profile, ["a"])
        run = start(placed, session, values=values)
        assert run.wait(timeout=HANG_S).done
        [key] = {str(e.key) for e in run.events() if e.kind == "finished"}
        late.append(True)
        for handle in workers.live():
            handle.process.kill()
        until(lambda: not workers.live(), "the worker did not end", poll_s=0.05)
        quiet_s = profile.pool.poll_s
        session.stalled(quiet_s, HANG_S, {key: "cpu"}, ())
        assert not session.stalled(quiet_s, HANG_S, {key: "cpu"}, ())
        with pytest.raises(AllocationTooShort, match="1 outcome.* did not reach this run"):
            session.stalled(profile.lease.stale_after_s, HANG_S, {key: "cpu"}, ())
        with pytest.raises(AllocationTooShort) as caught:
            session.stalled(quiet_s, HANG_S, {"another": "cpu"}, ())
        assert "outcome" not in str(caught.value)


@pytest.mark.usefixtures("found_by_workers")
def test_a_job_whose_time_was_extended_goes_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Before a run is refused the job's end is read again, once; its workers get the new end."""
    asked: list[list[str]] = []

    def squeue(argv: list[str]) -> str:
        asked.append(argv)
        return datetime.datetime.fromtimestamp(time.time() + 10 * REQUEST_S).isoformat()

    profile = _profile()
    environ = {"SLURM_JOB_ID": "7", "SLURM_JOB_END_TIME": str(time.time() + 600)}
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    workers = HostWorkers(profile, job=JobEnd(environ, squeue))
    with (
        packaged(registry(TASK), tmp_path / "cache"),
        PoolSession(profile, tmp_path / "session", tmp_path / "store", substrate=workers) as session,
    ):
        placed, values = planned(TASK, profile, ["a"])
        assert start(placed, session, values=values).wait(timeout=HANG_S).done
    assert len(asked) == 1


def test_the_end_of_the_job_is_read_once_for_every_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Three plans in a job whose end only `squeue` tells ask it once."""
    log, told = tmp_path / "asked", tmp_path / "bin"
    told.mkdir()
    (told / "squeue").write_text(f"#!/bin/sh\necho asked >> {log}\necho 2999-01-01T00:00:00\n")
    (told / "squeue").chmod(0o755)
    monkeypatch.setenv("PATH", f"{told}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    monkeypatch.setenv("SLURM_JOB_ID", "31")
    with packaged(registry(TASK), tmp_path / "cache"):
        for text in "abc":
            planned(TASK, _profile(), [text])
    assert log.read_text().split() == ["asked"]


def _timed(profile: ExecutionProfile, name: str, time_s: float) -> ExecutionProfile:
    classes = dict(profile.resource_classes)
    classes[name] = classes[name].model_copy(update={"time_s": time_s})
    return profile.model_copy(update={"resource_classes": classes})


class _Queued(LocalSubstrate):  # type: ignore[misc]  # pydra is untyped here
    """A substrate whose workers never start, as Slurm jobs that wait."""

    def start(self, cls: Any, n: int) -> list[WorkerHandle]:  # noqa: ANN401, ARG002 - a pydra worker class
        """Start none."""
        return []


@pytest.mark.parametrize(
    ("name", "time_s", "request_s", "refused"),
    [("cpu", 300, None, True), ("cpu", 301, None, False), ("cpu", 310, 320, False), ("gpu", 60, None, False)],
)
def test_a_slurm_class_a_plan_is_placed_on_must_give_its_workers_time_for_work(
    tmp_path: Path, name: str, time_s: int, request_s: float | None, refused: bool
) -> None:
    """Slurm gives whole minutes, so 301 s and 310 s are 360 s; a short class the plan does not use refuses nothing."""
    profile = _timed(ExecutionProfile.load(CLUSTER, {"timeouts": {"request_s": request_s}}), name, time_s)
    assert profile.pool.quantum_s == 300
    with (
        packaged(registry(TASK), tmp_path / "cache"),
        PoolSession(profile, tmp_path / "session", tmp_path / "store", substrate=_Queued(), here=False) as session,
    ):
        placed, values = planned(TASK, profile, ["a"])
        if refused:
            with pytest.raises(ClassTimeTooShort, match=r"'cpu' .*300 s.*pool\.quantum_s.*time_s"):
                start(placed, session, values=values)
            return
        run = start(placed, session, values=values)
        run.cancel()
        with contextlib.suppress(RunCancelled):
            run.wait(timeout=HANG_S)


def test_a_class_time_says_nothing_without_slurm_jobs(tmp_path: Path) -> None:
    """Workers on this host have no job of the class's `time_s`, so a short one refuses nothing."""
    profile = _timed(_profile(None), "cpu", 1)
    with (
        packaged(registry(TASK), tmp_path / "cache"),
        PoolSession(profile, tmp_path / "session", tmp_path / "store", substrate=_Queued()) as session,
    ):
        placed, values = planned(TASK, profile, ["a"])
        run = start(placed, session, values=values)
        run.cancel()
        with contextlib.suppress(RunCancelled):
            run.wait(timeout=HANG_S)
