"""A run whose Slurm job has too little time left for a worker to take work, on a clock the test holds."""

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from pool_stack_fixture import packaged, planned, registry, scoring
from senselab_core.runtime.execution import warm
from senselab_core.runtime.execution.events import TERMINAL, read_events
from senselab_core.runtime.execution.executor import AllocationTooShort
from senselab_core.runtime.execution.run import start
from senselab_core.runtime.execution.warm import ClassTimeTooShort, HostWorkers, PoolSession
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.vendor.pydra.workers.pool.substrate import LocalSubstrate, WorkerHandle

pytestmark = pytest.mark.contract

TASK = scoring("short_allocation_test.score")
QUANTUM_S, REQUEST_S = 60, 900
NO_PROGRESS_S = 250.0
"""Longer than a run here may take: a run that ends earlier did not end for want of progress."""
END = 10_000.0
CLUSTER = Path(__file__).resolve().parents[2] / "data/profiles/cluster.yaml"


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
    workers = HostWorkers(profile, ends_at=END, clock=lambda: END - left)
    workers.start(warm.worker_classes(profile)[0], 1)
    assert asked == ([1] if starts else [])
    assert (workers.too_short() is None) is starts


def test_no_slurm_job_is_no_limit(asked: list[int]) -> None:
    """A process outside a Slurm job starts its workers at any time."""
    profile = _profile()
    workers = HostWorkers(profile, ends_at=None, clock=lambda: END)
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
    workers = HostWorkers(profile, ends_at=END, clock=lambda: END - 600)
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


class _Finishing(HostWorkers):
    """Workers of a job whose time ran short while one of them still works, for `looks` listings."""

    def __init__(self, profile: ExecutionProfile, looks: int) -> None:
        super().__init__(profile, ends_at=END, clock=lambda: END - 600)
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


@pytest.mark.parametrize(("time_s", "refused"), [(300, True), (301, False)])
def test_a_slurm_class_whose_workers_could_take_no_work_is_refused(time_s: int, refused: bool) -> None:
    """A Slurm worker has used some of its time when it first asks for work, so its limit is above what it needs."""
    profile = ExecutionProfile.load(CLUSTER)
    classes = {n: c.model_copy(update={"time_s": time_s}) for n, c in profile.resource_classes.items()}
    short = profile.model_copy(
        update={"resource_classes": classes, "pool": profile.pool.model_copy(update={"quantum_s": 300})}
    )
    if not refused:
        assert warm.worker_classes(short)
        return
    with pytest.raises(ClassTimeTooShort, match=r"300 s.*pool\.quantum_s.*time_s"):
        warm.worker_classes(short)
