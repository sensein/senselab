"""Runs on senselab's warm pool session: results, warm reuse, a load out of memory, a hold, a license, a cancel."""

import errno
import json
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from backends.pool_backend_fixture import BROKEN_CALL
from pool_stack_fixture import packaged, planned, registry, scoring
from senselab_core.cli import main as cli_main
from senselab_core.kernel.identity import ReusePolicy
from senselab_core.runtime.call import RunConfig, TaskCall
from senselab_core.runtime.execution import warm
from senselab_core.runtime.execution.calls import call
from senselab_core.runtime.execution.events import TERMINAL, read_events, run_dir_of
from senselab_core.runtime.execution.executor import TIMED_OUT, FaultRecord, NoProgress, QueueHeld
from senselab_core.runtime.execution.results import NotRun, Output
from senselab_core.runtime.execution.run import Run, prepare, start
from senselab_core.runtime.execution.warm import PoolSession, claim_leases
from senselab_core.runtime.licenses import LicensePolicy
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.site_placement import PlacementAnswer, PlacementRequest, PlacementValues, load_overrides
from senselab_core.runtime.storage import FileOps, using_file_ops
from senselab_core.testing.pools import NEVER_IDLE, entry_contexts, served
from senselab_core.testing.pools import POOL_PROFILE as PROFILE
from senselab_core.testing.waits import until
from senselab_core.vendor.pydra.workers.pool.beater import expiry_payload, pool_expire
from senselab_core.vendor.pydra.workers.pool.substrate import WorkerHandle

pytestmark = pytest.mark.contract

TASK = scoring("warm_pool_test.score")
BACKEND = "backends.pool_backend_fixture"

QUANTUM = 8
"""The most jobs of a ticket under the profiles here."""
LARGE = 128
"""The jobs of a ticket that a worker takes many polls to give back."""
HANG_S = 300
"""A run not ended by then hangs."""
ROUNDS = 2
"""The runs each thread starts, one after another."""

TWO_CLASSES = ExecutionProfile.load(
    "laptop",
    {
        "devices": ["cpu"],
        "resource_classes": {
            "cpu": {"device": "cpu", "mem_bytes": 2**30, "max_workers": 1},
            "cpu:big": {"device": "cpu", "mem_bytes": 2**31, "max_workers": 1},
        },
        "pool": {"poll_s": 0.05, "first_poll_s": 0.05, "quantum_items": 8, "quantum_s": 60, "idle_polls": NEVER_IDLE},
        "lease": {"stale_after_s": 4.0, "renew_fraction": 0.2, "attribute_delay_s": 0, "wait_s": 10.0},
        "faults": {"infrastructure_replacements": 2},
    },
)
"""A small and a big CPU class, the small one first in the ladder."""

ONE_FAULT = TWO_CLASSES.model_copy(
    update={"faults": TWO_CLASSES.faults.model_copy(update={"infrastructure_replacements": 1})}
)
"""As `TWO_CLASSES`, but the first broken call holds its model."""

RESIDENT = ExecutionProfile.load(
    "laptop",
    {
        "devices": ["cpu"],
        "resource_classes": {"cpu": {"device": "cpu", "mem_bytes": 2**30, "max_workers": 1}},
        "lease": {"stale_after_s": 4.0, "renew_fraction": 0.2, "attribute_delay_s": 0, "wait_s": 10.0},
    },
)
"""One CPU class, the packaged laptop profile's pool settings: its polls and its idle window."""

BOUND_S = 2.0
BOUNDED = ExecutionProfile.load(
    "laptop",
    {
        "devices": ["cpu"],
        "resource_classes": {"cpu": {"device": "cpu", "mem_bytes": 2**30, "max_workers": 1}},
        "pool": {
            "poll_s": 0.05,
            "first_poll_s": 0.05,
            "quantum_items": 8,
            "quantum_s": 60,
            "idle_polls": 40,
            "no_progress_s": BOUND_S,
        },
        "lease": {"stale_after_s": 4.0, "renew_fraction": 0.2, "attribute_delay_s": 0, "wait_s": 10.0},
        "faults": {"infrastructure_replacements": 1000},
    },
)
"""One CPU class whose runs fail after `BOUND_S` without progress; a refused start never breaks the class first."""

DEADLINE = ExecutionProfile.load(
    "laptop",
    {
        "devices": ["cpu"],
        "resource_classes": {"cpu": {"device": "cpu", "mem_bytes": 2**30, "max_workers": 1}},
        "pool": {
            "poll_s": 0.05,
            "first_poll_s": 0.05,
            "quantum_items": 8,
            "quantum_s": 60,
            "idle_polls": 40,
            "start_deadline_s": 0.2,
            "start_deadline_failures": 2,
        },
        "lease": {"stale_after_s": 4.0, "renew_fraction": 0.2, "attribute_delay_s": 0, "wait_s": 10.0},
        "faults": {"infrastructure_replacements": 1000},
    },
)
"""One CPU class whose refused starts break it after two failures over 0.2 s, well inside its no-progress bound."""

HUNG = ExecutionProfile.load("laptop", {"devices": ["cpu"], "lease": {"attribute_delay_s": 15}})
"""The packaged laptop profile and its worker processes.

A worker that ended is marked only after the delay, so the next one has looked at its claim before.
"""

CLUSTER = (
    next(p for p in Path(__file__).resolve().parents if p.name == "packages")
    / "senselab-core/tests/data/profiles/cluster.yaml"
)


class _Queued:
    """A substrate whose every start is a job that stays queued, as a Slurm worker job waiting for a GPU does."""

    def __init__(self) -> None:
        """No job submitted yet."""
        self.handles: list[WorkerHandle] = []

    def check_root(self, root: object) -> None:
        """Every root is reachable."""

    def attach(self, attachment: object) -> None:
        """Nothing to keep."""

    def start(self, cls: Any, n: int) -> list[WorkerHandle]:  # noqa: ANN401 - a pydra worker class
        made = [WorkerHandle(f"{len(self.handles) + i:032x}", cls.name) for i in range(n)]
        self.handles += made
        return made

    def live(self) -> list[WorkerHandle]:
        return list(self.handles)

    def stop(self, workers: object) -> None:
        """A queued job is left to the test's end."""

    def can_start(self, cls: object) -> bool:
        return True


class _Outage:
    """A substrate whose starts are refused while `down` is set, as a restarting scheduler refuses; else local."""

    def __init__(self) -> None:
        """Down, over a local substrate for when it is back."""
        self.down = True
        self.local = warm.substrate_of(RESIDENT)

    def check_root(self, root: Any) -> None:  # noqa: ANN401 - a path
        self.local.check_root(root)

    def attach(self, attachment: object) -> None:
        self.local.attach(attachment)

    def start(self, cls: Any, n: int) -> list[Any]:  # noqa: ANN401 - a pydra worker class
        if self.down:
            raise RuntimeError("sbatch: error: Slurm controller not responding")
        return list(self.local.start(cls, n))

    def live(self) -> list[Any]:
        return list(self.local.live())

    def stop(self, workers: Any) -> None:  # noqa: ANN401 - pydra worker handles
        self.local.stop(workers)

    def can_start(self, cls: Any) -> Any:  # noqa: ANN401 - a pydra worker class
        return self.local.can_start(cls)


class _Refusing:
    """A substrate whose every start is refused, as a rejected `sbatch` is; it lists no worker."""

    def check_root(self, root: object) -> None:
        """Every root is reachable."""

    def attach(self, attachment: object) -> None:
        """Nothing to keep."""

    def start(self, cls: object, n: int) -> list[object]:
        raise RuntimeError("sbatch: error: invalid partition specified")

    def live(self) -> list[object]:
        return []

    def stop(self, workers: object) -> None:
        """Nothing was started."""

    def can_start(self, cls: object) -> bool:
        return True


class _Unlisted(_Refusing):
    """A substrate whose listing fails, as an `squeue` that times out does."""

    def live(self) -> list[object]:
        raise RuntimeError("could not run squeue: timed out after 60 s")


@pytest.fixture
def planted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the fixture backend's load counter and planted faults at files under `tmp_path`, for every process."""
    monkeypatch.setenv("SENSELAB_TEST_LOADS", str(tmp_path / "loads"))
    monkeypatch.setenv("SENSELAB_TEST_OOM_LOADS", str(tmp_path / "oom"))
    monkeypatch.setenv("SENSELAB_TEST_BROKEN", str(tmp_path / "broken"))
    monkeypatch.setenv("SENSELAB_TEST_REFUSED", str(tmp_path / "refused"))
    backends = str(Path(__file__).parents[1])
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([backends, *filter(None, [os.environ.get("PYTHONPATH")])]))
    return tmp_path


@pytest.fixture
def calls_wait(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The file that every call waits for the end of."""
    hold = tmp_path / "hold"
    hold.touch()
    monkeypatch.setenv("SENSELAB_TEST_HOLD", str(hold))
    return hold


def _sent(run: Run) -> None:
    """Wait until a job of `run` is in the pool."""
    until(lambda: any(e.kind == "queued" for e in run.events()), "no job was sent", poll_s=PROFILE.pool.poll_s)


def _loads(tmp_path: Path) -> int:
    path = tmp_path / "loads"
    return len(path.read_text().split()) if path.exists() else 0


def _kinds(run_dir: Path) -> list[str]:
    return sorted(e.kind for e in read_events(run_dir) if e.kind in {"finished", "cache_hit", "failed"})


def test_a_run_on_a_session_gives_each_records_result(tmp_path: Path, planted: Path) -> None:
    """Every record's job runs on the pool worker, its result is read back from the store, its events logged."""
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"), served(tmp_path) as (session, _):
        placed, values = planned(TASK, PROFILE, ["a", "b"])
        run = start(placed, session, values=values)
        status = run.wait(timeout=120)
        given = list(run.results())
    assert status.done
    assert [g.outputs["value"] for _, g in given] == ["a", "b"]  # type: ignore[union-attr]
    assert _kinds(run.run_dir) == ["finished", "finished"]


def test_two_runs_on_a_caller_owned_session_load_the_model_once(tmp_path: Path, planted: Path) -> None:
    """Two runs of two plans on one session's worker process load the backend once; a repeated key is a reuse."""
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"):
        session = PoolSession(RESIDENT, tmp_path / "session", tmp_path / "store")
        try:
            first, values = planned(TASK, RESIDENT, ["a"])
            assert start(first, session, values=values).wait(timeout=180).done
            second, values = planned(TASK, RESIDENT, ["a", "b", "c"])
            run = start(second, session, values=values)
            assert run.wait(timeout=180).done
        finally:
            session.close()
    assert _loads(tmp_path) == 1
    assert _kinds(run.run_dir) == ["cache_hit", "finished", "finished"]


def test_two_calls_without_a_session_load_the_model_once(tmp_path: Path, planted: Path) -> None:
    """Two calls given no session run on the process's default session: one worker process, one load."""
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"):
        first = call(TaskCall.model_validate({"task": TASK.name, "inputs": {"text": "a"}}), profile=RESIDENT)
        second = call(TaskCall.model_validate({"task": TASK.name, "inputs": {"text": "b"}}), profile=RESIDENT)
        assert len(warm._DEFAULTS) == 1
    assert (first.outputs["value"], second.outputs["value"]) == ("a", "b")
    assert _loads(tmp_path) == 1


def test_a_run_whose_every_job_is_a_store_hit_sends_nothing_to_the_pool(tmp_path: Path, planted: Path) -> None:
    """A second run of done jobs, on a session with no worker, is served by its coordinator: each a `cache_hit`."""
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"):
        with served(tmp_path / "first", store=tmp_path / "store") as (session, _):
            placed, values = planned(TASK, PROFILE, ["a", "b", "b"])
            assert start(placed, session, values=values).wait(timeout=120).done
        with served(tmp_path / "second", store=tmp_path / "store", workers=0) as (session, _):
            again, values = planned(TASK, PROFILE, ["b", "a"])
            run = start(again, session, values=values)
            assert run.wait(timeout=60).done
    assert _kinds(run.run_dir) == ["cache_hit", "cache_hit"] and _loads(tmp_path) == 1
    assert [e.kind for e in read_events(run.run_dir)].count("queued") == 2, "a job was sent"


def test_explicit_values_and_the_site_hook_are_the_worker_classes_a_run_opens(tmp_path: Path, planted: Path) -> None:
    """A run's explicit time and its hook's worker cap place its default session's class; another session is refused."""
    two = RESIDENT.model_copy(
        update={"resource_classes": {"cpu": RESIDENT.resource_classes["cpu"].model_copy(update={"max_workers": 2})}}
    )

    def hook(request: PlacementRequest) -> PlacementAnswer:  # noqa: ARG001 - answers every request alike
        return PlacementAnswer(classes={"cpu": PlacementValues(max_workers=1)}, why="one worker")

    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"):
        placed, values = planned(TASK, two, ["a"])
        placed = replace(placed, overrides=load_overrides({"cpu": {"time_s": 600}}), hook=hook)
        with PoolSession(two, tmp_path / "session", tmp_path / "cache" / "2x" / "results") as other:
            with pytest.raises(ValueError, match="other placement values"):
                start(placed, other, values=values)
        run = start(placed, values=values)
        assert run.wait(timeout=180).done
        [opened] = warm._DEFAULTS.values()
    [cpu] = opened.classes
    assert (cpu.time, cpu.max_workers) == (600, 1)
    [placement, closing] = [e.placement for e in read_events(run.run_dir) if e.kind == "placement"]
    assert placement is not None and closing is not None
    assert (placement.used.time_s, placement.used.max_workers, placement.verdict) == (600, 1, "accepted")


def test_a_process_holds_one_default_session_and_closes_the_one_it_replaces(tmp_path: Path, planted: Path) -> None:
    """A call under other worker classes closes the default session the process holds and opens one for them."""
    two = RESIDENT.model_copy(
        update={"resource_classes": {"cpu": RESIDENT.resource_classes["cpu"].model_copy(update={"max_workers": 2})}}
    )
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"):
        call(TaskCall.model_validate({"task": TASK.name, "inputs": {"text": "a"}}), profile=RESIDENT)
        [first] = warm._DEFAULTS.values()
        call(TaskCall.model_validate({"task": TASK.name, "inputs": {"text": "b"}}), profile=two)
        [second] = warm._DEFAULTS.values()
    assert second is not first and first.pool._closed and not second.pool._closed


def test_a_failed_open_of_a_new_default_session_closes_the_one_it_replaced(
    tmp_path: Path, planted: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next default session's open raises (a Slurm pool under the temporary directory): the one it replaced closes.

    No session is held after; the cache of the second call is under the interpreter's temporary directory whatever
    pytest's own base directory is.
    """
    local = Path(tempfile.mkdtemp(prefix="senselab-node-local-"))
    try:
        with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"):
            call(TaskCall.model_validate({"task": TASK.name, "inputs": {"text": "a"}}), profile=RESIDENT)
            [first] = warm._DEFAULTS.values()
            monkeypatch.setenv("SENSELAB_CACHE", str(local))
            with pytest.raises(ValueError, match="every node") as refused:
                call(
                    TaskCall.model_validate({"task": TASK.name, "inputs": {"text": "b"}}),
                    profile=ExecutionProfile.load(CLUSTER),
                )
    finally:
        shutil.rmtree(local, ignore_errors=True)
    assert type(refused.value).__name__ == "NodeLocalStorage"
    assert first.pool._closed and not warm._DEFAULTS and not warm._RETIRED


def test_a_replaced_default_session_is_closed_only_when_its_live_run_ends(
    tmp_path: Path, planted: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A call under other worker classes retires the session a live run is on; the run ends done, then it closes."""
    monkeypatch.setenv("SENSELAB_TEST_SLEEP_S", "1")
    two = RESIDENT.model_copy(
        update={"resource_classes": {"cpu": RESIDENT.resource_classes["cpu"].model_copy(update={"max_workers": 2})}}
    )
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"):
        placed, values = planned(TASK, RESIDENT, ["a", "b", "c"])
        live = start(placed, values=values)
        [first] = warm._DEFAULTS.values()
        given = call(TaskCall.model_validate({"task": TASK.name, "inputs": {"text": "d"}}), profile=two)
        assert given.outputs["value"] == "d" and not first.pool._closed
        assert live.wait(timeout=100).done
        deadline = time.monotonic() + 10
        while not first.pool._closed and time.monotonic() < deadline:
            time.sleep(0.05)
    assert first.pool._closed and _kinds(live.run_dir) == ["finished"] * 3


def test_callers_that_first_use_a_key_at_once_share_one_opened_session(tmp_path: Path, planted: Path) -> None:
    """Threads making their first call at once open one default session between them, and no other pool root."""
    gate = threading.Barrier(4)
    given: list[object] = []

    def first(text: str) -> None:
        gate.wait()
        given.append(call(TaskCall.model_validate({"task": TASK.name, "inputs": {"text": text}}), profile=RESIDENT))

    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"):
        threads = [threading.Thread(target=first, args=(t,)) for t in "abcd"]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(100)
        held = list(warm._DEFAULTS.values())
    assert len(given) == 4 and len(held) == 1
    assert [p.name for p in (tmp_path / "cache" / warm.POOLS_DIR).iterdir()] == [held[0].root.name]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="fork is POSIX")
def test_a_forked_child_opens_its_own_default_session_and_leaves_the_parents_workers(
    tmp_path: Path, planted: Path
) -> None:
    """A call in a forked child runs on a session of its own; the child's exit stops none of the parent's workers."""
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"):
        call(TaskCall.model_validate({"task": TASK.name, "inputs": {"text": "a"}}), profile=RESIDENT)
        [parents] = warm._DEFAULTS.values()
        pid = os.fork()
        if pid == 0:  # the child: one call, then what its exit runs
            code = 1
            try:
                given = call(TaskCall.model_validate({"task": TASK.name, "inputs": {"text": "b"}}), profile=RESIDENT)
                [own] = warm._DEFAULTS.values()
                code = 0 if given.outputs["value"] == "b" and own is not parents else 2
                warm.close_default_sessions()
            finally:
                os._exit(code)
        deadline = time.monotonic() + 100
        while (ended := os.waitpid(pid, os.WNOHANG)) == (0, 0) and time.monotonic() < deadline:
            time.sleep(0.2)
        if ended == (0, 0):
            os.kill(pid, 9)
            os.waitpid(pid, 0)
        assert ended[0] == pid and os.waitstatus_to_exitcode(ended[1]) == 0
        third = call(TaskCall.model_validate({"task": TASK.name, "inputs": {"text": "c"}}), profile=RESIDENT)
        assert list(warm._DEFAULTS.values()) == [parents] and not parents.pool._closed
    assert third.outputs["value"] == "c" and _loads(tmp_path) == 2


def test_a_load_out_of_memory_moves_the_job_to_the_larger_class(tmp_path: Path, planted: Path) -> None:
    """A load that runs out of memory on the small class is retried on the big one, uncharged, and gives the result."""
    (tmp_path / "oom").write_text("1")
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"), served(tmp_path, TWO_CLASSES) as (session, pool):
        pool.serve("cpu:big")
        placed, values = planned(TASK, TWO_CLASSES, ["a"])
        assert placed.placement.nodes["a"].resource_class == "cpu"
        run = start(placed, session, values=values)
        assert run.wait(timeout=180).done
        [(_, given)] = list(run.results())
        stored = session.store.stored(next(iter(given.entries.values())).checksum)  # type: ignore[union-attr]
    assert given.outputs["value"] == "a"  # type: ignore[union-attr]
    assert [context["pool"]["class"] for _, context, _ in stored] == ["cpu:big"]
    assert _loads(tmp_path) == 2


def test_a_later_session_reads_an_earlier_ones_unfit_record_and_starts_on_the_larger_class(
    tmp_path: Path, planted: Path
) -> None:
    """A load's unfit record is kept under the measures root: a session over another root starts on the big class."""
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"):
        (tmp_path / "oom").write_text("1")
        with served(tmp_path / "first", TWO_CLASSES, store=tmp_path / "store") as (session, pool):
            pool.serve("cpu:big")
            placed, values = planned(TASK, TWO_CLASSES, ["a"])
            assert start(placed, session, values=values).wait(timeout=180).done
            first = session.calibration.root
        with served(tmp_path / "second", TWO_CLASSES, store=tmp_path / "store") as (session, pool):
            pool.serve("cpu:big")
            assert session.calibration.root == first and first.is_relative_to(tmp_path / "cache")
            placed, values = planned(TASK, TWO_CLASSES, ["b"])
            run = start(placed, session, values=values)
            assert run.wait(timeout=180).done
            [(_, given)] = list(run.results())
            stored = session.store.stored(next(iter(given.entries.values())).checksum)  # type: ignore[union-attr]
    assert [context["pool"]["class"] for _, context, _ in stored] == ["cpu:big"]
    assert _loads(tmp_path) == 3


def test_under_own_trust_another_users_unfit_record_does_not_steer_placement(tmp_path: Path, planted: Path) -> None:
    """A group-trusted session's unfit record is not read by an own-trusted one, whose calibration is the uid's."""
    group = TWO_CLASSES.model_copy(
        update={"calibration": TWO_CLASSES.calibration.model_copy(update={"trust": "group"})}
    )
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"):
        (tmp_path / "oom").write_text("1")
        with served(tmp_path / "first", group, store=tmp_path / "store") as (session, pool):
            pool.serve("cpu:big")
            placed, values = planned(TASK, group, ["a"])
            assert start(placed, session, values=values).wait(timeout=100).done
            shared = session.calibration.root
        with served(tmp_path / "second", TWO_CLASSES, store=tmp_path / "store") as (session, pool):
            pool.serve("cpu:big")
            assert session.calibration.root == shared / str(os.geteuid())
            placed, values = planned(TASK, TWO_CLASSES, ["b"])
            run = start(placed, session, values=values)
            assert run.wait(timeout=100).done
            [(_, given)] = list(run.results())
            stored = session.store.stored(next(iter(given.entries.values())).checksum)  # type: ignore[union-attr]
    assert [context["pool"]["class"] for _, context, _ in stored] == ["cpu"]


def test_off_host_workers_get_only_tolerant_unsampled_hits_served_by_the_coordinator(
    tmp_path: Path, planted: Path
) -> None:
    """Off-host workers: the coordinator serves a tolerant, unsampled run's hit; an exact run's goes to the pool."""
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"):
        with served(tmp_path / "seed", store=tmp_path / "store") as (session, _):
            placed, values = planned(TASK, PROFILE, ["a"])
            assert start(placed, session, values=values).wait(timeout=100).done
        tolerant = RunConfig(ReusePolicy.TOLERANT, 0.0)
        with served(tmp_path / "remote", store=tmp_path / "store", workers=0, here=False) as (session, _):
            again, values = planned(TASK, PROFILE, ["a"], tolerant)
            served_here = start(again, session, values=values)
            assert served_here.wait(timeout=60).done
        with served(tmp_path / "exact", store=tmp_path / "store", here=False) as (session, _):
            exact, values = planned(TASK, PROFILE, ["a"], RunConfig(ReusePolicy.EXACT, 0.0))
            sent = start(exact, session, values=values)
            assert sent.wait(timeout=100).done
    sending = {"queued", "cache_hit"}
    assert [e.kind for e in read_events(served_here.run_dir) if e.kind in sending] == ["queued", "cache_hit"]
    assert [e.kind for e in read_events(sent.run_dir) if e.kind in sending] == ["queued", "queued", "cache_hit"]
    assert _loads(tmp_path) == 2


def test_a_residency_broken_past_its_budget_holds_its_jobs_and_the_run(tmp_path: Path, planted: Path) -> None:
    """A load that fails for no resource reason, past the infrastructure budget, holds the job: no terminal event."""
    (tmp_path / "broken").write_text("")
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"), served(tmp_path, TWO_CLASSES) as (session, _):
        placed, values = planned(TASK, TWO_CLASSES, ["a"])
        run = start(placed, session, values=values)
        with pytest.raises(QueueHeld):
            run.wait(timeout=180)
    assert _kinds(run.run_dir) == []
    assert not run.status().done


def test_a_license_refusal_fails_every_job_and_is_not_raised(tmp_path: Path, planted: Path) -> None:
    """A run whose policy refuses the backend env's license fails each job with `LicenseRefused`; nothing is sent."""
    refusing = RunConfig(licenses=LicensePolicy(refuse=frozenset({"MIT"})))
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"), served(tmp_path) as (session, _):
        placed, values = planned(TASK, PROFILE, ["a", "b"])
        run = start(replace(placed, config=refusing), session, values=values)
        status = run.wait(timeout=120)
    failed = [e.failure for e in read_events(run.run_dir) if e.kind == "failed"]
    assert status.done
    assert [f.type for f in failed if f is not None] == ["LicenseRefused", "LicenseRefused"]
    assert _loads(tmp_path) == 0


@pytest.mark.parametrize("step", ["load", "call"])
def test_a_model_refused_for_its_precision_fails_each_job_and_is_neither_retried_nor_built_again(
    tmp_path: Path, planted: Path, step: str
) -> None:
    """Every job fails with the refusal, a content fault, after one build and one refusal."""
    (tmp_path / "refused").write_text(f"{step}\n")
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"), served(tmp_path) as (session, _):
        placed, values = planned(TASK, PROFILE, ["a", "b", "c"])
        run = start(placed, session, values=values)
        assert run.wait(timeout=120).done
    failed = [e.failure for e in read_events(run.run_dir) if e.kind == "failed" and e.failure is not None]
    assert [(f.type, f.fault, f.message) for f in failed] == [
        ("PrecisionMismatch", "content", "planted: use another model")
    ] * 3
    assert _loads(tmp_path) == 1
    assert (tmp_path / "refused").read_text().split() == [step, "refused"]


def test_a_cancelled_run_withdraws_its_unstarted_jobs(
    tmp_path: Path, planted: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancel withdraws the jobs the pool has not started; they end cancelled, and the run is cancelled."""
    monkeypatch.setenv("SENSELAB_TEST_SLEEP_S", "0.5")
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"), served(tmp_path) as (session, _):
        placed, values = planned(TASK, PROFILE, [str(i) for i in range(12)])
        run = start(placed, session, values=values)
        deadline = time.monotonic() + 60
        while not any(e.kind == "finished" for e in read_events(run.run_dir)) and time.monotonic() < deadline:
            time.sleep(0.05)
        run.cancel()
        status = run.wait(timeout=120)
    kinds = [e.kind for e in read_events(run.run_dir)]
    assert status.cancelled
    assert "cancelled" in kinds and kinds.count("finished") < 12


def test_the_store_entry_records_the_pool_facts_beside_a_context_it_never_splits_on(
    tmp_path: Path, planted: Path
) -> None:
    """An entry's context records where it ran (`pool`) and the run job (`senselab`); neither enters its slot."""
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"), served(tmp_path) as (session, _):
        placed, values = planned(TASK, PROFILE, ["a"])
        run = start(placed, session, values=values)
        run.wait(timeout=120)
        [(_, given)] = list(run.results())
        [(entry, context, _)] = session.store.stored(next(iter(given.entries.values())).checksum)  # type: ignore[union-attr]
        fingerprint = session.store.identity.fingerprint(context)
    assert context["pool"]["class"] == "cpu" and context["senselab"]["node"] == "a"
    assert entry.fingerprint == fingerprint
    assert json.loads(json.dumps(context["senselab"]))["plan"] == placed.hash


def test_a_runs_entry_contexts_carry_its_pool_facts(tmp_path: Path, planted: Path) -> None:
    """`entry_contexts` reads, from the run's own store, the context of the entry each result names, pool facts kept."""
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"), served(tmp_path) as (session, _):
        placed, values = planned(TASK, PROFILE, ["a", "b"])
        run = start(placed, session, values=values)
        assert run.wait(timeout=120).done
        contexts = entry_contexts(run)
    assert [c["pool"]["class"] for c in contexts] == ["cpu", "cpu"]
    assert sorted(c["senselab"]["node"] for c in contexts) == ["a", "a"]


def test_a_run_whose_pool_starts_no_worker_fails_within_its_no_progress_bound(tmp_path: Path, planted: Path) -> None:
    """No worker ever attaches: the run raises `NoProgress` naming the waiting class, within the profile's bound."""
    with (
        packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"),
        served(tmp_path, BOUNDED, workers=0) as (session, _),
    ):
        placed, values = planned(TASK, BOUNDED, ["a"])
        began = time.monotonic()
        run = start(placed, session, values=values)
        with pytest.raises(NoProgress, match="cpu") as caught:
            run.wait(timeout=60)
        took = time.monotonic() - began
    assert caught.value.classes == ("cpu",)
    assert caught.value.bound_s == BOUND_S
    assert BOUND_S <= took < BOUND_S + 10


def test_a_job_longer_than_the_bound_completes_while_its_worker_beats_its_claim(
    tmp_path: Path, planted: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One job runs past `no_progress_s` on a worker whose claim lease beats: the run ends done, not `NoProgress`."""
    monkeypatch.setenv("SENSELAB_TEST_SLEEP_S", str(3 * BOUND_S))
    with (
        packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"),
        served(tmp_path, BOUNDED) as (session, _),
    ):
        placed, values = planned(TASK, BOUNDED, ["a"])
        run = start(placed, session, values=values)
        status = run.wait(timeout=60)
    assert status.done and _kinds(run.run_dir) == ["finished"]


def test_a_class_whose_worker_is_still_starting_is_not_stalled(tmp_path: Path, planted: Path) -> None:
    """A worker job that stays queued past the bound keeps the run waiting; the run is then cancelled, not stalled."""
    with (
        packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"),
        PoolSession(BOUNDED, tmp_path / "session", tmp_path / "store", substrate=_Queued(), here=True) as session,
    ):
        placed, values = planned(TASK, BOUNDED, ["a"])
        run = start(placed, session, values=values)
        time.sleep(3 * BOUND_S)
        assert not run.status().done
        run.cancel()
        status = run.wait(timeout=60)
    assert status.cancelled


def test_a_class_whose_starts_are_refused_holds_its_jobs_with_the_start_error(tmp_path: Path, planted: Path) -> None:
    """Every start is refused: past its start deadline, and inside the no-progress bound, the pool breaks the class.

    The run raises the hold, naming the class and the refusal; the job has no terminal event.
    """
    with (
        packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"),
        PoolSession(DEADLINE, tmp_path / "session", tmp_path / "store", substrate=_Refusing(), here=True) as session,
    ):
        placed, values = planned(TASK, DEADLINE, ["a"])
        run = start(placed, session, values=values)
        with pytest.raises(QueueHeld, match="invalid partition") as caught:
            run.wait(timeout=60)
    assert caught.value.resource_class == "cpu" and caught.value.jobs == 1
    assert _kinds(run.run_dir) == []


def test_a_slurm_session_refuses_a_pool_root_on_node_local_storage(tmp_path: Path) -> None:
    """A Slurm substrate's workers run on other nodes: pydra refuses a root under the temporary directory, unwritten."""
    profile = ExecutionProfile.load(CLUSTER)
    root = Path(tempfile.gettempdir()) / f"senselab-node-local-{os.getpid()}" / "session"
    with pytest.raises(ValueError, match="every node") as refused:
        PoolSession(profile, root, tmp_path / "store")
    assert type(refused.value).__name__ == "NodeLocalStorage" and not root.exists()


def test_a_running_jobs_claim_lease_is_where_the_pool_layout_puts_it_and_beats(
    tmp_path: Path, planted: Path, calls_wait: Path
) -> None:
    """While a held job runs, `claim_leases` finds its ticket's claim in pydra's pool layout and its mark moves."""
    newest_mark = pytest.importorskip("senselab_core.vendor.pydra.engine.lease").newest_mark
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"), served(tmp_path) as (session, _):
        placed, values = planned(TASK, PROFILE, ["a"])
        run = start(placed, session, values=values)
        pool = session.root / "pool"
        try:
            until(
                lambda: bool(claim_leases(pool, ["cpu"])), "the job's claim never appeared", poll_s=PROFILE.pool.poll_s
            )
            [lease] = claim_leases(pool, ["cpu"])
            first = newest_mark(lease)
            assert first is not None
            until(
                lambda: (mark := newest_mark(lease)) is not None and mark > first,
                "the claim's mark never moved",
                poll_s=PROFILE.pool.poll_s,
            )
            assert claim_leases(pool, ["cpu:other"]) == []
        finally:
            calls_wait.unlink()
        assert run.wait(timeout=60).done


def test_a_claim_whose_beat_is_removed_while_it_is_read_counts_as_working(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The heartbeat removes `beat-<n>` between the look's listing and its stat: the claim is seen, so working."""
    with PoolSession(DEADLINE, tmp_path / "session", tmp_path / "store", substrate=_Refusing(), here=True) as session:
        queue = session.root / "pool" / "queues" / "planted"
        beat = queue / "claims" / "t.lease" / "token" / "beat-1"
        beat.mkdir(parents=True)
        (queue / "name").write_text("cpu", encoding="utf-8")

        def racing(listing: Callable[[str | Path], Iterable[object]]) -> Callable[[str | Path], Iterable[object]]:
            def listed(path: str | Path) -> Iterable[object]:
                if Path(path) != beat.parent or not beat.exists():
                    return listing(path)
                seen = list(listing(path))
                beat.rmdir()
                return seen

            return listed

        with monkeypatch.context() as patched:
            patched.setattr(os, "listdir", racing(os.listdir))
            patched.setattr(os, "scandir", racing(os.scandir))
            looked = session.working(["cpu"])
    assert not beat.exists()
    assert looked is True


def test_a_class_broken_in_one_run_is_attempted_afresh_by_the_next_run_on_the_session(
    tmp_path: Path, planted: Path
) -> None:
    """Run 1 is held while the substrate refuses; once it starts workers again, run 2 on the same session completes."""
    outage = _Outage()
    with (
        packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"),
        PoolSession(DEADLINE, tmp_path / "session", tmp_path / "store", substrate=outage, here=True) as session,
    ):
        placed, values = planned(TASK, DEADLINE, ["a"])
        with pytest.raises(QueueHeld, match="controller not responding"):
            start(placed, session, values=values).wait(timeout=60)
        outage.down = False
        again, values = planned(TASK, DEADLINE, ["b"])
        run = start(again, session, values=values)
        status = run.wait(timeout=100)
    assert status.done and _kinds(run.run_dir) == ["finished"]


def test_a_run_after_a_held_one_is_not_kept_waiting_by_the_jobs_it_left(tmp_path: Path, planted: Path) -> None:
    """Run 1 is held with jobs of another ticket still in the pool: run 2 of the same model ends."""
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"):
        placed, values = planned(TASK, TWO_CLASSES, [f"{BROKEN_CALL}-{i}" for i in range(QUANTUM + 1)])
        with pytest.raises(QueueHeld, match="the call is broken") as held:
            start(placed, values=values).wait(timeout=HANG_S)
        assert held.value.of_call and held.value.own
        assert not list((tmp_path / "cache" / warm.POOLS_DIR).iterdir())
        again, values = planned(TASK, TWO_CLASSES, ["a", "b"])
        run = start(again, values=values)
        assert run.wait(timeout=HANG_S).done
    assert _kinds(run.run_dir) == ["finished", "finished"]


def test_a_run_after_a_held_one_on_the_same_session_is_a_fresh_attempt(tmp_path: Path, planted: Path) -> None:
    """The jobs that run 1 left in the pool are withdrawn and its hold ends: run 2 of the same model ends.

    Run 2 starts while the worker still gives back the large ticket it was held on.
    """
    pool = TWO_CLASSES.pool.model_copy(update={"quantum_items": LARGE})
    profile = TWO_CLASSES.model_copy(update={"pool": pool, "lease": ExecutionProfile.load("laptop").lease})
    with (
        packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"),
        PoolSession(profile, tmp_path / "session", tmp_path / "store") as session,
    ):
        placed, values = planned(TASK, profile, [f"{BROKEN_CALL}-{i}" for i in range(LARGE + 1)])
        with pytest.raises(QueueHeld, match="the call is broken"):
            start(placed, session, values=values).wait(timeout=HANG_S)
        placed, values = planned(TASK, profile, ["a", "b"])
        run = start(placed, session, values=values)
        assert run.wait(timeout=HANG_S).done
    assert _kinds(run.run_dir) == ["finished", "finished"]


def test_a_run_reads_its_own_attempt_and_keeps_its_directory_where_it_is_told(tmp_path: Path, planted: Path) -> None:
    """A plan run into one store, then held over another: by itself the second run gave nothing, not the first's."""
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"):
        placed, values = planned(TASK, TWO_CLASSES, ["a"])
        first = start(placed, values=values, store=tmp_path / "one", run_root=tmp_path / "runs")
        assert first.wait(timeout=HANG_S).done and first.run_dir.is_relative_to(tmp_path / "runs")
        planted.joinpath("broken").write_text("")
        second = start(placed, values=values, store=tmp_path / "two", run_root=tmp_path / "runs")
        with pytest.raises(QueueHeld):
            second.wait(timeout=HANG_S)
    [(_, given)] = second.results(own=True)
    assert isinstance(given, NotRun) and given.kind == "pending"


def test_a_run_held_for_the_error_of_another_says_so_without_its_text(
    tmp_path: Path, planted: Path, calls_wait: Path
) -> None:
    """A good run of the same model beside a broken one: its hold names no input of the other run."""
    with (
        packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"),
        PoolSession(ONE_FAULT, tmp_path / "session", tmp_path / "store") as session,
    ):
        placed, values = planned(TASK, ONE_FAULT, [f"{BROKEN_CALL}-a"])
        broken = start(placed, session, values=values)
        until(lambda: _loads(tmp_path) == 1, "the broken job never ran", poll_s=PROFILE.pool.poll_s)
        placed, values = planned(TASK, ONE_FAULT, ["fine"])
        good = start(placed, session, values=values)
        _sent(good)
        calls_wait.unlink()
        with pytest.raises(QueueHeld) as first:
            broken.wait(timeout=HANG_S)
        with pytest.raises(QueueHeld) as second:
            good.wait(timeout=HANG_S)
    assert first.value.own and "the call is broken" in str(first.value)
    assert second.value.of_call and not second.value.own
    assert "RuntimeError, may come from another run" in str(second.value) and "by itself" in str(second.value)
    for text in (str(second.value), second.value.reason, second.value.cause.message):
        assert "the call is broken" not in text
    assert second.value.cause.type == "RuntimeError"


def test_a_call_with_the_jobs_of_two_runs_is_not_a_runs_own(tmp_path: Path, planted: Path, calls_wait: Path) -> None:
    """The second run has one of the two jobs of the ticket that broke."""
    with (
        packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"),
        PoolSession(ONE_FAULT, tmp_path / "session", tmp_path / "store") as session,
    ):
        placed, values = planned(TASK, ONE_FAULT, [f"{BROKEN_CALL}-a", f"{BROKEN_CALL}-b"])
        both = start(placed, session, values=values)
        until(lambda: _loads(tmp_path) == 1, "the broken jobs never ran", poll_s=PROFILE.pool.poll_s)
        placed, values = planned(TASK, ONE_FAULT, [f"{BROKEN_CALL}-a"])
        one = start(placed, session, values=values)
        _sent(one)
        calls_wait.unlink()
        with pytest.raises(QueueHeld) as first:
            both.wait(timeout=HANG_S)
        with pytest.raises(QueueHeld) as second:
            one.wait(timeout=HANG_S)
        assert len(warm.fault_jobs(session.root / "pool", first.value.reason)) == 2 and first.value.own
    assert second.value.of_call and not second.value.own and "the call is broken" not in str(second.value)


@pytest.mark.parametrize("record", ["null", "[]", "{}", "not json"])
def test_a_fault_record_that_is_none_names_no_job(tmp_path: Path, planted: Path, record: str) -> None:
    """The hold is then not taken for the run's own."""
    with (
        packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"),
        PoolSession(TWO_CLASSES, tmp_path / "session", tmp_path / "store") as session,
    ):
        placed, values = planned(TASK, TWO_CLASSES, [BROKEN_CALL])
        with pytest.raises(QueueHeld) as held:
            status = start(placed, session, values=values).wait(timeout=HANG_S)
            pytest.fail(f"no error; done: {status.done}, jobs: {status.counts}")
        root = session.root / "pool"
        assert warm.fault_jobs(root, held.value.reason)
        for path in root.glob("queues/*/faults/*/*"):
            path.unlink()
            path.write_text(record)
        assert warm.fault_jobs(root, held.value.reason) == frozenset()


COUNTED = "residency ab12 held on queue 'cpu' after 3 infrastructure faults in coordinator epoch 1 (the budget is 3)"


@pytest.mark.parametrize(
    ("reason", "kind"),
    [
        (f"{COUNTED}; the latest, at call: My Error: secret", "My Error"),
        (f"{COUNTED}; the latest, at call: My-Error: secret", "My-Error"),
        (f"{COUNTED}; the latest, at call: My: secret: secret", "My"),
        (f"{COUNTED}; the latest, at call: : secret", "QueueHeld"),
        (f"{COUNTED}; the last one was secret", "QueueHeld"),
        ("secret", "QueueHeld"),
    ],
)
def test_a_hold_that_may_be_of_another_run_never_has_the_errors_text(reason: str, kind: str) -> None:
    """Whatever the error's class is called, and also when the reason cannot be read; a run's own has it."""
    other = QueueHeld("cpu", 1, reason, own=False)
    for text in (str(other), other.reason, other.cause.message):
        assert "secret" not in text and "by itself" in text
    assert not other.own and other.cause.type == kind
    assert "secret" in str(QueueHeld("cpu", 1, reason, own=True))


@pytest.mark.parametrize(
    "reason",
    [
        f"{COUNTED}; the latest, at load: OSError: no such file",
        "worker class 'cpu' is broken: 3 consecutive failed starts; the latest: no such file; class {}",
    ],
)
def test_a_load_or_a_start_that_failed_is_said_to_every_run(reason: str) -> None:
    """It is of the model or the worker, not of a run's inputs."""
    held = QueueHeld("cpu", 1, reason, own=False)
    assert held.own and not held.of_call and "no such file" in str(held)


class _NoRoomForTheEnd(FileOps):
    """A disk that is full when a run writes that it is over."""

    def write(self, fd: int, data: bytes) -> int:
        if b'"holds"' in data:
            raise OSError(errno.ENOSPC, "planted: no space left")
        return super().write(fd, data)


def test_a_pool_whose_run_could_not_be_marked_ended_is_kept(
    tmp_path: Path, planted: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The run ends as it did, and who waits for it elsewhere sees its pool closed; also after a later run's hold."""
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"):
        placed, values = planned(TASK, TWO_CLASSES, ["a"])
        with using_file_ops(_NoRoomForTheEnd()):
            assert start(placed, values=values).wait(timeout=HANG_S).done
        broken, values = planned(TASK, TWO_CLASSES, [BROKEN_CALL])
        held = start(broken, values=values)
        with pytest.raises(QueueHeld):
            held.wait(timeout=HANG_S)
        [pool] = (tmp_path / "cache" / warm.POOLS_DIR).iterdir()
        assert not warm.coordinator_live(pool / "pool")
    assert len([r for r in caplog.records if "could not be written" in r.getMessage()]) == 1


def test_a_run_whose_pool_is_not_visible_here_is_not_over(tmp_path: Path) -> None:
    """The pool of a run on a shared folder may be on another machine's own disk."""
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"):
        placed, _ = planned(TASK, TWO_CLASSES, ["a"])
        run_dir = run_dir_of(placed.hash)
        attempt, _ = prepare(placed, run_dir, tmp_path / "store", tmp_path / "elsewhere" / "pool")
        watched = Run(run_dir)
        assert not watched.wait(timeout=0.1, poll=0.01).interrupted
        ended = Run(run_dir)
        ended.attempt = attempt
        ended.mark_ended()
        status = watched.wait(timeout=HANG_S)
        assert status.interrupted and status.held is None and status.holds == ()
        prepare(placed, run_dir, tmp_path / "store", tmp_path / "elsewhere" / "pool")
        assert not watched.wait(timeout=0.1, poll=0.01).interrupted


def test_a_pool_directory_that_cannot_be_deleted_is_logged(
    tmp_path: Path, planted: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The run still ends as it would."""
    removed, pools = shutil.rmtree, tmp_path / "cache" / warm.POOLS_DIR

    def stuck(path: Any, *given: Any, **how: Any) -> None:  # noqa: ANN401 - as `shutil.rmtree`
        if Path(path).parent != pools:
            removed(path, *given, **how)

    monkeypatch.setattr(shutil, "rmtree", stuck)
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"):
        placed, values = planned(TASK, TWO_CLASSES, [BROKEN_CALL])
        run = start(placed, values=values)
        with pytest.raises(QueueHeld):
            run.wait(timeout=HANG_S)
    assert [r.getMessage() for r in caplog.records if "could not be deleted" in r.getMessage()]


def test_a_run_whose_pool_is_deleted_reads_as_held(
    tmp_path: Path, planted: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Someone else who waits for a held run, whose retired pool is gone, is told so, as is `senselab status`."""
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"):
        placed, values = planned(TASK, TWO_CLASSES, [BROKEN_CALL])
        held = start(placed, values=values)
        with pytest.raises(QueueHeld):
            held.wait(timeout=HANG_S)
        status = Run(held.run_dir).wait(timeout=HANG_S)
        assert cli_main(["status", str(held.run_dir)]) == 0
    [line] = [said for said in capsys.readouterr().out.splitlines() if said.startswith("ended held: ")]
    assert "the call is broken" in line
    assert status.interrupted and not status.done
    assert "the call is broken" in str(status.held) and [h.residency for h in status.holds]


def test_runs_beside_one_that_is_held_all_end(tmp_path: Path, planted: Path) -> None:
    """Threads that start broken and good runs of one model at once: each run ends, done or held."""

    def runs(thread: int) -> list[str]:
        ends = []
        for n in range(ROUNDS):
            text = f"{BROKEN_CALL if thread % 2 else 'fine'}-{thread}-{n}"
            placed, values = planned(TASK, TWO_CLASSES, [f"{text}-{i}" for i in range(3)])
            run = start(placed, values=values)
            try:
                ends.append("done" if run.wait(timeout=HANG_S).done else "open")
            except QueueHeld:
                ends.append("held")
        return ends

    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"), ThreadPoolExecutor(4) as threads:
        ends = list(threads.map(runs, range(4)))
    assert {end for broken in ends[1::2] for end in broken} == {"held"}
    assert {end for good in ends[::2] for end in good} <= {"done", "held"}
    assert not warm._RETIRED


def test_a_failed_listing_at_the_no_progress_check_counts_as_working(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An unknown state is not a stall: a substrate whose listing raises leaves the session working, logged."""
    with PoolSession(DEADLINE, tmp_path / "session", tmp_path / "store", substrate=_Unlisted(), here=True) as session:
        assert session.working(["cpu"]) is True
    assert "could not run squeue" in caplog.text


def test_a_claim_that_ended_since_the_last_look_counts_as_working(tmp_path: Path) -> None:
    """A claim gone since the last look ended its ticket, whose outcome is on its way: working once, then not."""
    with PoolSession(DEADLINE, tmp_path / "session", tmp_path / "store", substrate=_Refusing(), here=True) as session:
        queue = session.root / "pool" / "queues" / "planted"
        (queue / "claims" / "t.lease").mkdir(parents=True)
        (queue / "name").write_text("cpu", encoding="utf-8")
        looks = [session.working(["cpu"]), session.working(["cpu"])]
        (queue / "claims" / "t.lease").rmdir()
        looks += [session.working(["cpu"]), session.working(["cpu"])]
    assert looks == [True, False, True, False]


def test_a_plan_placed_in_one_shell_runs_in_another_whose_env_root_differs(
    tmp_path: Path, planted: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A profile's identity is its values as written: another `SENSELAB_ENV_ROOT` changes no plan's profile."""
    override = {
        "devices": ["cpu"],
        "resource_classes": {"cpu": {"device": "cpu", "mem_bytes": 2**30, "max_workers": 1}},
        "pool": {"poll_s": 0.05, "first_poll_s": 0.05, "quantum_items": 8, "quantum_s": 60, "idle_polls": 40},
        "lease": {"stale_after_s": 4.0, "renew_fraction": 0.2, "attribute_delay_s": 0, "wait_s": 10.0},
        "env_roots": {"isolated": "${SENSELAB_TEST_ENV_ROOT}/v", "server": "${SENSELAB_TEST_ENV_ROOT}/s"},
    }
    monkeypatch.setenv("SENSELAB_TEST_ENV_ROOT", str(tmp_path / "first"))
    first = ExecutionProfile.load("laptop", override)
    monkeypatch.setenv("SENSELAB_TEST_ENV_ROOT", str(tmp_path / "second"))
    second = ExecutionProfile.load("laptop", override)
    assert first.env_root("isolated") != second.env_root("isolated")
    assert first.canonical_digest() != second.canonical_digest()
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"), served(tmp_path, second) as (session, _):
        placed, values = planned(TASK, first, ["a"])
        assert start(placed, session, values=values).wait(timeout=100).done


def site_hook_one(request: PlacementRequest) -> PlacementAnswer:  # noqa: ARG001 - answers every request alike
    """A site hook that keeps the profile's values: named by one host's `SENSELAB_TEST_HOOK`."""
    return PlacementAnswer(classes={}, why="the profile's values")


def site_hook_two(request: PlacementRequest) -> PlacementAnswer:  # noqa: ARG001 - answers every request alike
    """The same hook under another name: named by another host's `SENSELAB_TEST_HOOK`."""
    return PlacementAnswer(classes={}, why="the profile's values")


def test_a_plan_whose_placement_hook_is_a_variable_runs_where_the_variable_names_another_hook(
    tmp_path: Path, planted: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pattern-checked value written as a variable loads, plans and runs, under one identity on both hosts."""
    override = {
        "devices": ["cpu"],
        "resource_classes": {"cpu": {"device": "cpu", "mem_bytes": 2**30, "max_workers": 1}},
        "pool": {"poll_s": 0.05, "first_poll_s": 0.05, "quantum_items": 8, "quantum_s": 60, "idle_polls": 40},
        "lease": {"stale_after_s": 4.0, "renew_fraction": 0.2, "attribute_delay_s": 0, "wait_s": 10.0},
        "substrate": {"placement_hook": "${SENSELAB_TEST_HOOK}"},
    }
    monkeypatch.setenv("SENSELAB_TEST_HOOK", f"{__name__}:site_hook_one")
    first = ExecutionProfile.load("laptop", override)
    monkeypatch.setenv("SENSELAB_TEST_HOOK", f"{__name__}:site_hook_two")
    second = ExecutionProfile.load("laptop", override)
    assert first.substrate.placement_hook != second.substrate.placement_hook
    assert first.identity_digest() == second.identity_digest()
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"), served(tmp_path, second) as (session, _):
        placed, values = planned(TASK, first, ["a"])
        assert start(placed, session, values=values).wait(timeout=100).done


def test_a_worker_stopped_with_a_hung_job_does_not_hold_the_queue(
    tmp_path: Path, planted: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next worker takes over the claim of the stopped one: the hung job timed out, the other is answered.

    The hung call is ended here as a worker's beater ends one past its time limit, so that no limit is set which a good
    call on a busy host could pass too. The pool's record of the takeover gives the claim's age: below one renewal, so
    the next worker did not wait for its second look at that age.
    """
    monkeypatch.setenv("SENSELAB_TEST_HANG", "hang")
    lease = HUNG.lease
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache"):
        with PoolSession(HUNG, tmp_path / "session", tmp_path / "store") as session:
            placed, values = planned(TASK, HUNG, ["hang", "a"])
            run = start(placed, session, values=values)
            root, handles = session.pool.pool, session.pool.substrate.handles
            until(lambda: any(root.in_flight(h.token) for h in handles), "no call began", poll_s=0.05, hang_s=HANG_S)
            [hanging] = [h for h in handles if root.in_flight(h.token)]
            held = root.in_flight(hanging.token)
            expiry = expiry_payload(root.path, session.pool.settings.lease, held["queue"], held["ticket"], held["jobs"])
            pool_expire(tmp_path, expiry)
            hanging.process.kill()
            assert run.wait(timeout=2 * lease.stale_after_s).done
            [loss] = root.losses(held["queue"], held["ticket"])
            assert loss["broke"][0]["age"] < lease.renew_fraction * lease.stale_after_s
            assert root.worker_ended(hanging.token)
            [timed_out, answered] = [g for _, g in run.results()]
    assert isinstance(timed_out, FaultRecord) and (timed_out.type, timed_out.fault) == (TIMED_OUT, "resource")
    assert isinstance(answered, Output) and answered.outputs["value"] == "a"
    ends = {e.job.element: e.kind for e in run.events() if e.job and e.kind in TERMINAL}
    assert ends == {(0,): "failed", (1,): "finished"} and run.status().holds == ()
