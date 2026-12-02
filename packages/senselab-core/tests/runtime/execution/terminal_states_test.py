"""Which terminal state each job of a run is given: an aborted run's open jobs, and the block under a failed parent."""

import dataclasses
from collections.abc import Iterator
from pathlib import Path

import pytest
from elements_fixture import HEAR, SPLIT, packaged_here
from pool_stack_fixture import packaged, planned, registry, scoring
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution import runner
from senselab_core.runtime.execution.events import TERMINAL, EventLog, read_events, status_from
from senselab_core.runtime.execution.executor import NoProgress
from senselab_core.runtime.licenses import LicensePolicy
from senselab_core.runtime.planner import plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.pools import POOL_PROFILE, served

pytestmark = pytest.mark.contract

TASK = scoring("terminal_states_test.score")
UNSTARTED = ExecutionProfile.load(
    "laptop",
    {
        "devices": ["cpu"],
        "resource_classes": {"cpu": {"device": "cpu", "mem_bytes": 2**30, "max_workers": 1}},
        "pool": {"poll_s": 0.05, "quantum_items": 8, "quantum_s": 60, "idle_polls": 40, "no_progress_s": 1.0},
        "lease": {"stale_after_s": 4.0, "renew_fraction": 0.2, "attribute_delay_s": 0, "wait_s": 10.0},
    },
)
"""One CPU class whose runs raise `NoProgress` a second after their last progress: a pool with no worker aborts."""


def _aborted(tmp_path: Path) -> list[object]:
    """Run one job on a pool that starts no worker until the run raises `NoProgress`; return the run's events."""
    with packaged(registry(TASK), tmp_path / "cache"), served(tmp_path / "pool", UNSTARTED, workers=0) as (session, _):
        placed, values = planned(TASK, UNSTARTED, ["a"])
        events = EventLog(tmp_path / "run", "a1", 1)
        with pytest.raises(NoProgress):
            runner.PydraRunner(profile=UNSTARTED, work_dir=tmp_path / "pydra").run_plan(
                placed, session, values=values, events=events
            )
    return list(read_events(tmp_path / "run"))


@pytest.mark.xfail(strict=True, reason="an aborted run's open jobs are logged blocked")
def test_aborted_run_logs_no_blocked_for_jobs_nothing_blocked(tmp_path: Path) -> None:
    """A run that aborts while its job is in the pool gives that job no terminal event: nothing ended it."""
    events = _aborted(tmp_path)
    assert [e.kind for e in events if e.kind in TERMINAL] == []  # type: ignore[attr-defined]


@pytest.mark.xfail(strict=True, reason="an aborted run reads done")
def test_status_not_done_after_no_progress(tmp_path: Path) -> None:
    """The status of a run that aborted with its job in the pool is not done."""
    assert not status_from(_aborted(tmp_path)).done  # type: ignore[arg-type]


@pytest.fixture
def elements(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The runner reads the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


@pytest.mark.usefixtures("elements")
@pytest.mark.xfail(strict=True, reason="the block under a failed parent has no record")
def test_block_under_a_failed_parent_is_recorded(tmp_path: Path) -> None:
    """A split whose job fails (its license refused) gives no elements: its `map` consumer's block is logged blocked."""
    graph = Graph(
        inputs={"spans": "list[json]"},
        nodes=(
            TaskNode(id="split", task=SPLIT.name, task_version="1"),
            TaskNode(id="hear", task=HEAR.name, task_version="1"),
        ),
        edges=(
            Edge(source="input.spans", target="split.spans", kind="map"),
            Edge(source="split.segments", target="hear.audio", kind="map"),
        ),
    )
    records = RecordSet([Record(id="r0", inputs={"spans": ValueInput(value="a,b")})])
    planned_here = plan(graph, records, config=RunConfig(), execution=POOL_PROFILE)
    placed = dataclasses.replace(planned_here, config=RunConfig(licenses=LicensePolicy(refuse=frozenset({"MIT"}))))
    values = {placed.manifest.rows[0].inputs["spans"]: "a,b"}
    with served(tmp_path / "pool") as (session, _):
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=tmp_path / "pydra").run_plan(
            placed, session, values=values, events=EventLog(tmp_path / "run", "a1", 1)
        )
    [failed] = outcome.results["split"]
    assert failed.failure is not None and failed.failure.type == "LicenseRefused"
    assert "blocked" in [e.kind for e in read_events(tmp_path / "run") if e.node == "hear"]
