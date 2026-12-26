"""Which terminal state each job of a run is given, and which errors are foreign, all from pydra's records."""

import ast
import dataclasses
import inspect
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from elements_fixture import HEAR, SPLIT, packaged_here
from pool_stack_fixture import packaged, planned, registry, scoring
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution import runner
from senselab_core.runtime.execution.events import TERMINAL, Event, EventLog, PoolHold, read_events, status_from
from senselab_core.runtime.execution.executor import NoProgress
from senselab_core.runtime.execution.run import start
from senselab_core.runtime.licenses import LicensePolicy
from senselab_core.runtime.planner import plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.pools import POOL_PROFILE, served
from senselab_core.vendor.pydra.engine.runner import error_entry
from senselab_core.vendor.pydra.workers.pool.storage import PoolRoot

pytestmark = pytest.mark.contract

TASK = scoring("terminal_states_test.score")
UNSTARTED = ExecutionProfile.load(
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
            "no_progress_s": 1.0,
        },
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


def test_aborted_run_logs_no_blocked_for_jobs_nothing_blocked(tmp_path: Path) -> None:
    """A run that aborts while its job is in the pool gives that job no terminal event: nothing ended it."""
    events = _aborted(tmp_path)
    assert [e.kind for e in events if e.kind in TERMINAL] == []  # type: ignore[attr-defined]


def test_status_not_done_after_no_progress(tmp_path: Path) -> None:
    """The status of a run that aborted with its job in the pool is not done."""
    assert not status_from(_aborted(tmp_path)).done  # type: ignore[arg-type]


@pytest.fixture
def elements(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The runner reads the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def test_submitted_job_reads_queued_until_evidence(tmp_path: Path) -> None:
    """A job sent to a pool that never claims it is logged `queued` with its key, never `started`, and reads queued."""
    events = _aborted(tmp_path)
    assert {e.kind for e in events} == {"queued"}  # type: ignore[attr-defined]
    assert any(e.key is not None for e in events)  # type: ignore[attr-defined]
    status = status_from(events)  # type: ignore[arg-type]
    assert status.counts["queued"] == 1 and status.counts["running"] == 0


def _failed_parent(tmp_path: Path) -> tuple[runner.RunOutcome, list[Event]]:
    """Run `split` then `hear` over one record whose `split` job fails (its license refused)."""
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
    return outcome, read_events(tmp_path / "run")


@pytest.mark.usefixtures("elements")
def test_block_under_a_failed_parent_is_recorded(tmp_path: Path) -> None:
    """A split whose job fails (its license refused) gives no elements: its `map` consumer's block is logged blocked."""
    outcome, events = _failed_parent(tmp_path)
    [failed] = outcome.results["split"]
    assert failed.failure is not None and failed.failure.type == "LicenseRefused"
    assert "blocked" in [e.kind for e in events if e.node == "hear"]
    assert outcome.blocked["hear"] and not outcome.done


@pytest.mark.usefixtures("elements")
def test_blocked_names_its_upstream(tmp_path: Path) -> None:
    """The `blocked` event of the block under the failed `split` names `split`, as pydra's `Unrunnable` does."""
    _, events = _failed_parent(tmp_path)
    [blocked] = [e for e in events if e.kind == "blocked"]
    assert (blocked.node, blocked.upstream) == ("hear", ("split",))


class Unbuildable(Exception):  # noqa: N818 - the error a test raises
    """The error building a result raises here."""


class UnbuildableStore(runner.SenselabStore):
    """The run's records, refusing the result of every compiled node's job: its pydra `Result` cannot be built."""

    def record(self, checksum: str, result: Any) -> None:  # noqa: ANN401 - pydra's Result
        """Raise `Unbuildable` for a node job's result; hold any other."""
        if getattr(type(result.task), "senselab_node", None) is not None:
            raise Unbuildable("no pydra result")
        super().record(checksum, result)


def test_unbuilt_result_failure_is_recorded(tmp_path: Path) -> None:
    """A pool result whose pydra result cannot be built fails its job and the run raises that error."""
    with packaged(registry(TASK), tmp_path / "cache"), served(tmp_path / "pool") as (session, _):
        placed, values = planned(TASK, POOL_PROFILE, ["a"])
        with pytest.raises(Unbuildable):
            runner.PydraRunner(profile=POOL_PROFILE, work_dir=tmp_path / "pydra").run_plan(
                placed,
                session,
                values=values,
                events=EventLog(tmp_path / "run", "a1", 1),
                store=UnbuildableStore(tmp_path / "records"),
            )


def test_foreign_error_is_an_unreported_entry() -> None:
    """An entry the driver reported is not foreign, nor a nested workflow's `nodes` entry; any other is."""
    reported = error_entry("n_a", 0, ValueError("ran"), reported=True)
    unresolved = error_entry("n_b", 0, ValueError("no input"), phase="resolution")
    nested = error_entry("inner", None, ValueError("its nodes"), phase="nodes")
    assert runner.foreign_errors([reported, unresolved, nested]) == [unresolved]


def test_nested_runner_failure_is_foreign() -> None:
    """A `run` entry the runner made for a nested workflow job, which the driver never reported, is foreign."""
    made = error_entry("inner", 0, ValueError("could not build"), path=(("outer", 1),))
    assert runner.foreign_errors([made]) == [made]


def test_pipeline_element_holding_a_failed_job_is_not_foreign() -> None:
    """A `run` entry of a pipeline element is not foreign when the driver settled one of its inner jobs failed."""
    twin = error_entry("n_p", None, ValueError("its twin's node failed"), state_key=(2, 0))
    assert runner.foreign_errors([twin], {"p/f": [(2, 0)]}) == []
    assert runner.foreign_errors([twin], {"p/f": [(0, 0)], "q/f": [(2, 0)], "p": [(2, 0)]}) == [twin]


def test_same_label_in_two_frames_does_not_mask_a_foreign_error() -> None:
    """A reported entry of `n_a(0)` in the root frame leaves the unreported `n_a(0)` of a nested frame foreign."""
    reported = error_entry("n_a", 0, ValueError("ran"), reported=True)
    nested = error_entry("n_a", 0, ValueError("no input"), phase="resolution", path=(("outer", 0),))
    assert runner.foreign_errors([reported, nested]) == [nested]


def test_no_label_join() -> None:
    """The driver keeps no set of reported labels: what it reported is pydra's `JobErrorEntry.reported`."""
    tree = ast.parse(inspect.getsource(runner))
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "reported" and _on_self(n)]


def _on_self(node: ast.Attribute) -> bool:
    return isinstance(node.value, ast.Name) and node.value.id == "self"


def test_status_reports_the_pools_holds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`Run.status` lists the holds of the run's queues in the pool's newest epoch, listing no ticket or segment."""
    listed: list[str] = []
    reader = threading.current_thread()
    for name in ("settled", "depth", "work"):
        monkeypatch.setattr(PoolRoot, name, _counted(getattr(PoolRoot, name), name, reader, listed))
    current, older = "ab" * 32, "cd" * 32
    with packaged(registry(TASK), tmp_path / "cache"), served(tmp_path / "pool") as (session, _):
        placed, values = planned(TASK, POOL_PROFILE, ["a"])
        run = start(placed, session, values=values)
        assert run.wait(timeout=60).done
        pool = session.pool.pool
        [queue] = pool.queues()
        pool.hold(queue, 1, older)
        epoch = pool.take_epoch()
        pool.hold(queue, epoch, current)
        pool.hold("other", epoch, current)
        listed.clear()
        assert run.status().holds == (PoolHold(queue=queue, residency=current, epoch=epoch),)
    assert listed == []


def _counted(read: Any, name: str, reader: threading.Thread, listed: list[str]) -> Any:  # noqa: ANN401 - a method
    """Return `read`, recording `name` in `listed` each time `reader` calls it."""

    def counting(*args: object, **kwargs: object) -> object:
        if threading.current_thread() is reader:
            listed.append(name)
        return read(*args, **kwargs)

    return counting
