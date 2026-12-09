"""A cancelled run gives every element whose list was produced a terminal event."""

import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from elements_fixture import BOTH, HEAR, SPLIT, packaged_here
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.runtime.call import RunConfig, bind_input
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution import runner
from senselab_core.runtime.execution.events import TERMINAL, EventLog, read_events
from senselab_core.runtime.execution.executor import RunCancelled
from senselab_core.runtime.planner import plan
from senselab_core.testing.pools import POOL_PROFILE, served
from senselab_core.vendor.pydra.engine.runner import GraphRunner

ROWS = ["b,c", "d,e,f"]


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The runner reads the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


@pytest.mark.contract
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Task 4d-9: a node not split itself learns its elements from pydra's rounds, which report a cancelled "
    "upstream's readers as one unexpanded block",
)
def test_every_element_whose_list_was_produced_gets_a_terminal_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelled once record 0's list is produced: each element of that list ends in every node reading it."""
    graph = Graph(
        inputs={"spans": "list[json]"},
        nodes=tuple(
            TaskNode(id=n, task=t.name, task_version="1") for n, t in (("split", SPLIT), ("hear", HEAR), ("both", BOTH))
        ),
        edges=(
            Edge(source="input.spans", target="split.spans", kind="map"),
            Edge(source="split.segments", target="hear.audio", kind="map"),
            Edge(source="hear.value", target="both.left"),
            Edge(source="hear.value", target="both.right"),
        ),
    )
    records = RecordSet([Record(id=f"r{i}", inputs={"spans": ValueInput(value=v)}) for i, v in enumerate(ROWS)])
    placed = plan(graph, records, config=RunConfig(), execution=POOL_PROFILE)
    values = {bind_input("x", "json", v)[0]: v for v in ROWS}
    cancel = threading.Event()
    complete = GraphRunner.complete

    def completing(self: GraphRunner, job: Any, outcome: Any) -> None:  # noqa: ANN401 - pydra's
        complete(self, job, outcome)
        if job.name == "n_split" and job.state_index == 0:
            cancel.set()

    monkeypatch.setattr(GraphRunner, "complete", completing)
    with served(tmp_path / "pool") as (session, _), pytest.raises(RunCancelled):
        runner.PydraRunner(profile=POOL_PROFILE, work_dir=tmp_path / "pydra").run_plan(
            placed, session, values=values, events=EventLog(tmp_path / "run", "a1", 1), cancel=cancel
        )
    events = read_events(tmp_path / "run")
    produced = [e.job.element[0] for e in events if e.node == "split" and e.job and e.kind == "finished"]
    ended = {(e.node, e.job.element) for e in events if e.job and e.kind in TERMINAL}
    expected = {(n, (r, i)) for r in produced for i in range(len(ROWS[r].split(","))) for n in ("hear", "both")}
    assert produced and expected <= ended
