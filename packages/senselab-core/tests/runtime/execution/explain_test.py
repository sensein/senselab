"""`Plan.explain`'s store counts: pydra's `GraphRunner.plan` over the run's store, chasing through served entries."""

import dataclasses
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from elements_fixture import HEAR, SPLIT, TITLE, packaged_here
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution import runner
from senselab_core.runtime.execution.events import EventLog
from senselab_core.runtime.execution.run import bind_sources
from senselab_core.runtime.planner import Plan, plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.pools import POOL_PROFILE, served
from senselab_core.vendor.pydra.engine.portable.store import PortableStore
from senselab_core.vendor.pydra.engine.runner import GraphRunner

pytestmark = pytest.mark.contract

CHAIN = Graph(
    inputs={"title": "list[json]"},
    nodes=(TaskNode(id="a", task=TITLE.name, task_version="1"), TaskNode(id="b", task=TITLE.name, task_version="1")),
    edges=(Edge(source="input.title", target="a.title", kind="map"), Edge(source="a.value", target="b.title")),
)
SPLIT_HEAR = Graph(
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
CLUSTER = (
    next(p for p in Path(__file__).resolve().parents if p.name == "packages")
    / "senselab-core/tests/data/profiles/cluster.yaml"
)


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plans read the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _plan(graph: Graph, rows: Sequence[str]) -> Plan:
    port = next(iter(graph.inputs))
    records = [Record(id=f"r{i}", inputs={port: ValueInput(value=v)}) for i, v in enumerate(rows)]
    return plan(graph, RecordSet(records), config=RunConfig(), execution=POOL_PROFILE)


def _warm(graph: Graph, rows: Sequence[str], root: Path) -> Path:
    """Run `graph` over `rows` on a pool served under `root`; return its store."""
    placed = _plan(graph, rows)
    with served(root) as (session, _):
        values = bind_sources(placed)
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=root / "pydra").run_plan(
            placed, session, values=values, events=EventLog(root / "run", "a1", 1)
        )
        assert outcome.done
        return Path(session.store.path)


def _counts(text: str) -> str:
    [line] = [line for line in text.splitlines() if line.startswith("class cpu:")]
    return line


def test_explain_counts_from_store_through_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The counts are pydra's plan over the run's store: served jobs, computed jobs, and readers of computed ones."""
    planned: list[Any] = []
    original = GraphRunner.plan

    def recorded(self: GraphRunner, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - pydra's Plan
        found = original(self, *args, **kwargs)
        planned.append(found)
        return found

    monkeypatch.setattr(GraphRunner, "plan", recorded)
    store = _warm(CHAIN, ["x", "y"], tmp_path / "pool")
    text = _plan(CHAIN, ["x", "y", "z"]).explain(store=store, root=tmp_path / "runs")
    assert _counts(text) == "class cpu: 4 servable, 1 computed, nodes b deferred"
    assert planned and {n.path for n in planned[0].nodes} >= {"n_a", "n_b"}


def test_explain_chases_stored_results_without_port_members(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A warm rerun counts every node served, reading each entry's summary members and never a `port_` member."""
    reads: list[tuple[str, ...]] = []
    original = PortableStore.read

    def recorded(self: PortableStore, entry: Any, task: Any, *, outputs: Any = None) -> Any:  # noqa: ANN401
        reads.append(tuple(outputs) if outputs is not None else ("<whole>",))
        return original(self, entry, task, outputs=outputs)

    store = _warm(SPLIT_HEAR, ["b,c"], tmp_path / "pool")
    monkeypatch.setattr(PortableStore, "read", recorded)
    text = _plan(SPLIT_HEAR, ["b,c"]).explain(store=store, root=tmp_path / "runs")
    assert _counts(text) == "class cpu: 3 servable, 0 computed"
    assert ("elements_segments",) in reads
    assert all(name.startswith(("scalar_", "elements_")) for names in reads for name in names)


def test_downstream_of_split_is_deferred(tmp_path: Path) -> None:
    """An element split over a list no stored entry gives is deferred, not counted."""
    text = _plan(SPLIT_HEAR, ["b,c", "d"]).explain(store=tmp_path / "empty", root=tmp_path / "runs")
    assert _counts(text) == "class cpu: 0 servable, 2 computed, nodes hear deferred"


def test_keys_below_unrun_node_deferred(tmp_path: Path) -> None:
    """A node reading a job the store does not serve is deferred: its key waits on that job's result."""
    store = _warm(CHAIN, ["x"], tmp_path / "pool")
    text = _plan(CHAIN, ["x", "y"]).explain(store=store, root=tmp_path / "runs")
    assert _counts(text) == "class cpu: 2 servable, 1 computed, nodes b deferred"


def test_explain_defers_when_serving_context_unknown(tmp_path: Path) -> None:
    """With workers on hosts chosen at submission, the store cannot be asked, and a reader of such a job is deferred."""
    store = _warm(CHAIN, ["x"], tmp_path / "pool")
    cluster = POOL_PROFILE.model_copy(update={"substrate": ExecutionProfile.load(CLUSTER).substrate})
    placed = dataclasses.replace(_plan(CHAIN, ["x"]), execution=cluster)
    line = _counts(placed.explain(store=store, root=tmp_path / "runs"))
    assert line.startswith("class cpu: 0 servable, 0 computed, 1 undetermined (the node a slurm worker runs on")
    assert line.endswith(", nodes b deferred")
