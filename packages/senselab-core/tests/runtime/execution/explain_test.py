"""`Plan.explain`'s store counts: pydra's `GraphRunner.plan` over the run's store, chasing through served entries."""

import dataclasses
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from elements_fixture import GATE, HEAR, JOIN, KEPT, MAYBE, SPLIT, TAG, TITLE, packaged_here
from loops_fixture import looped
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.graph import Edge, Graph, LeafGraph, TaskNode
from senselab_core.kernel.rounds import round_of
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution import runner
from senselab_core.runtime.execution.events import TERMINAL, EventLog, read_events
from senselab_core.runtime.execution.plan_walk import StoreCounts, store_counts
from senselab_core.runtime.execution.portable import open_store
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


PARTICIPANTS = ["p2", "p1", "p2"]
"""Each row's participant: the first and third rows are one group."""


def _plan(graph: Graph, rows: Sequence[str]) -> Plan:
    port = next(iter(graph.inputs))
    records = [
        Record(id=f"r{i}", entities={"participant": PARTICIPANTS[i]}, inputs={port: ValueInput(value=v)})
        for i, v in enumerate(rows)
    ]
    return plan(graph, RecordSet(records), config=RunConfig(), execution=POOL_PROFILE)


def _warm(graph: Graph, rows: Sequence[str], root: Path, store: Path | None = None) -> Path:
    """Run `graph` over `rows` on a pool served under `root`, its store at `store` when given; return its store."""
    placed = _plan(graph, rows)
    with served(root, store=store) as (session, _):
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


def _task(node: str, task: Any, **fields: str) -> dict[str, Any]:  # noqa: ANN401 - a TaskSpec
    return {"id": node, "task": task.name, "task_version": "1", **fields}


def _edge(source: str, target: str, kind: str = "plain", **fields: int) -> dict[str, Any]:
    return {"source": source, "target": target, "kind": kind, **fields}


def _pipeline(inputs: dict[str, str], nodes: list[Any], edges: list[Any], value: str) -> dict[str, Any]:
    return {
        "id": "p",
        "kind": "pipeline",
        "graph": {"inputs": inputs, "nodes": nodes, "edges": edges, "outputs": {"value": value}},
    }


TITLES = ["x", "y", "x"]
SPANS = ["b,c", "g", "b,c"]
"""Rows whose third repeats the first."""
GRAPHS: dict[str, tuple[Graph, list[str]]] = {
    "chain": (CHAIN, TITLES),
    "chain_nested": (
        Graph.model_validate(
            {
                "inputs": {"title": "list[json]"},
                "nodes": [
                    _pipeline(
                        {"title": "json"},
                        [_task("a", TITLE), _task("b", TITLE)],
                        [_edge("input.title", "a.title"), _edge("a.value", "b.title")],
                        "b.value",
                    )
                ],
                "edges": [_edge("input.title", "p.title", "map")],
            }
        ),
        TITLES,
    ),
    "split_join": (
        Graph.model_validate(
            {
                "inputs": {"spans": "list[json]"},
                "nodes": [_task("split", SPLIT), _task("h", HEAR), _task("j", JOIN)],
                "edges": [
                    _edge("input.spans", "split.spans", "map"),
                    _edge("split.segments", "h.audio", "map"),
                    _edge("h.value", "j.values", "gather"),
                ],
            }
        ),
        SPANS,
    ),
    "split_join_nested": (
        Graph.model_validate(
            {
                "inputs": {"spans": "list[json]"},
                "nodes": [
                    _task("split", SPLIT),
                    _pipeline({"audio": "Audio"}, [_task("h", HEAR)], [_edge("input.audio", "h.audio")], "h.value"),
                    _task("j", JOIN),
                ],
                "edges": [
                    _edge("input.spans", "split.spans", "map"),
                    _edge("split.segments", "p.audio", "map"),
                    _edge("p.value", "j.values", "gather"),
                ],
            }
        ),
        SPANS,
    ),
    "hoisted": (
        Graph.model_validate(
            {
                "inputs": {"spans": "list[json]"},
                "nodes": [
                    _task("split", SPLIT),
                    _pipeline(
                        {"title": "json", "audio": "Audio"},
                        [_task("t", TITLE), _task("h", TAG)],
                        [
                            _edge("input.title", "t.title"),
                            _edge("input.audio", "h.segment"),
                            _edge("t.value", "h.label"),
                        ],
                        "h.value",
                    ),
                ],
                "edges": [
                    _edge("input.spans", "split.spans", "map"),
                    _edge("input.spans", "p.title", "map"),
                    _edge("split.segments", "p.audio", "map"),
                ],
            }
        ),
        SPANS,
    ),
}
GRAPHS["over"] = (
    Graph.model_validate(
        {
            "inputs": {"title": "list[json]"},
            "nodes": [_task("t", TITLE), _task("j", JOIN, over="participant"), _task("k", TITLE)],
            "edges": [
                _edge("input.title", "t.title", "map"),
                _edge("t.value", "j.values"),
                _edge("j.value", "k.title"),
            ],
        }
    ),
    TITLES,
)
GRAPHS["collect"] = (
    Graph.model_validate(
        {
            "inputs": {"title": "list[json]"},
            "nodes": [_task("a", TITLE), _task("b", TITLE), _task("j", JOIN)],
            "edges": [
                _edge("input.title", "a.title", "map"),
                _edge("a.value", "b.title"),
                _edge("b.value", "j.values", "collect", position=0),
                _edge("a.value", "j.values", "collect", position=1),
            ],
        }
    ),
    TITLES,
)
GRAPHS["chain_nested_twin_rows"] = (GRAPHS["chain_nested"][0], ["x", "g", "g"])
"""The nested chain whose last pipeline element is the twin of an element computed on a cold store."""
GRAPHS["pipeline_after_mapped"] = (
    Graph.model_validate(
        {
            "inputs": {"title": "list[json]"},
            "nodes": [
                _task("a", TITLE),
                _pipeline({"title": "json"}, [_task("t", TITLE)], [_edge("input.title", "t.title")], "t.value"),
            ],
            "edges": [_edge("input.title", "a.title", "map"), _edge("a.value", "p.title")],
        }
    ),
    TITLES,
)
"""A pipeline whose input is a per-element upstream node's output."""
ABSENT_ROWS = ["x", "content", "z"]
"""Rows whose second `MAYBE` gives a content absence."""


def _maybe(nodes: list[Any], edges: list[Any]) -> Graph:
    """Return a graph of `t` (`MAYBE`) mapped over the rows, with `nodes` and `edges`."""
    return Graph.model_validate(
        {
            "inputs": {"title": "list[json]"},
            "nodes": [_task("t", MAYBE), *nodes],
            "edges": [_edge("input.title", "t.maybe", "map"), *edges],
        }
    )


GRAPHS |= {
    "absent_flat": (_maybe([_task("r", TITLE)], [_edge("t.value", "r.title")]), ABSENT_ROWS),
    "absent_chain": (
        _maybe([_task("r", TITLE), _task("s", TITLE)], [_edge("t.value", "r.title"), _edge("r.value", "s.title")]),
        ABSENT_ROWS,
    ),
    "absent_collect": (
        _maybe(
            [_task("u", TITLE), _task("j", JOIN)],
            [
                _edge("input.title", "u.title", "map"),
                _edge("t.value", "j.values", "collect", position=0),
                _edge("u.value", "j.values", "collect", position=1),
            ],
        ),
        ABSENT_ROWS,
    ),
    "absent_over": (
        _maybe(
            [_task("j", JOIN, over="participant"), _task("k", TITLE)],
            [_edge("t.value", "j.values"), _edge("j.value", "k.title")],
        ),
        ABSENT_ROWS,
    ),
    "absent_accepted": (_maybe([_task("k", KEPT)], [_edge("t.value", "k.kept")]), ABSENT_ROWS),
    "absent_pipeline": (
        _maybe(
            [_pipeline({"title": "json"}, [_task("r", TITLE)], [_edge("input.title", "r.title")], "r.value")],
            [_edge("t.value", "p.title")],
        ),
        ABSENT_ROWS,
    ),
}


def _routed(otherwise: bool, *readers: Any) -> Graph:  # noqa: ANN401 - (node, task, port) readers
    """Return a graph routing each row's title on `g` (`GATE`) through case `yes` (`TITLE`), `readers` reading it."""
    branch = {
        "inputs": {"title": "json"},
        "nodes": [_task("a", TITLE)],
        "edges": [_edge("input.title", "a.title")],
        "outputs": {"value": "a.value"},
    }
    other = {
        **branch,
        "nodes": [_task("o", KEPT)],
        "edges": [_edge("input.title", "o.kept")],
        "outputs": {"value": "o.value"},
    }
    route = {
        "id": "r",
        "kind": "route",
        "cases": [{"id": "yes", "when": "g.ok", "graph": branch}],
        "otherwise": other if otherwise else None,
    }
    return Graph.model_validate(
        {
            "inputs": {"title": "list[json]"},
            "nodes": [_task("g", GATE), route, *(_task(n, t) for n, t, _ in readers)],
            "edges": [
                _edge("input.title", "g.answer", "map"),
                _edge("input.title", "r.title", "map"),
                *(_edge("r.value", f"{n}.{p}") for n, _, p in readers),
            ],
        }
    )


GRAPHS |= {
    "route": (_routed(True, ("k", TITLE, "title")), ["yes", "no", "yes"]),
    "route_unrouted": (_routed(False, ("k", TITLE, "title"), ("q", KEPT, "kept")), ["yes", "no", "unknown"]),
    "route_env_gate": (
        _routed(True, ("k", TITLE, "title"), ("q", KEPT, "kept")),
        ["review:never-reviewed", "yes", "no"],
    ),
}
GRAPHS |= {
    "loop": (Graph.model_validate(looped()), ["0|u3", "0|c2", "0|u3"]),
    "loop_absent_until": (Graph.model_validate(looped()), ["0|a2", "0|u1", "1|c2"]),
    "loop_max_rounds": (Graph.model_validate(looped(max_rounds=2)), ["0|u9", "1|u9", "0|u1"]),
}
RECOMPUTED = {"route_env_gate"}
"""Graphs no store makes warm: a gate absent for its environment is computed by every run, its route deferred."""
STORES = {"cold": 0, "partly_warm": 1, "warm": 3}
"""How many of the rows a run has stored before explain reads the store."""


@pytest.mark.parametrize("warmed", STORES.values(), ids=list(STORES))
@pytest.mark.parametrize("name", list(GRAPHS))
def test_explain_counts_equal_the_runs_events(tmp_path: Path, name: str, warmed: int) -> None:
    """Each counted job ends as counted (served `cache_hit`, computed `finished`); every other is of a deferred node."""
    graph, rows = GRAPHS[name]
    store = tmp_path / "store"
    if warmed:
        _warm(graph, rows[:warmed], tmp_path / "warm", store=store)
    placed = _plan(graph, rows)
    work = tmp_path / "work"
    counted = store_counts(
        placed, bind_sources(placed), store=open_store(store, work), work=work, run=RunConfig(), profile=POOL_PROFILE
    )["cpu"]
    with served(tmp_path / "run", store=store) as (session, _):
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=tmp_path / "pydra").run_plan(
            placed, session, values=bind_sources(placed), events=EventLog(tmp_path / "events", "a1", 1)
        )
    assert outcome.done
    events = [e for e in read_events(tmp_path / "events") if e.kind in TERMINAL]
    _agrees(counted, {(e.job.node, e.job.element): e.kind for e in events if e.job is not None}, placed.graph)
    if warmed == len(rows) and name in RECOMPUTED:
        assert counted.computed == 1 and set(counted.deferred) == {"r/yes/a", "r/otherwise/o", "k", "q"}
    elif warmed == len(rows):
        assert not counted.deferred and counted.computed == 0


def test_accepting_jobs_are_counted_computed_as_the_run_computes_them(tmp_path: Path) -> None:
    """Over a store holding `t` alone, each accepting reader is `computed`, the absent one too, as the run ends it."""
    graph, rows = GRAPHS["absent_accepted"]
    store = tmp_path / "store"
    _warm(_maybe([], []), rows, tmp_path / "warm", store=store)
    placed = _plan(graph, rows)
    work = tmp_path / "work"
    counted = store_counts(
        placed, bind_sources(placed), store=open_store(store, work), work=work, run=RunConfig(), profile=POOL_PROFILE
    )["cpu"]
    assert sorted((n, e, o) for n, e, o in counted.jobs if n == "k") == [("k", (i,), "computed") for i in range(3)]
    with served(tmp_path / "run", store=store) as (session, _):
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=tmp_path / "pydra").run_plan(
            placed, session, values=bind_sources(placed), events=EventLog(tmp_path / "events", "a1", 1)
        )
    assert outcome.done
    events = [e for e in read_events(tmp_path / "events") if e.kind in TERMINAL]
    _agrees(counted, {(e.job.node, e.job.element): e.kind for e in events if e.job is not None}, placed.graph)


def _agrees(counted: StoreCounts, ended: dict[tuple[str, tuple[int, ...]], str], graph: LeafGraph) -> None:
    """Assert `counted` against a run's terminal events by job, and its deferred nodes against the jobs not counted.

    A loop round's job not counted is of its body's node, which is deferred; a body node may also be deferred when its
    newest counted round is computed, as explain cannot tell whether another round follows.
    """
    kinds = {"servable": "cache_hit", "computed": "finished", "absent": "absent"}
    jobs = {(node, element): kinds[outcome] for node, element, outcome in counted.jobs}
    assert jobs == {job: ended[job] for job in jobs}
    uncounted = {round_of(graph, node)[0] for node, _ in set(ended) - set(jobs)}
    assert uncounted <= set(counted.deferred)
    assert {n for n in set(counted.deferred) - uncounted if n.split("/", 1)[0] not in graph.loops} == set()


def test_unreadable_entry_is_undetermined_with_its_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A served entry whose summary members cannot be read is undetermined, the read error named; its readers wait."""
    store = _warm(SPLIT_HEAR, ["b,c"], tmp_path / "pool")
    original = PortableStore.read

    def unreadable(self: PortableStore, entry: Any, task: Any, *, outputs: Any = None) -> Any:  # noqa: ANN401
        if outputs is not None and "elements_segments" in outputs:
            raise OSError("the member is gone")
        return original(self, entry, task, outputs=outputs)

    monkeypatch.setattr(PortableStore, "read", unreadable)
    line = _counts(_plan(SPLIT_HEAR, ["b,c"]).explain(store=store, root=tmp_path / "runs"))
    assert line == (
        "class cpu: 0 servable, 0 computed, 1 undetermined (the entry of split (0,) cannot be read: the member is "
        "gone), nodes hear deferred"
    )
