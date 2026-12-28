"""TRIAL: `each`, `gather`, `group` and `route` written as functions, run by the plan runner beside today's graphs."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from elements_fixture import ECHO, FRAGILE, GATE, HEAR, JOIN, KEPT, MAYBE, SPLIT, TITLE, packaged_here
from routes_fixture import branch, edge, task
from runs_fixture import run_served
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.declare import TaskSpec
from senselab_core.kernel.graph import Graph
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution import native
from senselab_core.runtime.execution.native import each, gather, group, route
from senselab_core.runtime.planner import Plan, plan
from senselab_core.testing.pools import POOL_PROFILE

pytestmark = pytest.mark.contract


@dataclass(frozen=True)
class Tool:
    """A configured tool of the element tasks."""

    spec: TaskSpec
    params: Mapping[str, Any] = field(default_factory=dict)
    backend_params: Mapping[str, Any] = field(default_factory=dict)
    model: None = None


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plans read the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


@native.Pipeline
def titled(answer: Any, title: Any) -> Any:  # noqa: ANN401
    """The title by one tool where the answer is yes, by another where it is not, then titled again."""
    gate = native.add(Tool(GATE), id="g", answer=answer)
    chosen = route(
        gate.ok,
        then=lambda title: {"value": native.add(Tool(TITLE), id="a", title=title).value},
        otherwise=lambda title: {"value": native.add(Tool(MAYBE), id="o", maybe=title).value},
        title=title,
    )
    native.add(Tool(KEPT), id="q", kept=chosen.value)
    return native.add(Tool(TITLE), id="k", title=chosen.value)


ROUTED = {
    "inputs": {"answer": "list[json]", "title": "list[json]"},
    "nodes": [
        task("g", GATE),
        {
            "id": "route",
            "kind": "route",
            "cases": [{"id": "then", "when": "g.ok", "graph": branch("a", TITLE, "title")}],
            "otherwise": branch("o", MAYBE, "maybe"),
        },
        task("q", KEPT),
        task("k", TITLE),
    ],
    "edges": [
        edge("input.answer", "g.answer", "map"),
        edge("input.title", "route.title", "map"),
        edge("route.value", "q.kept"),
        edge("route.value", "k.title"),
    ],
    "outputs": {"value": "k.value"},
}


@native.Pipeline
def joined(spans: Any) -> Any:  # noqa: ANN401
    """Hear each segment of a recording and join them, then join a participant's recordings."""
    parts = native.add(Tool(SPLIT), id="split", spans=spans)
    heard = native.add(Tool(HEAR), id="hear", audio=each(parts.segments))
    one = native.add(Tool(JOIN), id="one", values=gather(heard.value))
    return native.add(Tool(JOIN), id="all", values=group(one.value, by="participant"))


JOINED = {
    "inputs": {"spans": "list[json]"},
    "nodes": [task("split", SPLIT), task("hear", HEAR), task("one", JOIN), task("all", JOIN, over="participant")],
    "edges": [
        edge("input.spans", "split.spans", "map"),
        edge("split.segments", "hear.audio", "map"),
        edge("hear.value", "one.values", "gather"),
        edge("one.value", "all.values"),
    ],
    "outputs": {"value": "all.value"},
}


@native.Pipeline
def chained(spans: Any) -> Any:  # noqa: ANN401
    """Two steps on each segment, one of which fails on the letter `a`, then joined per recording and participant."""
    parts = native.add(Tool(SPLIT), id="split", spans=spans)
    same = native.add(Tool(ECHO), id="echo", echo=each(parts.segments))
    heard = native.add(Tool(FRAGILE), id="hear", fragile=same.audio)
    one = native.add(Tool(JOIN), id="one", values=gather(heard.value))
    return native.add(Tool(JOIN), id="all", values=group(one.value, by="participant"))


CHAINED = {
    "inputs": {"spans": "list[json]"},
    "nodes": [
        task("split", SPLIT),
        task("echo", ECHO),
        task("hear", FRAGILE),
        task("one", JOIN),
        task("all", JOIN, over="participant"),
    ],
    "edges": [
        edge("input.spans", "split.spans", "map"),
        edge("split.segments", "echo.echo", "map"),
        edge("echo.audio", "hear.fragile"),
        edge("hear.value", "one.values", "gather"),
        edge("one.value", "all.values"),
    ],
    "outputs": {"value": "all.value"},
}


def _records(rows: list[dict[str, str]], people: list[str]) -> RecordSet:
    return RecordSet(
        [
            Record(id=f"r{i}", entities={"participant": p}, inputs={k: ValueInput(value=v) for k, v in row.items()})
            for i, (row, p) in enumerate(zip(rows, people, strict=True))
        ]
    )


def _plan(graph: Graph, data: RecordSet) -> Plan:
    return plan(graph, data, config=RunConfig(), execution=POOL_PROFILE)


def _said(placed: Plan) -> tuple[Any, ...]:
    edges = sorted((e.source, e.target, e.kind, e.position or 0, e.route or "") for e in placed.graph.edges)
    nodes = sorted((n.id, n.node.task, n.node.over or "", n.gates) for n in placed.graph.nodes)
    return nodes, edges, dict(placed.graph.outputs), dict(placed.graph.inputs)


@pytest.mark.parametrize(
    ("pipeline", "document", "rows"),
    [
        (titled, ROUTED, [{"answer": a, "title": f"x{i}"} for i, a in enumerate(["yes", "no", "unknown", "yes"])]),
        (joined, JOINED, [{"spans": s} for s in ("b,c", "d", "a,e", "f,g")]),
        (chained, CHAINED, [{"spans": s} for s in ("b,c", "d,a,e", "f", "g,h")]),
    ],
    ids=["route", "each-gather-group", "two-steps-each"],
)
def test_a_function_runs_as_todays_graph(
    pipeline: native.Pipeline, document: dict[str, Any], rows: list[dict[str, str]], tmp_path: Path
) -> None:
    """The same graph, values, absences, failures, blocked readers, events and checksums."""
    data = _records(rows, ["p2", "p1", "p2", "p1"])
    placed = _plan(pipeline.construct().graph(), data)
    today = _plan(Graph.model_validate(document), data)
    assert _said(placed) == _said(today)
    with native.driven_by(pipeline) as driven:
        outcome, values, events = run_served(placed, tmp_path / "native")
    assert len(driven) == 1
    before, held, logged = run_served(today, tmp_path / "today")
    assert values == held and outcome.done == before.done
    assert (outcome.absent, outcome.blocked) == (before.absent, before.blocked)

    def ended(events: Any) -> Any:  # noqa: ANN401
        kept = [e for e in events if e.job and e.kind in ("finished", "failed", "absent", "blocked")]
        return sorted((e.job.node, e.job.element, e.kind, e.key or "", str(e.failure)) for e in kept)

    assert ended(events) == ended(logged)
