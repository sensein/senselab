"""Route graphs over the element tasks: gates `g` and `h` on the records' answers, branches on their titles."""

from collections.abc import Mapping, Sequence
from typing import Any

from elements_fixture import BOTH, GATE, KEPT, MAYBE, TITLE
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.graph import Graph
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.planner import Plan, plan
from senselab_core.testing.pools import POOL_PROFILE


def task(node: str, spec: Any, **fields: Any) -> dict[str, Any]:  # noqa: ANN401 - a TaskSpec and node fields
    """Return task node `node` of `spec`, with node `fields`."""
    return {"id": node, "task": spec.name, "task_version": "1", **fields}


def edge(source: str, target: str, kind: str = "plain") -> dict[str, Any]:
    """Return an edge of `kind` from `source` to `target`."""
    return {"source": source, "target": target, "kind": kind}


def branch(node: str, spec: Any, port: str) -> dict[str, Any]:  # noqa: ANN401 - a TaskSpec
    """Return a branch of one `spec` node reading the route's `title` on `port`, its `value` the branch's."""
    return {
        "inputs": {"title": "json"},
        "nodes": [task(node, spec)],
        "edges": [edge("input.title", f"{node}.{port}")],
        "outputs": {"value": f"{node}.value"},
    }


def routed(cases: Sequence[dict[str, Any]], otherwise: dict[str, Any] | None, *readers: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return a graph gating route `r` on `g` (and `h`) over the records' answers, `readers` reading `r.value`.

    Its output is the value of reader `k`.
    """
    route = {"id": "r", "kind": "route", "cases": list(cases), "otherwise": otherwise}
    return {
        "inputs": {"first": "list[json]", "second": "list[json]", "title": "list[json]"},
        "nodes": [task("g", GATE), task("h", GATE), route, *(task(n, t) for n, t, _ in readers)],
        "edges": [
            edge("input.first", "g.answer", "map"),
            edge("input.second", "h.answer", "map"),
            edge("input.title", "r.title", "map"),
            *(edge("r.value", f"{n}.{p}") for n, _, p in readers),
        ],
        "outputs": {"value": "k.value"},
    }


TWO_CASES = routed(
    [
        {"id": "first", "when": "g.ok", "graph": branch("a", TITLE, "title")},
        {"id": "second", "when": "h.ok", "graph": branch("b", MAYBE, "maybe")},
    ],
    branch("o", KEPT, "kept"),
    ("k", TITLE, "title"),
)
"""Two cases and `otherwise`, `k` reading the merged value."""
ONE_CASE = routed(
    [{"id": "yes", "when": "g.ok", "graph": branch("a", TITLE, "title")}],
    None,
    ("k", TITLE, "title"),
    ("q", KEPT, "kept"),
)
"""One case and no `otherwise`, `k` propagating and `q` accepting the merged value."""


def route_plan(document: Mapping[str, Any], rows: Sequence[tuple[str, str]]) -> Plan:
    """Return `document` planned over records of (first answer, second answer), each titled by its index."""
    records = [
        Record(
            id=f"r{i}",
            inputs={
                "first": ValueInput(value=first),
                "second": ValueInput(value=second),
                "title": ValueInput(value=f"x{i}"),
            },
        )
        for i, (first, second) in enumerate(rows)
    ]
    return plan(Graph.model_validate(document), RecordSet(records), config=RunConfig(), execution=POOL_PROFILE)


CLASSIFIED = {
    "inputs": {"first": "list[json]", "second": "list[json]", "title": "list[json]"},
    "nodes": [
        task("c", GATE),
        task("x", TITLE),
        {
            "id": "r",
            "kind": "route",
            "cases": [
                {
                    "id": "yes",
                    "when": "c.ok",
                    "graph": {
                        "inputs": {"left": "json", "right": "json"},
                        "nodes": [task("a", BOTH)],
                        "edges": [edge("input.left", "a.left"), edge("input.right", "a.right")],
                        "outputs": {"value": "a.value"},
                    },
                }
            ],
            "otherwise": branch("o", TITLE, "title")
            | {"inputs": {"left": "json", "right": "json"}}
            | {"edges": [edge("input.left", "o.title")]},
        },
        task("k", TITLE),
    ],
    "edges": [
        edge("input.first", "c.answer", "map"),
        edge("input.title", "x.title", "map"),
        edge("x.value", "r.left"),
        edge("input.second", "r.right", "map"),
        edge("r.value", "k.title"),
    ],
    "outputs": {"value": "k.value"},
}
"""A route gated on mapped classifier `c` whose branches read mapped `x` and the records: three stateful upstreams."""
