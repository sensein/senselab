"""Samples of the graph document's types, for the value contracts."""

from collections.abc import Callable

from senselab_core.kernel.built import BuiltWith
from senselab_core.kernel.graph import (
    Edge,
    Graph,
    GraphIssue,
    LoopNode,
    PipelineNode,
    RouteCase,
    RouteNode,
    TaskNode,
    _NodeFields,
)

Register = Callable[..., None]


def register_graph_samples(register: Register) -> None:
    """Register samples of the graph document's types with `register` (`values.register_samples`)."""
    nodes = (
        TaskNode(id="e", task="speech.embed", task_version="1", params={"w": 2}, backend_params={"b": {"n": [1]}}),
        TaskNode(id="p", task="speech.pool", task_version="1", model="org/m@main", over="session"),
    )
    edges = (
        Edge(source="input.clips", target="e.audio", kind="map"),
        Edge(source="e.v", target="p.vs", kind="gather"),
        Edge(source="e.v", target="q.vs", kind="collect", position=0),
        Edge(source="input.clips", target="q.vs", kind="map", position=1),
    )
    inner = Graph(inputs={"a": "Audio"}, nodes=nodes[:1], edges=(Edge(source="input.a", target="e.audio"),))
    other = Graph(inputs={"a": "Audio"}, outputs={"o": "input.a"})
    cases = (RouteCase(id="speech", when="v.ok", graph=inner), RouteCase(id="quiet", when="w.ok", graph=other))
    register(
        _NodeFields, lambda: [_NodeFields(id="a"), _NodeFields(id="b", over="session")], invalid_updates=[{"id": "a.b"}]
    )
    register(TaskNode, lambda: nodes, invalid_updates=[{"id": "a.b"}, {"task": ""}, {"params": [1]}])
    register(
        PipelineNode,
        lambda: [
            PipelineNode(id="p", kind="pipeline", graph=inner),
            PipelineNode(id="q", kind="pipeline", graph=other),
        ],
        invalid_updates=[{"kind": "task"}],
    )
    register(RouteCase, lambda: cases, invalid_updates=[{"when": "v"}, {"id": "otherwise"}])
    register(
        RouteNode,
        lambda: [
            RouteNode(id="r", kind="route", cases=cases),
            RouteNode(id="r", kind="route", cases=cases[1:], otherwise=inner),
        ],
        invalid_updates=[{"cases": ()}, {"cases": (cases[0], cases[0])}],
    )
    body = Graph(inputs={"a": "Audio"}, outputs={"done": "input.a", "a": "input.a"})
    register(
        LoopNode,
        lambda: [
            LoopNode(id="l", kind="loop", body=body, until="done", carry={"a": "a"}, max_rounds=4),
            LoopNode(id="l", kind="loop", body=body, until="a", carry={"a": "done"}),
        ],
        invalid_updates=[{"max_rounds": 0}, {"carry": {}}, {"body": Graph(outputs={"rounds": "input.a"})}],
    )
    register(Edge, lambda: edges, invalid_updates=[{"kind": "route"}, {"source": "a"}, {"position": -1}])
    register(
        Graph,
        lambda: [Graph(inputs={"clips": "list[Audio]"}, nodes=nodes, edges=edges, outputs={"v": "p.v"}), Graph()],
        invalid_updates=[{"format": "graph@1.0"}, {"nodes": (nodes[0], nodes[0])}, {"inputs": {"x": "list["}}],
    )
    register(
        BuiltWith,
        lambda: [
            BuiltWith(name="mask", settings={"pad_s": 1.0, "labels": ["a"]}, defaults={"pad_s": 0.3}),
            BuiltWith(name="mask"),
        ],
        invalid_updates=[{"name": ""}, {"settings": ["pad_s"]}],
    )
    register(
        GraphIssue,
        lambda: [
            GraphIssue(code="cycle", node="a", port=None, message="nodes ['a'] form a cycle"),
            GraphIssue(code="unknown_port", node=None, port="x", message="the graph declares no input 'x'"),
        ],
        invalid_updates=[{"code": "other"}, {"message": ""}],
    )
