"""A function pipeline: its definition, construction into a pydra workflow, and the graph read off it."""

import functools
import inspect
import typing
import warnings
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from senselab_core.kernel.declare import list_item
from senselab_core.kernel.graph import (
    GRAPH_INPUT,
    OTHERWISE,
    PATH_SEPARATOR,
    Edge,
    Graph,
    Leaf,
    LeafEdge,
    LeafGraph,
    RouteCase,
    RouteNode,
    split,
    task_node,
)
from senselab_core.kernel.pipeline import CASE_THEN, PipelineError
from senselab_core.runtime.execution import compiler, nodes
from senselab_core.runtime.execution.compiler import GATHERED, MERGED, NODE, graph_node
from senselab_core.runtime.execution.executor import GraphScope
from senselab_core.runtime.execution.nodes import (
    ELEMENTS,
    PORT,
    PORT_INPUT,
    RECORDS,
    RECORD_FIELD,
)
from senselab_core.runtime.execution.pipelines.build import BUILD, _Build, _named, author_outputs
from senselab_core.runtime.execution.pipelines.types import Outputs, Recordings, port_name, port_type, unwrap
from senselab_core.runtime.planner import Plan
from senselab_core.vendor.pydra.compose import python, workflow
from senselab_core.vendor.pydra.utils.typing import TypeParser


@dataclass(frozen=True)
class Pipeline:
    """A pipeline: `function`, whose parameters are its inputs and whose keyword-only ones are its `settings`.

    Called while another pipeline is written, its steps are added to that one, under its name.
    """

    function: Callable[..., Any]
    settings: Mapping[str, Any] = field(default_factory=dict)
    pins: Mapping[str, str] = field(default_factory=dict)

    @property
    def name(self) -> str:
        """The function's name."""
        return self.function.__name__

    @functools.cached_property
    def inputs(self) -> dict[str, str]:
        """The port type of each input, from the function's annotations."""
        hints = typing.get_type_hints(self.function)
        held = inspect.signature(self.function).parameters.values()
        return {p.name: port_name(hints[p.name]) for p in held if p.kind is not p.KEYWORD_ONLY}

    @property
    def defaults(self) -> dict[str, Any]:
        """Each setting with its value: the one given, else the function's default."""
        held = inspect.signature(self.function).parameters.values()
        return {p.name: self.settings.get(p.name, p.default) for p in held if p.kind is p.KEYWORD_ONLY}

    def set(self, **settings: Any) -> "Pipeline":  # noqa: ANN401
        """Return the pipeline with `settings` changed."""
        if unknown := sorted(set(settings) - set(self.defaults)):
            raise PipelineError(f"{self.name} has no setting {unknown}; it has {sorted(self.defaults)}")
        return replace(self, settings={**self.settings, **settings})

    def __call__(self, **inputs: Any) -> Outputs:  # noqa: ANN401
        """Add the steps of the pipeline to the one under construction."""
        build = BUILD.get()
        if build is None:
            raise PipelineError(f"{self.name} is called on data by `senselab`, not here")
        outer, path = build.prefix, build.distinct(self.name)
        build.prefix = f"{path}__"
        try:
            return Outputs(path, author_outputs(self.function(**inputs, **self.settings), self.name))
        finally:
            build.prefix = outer

    def construct(self, placed: Plan | None = None) -> "Constructed":
        """Have pydra construct the workflow: over the records of `placed`, its calls settled, or with neither."""
        build = _Build(placed, pins=self.pins)
        found: dict[str, Any] = {}
        records = python.define(
            nodes.record_row,
            version=nodes.NODE_VERSION,
            code_hash=nodes.CODE_HASH,
            inputs={"scope": GraphScope, RECORD_FIELD: int},
            outputs={f"{GRAPH_INPUT}{p}": Any for p in self.inputs},
            name=RECORDS,
        )
        records.senselab_node = None

        def construct(scope: GraphScope, rows: list[int]) -> Any:  # noqa: ANN401 - lazy outputs
            for held in (build.made, build.tools, build.merged, build.over, found):
                held.clear()  # pydra may construct a workflow again
            read = workflow.add(records(scope=scope).split(row=rows), name=RECORDS)
            given: dict[str, Any] = {}
            for port, declared in self.inputs.items():
                lazy = getattr(read, f"{GRAPH_INPUT}{port}")
                item = list_item(declared)
                lazy._type = read._node.state.nest_output_type(port_type(item or declared))
                given[port] = lazy if item is None else Recordings(port, lazy)
            token = BUILD.set(build)
            try:
                found.update(author_outputs(self.function(**given, **self.settings), self.name))
            finally:
                BUILD.reset(token)
            return tuple(found.values())

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, message="version=")
            outputs = ["out"]  # named after the construction, which is what knows them

            held = _Constructor(construct)

            def whole(scope: GraphScope, rows: list[int]) -> Any:  # noqa: ANN401
                return held(scope, rows)[0]

            cls = workflow.define(
                whole,
                inputs={"scope": GraphScope, "rows": list[int]},
                outputs=dict.fromkeys(outputs, Any),
                name="plan",
                version=nodes.NODE_VERSION,
                code_hash=nodes.CODE_HASH,
            )
        rows = [0] if placed is None else list(range(len(placed.manifest.rows)))
        task = cls(scope=GraphScope(plan_hash="0" * 64 if placed is None else placed.hash), rows=rows)
        return Constructed(self, build, task, task.construct(), found)


class _Constructor:
    """A construction pydra calls and never hashes: hashed, it walks every library the author's function reaches."""

    def __init__(self, construct: Callable[..., Any]) -> None:
        """Hold the constructor."""
        self.construct = construct

    def __call__(self, scope: GraphScope, rows: list[int]) -> Any:  # noqa: ANN401 - lazy outputs
        """Construct."""
        return self.construct(scope, rows)

    def __bytes_repr__(self, cache: object) -> Iterator[bytes]:  # noqa: ARG002 - pydra's protocol
        """Give this object's own name: each construction has a workflow class of its own, which pydra caches by."""
        yield f"construction {id(self)}".encode()


@dataclass(frozen=True)
class Constructed:
    """A pipeline pydra constructed: the task the driver runs, its workflow, and each output's lazy value."""

    pipeline: Pipeline
    build: _Build
    task: Any
    workflow: Any
    outputs: Mapping[str, Any]

    def _source(self, lazy: Any) -> list[tuple[str, str, str | None]]:  # noqa: ANN401
        """Return what `lazy` reads: `<path>.<port>`, the edge kind and the route it is read through; one per branch."""
        name, held = lazy._node.name, lazy._field
        if name == RECORDS:
            return [(f"input.{held.removeprefix(GRAPH_INPUT)}", "map", None)]
        if name.startswith(MERGED):
            ref, branches = self.build.merged[name]
            return [(self._source(v)[0][0], "plain", ref) for v in branches.values()]
        path = graph_node([name], copies=True)
        kind = "map" if held.startswith(ELEMENTS) else "gather" if name.startswith(GATHERED) else "plain"
        return [(f"{path}.{nodes.output_port(held)}", kind, None)]

    def leaf(self) -> LeafGraph:
        """Return the graph the runner reads (`Plan.graph`), read off the pydra workflow."""
        leaves, edges = [], []
        for node in self.workflow.nodes:
            path = graph_node([node.name])
            if path is None:
                continue
            tool = self.build.tools[path]
            held = task_node(
                path.rsplit(PATH_SEPARATOR, 1)[-1],
                over=self.build.over.get(path),
                task=tool.spec.name,
                task_version=tool.spec.version,
                params=tool.params,
                backend_params=tool.backend_params,
                model=tool.model,
            )
            held = held.model_copy(
                update={"params": tool.spec.params.model_validate(dict(held.params)).model_dump(mode="json")}
            )
            gates = node.gates
            order = [v for k, v in gates.items() if k != "_when"] + ([gates["_when"]] if "_when" in gates else [])
            leaves.append(Leaf(path, held, tuple(self._source(g)[0][0] for g in order)))
            for field_, lazy in node.lazy_inputs:
                port, _, position = field_.removeprefix(PORT_INPUT).partition("[")
                nested = [v for v in node.entries if v == field_]
                target = f"{path}.{node.entries[field_][0].removeprefix(PORT_INPUT) if nested else port}"
                at = (
                    [k for k in node.entries if node.entries[k][0] == node.entries[field_][0]].index(field_)
                    if nested
                    else None
                )
                for source, kind, through in self._source(lazy):
                    edges.append(LeafEdge(source, target, "collect" if nested else kind, at, through))  # type: ignore[arg-type]
        outputs = {n: self._source(v)[0][0] for n, v in self.outputs.items()}
        inputs = {p: k if list_item(k) else f"list[{k}]" for p, k in self.pipeline.inputs.items()}
        return LeafGraph(inputs, tuple(leaves), tuple(edges), outputs, {})

    def graph(self) -> Graph:
        """Return the `Graph` document today's planner takes, written from `leaf`: a pipeline inside is flat."""
        leaf = self.leaf()
        routes = {p for p in self.build.merged if not p.startswith(MERGED)}
        inside = {n.id: next((r for r in routes if n.id.startswith(r + PATH_SEPARATOR)), None) for n in leaf.nodes}
        if len(routes) == 0:
            return Graph(
                inputs=dict(leaf.inputs),
                nodes=tuple(n.node for n in leaf.nodes),
                edges=tuple(
                    Edge(source=e.source, target=e.target, kind=e.kind, position=e.position) for e in leaf.edges
                ),
                outputs=dict(leaf.outputs),
            )
        [route_id] = routes
        merged = {r: v for n, (r, v) in self.build.merged.items() if n.startswith(MERGED)}
        cases: dict[str, Graph] = {}
        into: dict[str, LeafEdge] = {}
        for case in dict.fromkeys(n.id.split(PATH_SEPARATOR)[1] for n in leaf.nodes if inside[n.id]):
            prefix = f"{route_id}{PATH_SEPARATOR}{case}{PATH_SEPARATOR}"
            edges, inputs = [], {}
            for e in leaf.edges:
                if not e.target.startswith(prefix):
                    continue
                source = e.source.removeprefix(prefix)
                if not e.source.startswith(prefix):
                    port = e.source.replace(".", "_")
                    into[port] = e
                    kind = e.source.startswith("input.") and list_item(leaf.inputs[split(e.source)[1]])
                    inputs[port] = kind or self._kind(leaf, e.source)
                    source = f"input.{port}"
                edges.append(Edge(source=source, target=e.target.removeprefix(prefix)))
            outputs = {
                split(r)[1]: self._source(v[k])[0][0].removeprefix(prefix)
                for r, v in merged.items()
                for k in (str(len(cases)),)
            }
            held = tuple(n.node for n in leaf.nodes if n.id.startswith(prefix))
            cases[case] = Graph(inputs=inputs, nodes=held, edges=tuple(edges), outputs=outputs)
        gate = next(n.gates[0] for n in leaf.nodes if inside[n.id])
        every = {p: k for g in cases.values() for p, k in g.inputs.items()}
        cases = {c: g.model_copy(update={"inputs": every}) for c, g in cases.items()}
        node = RouteNode(
            id=route_id,
            kind="route",
            cases=(RouteCase(id=CASE_THEN, when=gate, graph=cases[CASE_THEN]),),
            otherwise=cases.get(OTHERWISE),
        )
        at_root = [n.node for n in leaf.nodes if not inside[n.id]]
        edges = [Edge(source=e.source, target=f"{route_id}.{p}", kind=e.kind) for p, e in into.items()]
        done = set()
        for e in leaf.edges:
            if inside[split(e.target)[0]] or (e.route, e.target) in done:
                continue
            done.add((e.route or e.source, e.target))
            edges.append(Edge(source=e.route or e.source, target=e.target, kind=e.kind, position=e.position))
        return Graph(inputs=dict(leaf.inputs), nodes=(*at_root, node), edges=tuple(edges), outputs=dict(leaf.outputs))

    def _kind(self, leaf: LeafGraph, ref: str) -> str:
        node, port = split(ref)
        name = next(n.name for n in self.workflow.nodes if graph_node([n.name]) == node)
        return port_name(TypeParser.strip_splits(getattr(self.workflow[name].lzout, f"{PORT}{port}")._type)[0])


def pins_of(placed: Plan) -> dict[str, str]:
    """Return the model each step of a run was pinned to, by step: the record a later process needs to go on with it."""
    held = placed.logical.models
    return {step: f"{m.ref.id}@{m.identity}" for step, m in held.items() if m is not None}
