"""A placed plan compiled to a pydra workflow (`compile_plan`).

The workflow is a `records` node split over the manifest's rows, one node per graph node (a `map` edge reads the row,
so every mapped node shares the one record axis, and a node is split over its stateful upstreams paired by state key),
and, for each node a `gather` edge reads, a copy of it combined over its last split. Each task node is a compiled node
(`nodes`) and each pipeline node a nested workflow of them (`nodes.pipeline_class`), so pydra computes every job's
checksum from its record.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from senselab_core.kernel.graph import (
    INPUT,
    PATH_SEPARATOR,
    Edge,
    Graph,
    LeafEdge,
    LeafGraph,
    PipelineNode,
    TaskNode,
    element_axis,
    fan_out_issues,
    mapped_nodes,
    node_splits,
    order,
    split,
)
from senselab_core.runtime.call import packaged
from senselab_core.runtime.execution.executor import GraphScope
from senselab_core.runtime.execution.nodes import (
    ELEMENTS,
    GRAPH_INPUT,
    PORT,
    RECORD_FIELD,
    RECORDS,
    SCALAR,
    KeyedLockUnreadable,
    NodeInputs,
    NodeOutputs,
    graph_input,
    node_class,
    node_inputs,
    pipeline_class,
    plan_class,
    plan_config,
    port_input,
    records_class,
)
from senselab_core.runtime.planner import Plan, check_runnable
from senselab_core.vendor.pydra.compose import workflow
from senselab_core.vendor.pydra.utils.resources import ComputeResources

NODE = "n_"
"""The prefix of the pydra node of a graph node."""
GATHERED = "g_"
"""The prefix of the pydra node of a graph node's copy a `gather` edge reads."""


@dataclass(frozen=True)
class Feed:
    """How one input port of a compiled node is fed: the graph edge and its source node (`input` for a graph input)."""

    port: str
    edge: Edge | LeafEdge
    source: str
    source_port: str


def _feeds(graph: Graph | LeafGraph, node: str) -> list[Feed]:
    return [Feed(split(e.target)[1], e, *split(e.source)) for e in graph.edges if split(e.target)[0] == node]


def feeds(placed: Plan, node: str) -> list[Feed]:
    """Return how each input port of `node` (a path, `Plan.graph`) is fed, through any pipeline's ports."""
    return _feeds(placed.graph, node)


def compile_plan(placed: Plan) -> Any:  # noqa: ANN401 - a pydra workflow task
    """Return `placed` as a pydra workflow task of compiled nodes (`nodes.node_class`) and pipelines.

    A node whose keyed env lock cannot be read is compiled unkeyed and its class holds the refusal as
    `senselab_refusal`: the driver fails its jobs with it, and every other node runs.

    A `map` edge from a graph input reads the `records` node's `input_<port>` output; a broadcast graph input is the
    one identity every row holds; a `map` edge from a node's list port is a split over that node's `elements_<port>`
    output; a node names every stateful upstream in one scalar splitter, beside its element field when it has one
    (`_wired`); a `gather` edge reads a copy of its source combined over its last split (`_combined_over`). A pipeline
    node is a nested workflow taking its scope (`GraphScope` with its path) and its ports' references, whose outputs
    are its inner nodes' (`_Level`). Each task node carries its resource class as a routing tag.

    Raises:
        ValueError: the graph has a nested fan-out (`fan_out_issues`).
        NotRunYet: the graph uses a construct the runner does not run yet (`check_runnable`).
    """
    flat = placed.graph
    refused = fan_out_issues(flat)
    if refused:
        raise ValueError("; ".join(i.message for i in refused))
    check_runnable(placed.logical.graph)
    policy = plan_config(placed).identity_policy
    given: dict[str, NodeInputs] = {}
    unreadable: dict[str, KeyedLockUnreadable] = {}
    for n in flat.nodes:
        try:
            given[n.id] = node_inputs(placed, n.id, policy)
        except KeyedLockUnreadable as error:
            unreadable[n.id] = error
            given[n.id] = node_inputs(placed, n.id, policy.model_copy(update={"environment": {"*": "context"}}))
    classes = {n.id: node_class(placed, n.id, given[n.id]) for n in flat.nodes}
    for node, refusal in unreadable.items():
        classes[node].senselab_refusal = refusal
    root = placed.logical.graph
    registry = packaged().registry
    first = {n.id: f"{PORT}{NodeOutputs.of(registry.spec(n.task)).ports[0]}" for n in flat.nodes}
    first |= {n.id: f"{PORT}{min(n.graph.outputs)}" for n in root.nodes if isinstance(n, PipelineNode)}
    compiled = _Compiled(placed, classes, given, node_splits(flat), first)
    axes = node_splits(root)
    for pipeline in root.nodes:
        if isinstance(pipeline, PipelineNode):
            compiled.pipelines[pipeline.id] = _pipeline_class(compiled, pipeline, len(axes[pipeline.id]))
    records = records_class(placed)
    mapped = bool(mapped_nodes(flat))

    def construct(scope: GraphScope, rows: list[int]) -> Any:  # noqa: ANN401 - the lazy outputs pydra reads
        level = _Level(compiled, root, "", axes, None)
        if mapped:
            level.added[RECORDS] = workflow.add(records(scope=scope).split(row=rows), name=RECORDS)
        level.build()
        return tuple(level.first(n) for n in order(root))

    return plan_class(construct, order(root))(
        scope=GraphScope(plan_hash=placed.hash), rows=list(range(len(placed.manifest.rows)))
    )


def node_name(node: str) -> str:
    """Return the pydra node of graph node `node` (an id at its level)."""
    return f"{NODE}{node}"


def gathered_name(node: str) -> str:
    """Return the pydra node of `node`'s copy a `gather` edge reads."""
    return f"{GATHERED}{node}"


def graph_node(names: Sequence[str], *, copies: bool = False) -> str | None:
    """Return the graph node (its path) of the pydra node at `names`: its enclosing workflow nodes', then its own.

    None for the `records` node, and for a gather's copy unless `copies`.
    """
    prefixes = (NODE, GATHERED) if copies else (NODE,)
    parts = []
    for name in names:
        found = next((p for p in prefixes if name.startswith(p)), None)
        if found is None:
            return None
        parts.append(name[len(found) :])
    return PATH_SEPARATOR.join(parts)


@dataclass
class _Compiled:
    """What every level of a compiled plan reads: the plan, each task node's class and inputs, each node's splits."""

    placed: Plan
    classes: Mapping[str, Any]
    given: Mapping[str, NodeInputs]
    axes: Mapping[str, tuple[str, ...]]
    first: Mapping[str, str]
    pipelines: dict[str, Any] = field(default_factory=dict)


def _pipeline_class(compiled: _Compiled, node: PipelineNode, outer: int) -> Any:  # noqa: ANN401 - a workflow class
    """Return the nested workflow class of pipeline `node`, split `outer` times where it is added.

    Its constructor adds the pipeline's nodes (`_Level`); its outputs are named as a task node's, per pipeline output.
    """
    prefix = node.id + PATH_SEPARATOR
    axes = {n.id: compiled.axes[prefix + n.id][outer:] for n in node.graph.nodes}
    declared = [pair for name, ref in sorted(node.graph.outputs.items()) for pair in _declared(node, name, ref)]

    def construct(**ports: Any) -> Any:  # noqa: ANN401 - the lazy outputs pydra reads
        level = _Level(compiled, node.graph, prefix, axes, {p: ports[port_input(p)] for p in node.graph.inputs})
        level.build()
        return tuple(getattr(level.added[node_name(inner)], output) for _, (inner, output) in declared)

    inputs = [port_input(p) for p in sorted(node.graph.inputs)]
    return pipeline_class(construct, inputs, [name for name, _ in declared])


def _declared(node: PipelineNode, name: str, ref: str) -> list[tuple[str, tuple[str, str]]]:
    """Return the outputs pipeline output `name` from inner `ref` declares, each with the inner node and output read."""
    inner, port = split(ref)
    task = next(n for n in node.graph.nodes if n.id == inner)
    assert isinstance(task, TaskNode)
    held = NodeOutputs.of(packaged().registry.spec(task.task))
    found = [(PORT, True), (SCALAR, port in held.scalars), (ELEMENTS, port in held.lists)]
    return [(f"{kind}{name}", (inner, f"{kind}{port}")) for kind, declared in found if declared]


@dataclass
class _Level:
    """One level of the compiled workflow: the root graph, or a pipeline's inside its nested workflow.

    `axes` are each node's splits within the level; `inputs` are a pipeline's own inputs by port (None at the root).
    """

    compiled: _Compiled
    graph: Graph
    prefix: str
    axes: Mapping[str, tuple[str, ...]]
    inputs: Mapping[str, Any] | None
    added: dict[str, Any] = field(default_factory=dict)

    def build(self) -> None:
        """Add every node of the level, and a combined copy of each node a `gather` edge reads."""
        gathered = {split(e.source)[0] for e in self.graph.edges if e.kind == "gather"}
        by_id = {n.id: n for n in self.graph.nodes if isinstance(n, (TaskNode, PipelineNode))}
        for node in order(self.graph):
            make = self._maker(by_id[node])
            path = self.prefix + node
            record = self.compiled.placed.placement.nodes.get(path)
            resources = None if record is None else ComputeResources(tags=(record.resource_class,))
            self.added[node_name(node)] = workflow.add(
                self._wired(node, make), name=node_name(node), resources=resources
            )
            if node in gathered:
                combined = self._wired(node, make).combine(self._combined_over(node))
                self.added[gathered_name(node)] = workflow.add(combined, name=gathered_name(node), resources=resources)

    def first(self, node: str) -> Any:  # noqa: ANN401 - a lazy output
        """Return `node`'s first output port, the plan workflow's output of it."""
        return getattr(self.added[node_name(node)], self.compiled.first[self.prefix + node])

    def _maker(self, node: TaskNode | PipelineNode) -> Callable[[Mapping[str, Any]], Any]:
        """Return what makes `node`'s task from its port inputs."""
        path = self.prefix + node.id
        if isinstance(node, TaskNode):
            cls, constant = self.compiled.classes[path], self.compiled.given[path].given()
            return lambda values: cls(**constant, **values)
        cls = self.compiled.pipelines[path]
        scope = GraphScope(plan_hash=self.compiled.placed.hash, path=path)
        return lambda values: cls(scope=scope, **values)

    def _wired(self, node: str, make: Callable[[Mapping[str, Any]], Any]) -> Any:  # noqa: ANN401 - a pydra task
        """Return a task of `node`, its ports wired to their lazy sources, its stateful upstreams paired in a splitter.

        A stateful upstream is the records, a split node, or a gather copy still split. The splitter is the scalar
        `(_u, ..., field)`, `field` the element field of a `map` from a node's list port; with no element field it is
        `(_u, ...)` over two or more. pydra pairs them by state key and adds no axis. A pipeline's own input is its
        workflow's input, read whole.
        """
        values: dict[str, Any] = {}
        paired: set[str] = set()
        items: dict[str, Any] = {}
        rows = self.compiled.placed.manifest.rows
        for feed in _feeds(self.graph, node):
            name = port_input(feed.port)
            if feed.source == INPUT and self.inputs is not None:
                values[name] = self.inputs[feed.source_port]
            elif feed.source == INPUT and feed.edge.kind == "map":
                values[name] = getattr(self.added[RECORDS], f"{GRAPH_INPUT}{feed.source_port}")
                paired.add(RECORDS)
            elif feed.source == INPUT:
                values[name] = graph_input(rows[0].inputs[feed.source_port]) if rows else None
            elif feed.edge.kind == "map":
                items[name] = getattr(self.added[node_name(feed.source)], f"{ELEMENTS}{feed.source_port}")
            elif feed.edge.kind == "gather":
                values[name] = getattr(self.added[gathered_name(feed.source)], f"{PORT}{feed.source_port}")
                if self.axes[feed.source][:-1]:
                    paired.add(gathered_name(feed.source))
            else:
                values[name] = getattr(self.added[node_name(feed.source)], f"{PORT}{feed.source_port}")
                if self.axes[feed.source]:
                    paired.add(node_name(feed.source))
        task = make(values)
        names = tuple(f"_{u}" for u in sorted(paired))
        if items:
            return task.split((*names, *items) if names else next(iter(items)), **items)
        return task.split(names) if len(names) > 1 else task

    def _combined_over(self, node: str) -> str:
        """Return the field a gather copy of `node` is combined over: its element field, or `records.row`."""
        if not any(map(element_axis, self.axes[node])):
            return f"{RECORDS}.{RECORD_FIELD}"
        return next(port_input(f.port) for f in _feeds(self.graph, node) if f.edge.kind == "map" and f.source != INPUT)
