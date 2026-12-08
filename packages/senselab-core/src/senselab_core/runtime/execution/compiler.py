"""A placed plan compiled to a pydra workflow (`compile_plan`).

The workflow is a `records` node split over the manifest's rows, one node per graph node (a `map` edge reads the row,
so every mapped node shares the one record axis, and a node is split over its stateful upstreams paired by state key),
and, for each node a `gather` edge reads, a copy of it combined over its last split. Each node is a compiled node
(`nodes`), so pydra computes every job's checksum from its record.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from senselab_core.kernel.graph import (
    Edge,
    element_axis,
    fan_out_issues,
    mapped_nodes,
    node_splits,
    order,
    split,
    task_nodes,
)
from senselab_core.runtime.call import packaged
from senselab_core.runtime.execution.executor import GraphScope
from senselab_core.runtime.execution.nodes import (
    ELEMENTS,
    GRAPH_INPUT,
    PORT,
    RECORD_FIELD,
    RECORDS,
    KeyedLockUnreadable,
    NodeInputs,
    NodeOutputs,
    graph_input,
    node_class,
    node_inputs,
    plan_class,
    plan_config,
    port_input,
    records_class,
)
from senselab_core.runtime.planner import Plan, check_runnable
from senselab_core.vendor.pydra.compose import workflow
from senselab_core.vendor.pydra.utils.resources import ComputeResources


@dataclass(frozen=True)
class Feed:
    """How one input port of a compiled node is fed: the graph edge and its source node (`input` for a graph input)."""

    port: str
    edge: Edge
    source: str
    source_port: str


def feeds(placed: Plan, node: str) -> list[Feed]:
    """Return how each input port of `node` is fed."""
    return [
        Feed(split(e.target)[1], e, *split(e.source)) for e in placed.logical.graph.edges if split(e.target)[0] == node
    ]


def compile_plan(placed: Plan) -> Any:  # noqa: ANN401 - a pydra workflow task
    """Return `placed` as a pydra workflow task of compiled nodes (`nodes.node_class`).

    A node whose keyed env lock cannot be read is compiled unkeyed and its class holds the refusal as
    `senselab_refusal`: the driver fails its jobs with it, and every other node runs.

    A `map` edge from a graph input reads the `records` node's `input_<port>` output; a broadcast graph input is the
    one identity every row holds; a `map` edge from a node's list port is a split over that node's `elements_<port>`
    output; a node names every stateful upstream in one scalar splitter, beside its element field when it has one
    (`_wired`); a `gather` edge reads a copy of its source combined over its last split (`_combined_over`). Each node
    carries its resource class as a routing tag.

    Raises:
        ValueError: the graph has a nested fan-out (`fan_out_issues`).
        NotRunYet: the graph uses a construct the runner does not run yet (`check_runnable`).
    """
    graph = placed.logical.graph
    refused = fan_out_issues(graph)
    if refused:
        raise ValueError("; ".join(i.message for i in refused))
    check_runnable(graph)
    mapped = mapped_nodes(graph)
    axes = node_splits(graph)
    policy = plan_config(placed).identity_policy
    given: dict[str, NodeInputs] = {}
    unreadable: dict[str, KeyedLockUnreadable] = {}
    for n in graph.nodes:
        try:
            given[n.id] = node_inputs(placed, n.id, policy)
        except KeyedLockUnreadable as error:
            unreadable[n.id] = error
            given[n.id] = node_inputs(placed, n.id, policy.model_copy(update={"environment": {"*": "context"}}))
    classes = {n.id: node_class(placed, n.id, given[n.id]) for n in graph.nodes}
    for node, refusal in unreadable.items():
        classes[node].senselab_refusal = refusal
    records = records_class(placed)
    scope = GraphScope(plan_hash=placed.hash)
    gathered = {split(e.source)[0] for e in graph.edges if e.kind == "gather"}
    ordered = order(graph)
    registry = packaged().registry
    first = {n.id: NodeOutputs.of(registry.spec(n.task)).ports[0] for n in task_nodes(graph)}

    def construct(scope: GraphScope, rows: list[int]) -> Any:  # noqa: ANN401 - the lazy outputs pydra reads
        added: dict[str, Any] = {}
        if mapped:
            added[RECORDS] = workflow.add(records(scope=scope).split(row=rows), name=RECORDS)
        outputs = []
        for node in ordered:
            resources = ComputeResources(tags=(placed.placement.nodes[node].resource_class,))
            constant = given[node].given()
            added[node_name(node)] = workflow.add(
                _wired(placed, node, classes, constant, added, axes), name=node_name(node), resources=resources
            )
            if node in gathered:
                combined = _wired(placed, node, classes, constant, added, axes).combine(
                    _combined_over(placed, node, axes)
                )
                added[_gathered(node)] = workflow.add(combined, name=_gathered(node), resources=resources)
            outputs.append(getattr(added[node_name(node)], f"{PORT}{first[node]}"))
        return tuple(outputs)

    return plan_class(construct, ordered)(scope=scope, rows=list(range(len(placed.manifest.rows))))


def node_name(node: str) -> str:
    """Return the pydra node of graph node `node`."""
    return f"n_{node}"


def _gathered(node: str) -> str:
    """Return the pydra node of `node`'s copy a `gather` edge reads."""
    return f"g_{node}"


def _wired(  # noqa: PLR0913 - the node, its classes and constant inputs, and what is added so far
    placed: Plan,
    node: str,
    classes: Mapping[str, Any],
    given: Mapping[str, object],
    added: Mapping[str, Any],
    axes: Mapping[str, tuple[str, ...]],
) -> Any:  # noqa: ANN401 - a pydra task
    """Return a task of `node`, each port wired to its lazy source and its stateful upstreams paired in one splitter.

    A stateful upstream is the records, a split node, or a gather copy still split per record. The splitter is the
    scalar `(_u, ..., field)`, `field` the element field of a `map` from a node's list port; with no element field it
    is `(_u, ...)` over two or more. pydra pairs them by state key and adds no axis.
    """
    values: dict[str, Any] = dict(given)
    paired: set[str] = set()
    items: dict[str, Any] = {}
    rows = placed.manifest.rows
    for feed in feeds(placed, node):
        field = port_input(feed.port)
        if feed.source == "input" and feed.edge.kind == "map":
            values[field] = getattr(added[RECORDS], f"{GRAPH_INPUT}{feed.source_port}")
            paired.add(RECORDS)
        elif feed.source == "input":
            values[field] = graph_input(rows[0].inputs[feed.source_port]) if rows else None
        elif feed.edge.kind == "map":
            items[field] = getattr(added[node_name(feed.source)], f"{ELEMENTS}{feed.source_port}")
        elif feed.edge.kind == "gather":
            values[field] = getattr(added[_gathered(feed.source)], f"{PORT}{feed.source_port}")
            if axes[feed.source][:-1]:
                paired.add(_gathered(feed.source))
        else:
            values[field] = getattr(added[node_name(feed.source)], f"{PORT}{feed.source_port}")
            if axes[feed.source]:
                paired.add(node_name(feed.source))
    task = classes[node](**values)
    names = tuple(f"_{u}" for u in sorted(paired))
    if items:
        return task.split((*names, *items) if names else next(iter(items)), **items)
    return task.split(names) if len(names) > 1 else task


def _combined_over(placed: Plan, node: str, axes: Mapping[str, tuple[str, ...]]) -> str:
    """Return the field `node`'s gather copy is combined over: the element field it is split over, or `records.row`."""
    if not any(map(element_axis, axes[node])):
        return f"{RECORDS}.{RECORD_FIELD}"
    owner, field = _element_field(placed, node, axes)
    return field if owner == node else f"{node_name(owner)}.{field}"


def _element_field(placed: Plan, node: str, axes: Mapping[str, tuple[str, ...]]) -> tuple[str, str]:
    """Return the element split `node`'s element axis comes from, and its element field.

    A node not split over a list itself takes it from its first per-element upstream in splitter order, the one
    pydra pairs the others with.
    """
    fed = feeds(placed, node)
    for feed in fed:
        if feed.edge.kind == "map" and feed.source != "input":
            return node, port_input(feed.port)
    carrier = min(f.source for f in fed if f.edge.kind == "plain" and any(map(element_axis, axes.get(f.source, ()))))
    return _element_field(placed, carrier, axes)
