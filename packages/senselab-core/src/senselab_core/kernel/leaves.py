"""A graph with its pipelines, routes and loops inlined, and the nodes of a pipeline that run beside it."""

from collections.abc import Callable, Collection, Iterable
from dataclasses import replace

from senselab_core.kernel.declare import Registry, list_item
from senselab_core.kernel.graph import (
    INPUT,
    LOOP_OUTPUTS,
    PATH_SEPARATOR,
    Edge,
    Graph,
    Leaf,
    LeafEdge,
    LeafGraph,
    LoopNode,
    PipelineNode,
    RouteNode,
    TaskNode,
    branches,
    nested,
    node_splits,
    order,
    split,
)


def leaf_graph(graph: Graph) -> LeafGraph:
    """Return `graph` with each pipeline, route and loop node inlined: its task nodes, each at its path.

    A pipeline's and a loop body's nodes are at `<node>/<inner>`, a route's at `<route>/<case>/<inner>` (`otherwise`
    for its `otherwise`), each gated as `Leaf.gates` says. An edge into a pipeline's, loop's or route's port joins each
    inner edge from that port (`through`); an edge from a pipeline's or loop's output leaves
    the inner node the output names, and one from a route's output leaves each branch's, its `route` the output read.
    A loop's nodes stand for its first round; `LeafGraph.loops` holds what feeds the later ones.

    Raises:
        ValueError: a pipeline or loop reads one of its inputs by an edge `through` refuses, or passes an input through
            to an output; a route or loop is not at the root, or a route is refused (`_routed`); a
            route's output is read by other than a plain edge, or as a graph output; a loop's own
            output (`LOOP_OUTPUTS`) is read, or a loop's output is a graph output.
    """
    nodes, edges, outputs, loops = _inlined(graph, "")
    return LeafGraph(graph.inputs, tuple(nodes), tuple(edges), outputs, loops)


def given_types(graph: LeafGraph, registry: Registry) -> dict[str, dict[str, str]]:
    """Return the type each wired input port of each node of `graph` is given, by node path and port.

    It is what the edge carries, which can be narrower than the port's declared type: a `Video` into a `Sequenced`
    port. An output declared `like` an input has the type that input is given. A port given values of more than one type
    is left out.
    """
    outputs: dict[str, dict[str, str]] = {INPUT: dict(graph.inputs)}
    given: dict[str, dict[str, str]] = {}
    for node_id in order(graph):
        [spec] = [registry.spec(n.task) for n in graph.nodes if n.id == node_id]
        edges = [e for e in graph.edges if split(e.target)[0] == node_id]
        ports = {split(e.target)[1]: _one(_carried(f, outputs) for f in edges if f.target == e.target) for e in edges}
        given[node_id] = {port: kind for port, kind in ports.items() if kind is not None}
        outputs[node_id] = dict(spec.outputs)
        for output, port in spec.like.items():
            kind = given[node_id].get(port)
            if kind is not None and spec.outputs[output] == spec.inputs[port]:
                outputs[node_id][output] = kind
            elif kind is not None and spec.outputs[output] == list_item(spec.inputs[port]):
                outputs[node_id][output] = list_item(kind) or kind
            elif kind is not None and list_item(kind) is None:
                outputs[node_id][output] = f"list[{kind}]"
    return given


def _one(kinds: Iterable[str | None]) -> str | None:
    """Return the one kind of `kinds`; None for several."""
    found = set(kinds)
    return found.pop() if len(found) == 1 else None


def _carried(edge: LeafEdge, outputs: dict[str, dict[str, str]]) -> str | None:
    """Return the type `edge` brings from its source in `outputs`: an element for `map`, a list for `gather`."""
    node, port = split(edge.source)
    kind: str | None = outputs[node][port]
    if edge.kind == "map":
        kind = list_item(str(kind))
    elif edge.kind == "gather":
        kind = f"list[{kind}]"
    return kind if kind is None or edge.position is None else f"list[{kind}]"


def through(outer: Edge | LeafEdge, into: LeafEdge, source: str) -> LeafEdge:
    """Return the edge from `source` that `outer`, into a pipeline's input, and `into`, from that input, are together.

    It is of the outer edge's kind, at the inner edge's position when the pipeline has its input in a list: a `map` edge
    with a position is one element, or one record's value, in a list.

    Raises:
        ValueError: the pipeline reads its input by a `map` or `gather` edge, or has a list from `outer` in a list.
    """
    where = f"{into.source} -> {into.target}"
    if into.kind == "gather" or (into.kind == "map" and into.position is None):
        raise ValueError(f"{where}: a pipeline reads its input by a {into.kind} edge")
    if into.position is None:
        return replace(into, source=source, kind=outer.kind, position=outer.position)
    if outer.kind not in ("plain", "map") or outer.position is not None:
        raise ValueError(f"{where}: a pipeline has its input in a list, and is given a list of steps' outputs for it")
    return replace(into, source=source, kind="collect" if outer.kind == "plain" else "map")


def _joined(edge: Edge, source: str, port: str, inner: list[LeafEdge]) -> list[LeafEdge]:
    """Return the edges from `source` that `edge` into a pipeline's `port` is: one per `inner` edge from that port.

    Raises:
        ValueError: as `through`.
    """
    return [through(edge, into, source) for into in inner if split(into.source)[1] == port]


_Branch = tuple[list[LeafEdge], dict[str, str]]
"""A pipeline's or route branch's edges from its own inputs, and its outputs."""


def _level_nodes(
    graph: Graph, prefix: str
) -> tuple[list[Leaf], list[LeafEdge], dict[str, _Branch], dict[str, list[_Branch]], dict[str, tuple[LeafEdge, ...]]]:
    """Return the leaves of one level of `leaf_graph`, the edges inside its nested nodes, their branches, its loops.

    A pipeline and a loop have one branch (`_Branch`), a route one per case in order and `otherwise` last; a loop's
    carried edges are as `LeafGraph.loops` holds them.

    Raises:
        ValueError: a route or loop below the root.
    """
    nodes: list[Leaf] = []
    edges: list[LeafEdge] = []
    inner: dict[str, _Branch] = {}
    routes: dict[str, list[_Branch]] = {}
    loops: dict[str, tuple[LeafEdge, ...]] = {}
    for node in graph.nodes:
        path = prefix + node.id
        if isinstance(node, TaskNode):
            nodes.append(Leaf(path, node))
        elif isinstance(node, PipelineNode) or (isinstance(node, LoopNode) and not prefix):
            held, joined, given, _ = _inlined(branches(node)[0], path + PATH_SEPARATOR)
            nodes += held
            edges += [e for e in joined if split(e.source)[0] != INPUT]
            into = [e for e in joined if split(e.source)[0] == INPUT]
            inner[node.id] = (into, given)
            if isinstance(node, LoopNode):
                loops[node.id] = tuple(
                    LeafEdge(given[output], e.target)
                    for port, output in sorted(node.carry.items())
                    for e in into
                    if split(e.source)[1] == port and output in given
                )
        elif isinstance(node, RouteNode) and not prefix:
            held, joined, routes[node.id] = _routed(graph, node)
            nodes += held
            edges += joined
        else:
            raise ValueError(f"node {path!r}: a {node.kind} node is not inlined here")
    return nodes, edges, inner, routes, loops


def _inlined(
    graph: Graph, prefix: str
) -> tuple[list[Leaf], list[LeafEdge], dict[str, str], dict[str, tuple[LeafEdge, ...]]]:
    """Return the leaves, edges, outputs and loops (`LeafGraph.loops`) of one level of `leaf_graph`, under `prefix`.

    An edge from the level's own input keeps the `input.<port>` source, for the level above to join.
    """
    nodes, edges, inner, routes, loops = _level_nodes(graph, prefix)

    def source(ref: str) -> str:
        node, port = split(ref)
        if node in routes:
            raise ValueError(
                f"{ref} is a route's output, and a graph output is the result of one step: {ref} is given by another "
                "step in each case; add a step that reads it, and output that step's"
            )
        if node in loops and port in LOOP_OUTPUTS:
            raise ValueError(f"{ref} is a loop's own output, which the run does not read")
        return inner[node][1][port] if node in inner else ref if node == INPUT else prefix + ref

    def joined(e: Edge, ref: str) -> list[LeafEdge]:
        target, port = split(e.target)
        if target in inner:
            return _joined(e, ref, port, inner[target][0])
        if target in routes:
            return [found for into, _ in routes[target] for found in _joined(e, ref, port, into)]
        return [LeafEdge(ref, prefix + e.target, e.kind, e.position)]

    for e in graph.edges:
        node, port = split(e.source)
        if node not in routes:
            edges += joined(e, source(e.source))
        elif e.kind != "plain":
            raise ValueError(f"{e.source} -> {e.target}: a route's output is read by a plain edge")
        else:
            edges += [replace(f, route=e.source) for _, given in routes[node] for f in joined(e, given[port])]
    return nodes, edges, _level_outputs(graph, prefix, loops, source), loops


def _level_outputs(graph: Graph, prefix: str, loops: Collection[str], source: Callable[[str], str]) -> dict[str, str]:
    """Return the outputs of one level of `leaf_graph`, each ref resolved by `source`.

    Raises:
        ValueError: an output is a loop's, or a nested level's passes an input through.
    """
    looped = sorted(ref for ref in graph.outputs.values() if split(ref)[0] in loops)
    if looped:
        raise ValueError(f"graph outputs {looped} are a loop's, which the run reads only into a task node")
    outputs = {name: source(ref) for name, ref in graph.outputs.items()}
    passed = sorted(name for name, ref in outputs.items() if prefix and split(ref)[0] == INPUT)
    if passed:
        raise ValueError(f"pipeline {prefix.rstrip(PATH_SEPARATOR)!r}: outputs {passed} pass an input through")
    return outputs


def _routed(graph: Graph, node: RouteNode) -> tuple[list[Leaf], list[LeafEdge], list[_Branch]]:
    """Return root route `node`'s branches inlined (`leaf_graph`): their leaves, edges between them, and branches.

    The branches (`_Branch`) are in case order, `otherwise` last; case `k`'s leaves are gated on the first `k + 1`
    gates, `otherwise`'s on all.

    Raises:
        ValueError: a gate is not an output of a task node of `graph`, the route declares no output, or a branch holds
            a route or loop, joins its nodes by other than plain edges, or passes an input through.
    """
    tasks = {n.id for n in graph.nodes if isinstance(n, TaskNode)}
    gates = [c.when for c in node.cases]
    if not all(split(g)[0] in tasks for g in gates):
        raise ValueError(f"route {node.id!r}: gates {gates} are not all task nodes' outputs")
    if not node.cases[0].graph.outputs:
        raise ValueError(f"route {node.id!r} declares no output")
    leaves: list[Leaf] = []
    edges: list[LeafEdge] = []
    branches: list[_Branch] = []
    for k, (segment, branch) in enumerate(nested(node)):
        held, joined, given, _ = _inlined(branch, node.id + PATH_SEPARATOR + segment)
        leaves += [replace(leaf, gates=tuple(gates[: k + 1])) for leaf in held]
        between = [e for e in joined if split(e.source)[0] != INPUT]
        if any(e.kind != "plain" for e in between):
            raise ValueError(f"route {node.id!r}: a branch joins its nodes by other than plain edges")
        edges += between
        branches.append(([e for e in joined if split(e.source)[0] == INPUT], given))
    return leaves, edges, branches


def hoisted_nodes(graph: Graph) -> dict[str, tuple[str, ...]]:
    """Return, per pipeline node of the root graph `graph`, its inner nodes (`leaf_graph`) split less than it, in order.

    An inner node is split less when its splits inlined (`leaf_graph`) do not extend the pipeline's own; it runs beside
    the pipeline, once per its own element.

    Raises:
        ValueError: as `leaf_graph`.
    """
    flat, axes = node_splits(leaf_graph(graph)), node_splits(graph)
    found = {}
    for node in graph.nodes:
        if isinstance(node, PipelineNode):
            outer = axes[node.id]
            prefix = node.id + PATH_SEPARATOR
            inner = order(leaf_graph(node.graph))
            found[node.id] = tuple(n for n in inner if flat[prefix + n][: len(outer)] != outer)
    return found
