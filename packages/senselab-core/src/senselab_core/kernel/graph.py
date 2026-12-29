"""The graph document `graph@2.0` and its checks.

Task, pipeline, route and loop nodes are joined by plain, `map`, `gather` and `collect` edges. A graph is data:
it is read from JSON with `graph_form.read_graph`, checked against a registry with `validate` (and against a
dataset's entities with `split_rules.grouping_issues`; `typed_outputs` adds its output types), ordered with `order`, its
per-element nodes named by `mapped_nodes` and their splits by `node_splits`, its fan-out issues by `fan_out_issues`,
its nodes at every level by `walk`, and identified by `graph_digest`. `graph_schema` is its published JSON Schema;
`rounds` names a loop round's nodes.
"""

import heapq
from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Annotated, Any, ClassVar, Literal, Union

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    Discriminator,
    Field,
    PlainSerializer,
    StringConstraints,
    Tag,
    model_validator,
)

from senselab_core.kernel._base import Frozen, FrozenMapping, NonEmptyStr, backend_level, thawed
from senselab_core.kernel.absent import AbsentMode
from senselab_core.kernel.built import Built
from senselab_core.kernel.declare import (
    LIST_PORT,
    PORT_NAME,
    Registry,
    RetiredTask,
    TaskSpec,
    UnknownTask,
    kernel_types,
    list_item,
    member_type,
)
from senselab_core.kernel.formats import GRAPH_FORMAT, FormatTag, Formatted
from senselab_core.kernel.identity import Params
from senselab_core.kernel.port_types import PORT_PROTOCOLS
from senselab_core.kernel.refused import Refused

BackendEntries = Annotated[
    Mapping[str, Params], BeforeValidator(backend_level), AfterValidator(FrozenMapping), PlainSerializer(thawed)
]
"""A read-only mapping of backend name to the params given for it."""

INPUT = "input"
"""The node part of a reference to a graph input, `input.<name>`; no node takes this id."""

PATH_SEPARATOR = "/"
"""Joins a nested node's id to its enclosing node's: `<pipeline or loop>/<inner>`, `<route>/<case>/<inner>`."""

OTHERWISE = "otherwise"
"""The path segment of a route's `otherwise` branch; no case takes this id."""

_NAME = PORT_NAME

NodeId = Annotated[str, StringConstraints(pattern=rf"^{_NAME}$")]
"""A node's or route case's id: letters, digits and underscores, not starting with a digit."""
NodePath = Annotated[str, StringConstraints(pattern=rf"^{_NAME}(/{_NAME})*$")]
"""A node's id prefixed by the ids of the nodes (and route cases) it is nested in."""
PortName = Annotated[str, StringConstraints(pattern=rf"^{_NAME}$")]
"""A graph input's or output's name, of the same form as a node id."""
PortRef = Annotated[str, StringConstraints(pattern=rf"^{_NAME}\.{_NAME}$")]
"""`<node>.<port>`, or `input.<name>` for a graph input."""
PortType = Annotated[str, StringConstraints(pattern=rf"^({_NAME}|list\[{_NAME}\]|list\[list\[{_NAME}\]\])$")]
"""A kernel port type name, `list[T]` for a list of them, or `list[list[T]]` for one list per record."""

LoopStop = Literal["until", "max-rounds", "cycle", "absent"]
"""Why a loop stopped, as pydra reports it: `until` true, `max_rounds` reached, a repeated round or `until` absent."""
LOOP_OUTPUTS: Mapping[str, str] = FrozenMapping({"rounds": "int", "converged": "bool", "stopped": "LoopStop"})
"""The outputs a loop node adds to its body's, with their port types; `converged` is `Absent` when `stopped` is
`absent`."""

_RECORD_AXIS = INPUT
"""The split of the root graph's `map`ped inputs: the records, which they zip into."""
_GROUP = "over:"
"""The prefix of the split an `over` node runs in: one per group of its key."""


def _empty() -> Any:  # noqa: ANN401 - a pydantic field default
    return Field(default_factory=lambda: FrozenMapping({}))


EdgeKind = Literal["plain", "map", "gather", "collect"]
NodeKind = Literal["task", "pipeline", "route", "loop"]
IssueCode = Literal[
    "unknown_task",
    "retired_task",
    "version_mismatch",
    "unknown_port",
    "type_mismatch",
    "unmapped_list",
    "drop_moves_positions",
    "gather_without_map",
    "nested_fan_out",
    "gather_into_split",
    "over_fed_per_element",
    "group_mismatch",
    "over_without_records",
    "split_nested_output",
    "output_per_element",
    "cycle",
    "unbound_input",
    "route_outputs_differ",
    "route_inputs_differ",
    "until_not_bool",
    "carry_unknown_port",
    "unknown_grouping_key",
]


def split(ref: str) -> tuple[str, str]:
    """Return the node and port of a `PortRef`."""
    node, port = ref.split(".")
    return node, port


class GraphFormatRetired(ValueError, Refused):
    """A graph document of a retired format; `found` is its tag."""

    def __init__(self, found: str) -> None:
        """Name the retired tag and its replacement."""
        super().__init__(f"{found} is retired; write {GRAPH_FORMAT}")
        self.found = found


class UnknownGraphKind(ValueError):
    """A node or edge `kind` this reader does not know, which a later minor may add; `kind` and `found` name it."""

    def __init__(self, what: str, kind: str, found: str) -> None:
        """Name the kind and the document's format."""
        super().__init__(f"{found} names {what} kind {kind!r}, which a {GRAPH_FORMAT} reader does not know")
        self.kind = kind
        self.found = found


def _no_over(graph: "Graph", where: str) -> None:
    """Refuse `over` on a node of a nested graph, which has no dataset records to group."""
    grouped = sorted(n.id for n in graph.nodes if n.over is not None)
    if grouped:
        raise ValueError(f"{where}: nodes {grouped} of a nested graph group with over; only the root graph groups")


class _NodeFields(Frozen):
    """What every node has: its id and the dataset grouping key it runs once per group of, if any."""

    id: NodeId
    over: NonEmptyStr | None = None


class TaskNode(_NodeFields):
    """One call of a declared task: its version, params, per-backend params and model reference."""

    kind: Literal["task"] = "task"
    task: NonEmptyStr
    task_version: NonEmptyStr
    params: Params = _empty()
    backend_params: BackendEntries = _empty()
    model: NonEmptyStr | None = None


def task_node(  # noqa: PLR0913 - a task node's fields
    node_id: str,
    *,
    task: str,
    task_version: str,
    params: Mapping[str, Any] | BaseModel,
    backend_params: Mapping[str, Any],
    model: object | None,
    over: str | None = None,
) -> TaskNode:
    """Return the task node holding a call: `params` as JSON (a params model is dumped), `model` as its text form."""
    return TaskNode(
        id=node_id,
        over=over,
        task=task,
        task_version=task_version,
        params=params.model_dump(mode="json") if isinstance(params, BaseModel) else params,
        backend_params=backend_params,
        model=None if model is None else str(model),
    )


class PipelineNode(_NodeFields):
    """A graph inline as one node: its ports are the graph's inputs and outputs."""

    kind: Literal["pipeline"]
    graph: "Graph"

    @model_validator(mode="after")
    def _check_nested(self) -> "PipelineNode":
        _no_over(self.graph, f"pipeline {self.id!r}")
        return self


class RouteCase(Frozen):
    """One case of a route, `id` naming it in paths: the graph that runs when the `bool` output `when` is true."""

    id: NodeId
    when: PortRef
    graph: "Graph"

    @model_validator(mode="after")
    def _check_nested(self) -> "RouteCase":
        if self.id == OTHERWISE:
            raise ValueError(f"no route case may be named {OTHERWISE!r}")
        _no_over(self.graph, f"route case {self.id!r}")
        return self


class RouteNode(_NodeFields):
    """The first case whose `when` is true runs, else `otherwise`; with no `otherwise`, the outputs are absent.

    Case ids are distinct. Every case and `otherwise` declare the same outputs; the node's inputs are those any of
    them declares, each with one type and one absence mode.
    """

    kind: Literal["route"]
    cases: tuple[RouteCase, ...] = Field(min_length=1)
    otherwise: "Graph | None" = None

    @model_validator(mode="after")
    def _check_cases(self) -> "RouteNode":
        repeated = _repeated([c.id for c in self.cases])
        if repeated:
            raise ValueError(f"route {self.id!r}: case ids {repeated} are repeated")
        if self.otherwise is not None:
            _no_over(self.otherwise, f"route {self.id!r} otherwise")
        return self


class LoopNode(_NodeFields):
    """`body` runs in rounds until its `bool` output `until` is true or pydra stops it.

    `carry` maps each carried body input to the body output of the previous round that feeds it, at least one pair;
    round one takes the node's inputs. `max_rounds` is a safety stop. The outputs are the last round's body outputs
    and `LOOP_OUTPUTS`.
    """

    kind: Literal["loop"]
    body: "Graph"
    until: PortName
    carry: Annotated[Mapping[PortName, PortName], AfterValidator(FrozenMapping), PlainSerializer(dict)]
    max_rounds: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _check_body(self) -> "LoopNode":
        if not self.carry:
            raise ValueError(f"loop {self.id!r}: carry names no port; a loop carries at least one")
        reserved = sorted(set(self.body.outputs) & set(LOOP_OUTPUTS))
        if reserved:
            raise ValueError(f"loop {self.id!r}: body outputs {reserved} are the loop's own outputs")
        _no_over(self.body, f"loop {self.id!r}")
        return self


def _node_kind(value: object) -> str | None:
    if isinstance(value, Mapping):
        kind = value.get("kind", "task")
        return kind if isinstance(kind, str) else None
    return getattr(value, "kind", None)


Node = Annotated[
    Union[
        Annotated[TaskNode, Tag("task")],
        Annotated[PipelineNode, Tag("pipeline")],
        Annotated[RouteNode, Tag("route")],
        Annotated[LoopNode, Tag("loop")],
    ],
    Discriminator(_node_kind),
]
"""A node of one of the four kinds, told apart by `kind` (`task` when absent)."""


class Edge(Frozen):
    """A wire from an output or graph input to a node's input port.

    `map` runs the target once per element of a `list[T]` source; `gather` collects a mapped node's outputs into a
    list; `collect` edges, each with a distinct `position` from 0, together feed one `list[T]` port their sources in
    position order.
    """

    source: PortRef
    target: PortRef
    kind: EdgeKind = "plain"
    position: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _position_iff_collect(self) -> "Edge":
        if (self.kind == "collect") != (self.position is not None):
            raise ValueError(f"{self.source} -> {self.target}: a collect edge has a position and no other edge has")
        return self


def _repeated(ids: list[str]) -> list[str]:
    seen: set[str] = set()
    repeated: set[str] = set()
    for i in ids:
        (repeated if i in seen else seen).add(i)
    return sorted(repeated)


def _check_bindings(edges: tuple[Edge, ...]) -> None:
    """Refuse a port bound by several edges unless all are `collect`, with positions `0..n-1`."""
    by_port: dict[str, list[Edge]] = {}
    for e in edges:
        by_port.setdefault(e.target, []).append(e)
    shared = sorted(t for t, es in by_port.items() if len(es) > 1 and any(e.kind != "collect" for e in es))
    if shared:
        raise ValueError(f"ports {shared} are each bound by more than one edge; only collect edges share a port")
    for port, es in by_port.items():
        positions = sorted(e.position for e in es if e.position is not None)
        if positions and positions != list(range(len(es))):
            raise ValueError(f"collect edges into {port} have positions {positions}; they are 0..{len(es) - 1}")


class Graph(Formatted):
    """A `graph@2.0` document: typed inputs and their absence modes, nodes, edges and named outputs.

    Node ids are distinct and none is `input`; an edge targets a node's input port, and a port is bound by one edge or
    by `collect` edges only. `input_absent` gives each graph input that does not propagate an `Absent` its mode,
    `accept`, or `drop` for a `list[T]` input.
    """

    digest_excluded: ClassVar[frozenset[str]] = frozenset({"built"})
    format: FormatTag = GRAPH_FORMAT
    port_value: ClassVar[bool] = False
    inputs: Annotated[Mapping[PortName, PortType], AfterValidator(FrozenMapping), PlainSerializer(dict)] = _empty()
    input_absent: Annotated[Mapping[PortName, AbsentMode], AfterValidator(FrozenMapping), PlainSerializer(dict)] = (
        _empty()
    )
    nodes: tuple[Node, ...] = ()
    edges: tuple[Edge, ...] = ()
    outputs: Annotated[Mapping[PortName, PortRef], AfterValidator(FrozenMapping), PlainSerializer(dict)] = _empty()
    built: Built = Field(default=None, exclude=True, repr=False)
    """What a `Pipeline` built the graph with, no part of its value or document."""

    @model_validator(mode="after")
    def _check_structure(self) -> "Graph":
        ids = [n.id for n in self.nodes]
        if _repeated(ids):
            raise ValueError(f"node ids {_repeated(ids)} are repeated")
        if INPUT in ids:
            raise ValueError(f"no node may be named {INPUT!r}")
        if any(split(e.target)[0] == INPUT for e in self.edges):
            raise ValueError("an edge cannot target a graph input")
        _check_bindings(self.edges)
        for name, mode in self.input_absent.items():
            if name not in self.inputs:
                raise ValueError(f"input_absent names {name!r}, which is not a graph input")
            if mode in ("propagate", "fill"):
                raise ValueError(
                    f"input_absent {name!r} is {mode}: every input propagates unless given, and a graph has no fill"
                )
            if mode == "drop" and not LIST_PORT.match(self.inputs[name]):
                raise ValueError(f"input_absent {name!r} is drop, which needs a list input, not {self.inputs[name]}")
        return self


for _model in (PipelineNode, RouteCase, RouteNode, LoopNode):
    _model.model_rebuild()


def nested(node: Node) -> tuple[tuple[str, Graph], ...]:
    """Return the graphs nested in `node`, each with the path segment between the node and its inner nodes.

    A pipeline's graph and a loop's body have none (`""`); a route's cases have `<case id>/` and `otherwise` has
    `otherwise/`.
    """
    if isinstance(node, PipelineNode):
        return (("", node.graph),)
    if isinstance(node, LoopNode):
        return (("", node.body),)
    if isinstance(node, RouteNode):
        cases = tuple((c.id + PATH_SEPARATOR, c.graph) for c in node.cases)
        return cases + (() if node.otherwise is None else ((OTHERWISE + PATH_SEPARATOR, node.otherwise),))
    return ()


def branches(node: Node) -> tuple[Graph, ...]:
    """Return the graphs nested in `node`: a pipeline's graph, a route's cases then `otherwise`, a loop's body."""
    return tuple(g for _, g in nested(node))


def walk(graph: Graph, prefix: str = "") -> Iterator[tuple[str, Node]]:
    """Yield every node at every level with its path, each node before the nodes nested in it."""
    for node in graph.nodes:
        path = prefix + node.id
        yield path, node
        for segment, inner in nested(node):
            yield from walk(inner, path + PATH_SEPARATOR + segment)


def optional_inputs(graph: Graph, registry: Registry) -> frozenset[str]:
    """Return the inputs of `graph` that may be left out: every node that reads one, at least one, may do without it.

    A task node may do without its task's `optional` ports, a pipeline, route or loop without the optional inputs of its
    graphs (`optional_ports`). An input in a list (`gather`, `collect`) is always given.
    """
    ports = {n.id: optional_ports(n, registry) for n in graph.nodes}
    reads: dict[str, list[bool]] = {}
    for e in graph.edges:
        (source, name), (node, port) = split(e.source), split(e.target)
        if source == INPUT:
            reads.setdefault(name, []).append(e.kind in ("plain", "map") and port in ports.get(node, ()))
    return frozenset(name for name, may in reads.items() if name in graph.inputs and all(may))


def optional_ports(node: Node, registry: Registry) -> frozenset[str]:
    """Return the input ports of `node` that may be left unbound; none for a task `registry` does not declare."""
    if isinstance(node, TaskNode):
        return frozenset(next((s.optional for s in registry.tasks() if s.name == node.task), ()))
    held = [(g.inputs, optional_inputs(g, registry)) for g in branches(node)]
    refused = {p for inputs, optional in held for p in inputs if p not in optional}
    return frozenset(p for inputs, _ in held for p in inputs) - refused


def task_nodes(graph: Graph) -> tuple[TaskNode, ...]:
    """Return the graph's nodes, each a task node.

    Raises:
        TypeError: a node is of another kind.
    """
    found = []
    for node in graph.nodes:
        if not isinstance(node, TaskNode):
            raise TypeError(f"node {node.id!r} is a {node.kind} node, not a task node")
        found.append(node)
    return tuple(found)


def map_tasks(graph: Graph, change: Callable[[TaskNode], TaskNode]) -> Graph:
    """Return `graph` with `change` applied to every task node at every level."""

    def changed(node: Node) -> Node:
        if isinstance(node, TaskNode):
            return change(node)
        if isinstance(node, PipelineNode):
            return node.model_copy(update={"graph": map_tasks(node.graph, change)})
        if isinstance(node, LoopNode):
            return node.model_copy(update={"body": map_tasks(node.body, change)})
        cases = tuple(c.model_copy(update={"graph": map_tasks(c.graph, change)}) for c in node.cases)
        otherwise = None if node.otherwise is None else map_tasks(node.otherwise, change)
        return node.model_copy(update={"cases": cases, "otherwise": otherwise})

    return graph.model_copy(update={"nodes": tuple(changed(n) for n in graph.nodes)})


@dataclass(frozen=True)
class Leaf:
    """A task node of a graph at its path (`<pipeline>/<inner>`, `<route>/<case>/<inner>`, or its id), in a `LeafGraph`.

    `gates` are the `bool` outputs (`<node>.<port>`) a route's branch node is gated on: its case's and each earlier
    case's, or every case's for `otherwise`.
    """

    id: str
    node: TaskNode
    gates: tuple[str, ...] = ()
    kind: Literal["task"] = "task"

    @property
    def over(self) -> str | None:
        """The grouping key the node runs once per group of, if any."""
        return self.node.over

    @property
    def task(self) -> str:
        """The node's task."""
        return self.node.task

    @property
    def task_version(self) -> str:
        """The node's task version."""
        return self.node.task_version

    @property
    def params(self) -> Params:
        """The node's params."""
        return self.node.params

    @property
    def backend_params(self) -> Mapping[str, Params]:
        """The node's per-backend params."""
        return self.node.backend_params

    @property
    def model(self) -> str | None:
        """The node's model reference."""
        return self.node.model


@dataclass(frozen=True)
class LeafEdge:
    """An edge of a `LeafGraph`: `<path>.<port>` refs, its kind and collect position.

    `route` names the route output (`<route>.<port>`) the edge reads through, its source one branch's output; a port fed
    so has one such edge per branch, in branch order.
    """

    source: str
    target: str
    kind: EdgeKind = "plain"
    position: int | None = None
    route: str | None = None


@dataclass(frozen=True)
class LeafGraph:
    """A graph with each pipeline inlined (`leaf_graph`): its task nodes by path, the edges between them, its inputs.

    `loops` holds, per root loop, the edges that feed its body's carried inputs from the round before, in place of the
    edges from those inputs, in every round after the first. It is the runtime's view of a validated graph, never
    serialised or hashed.
    """

    inputs: Mapping[str, str]
    nodes: tuple[Leaf, ...]
    edges: tuple[LeafEdge, ...]
    outputs: Mapping[str, str]
    loops: Mapping[str, tuple[LeafEdge, ...]] = field(default_factory=dict)


def leaf_graph(graph: Graph) -> LeafGraph:
    """Return `graph` with each pipeline, route and loop node inlined: its task nodes, each at its path.

    A pipeline's and a loop body's nodes are at `<node>/<inner>`, a route's at `<route>/<case>/<inner>` (`otherwise`
    for its `otherwise`), each gated as `Leaf.gates` says. An edge into a pipeline's, loop's or route's port joins each
    inner `plain` edge from that port, keeping the outer edge's kind; an edge from a pipeline's or loop's output leaves
    the inner node the output names, and one from a route's output leaves each branch's, its `route` the output read.
    A loop's nodes stand for its first round; `LeafGraph.loops` holds what feeds the later ones.

    Raises:
        ValueError: a pipeline or loop holds a pipeline, route or loop, reads one of its inputs by other than a plain
            edge, or passes an input through to an output; a route is not at the root, or is refused (`_routed`); a
            route's output is read by other than a plain edge, by a pipeline, or as a graph output; a loop's own
            output (`LOOP_OUTPUTS`) is read, or a loop's output is a graph output.
    """
    nodes, edges, outputs, loops = _inlined(graph, "")
    return LeafGraph(graph.inputs, tuple(nodes), tuple(edges), outputs, loops)


def _leaf_edge(edge: Edge, source: str, target: str) -> LeafEdge:
    return LeafEdge(source, target, edge.kind, edge.position)


def _joined(edge: Edge, port: str, inner: list[LeafEdge]) -> list[str]:
    """Return the targets `edge` into a pipeline's `port` reaches: each `inner` edge's from that port.

    Raises:
        ValueError: the pipeline reads `port` by other than a plain edge.
    """
    found = []
    for into in (e for e in inner if split(e.source)[1] == port):
        if into.kind != "plain":
            raise ValueError(f"{into.source} -> {into.target}: a pipeline reads its input by a {into.kind} edge")
        found.append(into.target)
    return found


_Branch = tuple[list[LeafEdge], dict[str, str]]
"""A pipeline's or route branch's edges from its own inputs, and its outputs."""


def _level_nodes(
    graph: Graph, prefix: str
) -> tuple[list[Leaf], list[LeafEdge], dict[str, _Branch], dict[str, list[_Branch]], dict[str, tuple[LeafEdge, ...]]]:
    """Return the leaves of one level of `leaf_graph`, the edges inside its nested nodes, their branches, its loops.

    A pipeline and a loop have one branch (`_Branch`), a route one per case in order and `otherwise` last; a loop's
    carried edges are as `LeafGraph.loops` holds them.

    Raises:
        ValueError: a pipeline, route or loop below the root.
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
        elif isinstance(node, (PipelineNode, LoopNode)) and not prefix:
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
            raise ValueError(f"{ref} is a route's output, which the run reads only into a task or route node")
        if node in loops and port in LOOP_OUTPUTS:
            raise ValueError(f"{ref} is a loop's own output, which the run does not read")
        return inner[node][1][port] if node in inner else ref if node == INPUT else prefix + ref

    def targets(e: Edge) -> list[str]:
        target, port = split(e.target)
        if target in inner:
            return _joined(e, port, inner[target][0])
        if target in routes:
            return [t for into, _ in routes[target] for t in _joined(e, port, into)]
        return [prefix + e.target]

    for e in graph.edges:
        node, port = split(e.source)
        if node not in routes:
            edges += [_leaf_edge(e, source(e.source), t) for t in targets(e)]
        elif e.kind != "plain" or split(e.target)[0] in inner:
            raise ValueError(f"{e.source} -> {e.target}: a route's output is read by a plain edge into a task or route")
        else:
            edges += [
                LeafEdge(given[port], t, e.kind, e.position, e.source) for _, given in routes[node] for t in targets(e)
            ]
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
            a pipeline, route or loop, joins its nodes by other than plain edges, or passes an input through.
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


def collected(graph: Graph, port: str) -> tuple[str, ...]:
    """Return the sources of the `collect` edges into `port` (`<node>.<port>`) in position order; empty for none."""
    edges = sorted((e for e in graph.edges if e.target == port and e.kind == "collect"), key=lambda e: e.position or 0)
    return tuple(e.source for e in edges)


class GraphIssue(Frozen):
    """One problem `validate` found: its code, the node (by path) and port it concerns, and what is wrong."""

    code: IssueCode
    node: NodePath | None
    port: NonEmptyStr | None
    message: NonEmptyStr


def _accepts(source: str, target: str) -> bool:
    """Whether a value of port type `source` may be wired into a port of type `target`."""
    if source == target:
        return True
    source_list, target_list = LIST_PORT.match(source), LIST_PORT.match(target)
    if source_list or target_list:
        return bool(source_list and target_list and _accepts(source_list[1], target_list[1]))
    types = kernel_types()
    if source not in types or target not in types:
        return False
    found, wanted = types[source], types[target]
    if wanted in PORT_PROTOCOLS:
        members = {n for n in vars(wanted) if not n.startswith("_")} | set(getattr(wanted, "__annotations__", {}))
        fields = getattr(found, "model_fields", {})
        return all(n in fields or hasattr(found, n) for n in members)
    return issubclass(found, wanted)


def _gates(node: Node | Leaf) -> tuple[str, ...]:
    if isinstance(node, Leaf):
        return node.gates
    return tuple(c.when for c in node.cases) if isinstance(node, RouteNode) else ()


def _successors(graph: "Graph | LeafGraph") -> dict[str, set[str]]:
    """Each node's id mapped to the ids of the nodes its outputs feed, a route's gates included."""
    successors: dict[str, set[str]] = {n.id: set() for n in graph.nodes}
    wires = [(e.source, split(e.target)[0]) for e in graph.edges]
    wires += [(gate, n.id) for n in graph.nodes for gate in _gates(n)]
    for source_ref, target in wires:
        source = split(source_ref)[0]
        if source in successors and target in successors:
            successors[source].add(target)
    return successors


def _topological(successors: Mapping[str, set[str]]) -> list[str]:
    """The ids in topological order, the lexically smallest ready id first; ids on or after a cycle are left out."""
    waiting = dict.fromkeys(successors, 0)
    for targets in successors.values():
        for t in targets:
            waiting[t] += 1
    ready = [v for v, n in waiting.items() if n == 0]
    heapq.heapify(ready)
    ordered: list[str] = []
    while ready:
        v = heapq.heappop(ready)
        ordered.append(v)
        for t in successors[v]:
            waiting[t] -= 1
            if waiting[t] == 0:
                heapq.heappush(ready, t)
    return ordered


def _reached(successors: Mapping[str, set[str]], start: str) -> set[str]:
    reached: set[str] = set()
    pending = list(successors[start])
    while pending:
        v = pending.pop()
        if v not in reached:
            reached.add(v)
            pending.extend(successors[v])
    return reached


def _cycles(graph: "Graph | LeafGraph") -> list[list[str]]:
    """The node sets of the graph's cycles, each sorted, in order of their smallest id."""
    successors = _successors(graph)
    left = sorted(set(successors) - set(_topological(successors)))
    reached = {v: _reached(successors, v) for v in left}
    cycles: list[list[str]] = []
    placed: set[str] = set()
    for v in left:
        if v in reached[v] and v not in placed:
            cycle = [w for w in left if w in reached[v] and v in reached[w]]
            placed.update(cycle)
            cycles.append(cycle)
    return cycles


def _evaluation_order(graph: "Graph | LeafGraph") -> list[str]:
    """The ids in topological order, then the ids on or after a cycle, sorted."""
    successors = _successors(graph)
    ordered = _topological(successors)
    return ordered + sorted(set(successors) - set(ordered))


_Part = tuple[tuple[str, ...], str | None, str]
"""A contribution to a node's splits: the splits, the port it arrives on (None for a gate), and where it comes from."""


def group_key(axes: tuple[str, ...]) -> str | None:
    """Return the grouping key of splits `axes` (`node_splits`) of a node run once per group, else None."""
    return axes[0][len(_GROUP) :] if len(axes) == 1 and axes[0].startswith(_GROUP) else None


@dataclass
class _Splits:
    """Each node's splits, outermost first (`axes`), what each edge contributes to its target's, and the fan-out issues.

    A `map` from a root graph input splits over the records (`_RECORD_AXIS`); in a nested graph it splits over that
    input; a `map` from a node output adds a split over that output to the source's; `plain` and `collect` carry the
    source's splits; `gather` drops the source's last. A node's splits are its longest contribution, of which every
    other is a prefix. An `over` node splits over its groups, its record-split inputs gathered per group, so a gather
    from a (record, element) split into it is one list per group of every element of its records; a group's output
    reaches each record of the group, so it adds nothing to a record-split node's splits.
    """

    root: bool
    axes: dict[str, tuple[str, ...]] = field(default_factory=dict)
    contributed: dict[int, tuple[str, ...]] = field(default_factory=dict)
    issues: list[GraphIssue] = field(default_factory=list)

    def report(self, code: IssueCode, node: str, port: str | None, message: str) -> None:
        self.issues.append(GraphIssue(code=code, node=node, port=port, message=message))

    def of(self, ref: str) -> tuple[str, ...]:
        """The splits of the node `ref` names; none for a graph input."""
        source = split(ref)[0]
        return () if source == INPUT else self.axes.get(source, ())

    def edge(self, index: int, e: Edge | LeafEdge, parts: list[_Part], gathered: list[_Part]) -> None:
        """Add what `e` contributes to its target's splits; a gather from an unsplit node contributes nothing."""
        axes, port, where = self.of(e.source), split(e.target)[1], f"{e.source} -> {e.target}"
        if e.kind == "map":
            from_input = split(e.source)[0] == INPUT
            part = ((_RECORD_AXIS,) if self.root else (e.source,)) if from_input else (*axes, e.source)
        elif e.kind == "gather":
            if not axes:
                return
            part = axes[:-1]
            gathered.append((axes, port, where))
        else:
            part = axes
        self.contributed[index] = part
        parts.append((part, port, where))

    def grouped(self, node: Node | Leaf, parts: list[_Part]) -> None:
        """Set an `over` node's splits, reporting a contribution that is per element or of another group.

        An edge whose contribution is split reads per record or per group; an `over` node with none is reported.
        """
        if not any(part for part, port, _ in parts if port is not None):
            message = f"{node.id!r} groups over {node.over!r} with no per-record or per-group read"
            self.report("over_without_records", node.id, None, message)
        for part, port, where in parts:
            group = group_key(part)
            if part in ((), (_RECORD_AXIS,)) or group == node.over:
                continue
            if group is not None:
                message = f"{where}: {node.id!r} groups over {node.over!r}, and this runs once per {group!r} group"
                self.report("group_mismatch", node.id, port, message)
            else:
                message = f"{where}: {node.id!r} groups records, and this runs per element"
                self.report("over_fed_per_element", node.id, port, message)
        self.axes[node.id] = (_GROUP + str(node.over),)

    def node(self, node: Node | Leaf, parts: list[_Part], gathered: list[_Part]) -> None:
        """Set `node`'s splits from its contributions, reporting those that do not nest."""
        if node.over is not None:
            self.grouped(node, parts)
            return
        if any(p[:1] == (_RECORD_AXIS,) for p, _, _ in parts):
            parts = [p for p in parts if group_key(p[0]) is None]
        longest = max((p for p, _, _ in parts), key=len, default=())
        for part, port, where in parts:
            if longest[: len(part)] != part:
                message = f"{where}: {node.id!r} would split over both {list(part)} and {list(longest)}"
                self.report("nested_fan_out", node.id, port, message)
        for axes, port, where in gathered:
            if longest[: len(axes)] == axes:
                message = f"{where}: a gather feeds {node.id!r}, which runs once per element of what it gathers"
                self.report("gather_into_split", node.id, port, message)
        self.axes[node.id] = longest


def _splits(graph: "Graph | LeafGraph", *, root: bool = True) -> _Splits:
    found = _Splits(root)
    incoming: dict[str, list[tuple[int, Edge | LeafEdge]]] = {n.id: [] for n in graph.nodes}
    edges: tuple[Edge | LeafEdge, ...] = graph.edges
    for i, e in enumerate(edges):
        incoming.setdefault(split(e.target)[0], []).append((i, e))
    by_id = {n.id: n for n in graph.nodes}
    for node_id in _evaluation_order(graph):
        node = by_id[node_id]
        parts: list[_Part] = []
        gathered: list[_Part] = []
        for i, e in incoming[node_id]:
            found.edge(i, e, parts, gathered)
        parts += [(found.of(gate), None, f"gate {gate}") for gate in _gates(node)]
        found.node(node, parts, gathered)
    return found


def mapped_nodes(graph: "Graph | LeafGraph") -> set[str]:
    """The nodes of the root graph `graph` that run once per element or group: those with a split (`_Splits`)."""
    return {n for n, axes in _splits(graph).axes.items() if axes}


def element_axis(axis: str) -> bool:
    """Whether split `axis` (`node_splits`) is over a node's list output, not over the records or a group."""
    return axis != _RECORD_AXIS and group_key((axis,)) is None


def node_splits(graph: "Graph | LeafGraph") -> dict[str, tuple[str, ...]]:
    """Return each node's splits in the root graph `graph`, outermost first.

    A split is `input` for the records, `over:<key>` for groups, or the `<node>.<port>` list output it is over.
    """
    return dict(_splits(graph).axes)


def fan_out_issues(graph: "Graph | LeafGraph") -> list[GraphIssue]:
    """Return the fan-out issues of the root graph `graph`, each on the port it feeds or, for a node's own, its node.

    `nested_fan_out`: a node split over two splits neither of which nests in the other (two lists that would cross).
    `gather_into_split`: a `gather` into a node still split over what it gathers. `over_fed_per_element`: an `over`
    node fed per element. `group_mismatch`: an `over` node fed by a node of another group. `over_without_records`: an
    `over` node that no per-record or per-group read reaches. Several `map` edges from root graph inputs into one node
    are valid: the record lists zip per record.
    """
    return _splits(graph).issues


class _Level:
    """One `validate` run over one graph level: each node's ports, resolved in topological order, and the issues."""

    def __init__(self, graph: Graph, registry: Registry, prefix: str, issues: list[GraphIssue]) -> None:
        self.graph, self.registry, self.prefix, self.issues = graph, registry, prefix, issues
        self.inputs: dict[str, Mapping[str, str]] = {}
        self.outputs: dict[str, dict[str, str]] = {}
        self.specs: dict[str, TaskSpec] = {}
        self.splits = _splits(graph, root=not prefix)
        self.by_id = {n.id: n for n in graph.nodes}

    def issue(self, code: IssueCode, node: str | None, port: str | None, message: str) -> None:
        path = None if node is None else self.prefix + node
        self.issues.append(GraphIssue(code=code, node=path, port=port, message=message))

    def lookup(self, ref: str, side: Literal["inputs", "outputs"], context: str | None) -> str | None:
        """Return the type of port `ref` on `side` of its node (a graph input for `input.<name>`).

        None when the node's ports are unknown, or when the port is not declared, reported as `unknown_port`
        prefixed by `context` unless it is None.
        """
        node, port = split(ref)
        if node == INPUT:
            declared: Mapping[str, str] = self.graph.inputs
            missing = f"the graph declares no input {port!r}"
        elif node in self.inputs:
            declared = getattr(self, side)[node]
            missing = f"node {node!r} has no {side[:-1]} {port!r}"
        elif node in self.by_id:
            return None
        else:
            declared, missing = {}, f"the graph has no node {node!r}"
        if port not in declared:
            if context is not None:
                self.issue("unknown_port", None if node == INPUT else node, port, f"{context}: {missing}")
            return None
        return declared[port]

    def carried(self, index: int, edge: Edge, source: str) -> str | None:
        """The type `edge` delivers into its port: per element for `map`, a list for `gather`, per group for `over`.

        A gather into an `over` node is one list per group, not a list per record.
        """
        listed = LIST_PORT.match(source)
        if edge.kind == "map":
            if listed is None:
                return None
            source = listed[1]
        elif edge.kind == "gather":
            source = f"list[{source}]"
        grouped = self.by_id[split(edge.target)[0]].over is not None
        if grouped and edge.kind != "gather" and self.splits.contributed.get(index) == (_RECORD_AXIS,):
            return f"list[{source}]"
        return source

    def declare(self) -> None:
        """Find each node's declared ports, checking nested graphs, routes and loops on the way."""
        for node in self.graph.nodes:
            if isinstance(node, TaskNode):
                self._declare_task(node)
            elif isinstance(node, PipelineNode):
                self.inputs[node.id] = node.graph.inputs
                self.outputs[node.id] = self.nested(node.id, "", node.graph)
            elif isinstance(node, RouteNode):
                self._declare_route(node)
            else:
                self._declare_loop(node)

    def nested(self, node: str, segment: str, graph: Graph) -> dict[str, str]:
        prefix = f"{self.prefix}{node}{PATH_SEPARATOR}{segment}"
        return _validate_level(graph, self.registry, prefix, self.issues)

    def _declare_task(self, node: TaskNode) -> None:
        try:
            spec = self.registry.spec(node.task)
        except RetiredTask as retired:
            self.issue("retired_task", node.id, None, f"node {node.id!r}: {retired}")
            return
        except UnknownTask:
            self.issue("unknown_task", node.id, None, f"node {node.id!r}: no task {node.task!r} is declared")
            return
        if spec.version != node.task_version:
            message = f"node {node.id!r} names {node.task} v{node.task_version}; v{spec.version} is declared"
            self.issue("version_mismatch", node.id, None, message)
        self.specs[node.id] = spec
        self.inputs[node.id], self.outputs[node.id] = spec.inputs, dict(spec.outputs)

    def _declare_route(self, node: RouteNode) -> None:
        branched = nested(node)
        found = [self.nested(node.id, segment, g) for segment, g in branched]
        first = branched[0][0].rstrip(PATH_SEPARATOR)
        for (segment, _), outputs in zip(branched[1:], found[1:], strict=True):
            if outputs != found[0]:
                name = segment.rstrip(PATH_SEPARATOR)
                message = f"route {node.id!r}: {name} declares outputs {outputs}; {first} declares {found[0]}"
                self.issue("route_outputs_differ", node.id, None, message)
        inputs: dict[str, tuple[str, str]] = {}
        for _, g in branched:
            for port, declared in g.inputs.items():
                taken = (declared, g.input_absent.get(port, "propagate"))
                if inputs.setdefault(port, taken) != taken:
                    message = f"route {node.id!r}: input {port!r} is declared {inputs[port]} and {taken}"
                    self.issue("route_inputs_differ", node.id, port, message)
        self.inputs[node.id], self.outputs[node.id] = {p: t for p, (t, _) in inputs.items()}, found[0]

    def _declare_loop(self, node: LoopNode) -> None:
        body = self.nested(node.id, "", node.body)
        if body.get(node.until) != "bool":
            message = f"loop {node.id!r}: until {node.until!r} names no bool output of the body"
            self.issue("until_not_bool", node.id, node.until, message)
        for port, output in node.carry.items():
            if port not in node.body.inputs or output not in body:
                message = f"loop {node.id!r}: carry {port!r} <- {output!r} names a port the body does not declare"
                self.issue("carry_unknown_port", node.id, port, message)
            elif not _accepts(body[output], node.body.inputs[port]):
                into = node.body.inputs[port]
                message = f"loop {node.id!r}: carry {port!r} <- {output!r} carries {body[output]} into {into}"
                self.issue("type_mismatch", node.id, port, message)
        self.inputs[node.id], self.outputs[node.id] = node.body.inputs, {**body, **LOOP_OUTPUTS}

    def resolve_like(self) -> None:
        """Give each `like` output, in topological order, the type wired into the input it names."""
        incoming: dict[str, list[tuple[int, Edge]]] = {}
        for i, e in enumerate(self.graph.edges):
            incoming.setdefault(e.target, []).append((i, e))
        for node_id in _evaluation_order(self.graph):
            spec = self.specs.get(node_id)
            if spec is None:
                continue
            for output, port in spec.like.items():
                wired = self._wired(incoming.get(f"{node_id}.{port}", []))
                declared_in, declared_out = spec.inputs[port], spec.outputs[output]
                if wired is None or not _accepts(wired, declared_in):
                    continue
                if declared_out == declared_in:
                    self.outputs[node_id][output] = wired
                elif declared_out == list_item(declared_in):
                    self.outputs[node_id][output] = list_item(wired) or wired
                elif not LIST_PORT.match(wired):
                    self.outputs[node_id][output] = f"list[{wired}]"

    def _wired(self, edges: list[tuple[int, Edge]]) -> str | None:
        types = set()
        for i, e in edges:
            source = self.lookup(e.source, "outputs", None)
            types.add(None if source is None else self.carried(i, e, source))
        if len(types) != 1 or None in types:
            return None
        (wired,) = types
        return f"list[{wired}]" if edges[0][1].kind == "collect" else wired

    def check_edge(self, index: int, edge: Edge) -> None:
        where = f"{edge.source} -> {edge.target}"
        source, target = self.lookup(edge.source, "outputs", where), self.lookup(edge.target, "inputs", where)
        node, port = split(edge.target)
        source_node, source_port = split(edge.source)
        if edge.kind == "gather" and not (source_node != INPUT and self.splits.axes.get(source_node)):
            self.issue("gather_without_map", node, port, f"{where}: {source_node!r} is not mapped")
            return
        if source is None or target is None:
            return
        carried = self.carried(index, edge, source)
        if carried is None or (edge.kind == "map" and not _accepts(carried, target)):
            self.issue("type_mismatch", node, port, f"{where}: map needs a list of {target}, got {source}")
            return
        drops = source_node == INPUT and self.graph.input_absent.get(source_port) == "drop"
        if drops and node in self.specs and (refusal := self.specs[node].drop_refusal(port)):
            self.issue("drop_moves_positions", node, port, f"{where}: {refusal}")
        if edge.kind == "collect":
            carried = f"list[{carried}]"
        if edge.kind == "map" or _accepts(carried, target):
            return
        if edge.kind == "plain" and (listed := LIST_PORT.match(carried)) and _accepts(listed[1], target):
            self.issue("unmapped_list", node, port, f"{where}: a {carried} into a {target} port needs a map edge")
        else:
            self.issue("type_mismatch", node, port, f"{where}: {carried} is not {target}")

    def output_types(self) -> dict[str, str]:
        """Return the graph's output types by name; a nested graph's output from a split node is `nested_fan_out`."""
        found: dict[str, str] = {}
        for name, ref in self.graph.outputs.items():
            port_type = self.lookup(ref, "outputs", f"output {name!r} ({ref})")
            node, port = split(ref)
            if self.prefix and self.splits.axes.get(node):
                self.issue("split_nested_output", node, port, f"output {name!r} of a nested graph runs per element")
            if port_type is not None:
                found[name] = port_type
        return found

    def check_gates(self) -> None:
        for node in self.graph.nodes:
            for gate in _gates(node):
                found = self.lookup(gate, "outputs", f"route {node.id!r} gate {gate}")
                if found is not None and found != "bool":
                    self.issue("type_mismatch", node.id, None, f"route {node.id!r}: gate {gate} is {found}, not bool")


def _check_input_types(level: _Level) -> None:
    """Report graph inputs of no known port type."""
    registry = level.registry
    declared = {t for s in registry.tasks() for t in (*s.inputs.values(), *s.outputs.values())}
    known = set(kernel_types()) | {"bool"} | declared
    for name, port_type in level.graph.inputs.items():
        if member_type(port_type) not in known:
            level.issue(
                "type_mismatch", None, name, f"input {name!r}: {port_type} names no kernel or declared port type"
            )


def _validate_level(graph: Graph, registry: Registry, prefix: str, issues: list[GraphIssue]) -> dict[str, str]:
    """Append the issues of `graph`, a level nested under `prefix`, and return its output types by name."""
    level = _Level(graph, registry, prefix, issues)
    level.declare()
    _check_input_types(level)
    for issue in level.splits.issues:
        level.issue(issue.code, issue.node, issue.port, issue.message)
    level.resolve_like()
    for i, edge in enumerate(graph.edges):
        level.check_edge(i, edge)
    level.check_gates()
    bound = {e.target for e in graph.edges}
    for node_id, ports in level.inputs.items():
        optional = optional_ports(level.by_id[node_id], registry)
        for port in ports:
            if f"{node_id}.{port}" not in bound and port not in optional:
                level.issue("unbound_input", node_id, port, f"{node_id}.{port}: no edge binds this input")
    found = level.output_types()
    for cycle in _cycles(graph):
        for node_id in cycle:
            level.issue("cycle", node_id, None, f"nodes {cycle} form a cycle")
    return found


def typed_outputs(graph: Graph, registry: Registry) -> tuple[dict[str, str], list[GraphIssue]]:
    """Return the output types of `graph` by name and its issues, as `validate` finds them."""
    issues: list[GraphIssue] = []
    return _validate_level(graph, registry, "", issues), issues


def validate(graph: Graph, registry: Registry) -> list[GraphIssue]:
    """Return every issue of `graph`, nested graphs included, against `registry`; an empty list is a valid graph."""
    return typed_outputs(graph, registry)[1]


def order(graph: "Graph | LeafGraph") -> tuple[str, ...]:
    """Return the node ids in topological order, the lexically smallest ready id first.

    Raises:
        ValueError: if the graph has a cycle.
    """
    successors = _successors(graph)
    ordered = _topological(successors)
    if len(ordered) < len(successors):
        raise ValueError(f"the graph has cycles {_cycles(graph)}")
    return tuple(ordered)
