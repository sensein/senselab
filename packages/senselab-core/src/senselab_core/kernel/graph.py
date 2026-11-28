"""The graph document `graph@2.0` and its checks.

Task, pipeline, route and loop nodes are joined by plain, `map`, `gather` and `collect` edges. A graph is data:
it is read from JSON with `read_graph`, checked against a registry with `validate` (and against a dataset's entities
with `grouping_issues`), ordered with `order`, its per-element nodes named by `mapped_nodes`, its nested fan-outs by
`fan_out_issues`, its nodes at every level by `walk`, and identified by `graph_digest`. `graph_schema` is its
published JSON Schema.
"""

import heapq
import json
import re
from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Annotated, Any, ClassVar, Literal, Union

from pydantic import AfterValidator, Discriminator, Field, PlainSerializer, StringConstraints, Tag, model_validator
from senselab_worker.digest import identity_digest

from senselab_core.kernel._base import Frozen, FrozenJsonSchema, FrozenMapping, NonEmptyStr, thawed
from senselab_core.kernel.absent import AbsentMode
from senselab_core.kernel.declare import PORT_PROTOCOLS, SCHEMA_DIALECT, Registry, TaskSpec, UnknownTask, kernel_types
from senselab_core.kernel.formats import (
    GRAPH_FORMAT,
    RETIRED_GRAPH_FORMATS,
    FormatTag,
    Formatted,
    FormatVerdict,
    check,
    later_minor,
)
from senselab_core.kernel.identity import Params

GRAPH_DIGEST_TAG = "graph@2"
"""The identity tag of a graph's canonical JSON."""

INPUT = "input"
"""The node part of a reference to a graph input, `input.<name>`; no node takes this id."""

PATH_SEPARATOR = "/"
"""Joins a nested node's id to its enclosing node's: `<outer>/<inner>`."""

_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_LIST = re.compile(rf"^list\[({_NAME})\]$")

NodeId = Annotated[str, StringConstraints(pattern=rf"^{_NAME}$")]
"""A node's id: letters, digits and underscores, not starting with a digit."""
NodePath = Annotated[str, StringConstraints(pattern=rf"^{_NAME}(/{_NAME})*$")]
"""A node's id prefixed by the ids of the nodes it is nested in, `<outer>/<inner>`."""
PortName = Annotated[str, StringConstraints(pattern=rf"^{_NAME}$")]
"""A graph input's or output's name, of the same form as a node id."""
PortRef = Annotated[str, StringConstraints(pattern=rf"^{_NAME}\.{_NAME}$")]
"""`<node>.<port>`, or `input.<name>` for a graph input."""
PortType = Annotated[str, StringConstraints(pattern=rf"^({_NAME}|list\[{_NAME}\])$")]
"""A kernel port type name, or `list[T]` for a list of them."""

LoopStop = Literal["until", "max-rounds", "cycle", "absent"]
"""Why a loop stopped, as pydra reports it: `until` true, `max_rounds` reached, a repeated round or `until` absent."""
LOOP_OUTPUTS: Mapping[str, str] = FrozenMapping({"rounds": "int", "converged": "bool", "stopped": "LoopStop"})
"""The outputs a loop node adds to its body's, with their port types."""
SCALAR_TYPES = frozenset({"bool", "int", "LoopStop"})
"""The port types that are not kernel value types: a `bool` task output and a loop's own outputs."""

_RECORD_AXIS = INPUT
"""The split of a graph's `map`ped inputs: they zip into one, the records at the top level."""


def _empty() -> Any:  # noqa: ANN401 - a pydantic field default
    return Field(default_factory=lambda: FrozenMapping({}))


EdgeKind = Literal["plain", "map", "gather", "collect"]
IssueCode = Literal[
    "unknown_task",
    "version_mismatch",
    "unknown_port",
    "type_mismatch",
    "unmapped_list",
    "gather_without_map",
    "nested_fan_out",
    "cycle",
    "unbound_input",
    "route_outputs_differ",
    "until_not_bool",
    "carry_unknown_port",
    "unknown_grouping_key",
]


def split(ref: str) -> tuple[str, str]:
    """Return the node and port of a `PortRef`."""
    node, port = ref.split(".")
    return node, port


class GraphFormatRetired(ValueError):
    """A graph document of a retired format; `found` is its tag."""

    def __init__(self, found: str) -> None:
        """Name the retired tag and the migration."""
        super().__init__(
            f"{found} is retired; set format to {GRAPH_FORMAT}, under which every graph@1.0 field reads unchanged"
        )
        self.found = found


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
    backend_params: Annotated[Mapping[str, Params], AfterValidator(FrozenMapping), PlainSerializer(thawed)] = _empty()
    model: NonEmptyStr | None = None


class PipelineNode(_NodeFields):
    """A graph inline as one node: its ports are the graph's inputs and outputs."""

    kind: Literal["pipeline"]
    graph: "Graph"


class RouteCase(Frozen):
    """One case of a route: the graph that runs when the `bool` output `when` is true."""

    when: PortRef
    graph: "Graph"


class RouteNode(_NodeFields):
    """The first case whose `when` is true runs, else `otherwise`; with no `otherwise`, the outputs are absent.

    Every case and `otherwise` declare the same outputs; the node's inputs are those any of them declares. Node ids
    are distinct across the branches, so a nested node's path `<route>/<inner>` names one node.
    """

    kind: Literal["route"]
    cases: tuple[RouteCase, ...] = Field(min_length=1)
    otherwise: "Graph | None" = None

    @model_validator(mode="after")
    def _check_ids(self) -> "RouteNode":
        repeated = _repeated([n.id for g in branches(self) for n in g.nodes])
        if repeated:
            raise ValueError(f"route {self.id!r}: node ids {repeated} are repeated across the route's branches")
        return self


class LoopNode(_NodeFields):
    """`body` runs in rounds until its `bool` output `until` is true or pydra stops it.

    `carry` maps a body input to the body output of the previous round that feeds it; round one takes the node's
    inputs. `max_rounds` is a safety stop. The outputs are the last round's body outputs and `LOOP_OUTPUTS`.
    """

    kind: Literal["loop"]
    body: "Graph"
    until: PortName
    carry: Annotated[Mapping[PortName, PortName], AfterValidator(FrozenMapping), PlainSerializer(dict)] = _empty()
    max_rounds: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _check_outputs(self) -> "LoopNode":
        reserved = sorted(set(self.body.outputs) & set(LOOP_OUTPUTS))
        if reserved:
            raise ValueError(f"loop {self.id!r}: body outputs {reserved} are the loop's own outputs")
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
    return sorted({i for i in ids if ids.count(i) > 1})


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
    by `collect` edges only. `input_absent` gives each graph input that does not propagate an `Absent` its mode.
    """

    format: FormatTag = GRAPH_FORMAT
    port_value: ClassVar[bool] = False
    inputs: Annotated[Mapping[PortName, PortType], AfterValidator(FrozenMapping), PlainSerializer(dict)] = _empty()
    input_absent: Annotated[Mapping[PortName, AbsentMode], AfterValidator(FrozenMapping), PlainSerializer(dict)] = (
        _empty()
    )
    nodes: tuple[Node, ...] = ()
    edges: tuple[Edge, ...] = ()
    outputs: Annotated[Mapping[PortName, PortRef], AfterValidator(FrozenMapping), PlainSerializer(dict)] = _empty()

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
        return self


for _model in (PipelineNode, RouteCase, RouteNode, LoopNode):
    _model.model_rebuild()


def branches(node: Node) -> tuple[Graph, ...]:
    """Return the graphs nested in `node`: a pipeline's graph, a route's cases then `otherwise`, a loop's body."""
    if isinstance(node, PipelineNode):
        return (node.graph,)
    if isinstance(node, RouteNode):
        return (*(c.graph for c in node.cases), *(() if node.otherwise is None else (node.otherwise,)))
    if isinstance(node, LoopNode):
        return (node.body,)
    return ()


def walk(graph: Graph, prefix: str = "") -> Iterator[tuple[str, Node]]:
    """Yield every node at every level with its path, each node before the nodes nested in it."""
    for node in graph.nodes:
        path = prefix + node.id
        yield path, node
        for inner in branches(node):
            yield from walk(inner, path + PATH_SEPARATOR)


def _graphs(graph: Graph) -> Iterator[Graph]:
    yield graph
    for _, node in walk(graph):
        yield from branches(node)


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


def collected(graph: Graph, port: str) -> tuple[str, ...]:
    """Return the sources of the `collect` edges into `port` (`<node>.<port>`) in position order; empty for none."""
    edges = sorted((e for e in graph.edges if e.target == port and e.kind == "collect"), key=lambda e: e.position or 0)
    return tuple(e.source for e in edges)


def read_graph(document: str | Mapping[str, Any]) -> Graph:
    """Return the graph in `document`, its JSON text or JSON mapping.

    Raises:
        GraphFormatRetired: it declares a retired format.
        pydantic.ValidationError: it is not a `graph@2` document.
    """
    data = json.loads(document) if isinstance(document, str) else document
    found = data.get("format") if isinstance(data, Mapping) else None
    if check(GRAPH_FORMAT, found, RETIRED_GRAPH_FORMATS) is FormatVerdict.RETIRED:
        raise GraphFormatRetired(str(found))
    return Graph.model_validate(data)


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
    source_list, target_list = _LIST.match(source), _LIST.match(target)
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


def _gates(node: Node) -> tuple[str, ...]:
    return tuple(c.when for c in node.cases) if isinstance(node, RouteNode) else ()


def _successors(graph: Graph) -> dict[str, set[str]]:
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


def _cycles(graph: Graph) -> list[list[str]]:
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


def _evaluation_order(graph: Graph) -> list[str]:
    """The ids in topological order, then the ids on or after a cycle, sorted."""
    successors = _successors(graph)
    ordered = _topological(successors)
    return ordered + sorted(set(successors) - set(ordered))


_Part = tuple[tuple[str, ...], str | None, str]
"""A contribution to a node's splits: the splits, the port it arrives on (None for a gate), and where it comes from."""


@dataclass
class _Splits:
    """Each node's splits, outermost first (`axes`), what each edge contributes to its target's, and the fan-out issues.

    A `map` from a graph input splits over the records (`_RECORD_AXIS`); a `map` from a node output adds a split over
    that output to the source's; `plain` and `collect` carry the source's splits; `gather` drops the source's last.
    A node's splits are its longest contribution, of which every other is a prefix; an `over` node splits over its
    groups, its record-split inputs gathered per group.
    """

    axes: dict[str, tuple[str, ...]] = field(default_factory=dict)
    contributed: dict[int, tuple[str, ...]] = field(default_factory=dict)
    issues: list[GraphIssue] = field(default_factory=list)

    def nested(self, node: str, port: str | None, message: str) -> None:
        self.issues.append(GraphIssue(code="nested_fan_out", node=node, port=port, message=message))

    def of(self, ref: str) -> tuple[str, ...]:
        """The splits of the node `ref` names; none for a graph input."""
        source = split(ref)[0]
        return () if source == INPUT else self.axes.get(source, ())

    def edge(self, index: int, e: Edge, parts: list[_Part], gathered: list[_Part]) -> None:
        """Add what `e` contributes to its target's splits; a gather from an unsplit node contributes nothing."""
        axes, port, where = self.of(e.source), split(e.target)[1], f"{e.source} -> {e.target}"
        if e.kind == "map":
            part = (_RECORD_AXIS,) if split(e.source)[0] == INPUT else (*axes, e.source)
        elif e.kind == "gather":
            if not axes:
                return
            part = axes[:-1]
            gathered.append((axes, port, where))
        else:
            part = axes
        self.contributed[index] = part
        parts.append((part, port, where))

    def node(self, node: Node, parts: list[_Part], gathered: list[_Part]) -> None:
        """Set `node`'s splits from its contributions, reporting those that do not nest."""
        if node.over is not None:
            for part, port, where in parts:
                if part not in ((), (_RECORD_AXIS,)):
                    self.nested(node.id, port, f"{where}: {node.id!r} groups records, and this runs per element")
            self.axes[node.id] = (f"over:{node.over}",)
            return
        longest = max((p for p, _, _ in parts), key=len, default=())
        for part, port, where in parts:
            if longest[: len(part)] != part:
                message = f"{where}: {node.id!r} would split over both {list(part)} and {list(longest)}"
                self.nested(node.id, port, message)
        for axes, port, where in gathered:
            if longest[: len(axes)] == axes:
                self.nested(node.id, port, f"{where}: a gather feeds {node.id!r}, which runs once per element")
        self.axes[node.id] = longest


def _splits(graph: Graph) -> _Splits:
    found = _Splits()
    incoming: dict[str, list[tuple[int, Edge]]] = {n.id: [] for n in graph.nodes}
    for i, e in enumerate(graph.edges):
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


def mapped_nodes(graph: Graph) -> set[str]:
    """The nodes that run once per element: those with a split (`_Splits`)."""
    return {n for n, axes in _splits(graph).axes.items() if axes}


def fan_out_issues(graph: Graph) -> list[GraphIssue]:
    """Return the nested fan-outs of `graph`, each reported on the port it feeds.

    A node split over two splits neither of which nests in the other (two lists that would cross), a `gather` into a
    node still split over what it gathers, and an `over` node fed per element are `nested_fan_out`. Several `map`
    edges from graph inputs into one node are valid: the record lists zip per record.
    """
    return _splits(graph).issues


def grouping_issues(graph: Graph, entities: Collection[str]) -> list[GraphIssue]:
    """Return an `unknown_grouping_key` issue for each node, at any level, whose `over` is not one of `entities`."""
    return [
        GraphIssue(
            code="unknown_grouping_key",
            node=path,
            port=None,
            message=f"node {path!r} groups over {node.over!r}; the dataset's entities are {sorted(entities)}",
        )
        for path, node in walk(graph)
        if node.over is not None and node.over not in entities
    ]


class _Level:
    """One `validate` run over one graph level: each node's ports, resolved in topological order, and the issues."""

    def __init__(self, graph: Graph, registry: Registry, prefix: str, issues: list[GraphIssue]) -> None:
        self.graph, self.registry, self.prefix, self.issues = graph, registry, prefix, issues
        self.inputs: dict[str, Mapping[str, str]] = {}
        self.outputs: dict[str, dict[str, str]] = {}
        self.specs: dict[str, TaskSpec] = {}
        self.splits = _splits(graph)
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
        """The type `edge` delivers into its port: per element for `map`, a list for `gather`, per group for `over`."""
        listed = _LIST.match(source)
        if edge.kind == "map":
            if listed is None:
                return None
            source = listed[1]
        elif edge.kind == "gather":
            source = f"list[{source}]"
        if self.by_id[split(edge.target)[0]].over is not None and self.splits.contributed.get(index) == (_RECORD_AXIS,):
            return f"list[{source}]"
        return source

    def declare(self) -> None:
        """Find each node's declared ports, checking nested graphs, routes and loops on the way."""
        for node in self.graph.nodes:
            if isinstance(node, TaskNode):
                self._declare_task(node)
            elif isinstance(node, PipelineNode):
                self.inputs[node.id] = node.graph.inputs
                self.outputs[node.id] = self.nested(node.id, node.graph)
            elif isinstance(node, RouteNode):
                self._declare_route(node)
            else:
                self._declare_loop(node)

    def nested(self, node: str, graph: Graph) -> dict[str, str]:
        return _validate_level(graph, self.registry, f"{self.prefix}{node}{PATH_SEPARATOR}", self.issues)

    def _declare_task(self, node: TaskNode) -> None:
        try:
            spec = self.registry.spec(node.task)
        except UnknownTask:
            self.issue("unknown_task", node.id, None, f"node {node.id!r}: no task {node.task!r} is declared")
            return
        if spec.version != node.task_version:
            message = f"node {node.id!r} names {node.task} v{node.task_version}; v{spec.version} is declared"
            self.issue("version_mismatch", node.id, None, message)
        self.specs[node.id] = spec
        self.inputs[node.id], self.outputs[node.id] = spec.inputs, dict(spec.outputs)

    def _declare_route(self, node: RouteNode) -> None:
        graphs = branches(node)
        found = [self.nested(node.id, g) for g in graphs]
        names = [f"case {i}" for i in range(len(node.cases))] + ["otherwise"]
        for name, outputs in zip(names[1:], found[1:], strict=False):
            if outputs != found[0]:
                message = f"route {node.id!r}: {name} declares outputs {outputs}; case 0 declares {found[0]}"
                self.issue("route_outputs_differ", node.id, None, message)
        inputs: dict[str, str] = {}
        for g in graphs:
            for port, declared in g.inputs.items():
                if inputs.setdefault(port, declared) != declared:
                    message = f"route {node.id!r}: input {port!r} is declared {inputs[port]} and {declared}"
                    self.issue("type_mismatch", node.id, port, message)
        self.inputs[node.id], self.outputs[node.id] = inputs, found[0]

    def _declare_loop(self, node: LoopNode) -> None:
        body = self.nested(node.id, node.body)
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
                elif not _LIST.match(wired):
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
        source_node = split(edge.source)[0]
        if edge.kind == "gather" and not (source_node != INPUT and self.splits.axes.get(source_node)):
            self.issue("gather_without_map", node, port, f"{where}: {source_node!r} is not mapped")
            return
        if source is None or target is None:
            return
        carried = self.carried(index, edge, source)
        if carried is None or (edge.kind == "map" and not _accepts(carried, target)):
            self.issue("type_mismatch", node, port, f"{where}: map needs a list of {target}, got {source}")
            return
        if edge.kind == "map":
            return
        if edge.kind == "collect":
            carried = f"list[{carried}]"
        if _accepts(carried, target):
            return
        listed = _LIST.match(carried)
        if edge.kind == "plain" and listed is not None and _accepts(listed[1], target):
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
                self.issue("nested_fan_out", node, port, f"output {name!r} of a nested graph runs per element")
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
    known = set(kernel_types()) | SCALAR_TYPES | declared
    for name, port_type in level.graph.inputs.items():
        listed = _LIST.match(port_type)
        if (listed[1] if listed else port_type) not in known:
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
        for port in ports:
            if f"{node_id}.{port}" not in bound:
                level.issue("unbound_input", node_id, port, f"{node_id}.{port}: no edge binds this input")
    found = level.output_types()
    for cycle in _cycles(graph):
        for node_id in cycle:
            level.issue("cycle", node_id, None, f"nodes {cycle} form a cycle")
    return found


def validate(graph: Graph, registry: Registry) -> list[GraphIssue]:
    """Return every issue of `graph`, nested graphs included, against `registry`; an empty list is a valid graph."""
    issues: list[GraphIssue] = []
    _validate_level(graph, registry, "", issues)
    return issues


def order(graph: Graph) -> tuple[str, ...]:
    """Return the node ids in topological order, the lexically smallest ready id first.

    Raises:
        ValueError: if the graph has a cycle.
    """
    successors = _successors(graph)
    ordered = _topological(successors)
    if len(ordered) < len(successors):
        raise ValueError(f"the graph has cycles {_cycles(graph)}")
    return tuple(ordered)


def _canonical_node(node: Node) -> dict[str, Any]:
    form: dict[str, Any] = node.model_dump(mode="json")
    if isinstance(node, PipelineNode):
        form["graph"] = canonical(node.graph)
    elif isinstance(node, RouteNode):
        form["cases"] = [{"when": c.when, "graph": canonical(c.graph)} for c in node.cases]
        form["otherwise"] = None if node.otherwise is None else canonical(node.otherwise)
    elif isinstance(node, LoopNode):
        form["body"] = canonical(node.body)
    return form


def canonical(graph: Graph) -> dict[str, Any]:
    """Return the graph's JSON form without `format` at any level, nodes sorted by id and edges by their fields.

    A route's cases keep their order.
    """
    form: dict[str, Any] = graph.model_dump(mode="json", exclude={"format", "nodes"})
    form["nodes"] = sorted((_canonical_node(n) for n in graph.nodes), key=lambda n: n["id"])
    form["edges"] = sorted(form["edges"], key=lambda e: (e["source"], e["target"], e["kind"], e["position"] or 0))
    return form


def graph_digest(graph: Graph) -> str:
    """Return `identity_digest("graph@2", canonical(graph))`.

    Raises:
        ValueError: if the graph, or a graph nested in it, declares a later minor than `graph@2.0`, whose fields this
            reader may not hold.
    """
    for g in _graphs(graph):
        if later_minor(GRAPH_FORMAT, g.format):
            raise ValueError(
                f"a {g.format} graph has fields a {GRAPH_FORMAT} reader does not hold; it has no digest here"
            )
    return identity_digest(GRAPH_DIGEST_TAG, canonical(graph))


def _open_objects(node: object) -> None:
    if isinstance(node, dict):
        if node.get("additionalProperties") is False and "properties" in node:
            del node["additionalProperties"]
        for child in node.values():
            _open_objects(child)
    elif isinstance(node, list):
        for child in node:
            _open_objects(child)


def graph_schema() -> dict[str, Any]:
    """Return the JSON Schema (2020-12) of a `graph@2` document; `format` is required and any minor of `graph@2`.

    A later minor may add fields at any level, so no object of the schema refuses an unknown property. A nested
    graph is the same schema with `format` optional.
    """
    schema = Graph.model_json_schema(ref_template="#/$defs/{model}", schema_generator=FrozenJsonSchema)
    _open_objects(schema)
    defs = schema.pop("$defs")
    nested = defs["Graph"]
    name, major = GRAPH_FORMAT.split(".")[0].split("@")
    nested["properties"]["format"] = {"type": "string", "pattern": rf"^{name}@{major}\.\d+$"}
    for ports in ("inputs", "outputs"):
        nested["properties"][ports]["additionalProperties"] = False
    root = json.loads(json.dumps(nested))
    root["properties"]["format"]["description"] = (
        f"Required in a published document; a reader given none reads the document as {GRAPH_FORMAT}."
    )
    root["required"] = sorted({"format", *root.get("required", ())})
    return {"$schema": SCHEMA_DIALECT, "x-senselab-format": GRAPH_FORMAT, **root, "$defs": defs}
