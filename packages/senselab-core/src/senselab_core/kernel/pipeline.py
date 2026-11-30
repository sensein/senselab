"""The `Pipeline` builder: it builds a `graph@2.0` document node by node and lists it without running anything.

`add` takes a `Composable`, a configured task or a `Pipeline`; `route`, `cases` and `loop` take pipelines as
branches and bodies. Each call checks its node's ports, and a nested graph against the rules of a nested level;
`graph` checks the whole document against the registry. Ports are `Port` handles: `input(...)`, `node.out.<port>`.
"""

import difflib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, TypeAdapter, ValidationError

from senselab_core.kernel._base import FrozenMapping
from senselab_core.kernel.declare import REGISTRY, Registry, TaskParams, TaskSpec
from senselab_core.kernel.graph import (
    LOOP_OUTPUTS,
    Edge,
    EdgeKind,
    Graph,
    GraphIssue,
    LoopNode,
    Node,
    NodeId,
    PipelineNode,
    PortName,
    PortType,
    RouteCase,
    RouteNode,
    TaskNode,
    branches,
    collected,
    graph_digest,
    typed_outputs,
)
from senselab_core.kernel.graph import nested as nested_graphs
from senselab_core.kernel.graph import validate as validate_graph
from senselab_core.kernel.identity import Params

CASE_THEN = "then"
"""The id of the one case of `route`."""
_INDENT = "  "


@runtime_checkable
class Composable(Protocol):
    """What `Pipeline.add` takes: a declaration with its params (mapping or model), backend params and model."""

    @property
    def spec(self) -> TaskSpec:
        """The declaration whose ports the node has."""
        ...

    @property
    def params(self) -> Params | BaseModel:
        """The params of the node."""
        ...

    @property
    def backend_params(self) -> Mapping[str, Any]:
        """The per-backend params of the node."""
        ...

    @property
    def model(self) -> object | None:
        """The model reference of the node; its `str` is the text form."""
        ...


class PipelineError(ValueError):
    """A pipeline call refused; `issues` are the graph issues behind it and `suggestions` the closest valid names."""

    def __init__(self, message: str, issues: Sequence[GraphIssue] = (), suggestions: Sequence[str] = ()) -> None:
        """Hold the message, the issues and the suggestions."""
        super().__init__(message)
        self.issues = tuple(issues)
        self.suggestions = tuple(suggestions)


class UnknownPort(AttributeError):
    """An output port a node does not have; `suggestions` are the closest names it has."""

    def __init__(self, message: str, suggestions: Sequence[str]) -> None:
        """Hold the message and the suggestions."""
        super().__init__(message)
        self.suggestions = tuple(suggestions)


@dataclass(frozen=True)
class Port:
    """An output of a node or an input of the pipeline it was made by: its `ref` (`<node>.<port>`) and `type`.

    The `type` of a node's port is the declared one; a `like` output takes the wired type when the graph is checked.
    """

    ref: str
    type: str
    owner: "Pipeline" = field(compare=False, repr=False)


@dataclass(frozen=True)
class Mapped:
    """A list port the node it feeds runs once per element of (`Pipeline.map`)."""

    port: Port


@dataclass(frozen=True)
class Gathered:
    """The per-element outputs of a mapped node, collected into a list (`Pipeline.gather`)."""

    port: Port


class _Outputs:
    """The `out` of a `NodeRef`: `out.<port>` is the `Port`."""

    __slots__ = ("_node", "_ports")

    def __init__(self, node: str, ports: Mapping[str, Port]) -> None:
        self._node = node
        self._ports = ports

    def __getattr__(self, name: str) -> Port:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._ports[name]
        except KeyError:
            close = difflib.get_close_matches(name, sorted(self._ports), n=3)
            hint = f"; did you mean {close}?" if close else ""
            raise UnknownPort(
                f"node {self._node!r} has no output {name!r}{hint} its outputs are {sorted(self._ports)}", close
            ) from None


@dataclass(frozen=True)
class NodeRef:
    """A node added to a pipeline: its `id` and its output ports, `out.<port>`."""

    id: str
    out: _Outputs


Wiring = Port | Mapped | Gathered | Sequence[Port]
"""What an input of a node takes: a port, a mapped or gathered port, or a list of ports (`collect`)."""


def _json(params: Params | BaseModel) -> Params:
    return params.model_dump(mode="json") if isinstance(params, BaseModel) else params


def _wires(value: Wiring) -> list[tuple[Port, EdgeKind, int | None]]:
    if isinstance(value, Port):
        return [(value, "plain", None)]
    if isinstance(value, Mapped):
        return [(value.port, "map", None)]
    if isinstance(value, Gathered):
        return [(value.port, "gather", None)]
    if isinstance(value, Sequence) and not isinstance(value, str):
        if not value:
            raise PipelineError("a collect list is empty; give at least one port")
        if not all(isinstance(p, Port) for p in value):
            raise PipelineError("a collect list holds ports only, not map or gather wrappers")
        return [(p, "collect", i) for i, p in enumerate(value)]
    raise PipelineError(f"give a port, map(port), gather(port) or a list of ports, not {type(value).__name__}")


def _parsed(adapter: Any, value: object, what: str) -> None:  # noqa: ANN401 - a pydantic TypeAdapter
    try:
        adapter.validate_python(value)
    except ValidationError as error:
        raise PipelineError(f"{what} {value!r} is invalid: {error.errors()[0]['msg']}") from None


_NODE_ID, _PORT_NAME, _PORT_TYPE = TypeAdapter(NodeId), TypeAdapter(PortName), TypeAdapter(PortType)


class Pipeline:
    """A pipeline under construction, over the declarations of `registry`; it satisfies `Composable`.

    `graph()` is its `Graph`. A pipeline added to another is inlined; its ports are its inputs and outputs.
    """

    def __init__(self, name: str, *, registry: Registry = REGISTRY) -> None:
        """Start an empty pipeline; `name` is a node id, which is its default id when added to another."""
        _parsed(_NODE_ID, name, "pipeline name")
        self.name = name
        self.registry = registry
        self._inputs: dict[str, str] = {}
        self._input_absent: Mapping[str, Any] = {}
        self._nodes: list[Node] = []
        self._edges: list[Edge] = []
        self._outputs: dict[str, str] = {}

    @classmethod
    def from_graph(cls, name: str, graph: Graph, *, registry: Registry = REGISTRY) -> "Pipeline":
        """Return the pipeline holding the nodes, edges and ports of `graph`."""
        built = cls(name, registry=registry)
        built._inputs = dict(graph.inputs)
        built._input_absent = dict(graph.input_absent)
        built._nodes = list(graph.nodes)
        built._edges = list(graph.edges)
        built._outputs = dict(graph.outputs)
        return built

    def input(self, name: str, type: str) -> Port:  # noqa: A002 - the port's type
        """Declare the graph input `name` of port type `type` and return its port."""
        _parsed(_PORT_NAME, name, "input name")
        _parsed(_PORT_TYPE, type, "input type")
        if name in self._inputs:
            raise PipelineError(f"input {name!r} is already declared")
        self._inputs[name] = type
        return Port(f"input.{name}", type, self)

    def map(self, port: Port) -> Mapped:
        """Return `port`, a list, as an input that runs its node once per element."""
        return Mapped(self._owned(port))

    def gather(self, port: Port) -> Gathered:
        """Return the outputs of a mapped node's `port` as one list."""
        return Gathered(self._owned(port))

    def add(self, node: Composable, *, id: str | None = None, over: str | None = None, **inputs: Wiring) -> NodeRef:  # noqa: A002
        """Add `node` and wire its input ports from `inputs`; `over` names a dataset grouping key.

        A `Pipeline` is added inline. The id defaults to the task's last name segment (a pipeline's name), made
        distinct by a numeric suffix.

        Raises:
            PipelineError: an input is unknown, missing or wired from another pipeline's port, or a nested pipeline
                breaks a rule of a nested level.
        """
        if isinstance(node, Pipeline):
            graph = node.graph(validate=False)
            return self._add(
                lambda i: PipelineNode(id=i, over=over, kind="pipeline", graph=graph), node.name, id, inputs
            )
        spec = node.spec
        return self._add(
            lambda i: TaskNode(
                id=i,
                over=over,
                task=spec.name,
                task_version=spec.version,
                params=_json(node.params),
                backend_params=node.backend_params,
                model=None if node.model is None else str(node.model),
            ),
            spec.name.rsplit(".", 1)[-1],
            id,
            inputs,
            spec,
        )

    def route(
        self,
        when: Port,
        then: "Pipeline",
        otherwise: "Pipeline | None" = None,
        *,
        id: str | None = None,
        **inputs: Wiring,  # noqa: A002
    ) -> NodeRef:
        """Run `then` when the `bool` port `when` is true, else `otherwise`: `cases` with the one case `then`."""
        return self.cases((CASE_THEN, when, then), otherwise=otherwise, id=id, **inputs)

    def cases(
        self,
        *cases: tuple[str, Port, "Pipeline"],
        otherwise: "Pipeline | None" = None,
        id: str | None = None,  # noqa: A002
        **inputs: Wiring,
    ) -> NodeRef:
        """Run the first case whose `bool` port is true, else `otherwise`; a case is `(id, gate, pipeline)`.

        Case ids are distinct and none is `otherwise`. The node's inputs are those the cases and `otherwise` declare.
        """
        if not cases:
            raise PipelineError("a route has at least one case")
        gates = [self._owned(gate) for _, gate, _ in cases]
        for (case, _, _), gate in zip(cases, gates, strict=True):
            if gate.type != "bool":
                raise PipelineError(f"case {case!r}: gate {gate.ref} is {gate.type}, not bool")
        return self._add(
            lambda i: RouteNode(
                id=i,
                kind="route",
                cases=tuple(
                    RouteCase(id=case, when=gate.ref, graph=p.graph(validate=False))
                    for (case, _, p), gate in zip(cases, gates, strict=True)
                ),
                otherwise=None if otherwise is None else otherwise.graph(validate=False),
            ),
            "route",
            id,
            inputs,
        )

    def loop(
        self,
        body: "Pipeline",
        *,
        until: str,
        carry: Mapping[str, str],
        max_rounds: int | None = None,
        id: str | None = None,  # noqa: A002
        **inputs: Wiring,
    ) -> NodeRef:
        """Run `body` in rounds until its `bool` output `until` is true.

        `carry` maps each carried body input to the body output of the previous round that feeds it, at least one
        pair; round one takes the node's inputs. The node's outputs are the body's and the loop's own.
        """
        return self._add(
            lambda i: LoopNode(
                id=i,
                kind="loop",
                body=body.graph(validate=False),
                until=until,
                carry=dict(carry),
                max_rounds=max_rounds,
            ),
            "loop",
            id,
            inputs,
        )

    def output(self, **ports: Port) -> None:
        """Name the pipeline's outputs, each a port of this pipeline."""
        for name, port in ports.items():
            _parsed(_PORT_NAME, name, "output name")
            if name in self._outputs:
                raise PipelineError(f"output {name!r} is already declared")
            self._owned(port)
        self._outputs.update({name: port.ref for name, port in ports.items()})

    def graph(self, *, validate: bool = True) -> Graph:
        """Return the `Graph` built so far; with `validate`, one the registry accepts.

        Raises:
            PipelineError: `validate` and the graph has issues, carried as `issues`.
        """
        try:
            built = Graph(
                inputs=self._inputs,
                input_absent=self._input_absent,
                nodes=tuple(self._nodes),
                edges=tuple(self._edges),
                outputs=self._outputs,
            )
        except ValidationError as error:
            raise PipelineError(_message(error)) from None
        issues = validate_graph(built, self.registry) if validate else []
        if issues:
            raise PipelineError("; ".join(i.message for i in issues), issues)
        return built

    def listing(self) -> str:
        """Return the pipeline as an indented tree of every level, as built and without running anything."""
        return listing(self.graph(validate=False), self.name)

    @property
    def spec(self) -> TaskSpec:
        """The pipeline as a declaration: its name, its graph digest as version, its inputs and typed outputs."""
        built = self.graph()
        return TaskSpec(
            name=self.name,
            version=graph_digest(built),
            kind="transform",
            inputs=built.inputs,
            outputs=typed_outputs(built, self.registry)[0],
            params=TaskParams,
        )

    @property
    def params(self) -> Params:
        """No params: a pipeline's settings are those of its nodes."""
        return FrozenMapping({})

    @property
    def backend_params(self) -> Mapping[str, Any]:
        """No per-backend params."""
        return FrozenMapping({})

    @property
    def model(self) -> None:
        """No model of its own."""
        return None

    def _owned(self, port: Port) -> Port:
        if not isinstance(port, Port):
            raise PipelineError(f"expected a port, got {type(port).__name__}")
        if port.owner is not self:
            raise PipelineError(f"port {port.ref!r} is of another pipeline, not of {self.name!r}")
        return port

    def _unique(self, base: str) -> str:
        taken = {n.id for n in self._nodes}
        found, n = base, 1
        while found in taken:
            n += 1
            found = f"{base}_{n}"
        return found

    def _add(
        self,
        build: Callable[[str], Node],
        default: str,
        node_id: str | None,
        inputs: Mapping[str, Wiring],
        spec: TaskSpec | None = None,
    ) -> NodeRef:
        """Build, wire and check one node, and add it only if all hold."""
        chosen = self._unique(default) if node_id is None else node_id
        _parsed(_NODE_ID, chosen, "node id")
        if any(n.id == chosen for n in self._nodes):
            raise PipelineError(f"node id {chosen!r} is already used")
        try:
            node = build(chosen)
        except ValidationError as error:
            raise PipelineError(f"node {chosen!r}: {_message(error)}") from None
        edges = self._edges_of(node, inputs, spec)
        typed = dict(spec.outputs) if spec is not None else self._nested_outputs(node)
        self._nodes.append(node)
        self._edges.extend(edges)
        return NodeRef(chosen, _Outputs(chosen, {name: Port(f"{chosen}.{name}", t, self) for name, t in typed.items()}))

    def _edges_of(self, node: Node, inputs: Mapping[str, Wiring], spec: TaskSpec | None) -> list[Edge]:
        declared = set(spec.inputs) if spec is not None else {p for g in branches(node) for p in g.inputs}
        unknown = sorted(set(inputs) - declared)
        if unknown:
            close = difflib.get_close_matches(unknown[0], sorted(declared), n=3)
            raise PipelineError(
                f"node {node.id!r} has no input {unknown[0]!r}; its inputs are {sorted(declared)}", suggestions=close
            )
        missing = sorted(declared - set(inputs))
        if missing:
            raise PipelineError(f"node {node.id!r}: no value for {missing}")
        edges = []
        for port, value in inputs.items():
            for source, kind, position in _wires(value):
                self._owned(source)
                edges.append(Edge(source=source.ref, target=f"{node.id}.{port}", kind=kind, position=position))
        return edges

    def _nested_outputs(self, node: Node) -> dict[str, str]:
        """Return the output types of a pipeline, route or loop node, refusing what breaks a nested level's rules.

        The node is checked alone in a wrapper graph, so its nested graphs report as `<node>/...` as they would in
        this pipeline; its inputs and gates are checked when `graph` is.
        """
        if isinstance(node, RouteNode):
            gates = {f"gate_{i}": "bool" for i in range(len(node.cases))}
            cases = tuple(c.model_copy(update={"when": f"input.gate_{i}"}) for i, c in enumerate(node.cases))
            node = node.model_copy(update={"cases": cases})
        else:
            gates = {}
        names = [*branches(node)[0].outputs, *(LOOP_OUTPUTS if isinstance(node, LoopNode) else ())]
        wrapper = Graph(inputs=gates, nodes=(node,), outputs={n: f"{node.id}.{n}" for n in names})
        types, issues = typed_outputs(wrapper, self.registry)
        issues = [i for i in issues if not (i.code == "unbound_input" and i.node == node.id)]
        if issues:
            raise PipelineError("; ".join(i.message for i in issues), issues)
        return types


def _message(error: ValidationError) -> str:
    return "; ".join(e["msg"].removeprefix("Value error, ") for e in error.errors())


def _wiring_lines(graph: Graph) -> dict[str, list[str]]:
    """Each node's input lines `<port> <- <source>`, a `collect` port's sources as one list in position order."""
    lines: dict[str, list[str]] = {}
    done: set[str] = set()
    for edge in graph.edges:
        node, port = edge.target.split(".")
        if edge.kind == "collect":
            if edge.target not in done:
                done.add(edge.target)
                lines.setdefault(node, []).append(f"{port} <- [{', '.join(collected(graph, edge.target))}]")
            continue
        how = "" if edge.kind == "plain" else f"{edge.kind} "
        lines.setdefault(node, []).append(f"{port} <- {how}{edge.source}")
    return lines


def _describe(node: Node) -> str:
    if isinstance(node, TaskNode):
        text = f"{node.task} v{node.task_version}"
        text += f" model {node.model}" if node.model else ""
        text += f" params {json.dumps(dict(node.params), sort_keys=True, default=list)}" if node.params else ""
    elif isinstance(node, LoopNode):
        carry = ", ".join(f"{port} <- {output}" for port, output in node.carry.items())
        text = f"loop until {node.until} carry {carry}"
        text += f" max_rounds {node.max_rounds}" if node.max_rounds is not None else ""
    else:
        text = node.kind
    return text + (f" over {node.over}" if node.over is not None else "")


def _header(node: Node, segment: str) -> str:
    if isinstance(node, RouteNode):
        case = segment.rstrip("/")
        gate = next((c.when for c in node.cases if c.id == case), None)
        return f"case {case} when {gate}" if gate is not None else case
    return "body" if isinstance(node, LoopNode) else "pipeline"


def _lines(graph: Graph, header: str, depth: int) -> list[str]:
    pad, inner = _INDENT * depth, _INDENT * (depth + 1)
    lines = [pad + header, *(f"{inner}input {name}: {kind}" for name, kind in graph.inputs.items())]
    wiring = _wiring_lines(graph)
    for node in graph.nodes:
        lines.append(f"{inner}node {node.id}: {_describe(node)}")
        lines += [f"{inner}{_INDENT}{line}" for line in wiring.get(node.id, [])]
        for segment, sub in nested_graphs(node):
            lines += _lines(sub, _header(node, segment), depth + 2)
    lines += [f"{inner}output {name} <- {ref}" for name, ref in graph.outputs.items()]
    return lines


def listing(graph: Graph, name: str) -> str:
    """Return `graph` as an indented tree of every level: inputs, nodes with their wiring, nested graphs, outputs."""
    return "\n".join(_lines(graph, f"pipeline {name}", 0))
