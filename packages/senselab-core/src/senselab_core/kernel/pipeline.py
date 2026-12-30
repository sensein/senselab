"""The `Pipeline` builder: it builds a `graph@2.1` document node by node and lists it without running anything.

`add` takes a `Composable`, a configured task or a `Pipeline`; `route`, `cases` and `loop` take pipelines as
branches and bodies. Every call builds the candidate graph and checks it, nested levels included, against the
registry; a call that does not hold raises `PipelineError` and leaves the pipeline as it was. Ports are `Port`
handles: `input(...)` and `node.out.<port>`, typed as the checked graph types them.
"""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import BaseModel, TypeAdapter, ValidationError

from senselab_core.kernel._base import FrozenMapping, closest
from senselab_core.kernel.absent import AbsentMode
from senselab_core.kernel.built import BuiltWith
from senselab_core.kernel.declare import REGISTRY, Registry, TaskParams, TaskSpec
from senselab_core.kernel.graph import (
    LOOP_OUTPUTS,
    PATH_SEPARATOR,
    Edge,
    EdgeKind,
    Graph,
    GraphIssue,
    LoopNode,
    Node,
    NodeId,
    PipelineNode,
    RouteCase,
    RouteNode,
    TaskNode,
    branches,
    collected,
    optional_ports,
    task_node,
    typed_outputs,
)
from senselab_core.kernel.graph import nested as nested_graphs
from senselab_core.kernel.graph import validate as validate_graph
from senselab_core.kernel.graph_form import graph_digest
from senselab_core.kernel.identity import Params

CASE_THEN = "then"
"""The id of the one case of `route`."""
_INDENT = "  "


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
    """An output of a node or an input of the pipeline it was made by: its `ref` (`<node>.<port>`) and `type`."""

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
            near = closest(name, self._ports)
            hint = f"; did you mean {near}?" if near else ""
            raise UnknownPort(
                f"node {self._node!r} has no output {name!r}{hint} its outputs are {sorted(self._ports)}", near
            ) from None

    def __dir__(self) -> list[str]:
        return sorted(self._ports)


@dataclass(frozen=True)
class NodeRef:
    """A node added to a pipeline: its `id` and its output ports, `out.<port>`."""

    id: str
    out: _Outputs


Wiring = Port | Mapped | Gathered | Sequence[Port | Mapped]
"""What an input of a node takes: a port, a mapped or gathered port, or a list of ports and mapped ports (`collect`)."""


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
        if not all(isinstance(p, (Port, Mapped)) for p in value):
            raise PipelineError("a collect list holds ports and map(port) only, not gather wrappers")
        return [(p.port, "map", i) if isinstance(p, Mapped) else (p, "collect", i) for i, p in enumerate(value)]
    raise PipelineError(f"give a port, map(port), gather(port) or a list of ports, not {type(value).__name__}")


def _message(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in e['loc'])}: {e['msg'].removeprefix('Value error, ')}".removeprefix(": ")
        for e in error.errors()
    )


class Pipeline:
    """A pipeline under construction, over the declarations of `registry`; it has the `Composable` attributes.

    `graph()` is its `Graph`. A pipeline added to another is inlined; its ports are its inputs and outputs.
    """

    def __init__(
        self,
        name: str,
        *,
        registry: Registry = REGISTRY,
        settings: Mapping[str, Any] | None = None,
        defaults: Mapping[str, Any] | None = None,
        without: Mapping[str, str] | None = None,
    ) -> None:
        """Start an empty pipeline; `name` is a node id, which is its default id when added to another.

        `settings` and `defaults` are those of a pipeline that reads a run config (`BuiltWith`); its graph carries them.
        `without` says, by a node's id, how to run without that node and what is then not done: a run whose user may not
        have the node's model is refused with it (`NoAccess`).
        """
        try:
            TypeAdapter[str](NodeId).validate_python(name)
        except ValidationError as error:
            raise PipelineError(f"pipeline name {name!r}: {_message(error)}") from None
        self.name = name
        self.registry = registry
        try:
            self._built: BuiltWith | None = BuiltWith(
                name=name, settings=settings, defaults=defaults or {}, without=without or {}
            )
        except ValidationError as error:
            raise PipelineError(f"pipeline {name!r}: {_message(error)}") from None
        self._inputs: dict[str, str] = {}
        self._input_absent: dict[str, AbsentMode] = {}
        self._optional: tuple[str, ...] = ()
        self._nodes: list[Node] = []
        self._edges: list[Edge] = []
        self._outputs: dict[str, str] = {}

    @classmethod
    def from_graph(cls, name: str, graph: Graph, *, registry: Registry = REGISTRY) -> "Pipeline":
        """Return the pipeline holding the nodes, edges and ports of `graph`.

        Raises:
            PipelineError: `graph` or a graph nested in it is of a later minor than this reader holds.
        """
        try:
            graph_digest(graph)
        except ValueError as error:
            raise PipelineError(str(error)) from None
        built = cls(name, registry=registry)
        built._built = graph.built
        built._inputs = dict(graph.inputs)
        built._input_absent = dict(graph.input_absent)
        built._optional = graph.optional
        built._nodes = list(graph.nodes)
        built._edges = list(graph.edges)
        built._outputs = dict(graph.outputs)
        return built

    def input(
        self,
        name: str,
        type: str,  # noqa: A002 - the port's type
        absent: AbsentMode | None = None,
        *,
        optional: bool = False,
    ) -> Port:
        """Declare the graph input `name` of port type `type` and return its port.

        `absent` is `accept`, or `drop` for a `list[T]` input; with none, an `Absent` propagates. Only a port that
        can do without it reads an `optional` input.

        Raises:
            PipelineError: the name is declared, the type is not a port type or the mode does not fit the type.
        """
        if name in self._inputs:
            raise PipelineError(f"input {name!r} is already declared")
        modes = {**self._input_absent, **({} if absent is None else {name: absent})}
        _, issues = typed_outputs(
            self._candidate(inputs={**self._inputs, name: type}, input_absent=modes), self.registry
        )
        own = [i for i in issues if i.node is None and i.port == name]
        if own:
            raise PipelineError("; ".join(i.message for i in own), own)
        self._inputs[name] = type
        self._input_absent = modes
        self._optional += (name,) * optional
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
            PipelineError: an input is unknown or missing, a port is of another pipeline, or the graph with the node
                has an issue of the node's own; the pipeline is then unchanged.
        """
        if isinstance(node, Pipeline):
            graph = node.graph(validate=False)
            return self._add(
                lambda i: PipelineNode(id=i, over=over, kind="pipeline", graph=graph), node.name, id, inputs
            )
        spec = node.spec
        return self._add(
            lambda i: task_node(
                i,
                over=over,
                task=spec.name,
                task_version=spec.version,
                params=node.params,
                backend_params=node.backend_params,
                model=node.model,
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
        id: str | None = None,  # noqa: A002
        **inputs: Wiring,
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
        gates = [self._owned(gate) for _, gate, _ in cases]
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
        """Name the pipeline's outputs, each a port of this pipeline.

        Raises:
            PipelineError: a name is declared or invalid, or a port is not of this pipeline; no output is then added.
        """
        for port in ports.values():
            self._owned(port)
        declared = sorted(set(ports) & set(self._outputs))
        if declared:
            raise PipelineError(f"outputs {declared} are already declared")
        outputs = {**self._outputs, **{name: port.ref for name, port in ports.items()}}
        self._candidate(outputs=outputs)
        self._outputs = outputs

    def graph(self, *, validate: bool = True) -> Graph:
        """Return the `Graph` built so far; with `validate`, one the registry accepts.

        Raises:
            PipelineError: `validate` and the graph has issues, carried as `issues`.
        """
        built = self._candidate()
        issues = validate_graph(built, self.registry) if validate else []
        if issues:
            raise PipelineError("; ".join(i.message for i in issues), issues)
        return built

    def listing(self) -> str:
        """Return the pipeline as an indented tree of every level, as built and without running anything."""
        return listing(self._candidate(), self.name)

    @property
    def spec(self) -> TaskSpec:
        """The pipeline as a declaration: its name, its graph digest as version, its inputs and typed outputs."""
        built = self._candidate()
        return TaskSpec(
            name=self.name,
            version=graph_digest(built),
            kind="transform",
            inputs=built.inputs,
            outputs=typed_outputs(built, self.registry)[0],
            params=TaskParams,
            same_rows=(),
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

    def _candidate(
        self,
        *,
        inputs: Mapping[str, str] | None = None,
        input_absent: Mapping[str, AbsentMode] | None = None,
        nodes: Sequence[Node] | None = None,
        edges: Sequence[Edge] | None = None,
        outputs: Mapping[str, str] | None = None,
    ) -> Graph:
        """Return the graph of this pipeline's state with the given parts replaced, refusing what the model refuses."""
        try:
            return Graph(
                inputs=self._inputs if inputs is None else inputs,
                input_absent=self._input_absent if input_absent is None else input_absent,
                optional=self._optional,
                nodes=tuple(self._nodes if nodes is None else nodes),
                edges=tuple(self._edges if edges is None else edges),
                outputs=self._outputs if outputs is None else outputs,
                built=self._built,
            )
        except ValidationError as error:
            raise PipelineError(_message(error)) from None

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
        """Build and wire one node, check the graph with it, and add it only if the node has no issue."""
        chosen = self._unique(default) if node_id is None else node_id
        try:
            node = build(chosen)
        except ValidationError as error:
            raise PipelineError(f"node {chosen!r}: {_message(error)}") from None
        edges = self._edges_of(node, inputs, spec)
        names = list(spec.outputs) if spec is not None else _output_names(node)
        probe = self._candidate(
            nodes=(*self._nodes, node), edges=(*self._edges, *edges), outputs={n: f"{chosen}.{n}" for n in names}
        )
        types, issues = typed_outputs(probe, self.registry)
        own = [i for i in issues if i.node is not None and i.node.split(PATH_SEPARATOR)[0] == chosen]
        if own:
            raise PipelineError("; ".join(i.message for i in own), own)
        self._nodes.append(node)
        self._edges.extend(edges)
        return NodeRef(chosen, _Outputs(chosen, {n: Port(f"{chosen}.{n}", types[n], self) for n in names}))

    def _edges_of(self, node: Node, inputs: Mapping[str, Wiring], spec: TaskSpec | None) -> list[Edge]:
        declared = set(spec.inputs) if spec is not None else {p for g in branches(node) for p in g.inputs}
        unknown = sorted(set(inputs) - declared)
        if unknown:
            near = list(dict.fromkeys(n for u in unknown for n in closest(u, declared)))
            raise PipelineError(
                f"node {node.id!r} has no inputs {unknown}; its inputs are {sorted(declared)}", suggestions=near
            )
        optional = optional_ports(node, self.registry)
        inputs = {p: v for p, v in inputs.items() if v is not None or p not in optional}
        missing = sorted(declared - set(inputs) - optional)
        if missing:
            raise PipelineError(f"node {node.id!r}: no value for {missing}")
        edges = []
        for port, value in inputs.items():
            for source, kind, position in _wires(value):
                self._owned(source)
                edges.append(Edge(source=source.ref, target=f"{node.id}.{port}", kind=kind, position=position))
        return edges


def _output_names(node: Node) -> list[str]:
    """The output ports of a pipeline, route or loop node: its first graph's outputs, and a loop's own."""
    return [*branches(node)[0].outputs, *(LOOP_OUTPUTS if isinstance(node, LoopNode) else ())]


def _wiring_lines(graph: Graph) -> dict[str, list[str]]:
    """Each node's input lines `<port> <- <source>`, a list port's sources as one list in position order."""
    lines: dict[str, list[str]] = {}
    done: set[str] = set()
    for edge in graph.edges:
        node, port = edge.target.split(".")
        if edge.position is not None:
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
        params = node.model_dump(mode="json")["params"]
        text += f" params {json.dumps(params, sort_keys=True)}" if params else ""
    elif isinstance(node, LoopNode):
        carry = ", ".join(f"{port} <- {output}" for port, output in node.carry.items())
        text = f"loop until {node.until} carry {carry}"
        text += f" max_rounds {node.max_rounds}" if node.max_rounds is not None else ""
    else:
        text = node.kind
    return text + (f" over {node.over}" if node.over is not None else "")


def _header(node: Node, segment: str) -> str:
    if isinstance(node, RouteNode):
        case = segment.rstrip(PATH_SEPARATOR)
        gate = next((c.when for c in node.cases if c.id == case), None)
        return f"case {case} when {gate}" if gate is not None else case
    return "body" if isinstance(node, LoopNode) else "pipeline"


def _lines(graph: Graph, header: str, depth: int) -> list[str]:
    pad, inner = _INDENT * depth, _INDENT * (depth + 1)
    lines = [pad + header]
    for name, kind in graph.inputs.items():
        lines.append(f"{inner}input {name}: {kind}" + (" (may be left out)" if name in graph.optional else ""))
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
