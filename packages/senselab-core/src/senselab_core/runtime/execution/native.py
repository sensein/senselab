"""TRIAL (not to merge): a senselab tool as a pydra task class, and a pipeline as a function that pydra constructs.

`tool_task` gives the pydra task of a configured tool, its call settled (`settled`), and `Pipeline` a function whose
body calls tools on lazy values, as it would call them on data. pydra holds the wiring, the splits, the gates, and the
types of the connections. `leaf_of` reads the runner's `LeafGraph` off the constructed workflow, and `native_plan`
replaces `compiler.compile_plan`: the workflow the driver runs is the one the author's function built.
"""

import contextlib
import contextvars
import functools
import inspect
import typing
import warnings
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Annotated, Any, cast

from senselab_core.kernel._base import closest
from senselab_core.kernel.declare import TaskSpec, kernel_types, list_item
from senselab_core.kernel.graph import (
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
from senselab_core.kernel.identity import CallIdentity
from senselab_core.kernel.pipeline import CASE_THEN, Composable, PipelineError
from senselab_core.runtime.call import RunConfig, host_hardware, packaged, pin_model
from senselab_core.runtime.execution import compiler, nodes
from senselab_core.runtime.execution.compiler import GATHERED, GROUPED, MERGED, NODE, graph_node
from senselab_core.runtime.execution.executor import GraphScope, WorkerSpec
from senselab_core.runtime.execution.hashing import register_identity_digests
from senselab_core.runtime.execution.nodes import (
    ELEMENTS,
    GRAPH_INPUT,
    PORT,
    RECORD_FIELD,
    RECORDS,
    SCALAR,
    NodeInputs,
    NodeOutputs,
    port_input,
)
from senselab_core.runtime.execution.providers import WORKER
from senselab_core.runtime.execution.workers import service_of
from senselab_core.runtime.keys import Call, call_identity_of, declared_slices, request_components, slice_identities
from senselab_core.runtime.placement import _params
from senselab_core.runtime.planner import Plan
from senselab_core.runtime.profiles import ExecutionProfile, resolve_execution
from senselab_core.vendor.pydra.compose import python, workflow
from senselab_core.vendor.pydra.compose.select import select
from senselab_core.vendor.pydra.engine.lazy import LazyField, LazyOutField
from senselab_core.vendor.pydra.engine.resident import ProvidedBy
from senselab_core.vendor.pydra.engine.workflow import Workflow
from senselab_core.vendor.pydra.utils.resources import ComputeResources
from senselab_core.vendor.pydra.utils.typing import TypeParser, is_lazy

SCALARS = {"bool": bool, "str": str, "json": Any}


def port_type(declared: str) -> Any:  # noqa: ANN401 - a type
    """Return the Python type of a declared port type."""
    item = list_item(declared)
    return list[port_type(item)] if item is not None else {**kernel_types(), **SCALARS}[declared]  # type: ignore[misc]


def port_name(kind: Any) -> str:  # noqa: ANN401 - a type
    """Return the declared port type of a Python type."""
    if typing.get_origin(kind) is list:
        return f"list[{port_name(typing.get_args(kind)[0])}]"
    return next(n for n, t in {**kernel_types(), **SCALARS}.items() if t is kind)


class PortParser(TypeParser):  # type: ignore[misc]  # pydra is untyped
    """pydra's check of a connection, with a protocol satisfied by its members: 15 lines that belong in pydra.

    pydra asks `issubclass`, which refuses a protocol whose members are not all methods, even for itself.
    """

    @classmethod
    def is_subclass(cls, klass: Any, candidates: Any, any_ok: bool = False) -> bool:  # noqa: ANN401, FBT001, FBT002
        """Return pydra's answer, or for one protocol whether `klass` has its members."""
        if not getattr(candidates, "_is_protocol", False) or not inspect.isclass(klass):
            return typing.cast(bool, super().is_subclass(klass, candidates, any_ok))
        wanted = [b for b in candidates.__mro__ if getattr(b, "_is_protocol", False) and b is not typing.Protocol]
        members = {n for b in wanted for n in (*vars(b), *getattr(b, "__annotations__", {})) if not n.startswith("_")}
        fields = {n for b in klass.__mro__ for n in vars(b).get("__annotations__", {})}
        return klass is candidates or all(n in fields or hasattr(klass, n) for n in members)


# --- a tool as a pydra task class ------------------------------------------------------------------------------------


def _checked(declared: str, label: str) -> Callable[[object], object]:
    """Return a converter that lets a lazy value through pydra's check of the connection, and any value as it is."""
    wanted = port_type(declared)
    parser = PortParser(wanted, label=label) if wanted is not Any else None

    def check(value: object) -> object:
        if parser is not None and is_lazy(value) and value._type is not Any:  # type: ignore[attr-defined]
            parser(value)
        return value

    return check


def tool_class(spec: TaskSpec, given: NodeInputs | None = None, joined: frozenset[str] = frozenset()) -> Any:  # noqa: ANN401
    """Return the pydra task class of tool `spec`: `nodes.node_class` with no plan, its connections checked by type.

    A type is in no record, so the class gives the record of today's compiled node.
    """
    register_identity_digests()
    after: dict[str, Callable[[object], object]] = dict.fromkeys(spec.span_keyed, nodes.span_keyed)
    after |= dict.fromkeys(spec.source_keyed, nodes.source_keyed) | dict.fromkeys(joined, nodes.joined_lists)

    def converter(port: str) -> Callable[[object], object]:
        check, then = _checked(spec.inputs[port], f"{port!r} of {spec.name}"), after.get(port, lambda v: v)
        return lambda value: then(check(value))  # type: ignore[no-untyped-call]

    inputs: dict[str, Any] = {
        "worker": Annotated[Any, ProvidedBy(WORKER if given is None else given.provider, keyed=False)],
        "call": python.arg(type=Any, default=None),
        "carried": python.arg(type=Any, keyed=False, default=None),
        **{port_input(p): python.arg(type=Any, absent=spec.absent.get(p), converter=converter(p)) for p in spec.inputs},
    }
    if given is not None and given.environment is not None:
        inputs[nodes.ENVIRONMENT] = Any
    if given is not None and given.absent is not None:
        inputs[nodes.ABSENT_AT_PLAN] = Any

    def define(**batching: Any) -> Any:  # noqa: ANN401
        return python.define(
            nodes.run_node,
            version=nodes.NODE_VERSION,
            code_hash=nodes.CODE_HASH,
            inputs=dict(inputs),
            outputs=NodeOutputs.of(spec).declared(),
            name=nodes.NODE_NAME,
            **batching,
        )

    cls = define(batched=nodes.run_nodes, units=nodes.node_units)
    cls.senselab_unbatched = define()
    return cls


@dataclass(frozen=True)
class Settled:
    """What a tool's record holds beside its inputs: the call, and the worker's keyed part (backend, version, model)."""

    call: CallIdentity
    worker: WorkerSpec


def settled(tool: Composable, config: RunConfig, execution: ExecutionProfile) -> Settled:
    """Return the call `tool` makes, settled when it is configured: its model pinned, its backend chosen, no worker.

    Raises:
        MissingProfileSlice: the task reads a dataset's profile, which is known only when a run is planned.
    """
    spec, catalogue, registry = tool.spec, packaged().catalogue, packaged().registry
    params = spec.params.model_validate(dict(tool.params))
    model, entry = pin_model(spec.name, typing.cast(Any, tool.model), catalogue)
    node = task_node(
        "tool",
        task=spec.name,
        task_version=spec.version,
        params=params,
        backend_params=tool.backend_params,
        model=tool.model,
    )
    read = functools.partial(_params, node)
    here = host_hardware(execution.sizing.device_query_s)
    chosen = resolve_execution(spec, entry, execution, here, registry, catalogue, read)
    placement = replace(chosen, **request_components(chosen.backend))
    cut = declared_slices(spec, config.settings, None, params.model_dump())
    call = Call(spec, params, {}, model, slice_identities(cut), service_of(placement.backend, model))
    identity, backend = call_identity_of(call, placement), placement.backend
    worker = WorkerSpec(
        backend=backend.name, backend_version=backend.version, model=identity.model, env="?", device=placement.device
    )  # fmt: skip - the env and device are in no record
    return Settled(identity, worker)


def tool_task(tool: Composable, given: Settled, **values: object) -> Any:  # noqa: ANN401 - a pydra task
    """Return the pydra task of `tool` on `values` by port, settled as `given`."""
    return tool_class(tool.spec)(worker=given.worker, call=given.call, **{port_input(p): v for p, v in values.items()})


# --- a pipeline as a function pydra constructs -----------------------------------------------------------------------


@dataclass(frozen=True)
class Marked:
    """A value read in another way than whole: `each` of a list, `gather` of every element's, `group` of records'."""

    value: Any
    how: str
    key: str | None = None


def each(values: object) -> Marked:
    """Run the tool that reads this once for each item of the list `values`."""
    return Marked(values, "each")


def gather(values: object) -> Marked:
    """Read as one list what a step gave for each item (`each`)."""
    return Marked(values, "gather")


def group(values: object, by: str) -> Marked:
    """Read as one list what a step gave for each recording, one list for each value of the entity `by`."""
    return Marked(values, "group", by)


class Outputs:
    """The outputs of a step while a pipeline is written: `out.<port>`, a typed lazy value of pydra."""

    def __init__(self, name: str, ports: Mapping[str, Any]) -> None:
        """Hold the lazy value of each port of step `name`."""
        self._name, self._ports = name, dict(ports)

    def __getattr__(self, port: str) -> Any:  # noqa: ANN401 - a lazy field
        """Return the lazy value of `port`."""
        if port.startswith("_"):
            raise AttributeError(port)
        if port not in self._ports:
            near = closest(port, self._ports)
            raise AttributeError(f"{self._name} has no output {port!r}; it has {sorted(self._ports)}. Closest: {near}")
        return self._ports[port]


@dataclass(frozen=True)
class Pinned:
    """A step's tool on the model a run recorded for it, whatever the catalogue names now."""

    spec: TaskSpec
    params: Any
    backend_params: Mapping[str, Any]
    model: object


@dataclass
class _Build:
    """The pipeline under construction: its pydra steps, how each is made, and what a plan settled of them."""

    placed: Plan | None = None
    refs: Any = None
    prefix: str = ""
    gates: tuple[tuple[Any, ...], Any] = ((), None)
    made: dict[str, tuple[Callable[[], Any], str, str | None]] = field(default_factory=dict)
    tools: dict[str, Composable] = field(default_factory=dict)
    merged: dict[str, tuple[str, dict[str, Any]]] = field(default_factory=dict)
    over: dict[str, str] = field(default_factory=dict)
    pins: Mapping[str, str] = field(default_factory=dict)

    def workflow(self) -> Any:  # noqa: ANN401
        return Workflow.under_construction()

    def distinct(self, name: str) -> str:
        taken = [graph_node([n]) or "" for n in self.workflow().node_names]
        path, k = self.prefix + name, 2
        while any(t == path or t.startswith(path + PATH_SEPARATOR) for t in taken) or path in self.merged:
            path, k = f"{self.prefix}{name}_{k}", k + 1
        return path

    def given(self, path: str) -> NodeInputs | None:
        if self.placed is None:
            return None
        return nodes.node_inputs(self.placed, path, nodes.plan_config(self.placed).identity_policy)


_BUILD: contextvars.ContextVar[_Build | None] = contextvars.ContextVar("senselab_native_build", default=None)


def _state(lazy: Any) -> str | None:  # noqa: ANN401
    """Return the pydra step `lazy` is read from when it runs for more than one element, else None."""
    node = lazy._node if isinstance(lazy, LazyOutField) else None
    return node.name if node is not None and node.state and node.state.depth() else None


def _copy(build: _Build, lazy: Any, key: str | None) -> Any:  # noqa: ANN401
    """Return `lazy` read from a copy of its step combined over its items, or over the records of each group `key`."""
    source, wf = lazy._node, build.workflow()
    make, own, _ = build.made[source.name]
    row = f"{RECORDS}.{RECORD_FIELD}"
    path = source.name.removeprefix(NODE)
    name = f"{GATHERED}{path}" if key is None else f"{GROUPED}0{compiler.HOISTED}{path}"
    if name not in wf.node_names:
        if key is None:
            task = make().combine(own)
        else:
            groups = [(0,)] if build.placed is None else build.placed.groups[key]
            by = {row: compiler._positions(groups)}
            task = make().combine(list(dict.fromkeys((own, row))), by=by)
        wf.add(task, name=name, resources=source._resources)
    found = getattr(wf[name].lzout, lazy._field)
    found._type = wf[name].state.nest_output_type(TypeParser.strip_splits(lazy._type)[0])
    return found


def add(tool: Composable, *, id: str | None = None, **inputs: Any) -> Outputs:  # noqa: A002, ANN401, C901, PLR0915
    """Add `tool` to the pipeline under construction and return its outputs; pydra checks each connection's type."""
    build = _BUILD.get()
    assert build is not None
    spec, wf = tool.spec, build.workflow()
    if wrong := sorted(set(inputs) ^ set(spec.inputs)):
        raise PipelineError(f"{spec.name} takes inputs {sorted(spec.inputs)}, got {sorted(inputs)}", (), wrong)
    path = build.distinct(id or spec.name.rsplit(".", 1)[-1])
    if path in build.pins:
        tool = Pinned(spec, tool.params, tool.backend_params, build.pins[path])
    name = compiler.node_name(path)
    values: dict[str, Any] = {}
    items: dict[str, Any] = {}
    gating = [_state(g) for g in (*build.gates[0], build.gates[1]) if g is not None]
    paired: list[str | None] = [*gating]
    wired: dict[str, Any] = {}
    for port, value in inputs.items():
        how = value.how if isinstance(value, Marked) else "plain"
        lazy = value.value if isinstance(value, Marked) else value
        if how == "each" and not isinstance(lazy, _Recordings):
            listed = getattr(lazy._node.lzout, f"{ELEMENTS}{lazy._field.removeprefix(PORT)}")
            listed._type = lazy._type
            items[port_input(port)], wired[port] = listed, lazy
            continue
        if isinstance(lazy, _Recordings):
            if how != "each":
                raise PipelineError(f"{lazy.port!r} is a list of recordings; read each({lazy.port})")
            lazy = lazy.lazy
        if how in ("gather", "group"):
            if value.key is not None:
                build.over[path] = value.key
            lazy = _copy(build, lazy, value.key)
        values[port_input(port)] = lazy
        paired += [_state(v) for v in (lazy if isinstance(lazy, list) else [lazy])]
    given = build.given(path)
    cls = tool_class(spec, given)
    cls.senselab_node = cls.senselab_unbatched.senselab_node = path
    constant = {"worker": None} if given is None else given.given()
    read = sorted({p for p in paired if p is not None})
    upstream = tuple(f"_{n}" for n in read)

    # pydra pairs plain upstreams of one axis itself, and an explicit pair of them stops a later gather
    named = any(gating) or any(n not in build.made for n in read if n != RECORDS)

    def make() -> Any:  # noqa: ANN401 - a pydra task
        task = cls(**constant, **values)
        if items:
            return task.split((*upstream, *items) if upstream else next(iter(items)), **items)
        return task.split(upstream) if len(upstream) > 1 and named else task

    try:
        task = make()
    except TypeError as error:
        raise PipelineError(_said(spec, inputs, error)) from None
    unless, when = build.gates
    gated = ({"unless": list(unless)} if unless else {}) | ({} if when is None else {"when": when})
    record = None if build.placed is None else build.placed.placement.nodes[path]
    resources = None if record is None else ComputeResources(tags=(record.resource_class,))
    wf.add(task, name=name, resources=resources, **gated)
    axes = [build.made[n][2] for n in read if n in build.made and build.made[n][2] is not None]
    axis = f"{name}.{next(iter(items))}" if items else next(iter(axes), None)
    build.made[name] = (make, next(iter(items), axis or f"{RECORDS}.{RECORD_FIELD}"), axis)
    build.tools[path] = tool
    lzout, state = wf[name].lzout, wf[name].state
    ports = {}
    for port, declared in spec.outputs.items():
        kind = port_type(declared)
        if port in spec.like:
            source = spec.like[port]
            held = TypeParser.strip_splits(cast(Any, wired.get(source, values.get(port_input(source))))._type)[0]
            held = typing.get_args(held)[0] if typing.get_origin(held) is list else held
            kind = list[held] if list_item(declared) else held  # type: ignore[valid-type]
        ports[port] = getattr(lzout, f"{PORT}{port}")
        ports[port]._type = state.nest_output_type(kind) if state else kind
    return Outputs(path, ports)


def _said(spec: TaskSpec, inputs: Mapping[str, Any], error: TypeError) -> str:
    """Return what is wrong with a connection pydra refused, and `each` when a list is given for one item."""
    for port, value in inputs.items():
        lazy = value.value if isinstance(value, Marked) else value
        if not is_lazy(lazy):
            continue
        held = TypeParser.strip_splits(lazy._type)[0]
        try:
            _checked(spec.inputs[port], port)(lazy)
        except TypeError:
            found = port_name(held)
            hint = f"; use each(...) to run it once for each item of the {found}" if found.startswith("list[") else ""
            return f"input {port!r} of {spec.name} takes {spec.inputs[port]}, not {found}{hint}"
    return str(error)


def route(gate: Any, then: Callable[..., Any], otherwise: Callable[..., Any] | None = None, **inputs: Any) -> Outputs:  # noqa: ANN401
    """Run `then` on `inputs` where the `bool` output `gate` is true, else `otherwise`; return what ran gave."""
    build = _BUILD.get()
    assert build is not None
    path = build.distinct("route")
    scalar = getattr(gate._node.lzout, f"{SCALAR}{gate._field.removeprefix(PORT)}")
    cases = [
        (CASE_THEN, then, ((), scalar)),
        *([] if otherwise is None else [(OTHERWISE, otherwise, ((scalar,), None))]),
    ]
    given: list[tuple[str, dict[str, Any]]] = []
    outer = build.prefix, build.gates
    for case, body, gates in cases:
        build.prefix, build.gates = f"{path}{PATH_SEPARATOR}{case}{PATH_SEPARATOR}", gates
        try:
            given.append((case, _named(body(**inputs))))
        finally:
            build.prefix, build.gates = outer
    build.merged[path] = ("", {})
    ports = {}
    for port in sorted(given[0][1]):
        read = [held[port] for _, held in given]
        slots = {"when_0": scalar, "value_0": read[0]} | ({"when_1": True, "value_1": read[1]} if len(read) > 1 else {})
        states = tuple(f"_{n}" for n in sorted({s for s in map(_state, slots.values()) if s is not None}))
        task = select(len(read))(**slots)
        name = compiler.merged_name(path, port)
        out = build.workflow().add(task.split(states) if len(states) > 1 else task, name=name).out
        out._type = read[0]._type
        ports[port] = out
        build.merged[name] = (f"{path}.{port}", {str(k): v for k, v in enumerate(read)})
    return Outputs(path, ports)


def _named(given: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return the outputs a pipeline's function returned by name: one lazy value has the name of its port."""
    if isinstance(given, LazyField):
        return {given._field.removeprefix(PORT): given}
    if isinstance(given, Outputs):
        return dict(given._ports)
    return dict(given)


@dataclass(frozen=True)
class _Recordings:
    """A pipeline's `list[T]` input: the recordings of a dataset, read by `each`."""

    port: str
    lazy: Any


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
        build = _BUILD.get()
        if build is None:
            raise PipelineError(f"{self.name} is called on data by `senselab`, not here")
        outer, path = build.prefix, build.distinct(self.name)
        build.prefix = f"{path}__"
        try:
            return Outputs(path, _named(self.function(**inputs, **self.settings)))
        finally:
            build.prefix = outer

    def construct(self, placed: Plan | None = None, refs: Any = None) -> "Constructed":  # noqa: ANN401
        """Have pydra construct the workflow: over the records of `placed`, its calls settled, or with neither."""
        build = _Build(placed, refs, pins=self.pins)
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
                given[port] = lazy if item is None else _Recordings(port, lazy)
            token = _BUILD.set(build)
            try:
                found.update(_named(self.function(**given, **self.settings)))
            finally:
                _BUILD.reset(token)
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


# --- what the runner reads, read off the constructed workflow --------------------------------------------------------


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
                port, _, position = field_.removeprefix(nodes.PORT_INPUT).partition("[")
                nested = [v for v in node.entries if v == field_]
                target = f"{path}.{node.entries[field_][0].removeprefix(nodes.PORT_INPUT) if nested else port}"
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


@contextlib.contextmanager
def driven_by(pipeline: Pipeline) -> Iterator[list[Constructed]]:
    """While open, a run drives the workflow `pipeline` constructs, not one compiled from the plan's graph."""
    from senselab_core.runtime.execution import runner  # noqa: PLC0415 - imports the compiler

    before, driven = getattr(runner, "compile_plan"), []  # noqa: B009

    def native_plan(placed: Plan, refs: Any) -> Any:  # noqa: ANN401
        driven.append(pipeline.construct(placed, refs))
        return driven[-1].task

    setattr(runner, "compile_plan", native_plan)  # noqa: B010 - TRIAL: the runner calls its module's name
    try:
        yield driven
    finally:
        setattr(runner, "compile_plan", before)  # noqa: B010
