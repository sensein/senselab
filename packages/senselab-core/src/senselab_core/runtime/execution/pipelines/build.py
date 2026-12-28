"""Building a function pipeline: the state pydra constructs in, `add` and `route`."""

import contextvars
import dataclasses
import typing
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, cast

from senselab_core.kernel.declare import TaskSpec, list_item
from senselab_core.kernel.graph import OTHERWISE, PATH_SEPARATOR
from senselab_core.kernel.pipeline import CASE_THEN, Composable, PipelineError
from senselab_core.runtime.execution import compiler, nodes
from senselab_core.runtime.execution.compiler import GATHERED, GROUPED, NODE, graph_node
from senselab_core.runtime.execution.nodes import (
    ELEMENTS,
    PORT,
    RECORD_FIELD,
    RECORDS,
    SCALAR,
    NodeInputs,
    port_input,
)
from senselab_core.runtime.execution.pipelines.tools import tool_class
from senselab_core.runtime.execution.pipelines.types import (
    Marked,
    Outputs,
    Recordings,
    StepValue,
    port_name,
    port_type,
    unwrap,
)
from senselab_core.runtime.planner import Plan
from senselab_core.vendor.pydra.compose.select import select
from senselab_core.vendor.pydra.engine.lazy import LazyField, LazyOutField
from senselab_core.vendor.pydra.engine.workflow import Workflow
from senselab_core.vendor.pydra.utils.resources import ComputeResources
from senselab_core.vendor.pydra.utils.typing import TypeParser, is_lazy

BUILD: contextvars.ContextVar["_Build | None"] = contextvars.ContextVar("senselab_pipeline_build", default=None)
"""The pipeline under construction, or None when no pipeline is being written."""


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
    made: dict[str, tuple[Callable[[], Any], str]] = field(default_factory=dict)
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


def _state(lazy: Any) -> str | None:  # noqa: ANN401
    """Return the pydra step `lazy` is read from when it runs for more than one element, else None."""
    node = lazy._node if isinstance(lazy, LazyOutField) else None
    return node.name if node is not None and node.state and node.state.depth() else None


def _copy(build: _Build, lazy: Any, key: str | None) -> Any:  # noqa: ANN401
    """Return `lazy` read from a copy of its step combined over its items, or over the records of each group `key`."""
    source, wf = lazy._node, build.workflow()
    make, own = build.made[source.name]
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
    build = BUILD.get()
    assert build is not None
    inputs = {port: unwrap(value) for port, value in inputs.items()}
    spec, wf = tool.spec, build.workflow()
    if wrong := sorted(set(inputs) ^ set(spec.inputs)):
        raise PipelineError(f"{spec.name} takes inputs {sorted(spec.inputs)}, got {sorted(inputs)}", (), wrong)
    path = build.distinct(id or spec.name.rsplit(".", 1)[-1])
    if path in build.pins:
        tool = Pinned(spec, tool.params, tool.backend_params, build.pins[path])
    name = compiler.node_name(path)
    values: dict[str, Any] = {}
    items: dict[str, Any] = {}
    paired: list[str | None] = [_state(g) for g in (*build.gates[0], build.gates[1]) if g is not None]
    wired: dict[str, Any] = {}
    for port, value in inputs.items():
        how = value.how if isinstance(value, Marked) else "plain"
        lazy = value.value if isinstance(value, Marked) else value
        if how == "each" and not isinstance(lazy, Recordings):
            listed = getattr(lazy._node.lzout, f"{ELEMENTS}{lazy._field.removeprefix(PORT)}")
            listed._type = lazy._type
            items[port_input(port)], wired[port] = listed, lazy
            continue
        if isinstance(lazy, Recordings):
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
    upstream = tuple(f"_{n}" for n in sorted({p for p in paired if p is not None}))

    def make() -> Any:  # noqa: ANN401 - a pydra task
        task = cls(**constant, **values)
        if items:
            return task.split((*upstream, *items) if upstream else next(iter(items)), **items)
        return task.split(upstream) if len(upstream) > 1 else task

    try:
        task = make()
    except TypeError as error:
        raise PipelineError(_said(spec, inputs, error)) from None
    unless, when = build.gates
    gated = ({"unless": list(unless)} if unless else {}) | ({} if when is None else {"when": when})
    record = None if build.placed is None else build.placed.placement.nodes[path]
    resources = None if record is None else ComputeResources(tags=(record.resource_class,))
    wf.add(task, name=name, resources=resources, **gated)
    build.made[name] = (make, next(iter(items), f"{RECORDS}.{RECORD_FIELD}"))
    build.tools[path] = tool
    lzout, state = wf[name].lzout, wf[name].state
    ports = {}
    for port, declared in spec.outputs.items():
        kind = port_type(declared)
        if port in spec.like:
            source = spec.like[port]
            held_value = wired.get(source, values.get(port_input(source)))
            if is_lazy(held_value):
                held = TypeParser.strip_splits(cast(Any, held_value)._type)[0]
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
            from senselab_core.runtime.execution.pipelines.tools import _checked  # noqa: PLC0415

            _checked(spec.inputs[port], port)(lazy)
        except TypeError:
            found = port_name(held)
            hint = f"; use each(...) to run it once for each item of the {found}" if found.startswith("list[") else ""
            return f"input {port!r} of {spec.name} takes {spec.inputs[port]}, not {found}{hint}"
    return str(error)


def route(gate: Any, then: Callable[..., Any], otherwise: Callable[..., Any] | None = None, **inputs: Any) -> Outputs:  # noqa: ANN401
    """Run `then` on `inputs` where the `bool` output `gate` is true, else `otherwise`; return what ran gave."""
    build = BUILD.get()
    assert build is not None
    path = build.distinct("route")
    gate = unwrap(gate)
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
            given.append((case, _named(body(**{k: unwrap(v) for k, v in inputs.items()}))))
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
    if isinstance(given, StepValue):
        return {given._port: given.lazy}
    if isinstance(given, dict):
        return {name: unwrap(value) for name, value in given.items()}
    raise PipelineError(f"a pipeline returns a mapping of outputs, got {type(given).__name__}")


def author_outputs(given: Any, name: str) -> dict[str, Any]:  # noqa: ANN401
    """Return `given`, the value a pipeline function returned, as its outputs by name.

    A pipeline always returns a mapping; an output name that `Result` already uses is refused.
    """
    from senselab_core.runtime.call import Result  # noqa: PLC0415 - the names Result already uses

    if not isinstance(given, dict):
        raise PipelineError(
            f"{name} must return a mapping of outputs, such as {{'voice': voice.spans}}, got {type(given).__name__}"
        )
    taken = {f.name for f in dataclasses.fields(Result)} | {"checksum", "lineage"}
    for output in sorted(given):
        if output in taken:
            raise PipelineError(f"{name} has an output {output!r}, which `Result` already uses; name it otherwise")
    return _named(given)
