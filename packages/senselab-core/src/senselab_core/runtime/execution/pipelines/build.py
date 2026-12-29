"""Writing a pipeline: each tool's call and each route becomes a node of the pydra workflow under construction."""

import contextvars
import typing
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from senselab_core.kernel.declare import TaskSpec, list_item
from senselab_core.kernel.graph import OTHERWISE, PATH_SEPARATOR, EdgeKind
from senselab_core.kernel.pipeline import CASE_THEN, Composable, PipelineError
from senselab_core.runtime.execution import nodes
from senselab_core.runtime.execution.compiler import GATHERED, GROUPED, HOISTED, merged_name, node_name
from senselab_core.runtime.execution.nodes import ELEMENTS, PORT, RECORD_FIELD, RECORDS, SCALAR, port_input
from senselab_core.runtime.execution.pipelines.values import (
    Marked,
    Outputs,
    PortParser,
    StepValue,
    Unknown,
    port_name,
    port_type,
)
from senselab_core.vendor.pydra.compose import python
from senselab_core.vendor.pydra.compose.select import select
from senselab_core.vendor.pydra.engine.lazy import LazyInField
from senselab_core.vendor.pydra.engine.workflow import Workflow
from senselab_core.vendor.pydra.utils.typing import TypeParser

INSIDE = "__"
"""Joins the name of a pipeline to the names of its steps."""


@dataclass(frozen=True)
class Step:
    """A tool's call: the tool, the entity it joins the recordings of, if any, and what makes its pydra task."""

    tool: Composable
    over: str | None
    make: Callable[[], Any]


class Route(NamedTuple):
    """A route: the lazy `bool` that decides it, and the lazy outputs of each case."""

    gate: Any
    cases: dict[str, dict[str, Any]]


class Constant(NamedTuple):
    """A plain value given to port `port` of step `step`."""

    step: str
    port: str
    value: object


class Source(NamedTuple):
    """What a pydra node stands for in the graph: a node, how its outputs are read, and the one output it holds."""

    node: str
    kind: EdgeKind = "plain"
    port: str | None = None


@dataclass
class Build:
    """The pipeline being written: what its pydra workflow does not hold of its steps, routes and plain values.

    `sources`, `splits` and `lists` are by pydra node: what it stands for, the field of the `each` whose items it runs
    for, and the node and field of that list. `beside` are the nodes after a gather read beside another step, and
    `joined` those after a route or a join, which pydra does not pair with every other (`_check_joins`).
    """

    prefix: str = ""
    gate: Mapping[str, Any] = field(default_factory=dict)
    names: set[str] = field(default_factory=set)
    steps: dict[str, Step] = field(default_factory=dict)
    routes: dict[str, Route] = field(default_factory=dict)
    constants: dict[str, Constant] = field(default_factory=dict)
    sources: dict[str, Source] = field(default_factory=dict)
    splits: dict[str, str | None] = field(default_factory=dict)
    lists: dict[str, tuple[str, str]] = field(default_factory=dict)
    beside: set[str] = field(default_factory=set)
    joined: set[str] = field(default_factory=set)

    def named(self, name: str) -> str:
        """Return `name` where the pipeline is being written, numbered when it is taken."""
        path, k = self.prefix + name, 2
        while path in self.names:
            path, k = f"{self.prefix}{name}_{k}", k + 1
        self.names.add(path)
        return path

    def step(self, value: object, use: str) -> tuple[Any, Step]:
        """Return the lazy value and the step of `value`, an output of a step that `use` reads.

        Raises:
            PipelineError: it is something else.
        """
        source = self.sources.get(value.lazy._node.name) if isinstance(value, StepValue) else None
        if source is None or source.node not in self.steps:
            said = repr(value) if isinstance(value, Unknown) else f"a plain {type(value).__name__}"
            raise PipelineError(f"{use} takes what a step gave, not {said}")
        return typing.cast(StepValue, value).lazy, self.steps[source.node]

    def split_of(self, read: list[str]) -> str | None:
        """Return the field of the `each` that one of the pydra nodes `read` runs for the items of, if any does."""
        return next((s for n in read if (s := self.splits.get(n)) is not None), None)


BUILD: contextvars.ContextVar[Build | None] = contextvars.ContextVar("senselab_pipeline_build", default=None)
"""The pipeline being written, or None when none is."""


def item_type(lazy: Any) -> Any:  # noqa: ANN401 - a pydra lazy value, and a type
    """Return the type of what `lazy` gives to one job."""
    return TypeParser.strip_splits(lazy._type)[0]


def _typed(lazy: Any, state: Any, kind: Any) -> Any:  # noqa: ANN401 - a pydra lazy value, state and type
    """Return `lazy`, whose type for one job of `state` is `kind`."""
    lazy._type = state.nest_output_type(kind) if state else kind
    return lazy


def _split_nodes(lazies: list[Any]) -> list[str]:
    """Return the pydra nodes `lazies` are read from that run for more than one job, in order."""
    return sorted({v._node.name for v in lazies if v._node.state and v._node.state.depth()})


def _items(build: Build, value: object) -> Any:  # noqa: ANN401 - a pydra lazy value
    """Return the lazy list whose items `each` of `value` runs a step for."""
    if isinstance(value, StepValue) and value.lazy._node.name == RECORDS:
        raise PipelineError(
            f"each(...) of {value!r} is not run yet: only a list that a step gave is; "
            "give the list whole to a tool, or make each item a recording of its own"
        )
    lazy, _ = build.step(value, "each(...)")
    if build.splits[lazy._node.name] is not None:
        raise PipelineError(
            f"each(...) of {value!r}, a list for each item of another, is not run yet; gather what the first items give"
        )
    kind = item_type(lazy)
    if typing.get_origin(kind) is not list:
        raise PipelineError(f"each(...) takes a list, and {value!r} is a {port_name(kind)}")
    listed = getattr(lazy._node.lzout, f"{ELEMENTS}{nodes.output_port(lazy._field)}")
    listed._type = lazy._type
    return listed


def _gathered(build: Build, value: object, key: str | None) -> Any:  # noqa: ANN401 - a pydra lazy value
    """Return the lazy list of what a step gave, from a copy of it combined over its items or an entity's records."""
    lazy, step = build.step(value, "gather(...)")
    own, workflow = lazy._node.name, Workflow.under_construction()
    path, split = build.sources[own].node, build.splits[own]
    if split is None and key is None:
        raise PipelineError(
            f"gather(...) joins what a step gave for each item, and {value!r} is one value of a recording; "
            'to join recordings, name the entity they share: gather(..., by="participant")'
        )
    name = f"{GATHERED}{path}" if key is None else f"{GROUPED}{key}{HOISTED}{path}"
    if name not in workflow.node_names:
        row = f"{RECORDS}.{RECORD_FIELD}"
        fields = [] if split is None else [split.removeprefix(f"{own}.")]
        grouped = {} if key is None else {"by": {row: [0]}}
        workflow.add(step.make().combine([*fields, *grouped.get("by", ())], **grouped), name=name)
        build.sources[name] = Source(path, "plain" if split is None else "gather")
        if own in build.lists:
            build.lists[name] = build.lists[own]
    copy = workflow[name]
    return _typed(getattr(copy.lzout, lazy._field), copy.state, item_type(lazy))


def _check(spec: TaskSpec, port: str, wanted: str, found: Any) -> None:  # noqa: ANN401 - a type
    """Refuse to connect a value of type `found` to `port`, which takes the port type `wanted`, by pydra's check."""
    if port_type(wanted) is Any or found is Any:
        return
    try:
        PortParser(port_type(wanted))(LazyInField(workflow=None, field=port, type=found))
    except TypeError:
        given = port_name(found)
        hint = f"; use each(...) to run it once for each item of the {given}" if list_item(given) else ""
        raise PipelineError(f"input {port!r} of {spec.name} takes {wanted}, not {given}{hint}") from None


@dataclass
class _Wiring:
    """What a step reads: lazy values by pydra input, the list it is run for each item of, and its entity, if any."""

    values: dict[str, Any] = field(default_factory=dict)
    items: dict[str, Any] = field(default_factory=dict)
    over: str | None = None

    def read(self) -> list[Any]:
        """Return each lazy value the step reads whole, those of a list one by one."""
        return [v for held in self.values.values() for v in (held if isinstance(held, list) else [held])]


def _check_routed(build: Build, value: object) -> None:
    """Refuse what the runner does not do yet around a route.

    Raises:
        PipelineError: `value` is `each`, `gather`, or a list inside a case, or a list with what a route gave.
    """
    listed = [v for v in value if isinstance(v, StepValue)] if isinstance(value, list) else []
    if build.gate and (listed or isinstance(value, Marked)):
        raise PipelineError(
            "each, gather, and a list of steps' outputs are not run yet inside a route's case; use route after them"
        )
    for member in listed:
        if (source := build.sources.get(member.lazy._node.name)) is not None and source.port is not None:
            raise PipelineError(f"{member!r}: a route's output in a list is not run yet; list what a step makes of it")


def _wired(build: Build, spec: TaskSpec, path: str, inputs: Mapping[str, object]) -> _Wiring:
    """Return how step `path` reads `inputs`, each checked by type; a plain value is noted as a constant."""
    keys = {v.key for v in inputs.values() if isinstance(v, Marked) and v.how == "gather"}
    if len(keys) > 1:
        raise PipelineError(f"{spec.name} is given lists joined in different ways, by {sorted(map(str, keys))}")
    found = _Wiring()
    for port, value in inputs.items():
        _check_routed(build, value)
        wanted, name = spec.inputs[port], port_input(port)
        if isinstance(value, Marked) and value.how == "each":
            lazy = found.items[name] = _items(build, value.value)
            _check(spec, port, wanted, typing.get_args(item_type(lazy))[0])
        elif isinstance(value, Marked):
            lazy = found.values[name] = _gathered(build, value.value, value.key)
            found.over = value.key or found.over
            _check(spec, port, wanted, item_type(lazy))
        elif isinstance(value, StepValue):
            found.values[name] = value.lazy
            _check(spec, port, wanted, item_type(value.lazy))
        elif isinstance(value, list) and any(isinstance(v, StepValue | Marked) for v in value):
            if not all(isinstance(v, StepValue) for v in value):
                raise PipelineError(f"the list given to input {port!r} of {spec.name} mixes steps' outputs and others")
            found.values[name] = [v.lazy for v in value]
            for member in value:
                _check(spec, port, list_item(wanted) or wanted, item_type(member.lazy))
        else:
            build.constants[f"{path.replace(PATH_SEPARATOR, INSIDE)}{INSIDE}{port}"] = Constant(path, port, value)
    return found


def _check_joins(build: Build, spec: TaskSpec, own: str, wiring: _Wiring) -> None:
    """Refuse a step whose upstream nodes pydra pairs only once it runs, and note what step `own` comes after.

    Raises:
        PipelineError: it reads items of two lists, or a list, items or a gather beside a step after a join.
    """
    upstream = _split_nodes(wiring.read())
    own_list = next(((v._node.name, v._field) for v in wiring.items.values()), None)
    held = [build.lists[n] for n in upstream if n in build.lists and build.splits.get(n) is not None]
    if own_list is not None and any(other != own_list for other in held):
        raise PipelineError(f"{spec.name} reads the items of two lists, which is not run yet; make one list of them")
    listed = any(isinstance(v, list) for v in wiring.values.values()) and len(upstream) > 1
    gathered = [n for n in upstream if len(upstream) > 1 and n != RECORDS and build.sources[n].kind == "gather"]
    after = build.joined.intersection(upstream)
    if after and (listed or own_list is not None or any(build.lists[n][0] in build.joined for n in gathered)):
        raise PipelineError(
            f"{spec.name} reads what {sorted(build.sources[n].node for n in after)} gave in a list, or beside each(...)"
            " or gather(...), and that comes after a route, a list, or a gather; this is not run yet"
        )
    if own_list is not None or held:
        build.lists[own] = own_list or held[0]
    if gathered or build.beside.intersection(upstream):
        build.beside.add(own)
    if after or listed or (len(upstream) > 1 and build.beside.intersection(upstream)):
        build.joined.add(own)


def _maker(build: Build, spec: TaskSpec, wiring: _Wiring) -> Callable[[], Any]:
    """Return what makes the pydra task of a step: its reads connected, and split as its sources are.

    The task stands for the step while the pipeline is written and is never run.
    """
    cls = python.define(
        nodes.run_node,
        version=nodes.NODE_VERSION,
        code_hash=nodes.CODE_HASH,
        inputs={name: Any for name in (*wiring.values, *wiring.items)},
        outputs=nodes.NodeOutputs.of(spec).declared(),
        name=nodes.NODE_NAME,
    )
    gates = _gates(build)
    upstream = _split_nodes([*wiring.read(), *gates])
    if len(upstream) > 1 and not wiring.items and not gates and build.split_of(upstream) is not None:
        raise PipelineError(
            f"{spec.name} reads several steps' outputs for each item, which is not run yet; "
            "read one of them with each(...), or gather them first"
        )
    names = tuple(f"_{n}" for n in upstream)
    # pydra pairs steps of one split itself, and an explicit pair of them stops a later gather
    paired = bool(_split_nodes(gates)) or any(
        n != RECORDS and (build.sources[n].kind != "plain" or build.sources[n].node not in build.steps)
        for n in upstream
    )

    def make() -> Any:  # noqa: ANN401 - a pydra task
        task = cls(**wiring.values)
        if wiring.items:
            return task.split((*names, *wiring.items) if names else next(iter(wiring.items)), **wiring.items)
        return task.split(names) if len(names) > 1 and paired else task

    return make


def _gates(build: Build) -> list[Any]:
    return [v for held in build.gate.values() for v in (held if isinstance(held, list) else [held])]


def _outputs(spec: TaskSpec, wiring: _Wiring, node: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return the lazy outputs of pydra node `node`, each typed as declared or `like` the input it follows."""
    found = {}
    for port, declared in spec.outputs.items():
        kind, source = port_type(declared), port_input(spec.like.get(port, ""))
        followed = wiring.items.get(source, wiring.values.get(source))
        if followed is not None and not isinstance(followed, list):
            held = item_type(followed)
            held = typing.get_args(held)[0] if typing.get_origin(held) is list else held
            kind = list[held] if list_item(declared) else held  # type: ignore[valid-type]
        found[port] = _typed(getattr(node.lzout, f"{PORT}{port}"), node.state, kind)
    return found


def writing(what: str) -> Build:
    """Return the pipeline being written.

    Raises:
        PipelineError: none is; the message names `what` was used.
    """
    build = BUILD.get()
    if build is None:
        raise PipelineError(f"{what} is used inside a pipeline; write a function with @sl.pipeline")
    return build


def add(tool: Composable, inputs: Mapping[str, object], name: str | None = None) -> Outputs:
    """Add a call of `tool` on `inputs` to the pipeline being written, and return its outputs.

    The step is named `name`, or by the tool's last name, numbered when that is taken.

    Raises:
        PipelineError: `tool` has other inputs, or does not take one of the values.
    """
    build, spec = writing("a step"), tool.spec
    if wrong := sorted(set(inputs) ^ set(spec.inputs)):
        raise PipelineError(f"{spec.name} takes inputs {sorted(spec.inputs)}, got {sorted(inputs)}", (), wrong)
    path = build.named(name or spec.name.rsplit(".", 1)[-1])
    wiring = _wired(build, spec, path, inputs)
    own, workflow = node_name(path), Workflow.under_construction()
    _check_joins(build, spec, own, wiring)
    make = _maker(build, spec, wiring)
    workflow.add(make(), name=own, **build.gate)
    build.steps[path], build.sources[own] = Step(tool, wiring.over, make), Source(path)
    item = next((f"{own}.{f}" for f in wiring.items), None)
    build.splits[own] = item or build.split_of(_split_nodes([*wiring.read(), *_gates(build)]))
    lazies = _outputs(spec, wiring, workflow[own])
    return Outputs(path, {port: StepValue(lazy, f"{path}.{port}") for port, lazy in lazies.items()})


def route(
    gate: object,
    then: Callable[..., Any],
    otherwise: Callable[..., Any] | None = None,
    **inputs: object,
) -> Outputs:
    """DRAFT: run `then` on `inputs` where the output `gate` of a step is true, else `otherwise`; return what ran gave.

    `then` and `otherwise` are tools, pipelines, or functions that return `{name: output}`, with the same output
    names. With no `otherwise`, the outputs are absent where `gate` is false. Where `gate` is absent, they are too.

    Raises:
        PipelineError: `gate` is not a `bool` of a step, the cases give other outputs, or a route is inside this one.
    """
    build = writing("route(...)")
    lazy, _ = build.step(gate, "route(...)")
    if item_type(lazy) is not bool:
        raise PipelineError(f"route(...) is decided by a bool, and {gate!r} is a {port_name(item_type(lazy))}")
    if build.gate:
        raise PipelineError("a route inside a route is not run yet; give each its own step after the other")
    path, outer = build.named("route"), build.prefix
    scalar = getattr(lazy._node.lzout, f"{SCALAR}{nodes.output_port(lazy._field)}")
    bodies = {CASE_THEN: then} | ({} if otherwise is None else {OTHERWISE: otherwise})
    cases = {}
    for case, body in bodies.items():
        build.prefix = f"{path}{PATH_SEPARATOR}{case}{PATH_SEPARATOR}"
        build.gate = {"when": scalar} if case == CASE_THEN else {"unless": [scalar]}
        try:
            cases[case] = _case_outputs(build, case, body(**inputs))
        finally:
            build.prefix, build.gate = outer, {}
    names = [sorted(given) for given in cases.values()]
    if names[0] != names[-1]:
        raise PipelineError(f"the cases of a route give the same outputs; one gives {names[0]}, the other {names[-1]}")
    build.routes[path] = Route(scalar, cases)
    values = {n: _merged(build, path, n, scalar, [given[n] for given in cases.values()]) for n in names[0]}
    return Outputs(path, values)


def _case_outputs(build: Build, case: str, given: object) -> dict[str, Any]:
    """Return the lazy outputs that a case of a route gave: a mapping, the outputs of a step, or one output."""
    if isinstance(given, StepValue):
        given = {given.name.rpartition(".")[2]: given}
    held = given._values if isinstance(given, Outputs) else given
    if not isinstance(held, dict) or not held:
        raise PipelineError(f"{case!r} of a route returns {{name: output}}, got {type(given).__name__}")
    lazies = {name: build.step(value, f"output {name!r} of a route")[0] for name, value in held.items()}
    outside = [n for n, v in lazies.items() if not build.sources[v._node.name].node.startswith(build.prefix)]
    if outside:
        raise PipelineError(f"outputs {outside} of {case!r} of a route are not made in it; run a step there")
    return lazies


def _merged(build: Build, path: str, port: str, gate: Any, cases: list[Any]) -> StepValue:  # noqa: ANN401
    """Add pydra's choice between output `port` of the `cases` of route `path`, and return it."""
    slots = {"when_0": gate, "value_0": cases[0]} | ({"when_1": True, "value_1": cases[1]} if len(cases) > 1 else {})
    split = _split_nodes([gate, *cases])
    names, name, workflow = tuple(f"_{n}" for n in split), merged_name(path, port), Workflow.under_construction()
    task = select(len(cases))(**slots)
    out = workflow.add(task.split(names) if len(names) > 1 else task, name=name).out
    build.sources[name], build.splits[name] = Source(path, "plain", port), build.split_of(split)
    build.joined.add(name)
    return StepValue(_typed(out, workflow[name].state, item_type(cases[0])), f"{path}.{port}")
