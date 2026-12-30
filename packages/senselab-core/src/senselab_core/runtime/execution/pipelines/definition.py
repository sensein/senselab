"""A pipeline: a function that pydra constructs a workflow from, and the graph that is planned and run."""

import functools
import inspect
import re
import typing
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, fields, replace
from types import SimpleNamespace
from typing import Any, NamedTuple, Self, cast

from pydantic import ValidationError

from senselab_core.kernel.built import BuiltWith
from senselab_core.kernel.declare import PORT_NAME
from senselab_core.kernel.graph import (
    INPUT,
    OTHERWISE,
    PATH_SEPARATOR,
    Edge,
    EdgeKind,
    Graph,
    RouteCase,
    RouteNode,
    TaskNode,
    split,
    task_node,
)
from senselab_core.kernel.pipeline import CASE_THEN, Composable, PipelineError
from senselab_core.kernel.port_types import without_none
from senselab_core.runtime.call import Result
from senselab_core.runtime.execution import nodes
from senselab_core.runtime.execution.compiler import node_name
from senselab_core.runtime.execution.executor import GraphScope
from senselab_core.runtime.execution.nodes import ELEMENTS, GRAPH_INPUT, PORT_INPUT, RECORD_FIELD, RECORDS
from senselab_core.runtime.execution.pipelines.build import BUILD, INSIDE, Build, item_type, left_out_of
from senselab_core.runtime.execution.pipelines.values import Outputs, StepValue, port_name, port_type
from senselab_core.vendor.pydra.compose import python, workflow
from senselab_core.vendor.pydra.engine.workflow import Workflow


class Written(NamedTuple):
    """A pipeline as it is planned: its graph, and the plain values given to its steps, by graph input."""

    graph: Graph
    inputs: Mapping[str, object]


RESERVED = frozenset(dir(Result)) | frozenset(f.name for f in fields(Result))
"""The names an output cannot have, since a result has them itself."""


class Settings(SimpleNamespace):
    """The value of each setting of a pipeline, read by its name: `settings.model`, or all with `dict(settings)`."""

    def __iter__(self) -> Iterator[tuple[str, Any]]:
        """Yield each setting's name and value, as the params of a tool do."""
        return iter(vars(self).items())


@dataclass(frozen=True, repr=False)
class Pipeline:
    """A function whose positional parameters are a pipeline's inputs and whose keyword-only ones are its settings.

    An input typed `T | None` may be left out, and may default to None; the steps may not depend on whether it is
    given. `settings` are the settings that were changed.
    """

    function: Callable[..., Any]
    settings: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Refuse a parameter that is no input with a type, or one with a default other than None where optional.

        Settings come after a `*`.

        Raises:
            PipelineError: naming the parameter.
        """
        for p in inspect.signature(self.function).parameters.values():
            if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                raise PipelineError(f"{self.name}: name each input and setting; {p} does not")
            if p.kind is not p.KEYWORD_ONLY and p.default is not p.empty:
                hint = typing.get_type_hints(self.function).get(p.name)
                if p.default is None and without_none(hint) is not None:
                    continue
                raise PipelineError(f"{self.name}: input {p.name!r} has a default; write settings after a `*`")
        self.inputs  # noqa: B018 - refuses an input without a type when the pipeline is made
        held = inspect.signature(self.function)
        given = [p.replace(default=self.settings.get(p.name, p.default)) for p in held.parameters.values()]
        named = {n: getattr(self.function, n) for n in ("__doc__", "__name__", "__qualname__", "__module__")}
        self.__dict__.update(named, __signature__=held.replace(parameters=given))

    def __repr__(self) -> str:
        """Return the call of the pipeline, with the settings it has."""
        return f"{self.name}{self.signature}"

    @property
    def signature(self) -> inspect.Signature:
        """The function's signature, the settings that were changed as their defaults."""
        return cast("inspect.Signature", self.__dict__["__signature__"])

    @property
    def name(self) -> str:
        """The function's name."""
        return self.function.__name__

    @functools.cached_property
    def inputs(self) -> dict[str, str]:
        """The type of each input, by name, as tools name their types."""
        hints, found = typing.get_type_hints(self.function), {}
        for p in inspect.signature(self.function).parameters.values():
            if p.kind is p.KEYWORD_ONLY:
                continue
            try:
                found[p.name] = port_name(without_none(hints[p.name]) or hints[p.name])
            except KeyError:
                raise PipelineError(f"{self.name}: input {p.name!r} needs a type, such as `{p.name}: Audio`") from None
            except LookupError as error:
                raise PipelineError(f"{self.name}: input {p.name!r}: {error}") from None
        return found

    @property
    def optional(self) -> list[str]:
        """The inputs typed `T | None`, which may be given None."""
        hints = typing.get_type_hints(self.function)
        return [p for p in self.inputs if without_none(hints[p]) is not None]

    @property
    def setting_names(self) -> list[str]:
        """The name of each setting; one that is not in `params` must be given."""
        return [p.name for p in inspect.signature(self.function).parameters.values() if p.kind is p.KEYWORD_ONLY]

    @property
    def params(self) -> Settings:
        """The value of each setting that has one: the one that was set, else the function's default."""
        held = self.signature.parameters
        return Settings(**{n: held[n].default for n in self.setting_names if held[n].default is not held[n].empty})

    def with_params(self, **settings: Any) -> Self:  # noqa: ANN401
        """Return the same pipeline with other settings.

        Raises:
            PipelineError: it has no such setting.
        """
        if unknown := sorted(set(settings) - set(self.setting_names)):
            raise PipelineError(f"{self.name} has no setting {unknown[0]!r}; it has {self.setting_names}")
        return replace(self, settings={**self.settings, **settings})

    def built(self, inside: Iterable[BuiltWith] = ()) -> BuiltWith:
        """Return the pipeline's name, settings, and defaults, with those of the pipelines `inside` it.

        It has no settings when one is no data, such as a `range`: a run config cannot give those.
        """
        held = inspect.signature(self.function).parameters
        defaults = {n: held[n].default for n in self.setting_names if held[n].default is not held[n].empty}
        held_inside = tuple(inside)
        try:
            return BuiltWith(name=self.name, settings=dict(self.params), defaults=defaults, inside=held_inside)
        except ValidationError:
            return BuiltWith(name=self.name, inside=held_inside)

    def add_to(self, build: Build, inputs: Mapping[str, object]) -> Outputs:
        """Add the steps of this pipeline on `inputs` to the one being written, under its name; return its outputs."""
        path, outer = build.named(self.name), build.prefix
        inputs = {port: self._held(path, port, value) for port, value in inputs.items()}
        build.inside.append(self.built())
        build.prefix = f"{path}{INSIDE}"
        try:
            return Outputs(path, self._written(inputs))
        finally:
            build.prefix = outer

    def _held(self, path: str, port: str, value: object) -> object:
        """Return `value` as input `port` of this pipeline, step `path` of another, holds it.

        Raises:
            PipelineError: the value may be left out and the input is required.
        """
        if port in self.optional:
            return replace(value, optional=value.optional or port) if isinstance(value, StepValue) else value
        if name := left_out_of(value):
            why = f"pipeline {path!r} needs it at input {port!r}"
            raise PipelineError(f"input {name!r} may be left out, and {why}")
        return value

    def _written(self, inputs: Mapping[str, object]) -> dict[str, StepValue]:
        """Run the function on `inputs` and return the outputs it named."""
        if missing := [name for name in self.setting_names if name not in dict(self.params)]:
            raise PipelineError(f"{self.name}: give the settings {missing}; they have no default")
        given = self.function(**inputs, **self.settings)
        if not isinstance(given, dict) or not given:
            raise PipelineError(
                f"{self.name} returns {type(given).__name__}; return its outputs by name, such as "
                "{'voice': voice.spans}"
            )
        for name, value in given.items():
            if not isinstance(name, str) or not re.fullmatch(PORT_NAME, name) or name.startswith("_"):
                raise PipelineError(f"{self.name}: an output cannot be named {name!r}; use letters and digits")
            if name in RESERVED:
                raise PipelineError(f"{self.name}: a result already has {name!r}; name the output otherwise")
            if not isinstance(value, StepValue):
                raise PipelineError(f"{self.name}: output {name!r} is not what a step gave, but {value!r}")
        return given

    def write(self) -> Written:
        """Run the function, have pydra construct its workflow, and return it as it is planned.

        With optional inputs it runs again with None for each of them, and for all of them, and must give the same
        steps.

        Raises:
            PipelineError: a step, a connection or an output is not one that can be run, or the steps depend on
                whether an optional input is given.
            StepValueError: the function needs a value that there is only when the pipeline runs.
        """
        read = self._traced()
        written, optional = read.written(), self.optional
        ways = [(name,) for name in optional] + ([tuple(optional)] if len(optional) > 1 else [])
        for left_out in ways:
            self._alike(read, left_out)
        return written

    def _alike(self, given: "_Reading", left_out: tuple[str, ...]) -> None:
        """Refuse steps that are others than those of `given` when the inputs `left_out` are None.

        Raises:
            PipelineError: naming the inputs and the first thing that differs.
        """
        names = " and ".join(map(repr, left_out))
        said = f"{self.name}: input{'s' if len(left_out) > 1 else ''} {names} may be left out, and"
        remedy = (
            f"the steps may not depend on whether an input is given: give {names} to the tool as it is, or write "
            "two pipelines"
        )
        try:
            found = self._traced(left_out).parts()
        except Exception as error:
            why = f"{type(error).__name__}: {error}"
            raise PipelineError(f"{said} then the function raises {why}; {remedy}") from error
        expected = given.parts(left_out)
        for part in {**expected, **found}:
            if part not in expected or part not in found or expected[part] != found[part]:
                raise PipelineError(f"{said} then {part} differs; {remedy}")

    def _traced(self, left_out: Collection[str] = ()) -> "_Reading":
        """Run the function once, with None for the inputs `left_out`, and return the workflow pydra constructed."""
        build, found = Build(), {}
        records = python.define(
            nodes.record_row,
            version=nodes.NODE_VERSION,
            code_hash=nodes.CODE_HASH,
            inputs={"scope": GraphScope, RECORD_FIELD: int},
            outputs={f"{GRAPH_INPUT}{p}": Any for p in self.inputs},
            name=RECORDS,
        )

        def construct(scope: GraphScope, rows: list[int]) -> Any:  # noqa: ANN401 - a lazy output
            read = workflow.add(records(scope=scope).split(row=rows), name=RECORDS)
            given = {}
            for port, declared in self.inputs.items():
                lazy = getattr(read, f"{GRAPH_INPUT}{port}")
                lazy._type = read._node.state.nest_output_type(port_type(declared))
                held = StepValue(lazy, port, port if port in self.optional else None)
                given[port] = None if port in left_out else held
            token = BUILD.set(build)
            try:
                found.update(self._written(given))
            finally:
                BUILD.reset(token)
            return next(iter(found.values())).lazy

        held = _Unhashed(construct)

        def whole(scope: GraphScope, rows: list[int]) -> Any:  # noqa: ANN401 - pydra takes a function
            return held.construct(scope, rows)

        task = nodes.plan_class(whole, ["out"])(scope=GraphScope(plan_hash="0" * 64), rows=[0])
        return _Reading(self, build, Workflow.construct(task), found)


@dataclass(frozen=True)
class _Unhashed:
    """A constructor that pydra never hashes: hashed, it walks every library that the author's function reaches."""

    construct: Callable[[GraphScope, list[int]], Any]

    def __bytes_repr__(self, cache: object) -> Iterator[bytes]:  # noqa: ARG002 - pydra's protocol
        """Give this object's own name; each construction has a workflow class of its own."""
        yield f"construction {id(self)}".encode()


def _node(name: str, tool: Composable, over: str | None) -> TaskNode:
    """Return the graph node of a call of `tool`, every param given."""
    return task_node(
        name,
        over=over,
        task=tool.spec.name,
        task_version=tool.spec.version,
        params=tool.spec.params.model_validate(dict(tool.params)),
        backend_params=tool.backend_params,
        model=tool.model,
    )


class _Read(NamedTuple):
    """One lazy value a step reads: `<node>.<port>`, how it is read, and its place in a list, if in one."""

    source: str
    kind: EdgeKind
    position: int | None = None


@dataclass(frozen=True)
class _Reading:
    """The graph of a pipeline, read off the workflow pydra constructed."""

    pipeline: Pipeline
    build: Build
    workflow: Any
    outputs: Mapping[str, StepValue]

    @functools.cached_property
    def built(self) -> BuiltWith:
        """What the pipeline was built with, which its graph and those of its routes' cases carry."""
        return self.pipeline.built(self.build.inside)

    def parts(self, left_out: Collection[str] = ()) -> dict[str, object]:
        """Return each step, what it reads, route and output, by what it is, without reads of the `left_out` inputs."""
        unread = {f"{INPUT}.{name}" for name in left_out}
        found: dict[str, object] = {}
        for path, step in self.build.steps.items():
            found[f"step {path!r}"] = _node(path.rpartition(PATH_SEPARATOR)[2], step.tool, step.over)
            for port, read, _ in self._reads(path):
                if read.source not in unread:
                    held = f"what input {port!r} of step {path!r} reads"
                    found[held] = [*cast("list[_Read]", found.get(held, [])), read]
        for name, constant in self.build.constants.items():
            found[f"the value of {name!r}"] = constant.value
        for path, (gate, cases) in self.build.routes.items():
            found[f"what decides {path!r}"] = self._source(gate).source
            for case, outputs in cases.items():
                found[f"what {case!r} of {path!r} gives"] = {n: self._source(v).source for n, v in outputs.items()}
        for name, value in self.outputs.items():
            found[f"output {name!r}"] = self._source(value.lazy).source
        return found

    def written(self) -> Written:
        """Return the graph, with a graph input for each plain value a step was given."""
        nodes_in: dict[str, list[TaskNode | RouteNode]] = defaultdict(list)
        edges_in: dict[str, list[Edge]] = defaultdict(list)
        entering: dict[str, dict[tuple[str, EdgeKind], tuple[str, str]]] = {r: {} for r in self.build.routes}
        for path, step in self.build.steps.items():
            case, _, name = path.rpartition(PATH_SEPARATOR)
            nodes_in[case].append(_node(name, step.tool, step.over))
            for port, read, kind in self._reads(path):
                source, how, position = read
                if case and not source.startswith(f"{case}{PATH_SEPARATOR}"):
                    into = entering[case.partition(PATH_SEPARATOR)[0]]
                    entry, _ = into.setdefault((source, how), (f"in_{len(into)}", kind))
                    source, how = f"{INPUT}.{entry}", "plain"
                source = source.removeprefix(f"{case}{PATH_SEPARATOR}")
                edges_in[case].append(Edge(source=source, target=f"{name}.{port}", kind=how, position=position))
        for path, into in entering.items():
            left_out = {f"{INPUT}.{name}" for name in self.pipeline.optional}
            optional = tuple(entry for (source, _), (entry, _) in into.items() if source in left_out)
            taken = {entry: kind for entry, kind in into.values()}
            nodes_in[""].append(self._route(path, nodes_in, edges_in, taken, optional))
            edges_in[""] += [Edge(source=s, target=f"{path}.{e}", kind=k) for (s, k), (e, _) in into.items()]
        constants = self.build.constants
        return Written(
            Graph(
                built=self.built,
                inputs={p: f"list[{k}]" for p, k in self.pipeline.inputs.items()}
                | {name: self._declared(c.step, c.port) for name, c in constants.items()},
                optional=tuple(self.pipeline.optional),
                nodes=tuple(nodes_in[""]),
                edges=tuple(edges_in[""]),
                outputs={name: self._output(name, value) for name, value in self.outputs.items()},
            ),
            {name: c.value for name, c in constants.items()},
        )

    def _route(
        self,
        path: str,
        nodes_in: Mapping[str, list[TaskNode | RouteNode]],
        edges_in: Mapping[str, list[Edge]],
        inputs: Mapping[str, str],
        optional: tuple[str, ...],
    ) -> RouteNode:
        """Return route `path`, whose cases all take `inputs`, those of `optional` ones that may be left out."""
        gate, cases = self.build.routes[path]
        graphs = {}
        for case, outputs in cases.items():
            held = f"{path}{PATH_SEPARATOR}{case}"
            refs = {n: self._source(v).source.removeprefix(f"{held}{PATH_SEPARATOR}") for n, v in outputs.items()}
            nodes, edges = tuple(nodes_in[held]), tuple(edges_in[held])
            held_in = {"inputs": inputs, "optional": optional, "nodes": nodes, "edges": edges}
            graphs[case] = Graph.model_validate({**held_in, "built": self.built, "outputs": refs})
        first = RouteCase(id=CASE_THEN, when=self._source(gate).source, graph=graphs[CASE_THEN])
        return RouteNode(id=path, kind="route", cases=(first,), otherwise=graphs.get(OTHERWISE))

    def _reads(self, path: str) -> Iterator[tuple[str, _Read, str]]:
        """Yield each input port of step `path` with what it reads and the type of that."""
        for name, constant in self.build.constants.items():
            if constant.step == path:
                yield constant.port, _Read(f"{INPUT}.{name}", "plain"), self._declared(path, constant.port)
        node = self.workflow[node_name(path)]
        placed: dict[str, int] = defaultdict(int)
        for name, lazy in node.lazy_inputs:
            read, kind, port = self._source(lazy), item_type(lazy), node.entries.get(name, (name,))[0]
            if name in node.entries:
                held: EdgeKind = "map" if split(read.source)[0] == INPUT else "collect"
                read = _Read(read.source, held, placed[port])
                placed[port] += 1
            yield port.removeprefix(PORT_INPUT), read, port_name(kind)

    def _source(self, lazy: Any) -> _Read:  # noqa: ANN401 - a pydra lazy value
        """Return what `lazy` reads."""
        node, held = lazy._node.name, lazy._field
        if node == RECORDS:
            return _Read(f"{INPUT}.{held.removeprefix(GRAPH_INPUT)}", "map")
        source = self.build.sources[node]
        kind: EdgeKind = "map" if held.startswith(ELEMENTS) else source.kind
        return _Read(f"{source.node}.{source.port or nodes.output_port(held)}", kind)

    def _declared(self, step: str, port: str) -> str:
        return self.build.steps[step].tool.spec.inputs[port]

    def _output(self, name: str, value: StepValue) -> str:
        """Return the `<step>.<port>` that gives output `name`.

        Raises:
            PipelineError: it is what an input or a route gave, or runs for each item of a list.
        """
        source = self._source(value.lazy).source
        if split(source)[0] not in self.build.steps:
            raise PipelineError(
                f"{self.pipeline.name}: output {name!r} is {value!r}, and a pipeline can only give what a step gave: "
                "give it to a step, and return what that gives"
            )
        if self.build.splits[value.lazy._node.name] is not None:
            raise PipelineError(f"{self.pipeline.name}: output {name!r} is one for each item; return a gather of it")
        return source
