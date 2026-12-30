"""The compiled node of a placed plan: the pydra task each graph node is, and the checksum pydra gives its job.

A node's inputs are `call` (its `CallIdentity`), one typed reference per input port as `in_<port>` (`InputRef` for a
graph input, a list of them for one given as a list, `PortRef` for an upstream port, `ElementRef` for an item of a
mapped list port, a list of `PortRef` in position order for a gather) and, when the identity policy keys its backend's
env, `environment` (an `EnvLock`).
`worker` is provided by a provider whose name is not keyed, and `carried` is not keyed: the node's `Carried` in the
graph, the pool job's `portable.JobCarry` once the driver submits it. A port input takes an `Absent` in its task's
`absent` mode, as pydra's field mode; a node absent at plan time has the input `ABSENT_AT_PLAN`, a constant pydra
`Absent`, so pydra completes each of its jobs absent. An optional input port of the task (`TaskSpec.optional`) is
always an input of the node, None by default, and a job that leaves it out holds nothing of it in its record
(`left_out`). Each input has a registered
digest (`hashing.register_identity_digests`), so pydra's `record_checksum` of the job's record is its checksum. Every
class declares its version and code-hash tier. A node's outputs are a function of its task: `port_<p>` for every
output port, `scalar_<p>` for every `bool` port and `elements_<p>` for every `list[T]` port. In the graph runner they
are the job's references (`NodeOutputs.of_result`); in its store entry, the port's stored form, the `bool` value and
each element's `{identity, hasher}` (`NodeOutputs.of_call`). A port whose whole value is an `Absent` is pydra's
`Absent` in the graph runner, its source the job and port (`absent_source`).
"""

import typing
import warnings
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Annotated, Any

import attrs

from senselab_core.kernel.absent import Absent, AbsentMode
from senselab_core.kernel.content import input_identity
from senselab_core.kernel.declare import BackendSpec, TaskSpec, list_item
from senselab_core.kernel.graph import INPUT, LeafGraph, element_axis, node_splits, order, split
from senselab_core.kernel.identity import (
    CallIdentity,
    EnvLock,
    IdentityPolicy,
    InputIdentity,
    ReusePolicy,
    is_gather,
)
from senselab_core.kernel.refused import Refused
from senselab_core.kernel.rounds import edges_into
from senselab_core.runtime.call import RunConfig, packaged
from senselab_core.runtime.envs import lock_file_sha
from senselab_core.runtime.execution.absence import to_pydra
from senselab_core.runtime.execution.executor import (
    Carried,
    ClipSpanNs,
    ElementRef,
    GraphScope,
    InputRef,
    PlanFragment,
    PortRef,
    ResultRef,
    WorkerSpec,
    source_of,
)
from senselab_core.runtime.execution.fragments import (
    absent_source,
    awaiting,
    node_call,
    node_fragment,
    placement_of_record,
)
from senselab_core.runtime.execution.hashing import UNSET, register_identity_digests
from senselab_core.runtime.execution.outputs import ResultIdentities
from senselab_core.runtime.execution.providers import HOST, WORKER
from senselab_core.runtime.execution.stored_inputs import StoredRead
from senselab_core.runtime.execution.workers import service_of
from senselab_core.runtime.keys import (
    call_identity_of,
    environment_input,
    graph_input_identity,
)
from senselab_core.runtime.planner import Plan
from senselab_core.vendor.pydra.compose import python, workflow
from senselab_core.vendor.pydra.engine.absent import Absent as PydraAbsent
from senselab_core.vendor.pydra.engine.resident import ProvidedBy
from senselab_core.vendor.pydra.utils.identity import record_checksum, task_record

NODE_VERSION = "1"
"""The declared version of `run_node`, which the record keys in place of its code."""
NODE_NAME = "node"
"""The name of every compiled node class; the node id is never part of its record."""
RECORDS = "records"
"""The pydra node split over the manifest's rows; every mapped node reads its row's graph inputs from it."""
RECORD_FIELD = "row"
"""The records node's row index input; `records.row` is the split every gather combines over."""
PORT = "port_"
"""The prefix of a compiled node's output of each output port, its `PortRef`."""
SCALAR = "scalar_"
"""The prefix of a compiled node's typed `bool` output of each `bool` port, from `ResultRef.scalars`."""
ELEMENTS = "elements_"
"""The prefix of a compiled node's output of each `list[T]` port: its `ElementRef`s in item order."""
GRAPH_INPUT = "input_"
"""The prefix of the records node's output of each graph input, its row's `InputRef`."""
ENVIRONMENT = "environment"
"""The input of a compiled node holding its `EnvLock` under a `keyed` environment mode; absent otherwise."""
PORT_INPUT = "in_"
"""The prefix of a compiled node's input of each input port, so no port name meets the node's own inputs."""
CODE_HASH = "user"
"""The code-hash tier every compiled class declares, so `PYDRA_CODE_HASH` never reaches a record."""
ABSENT_AT_PLAN = "absent_at_plan"
"""The input of a compiled node absent at plan time (`Plan.absent`), holding its pydra `Absent`; absent otherwise."""


class KeyedLockUnreadable(LookupError):
    """The identity policy keys a backend's env, and no lock file of that env can be read."""


def port_input(port: str) -> str:
    """Return the input of a compiled node that reads input port `port`."""
    return f"{PORT_INPUT}{port}"


def output_port(field: str) -> str:
    """Return the output port that output `field` of a compiled node is of."""
    return next(field.removeprefix(p) for p in (PORT, SCALAR, ELEMENTS) if field.startswith(p))


def run_node(**inputs: object) -> Any:  # noqa: ANN401 - the outputs are the node class's
    """Run a compiled node's job in its pool worker (`warm.call_node`); the graph runner never calls it."""
    from senselab_core.runtime.execution.warm import call_node  # noqa: PLC0415 - warm imports this module

    return call_node(inputs["worker"], inputs["carried"])


def run_nodes(**inputs: Any) -> list[object]:  # noqa: ANN401 - each input a list over the jobs, `worker` shared
    """Run compiled nodes' jobs as one batched call in their pool worker (`warm.call_nodes`)."""
    from senselab_core.runtime.execution.warm import call_nodes  # noqa: PLC0415 - warm imports this module

    return call_nodes(inputs["worker"], inputs["carried"])


def node_units(carried: object) -> float | None:
    """Return a job's size in its own units, as its pool job's `JobCarry` records it; None for the graph's job."""
    return typing.cast(float | None, getattr(carried, "units", None))


def record_row(**inputs: object) -> Any:  # noqa: ANN401 - the outputs are the records class's
    """Stand in for the records node's function, whose result the runner gives itself."""
    raise RuntimeError(f"the records node is given its row by the runner, not called; got {sorted(inputs)}")


class _Constructor:
    """A compiled workflow's constructor, which pydra hashes as one constant: the workflow's `scope` input names it."""

    def __init__(self, build: Callable[..., Any]) -> None:
        self.build = build

    def __bytes_repr__(self, cache: object) -> Iterator[bytes]:
        """Yield what pydra hashes in place of `build`, whose code reaches process-wide caches."""
        yield b"senselab.constructor"


def _workflow_class(build: Callable[..., Any], inputs: Mapping[str, Any], outputs: Mapping[str, Any], name: str) -> Any:  # noqa: ANN401 - a pydra workflow class
    """Return the workflow class `name`, which `build(**inputs)` constructs.

    Its record holds its `inputs`, a `GraphScope` as `scope` among them, and a declared version, never what `build` is.
    """
    constructor = _Constructor(build)

    def construct(**given: Any) -> Any:  # noqa: ANN401 - the lazy outputs pydra reads
        return constructor.build(**given)

    with warnings.catch_warnings():
        # the constructor is local to its plan, which its `scope` input names
        warnings.filterwarnings("ignore", category=UserWarning, message="version=")
        return workflow.define(
            construct,
            inputs={"scope": Any, **inputs},  # not `GraphScope`: a loop hashes its body's declared types by their code
            outputs=dict(outputs),
            name=name,
            version=NODE_VERSION,
            code_hash=CODE_HASH,
        )


def plan_class(construct: Callable[..., Any], nodes: Sequence[str]) -> Any:  # noqa: ANN401 - a pydra workflow class
    """Return the plan workflow's class: `construct(scope, rows)` builds it, with an output per node of `nodes`."""
    return _workflow_class(construct, {"rows": list[int]}, {f"n_{node}": Any for node in nodes}, "plan")


def pipeline_class(
    construct: Callable[..., Any],
    inputs: Mapping[str, AbsentMode | None],
    outputs: Sequence[str],
    optional: Collection[str] = (),
) -> Any:  # noqa: ANN401 - a pydra workflow class
    """Return a pipeline node's nested workflow class: `construct(**inputs)` builds it, with `outputs` in order.

    Each of `inputs` takes an `Absent` in its mode (None propagates), and is None by default when `optional` names it;
    a `scalar_` output is a `bool`.
    """
    return _workflow_class(
        construct,
        {
            n: workflow.arg(type=Any, absent=m, **({"default": None} if n in optional else {}))
            for n, m in inputs.items()
        },
        {name: bool if name.startswith(SCALAR) else Any for name in outputs},
        "pipeline",
    )


@dataclass(frozen=True)
class NodeOutputs:
    """A compiled node's outputs, by its task: every port, the `bool` ports and the `list[T]` ports."""

    ports: tuple[str, ...]
    scalars: tuple[str, ...]
    lists: tuple[str, ...]

    @classmethod
    def of(cls, spec: TaskSpec) -> "NodeOutputs":
        """Return the outputs of a node of task `spec`."""
        outputs = spec.outputs
        return cls(
            tuple(sorted(outputs)),
            tuple(sorted(p for p, declared in outputs.items() if declared == "bool")),
            tuple(sorted(p for p, declared in outputs.items() if list_item(declared) is not None)),
        )

    def declared(self) -> dict[str, Any]:
        """Return each output's name and pydra type."""
        return {
            **{f"{PORT}{p}": Any for p in self.ports},
            **{f"{SCALAR}{p}": bool for p in self.scalars},
            **{f"{ELEMENTS}{p}": list for p in self.lists},
        }

    def summary(self) -> tuple[str, ...]:
        """Return the outputs a result's reference is read from, beside its context: `scalar_<p>` and `elements_<p>`."""
        return (*(f"{SCALAR}{p}" for p in self.scalars), *(f"{ELEMENTS}{p}" for p in self.lists))

    def of_call(self, outputs: Mapping[str, object], identities: ResultIdentities) -> tuple[object, ...]:
        """Return the node's outputs as its entry stores them, in `declared` order, of stored `outputs`.

        `identities` are theirs under the run's identity policy; an `Absent` scalar is pydra's `Absent`.
        """
        scalars = [identities.scalars[p] for p in self.scalars]
        elements = [identities.elements.get(p, ()) for p in self.lists]
        return (
            *(outputs[p] for p in self.ports),
            *(s if isinstance(s, bool) else to_pydra(s) for s in scalars),
            *([{"identity": k.identity, "hasher": k.hasher} for k in keyed] for keyed in elements),
        )

    def of_result(self, ref: ResultRef) -> dict[str, object]:
        """Return the outputs of the job that gave `ref`; an `Absent` scalar or port is pydra's `Absent`.

        An absent port's `Absent` names the job and port as its source (`absent_source`), on each of its outputs.
        """
        absent = {
            p: to_pydra(a.model_copy(update={"source": absent_source(ref.job, p)})) for p, a in ref.absent.items()
        }
        found: dict[str, object] = {f"{PORT}{p}": absent.get(p) or ref.port(p) for p in self.ports}
        for port in self.scalars:
            scalar = ref.scalars[port]
            found[f"{SCALAR}{port}"] = absent.get(port) or (scalar if isinstance(scalar, bool) else to_pydra(scalar))
        for port in self.lists:
            found[f"{ELEMENTS}{port}"] = absent.get(port) or [
                ref.element(port, i) for i in range(len(ref.element_identities.get(port, ())))
            ]
        return found


def plan_config(placed: Plan) -> RunConfig:
    """Return the run config `placed` was placed under, or one of its logical plan's reuse policy."""
    return placed.config if placed.config is not None else RunConfig(reuse=ReusePolicy(placed.logical.reuse))


@dataclass(frozen=True)
class NodeInputs:
    """The inputs of a node's job that its ports do not give: the worker, the call, the carried fields, the env lock."""

    provider: str
    worker: WorkerSpec
    call: CallIdentity
    carried: Carried
    environment: EnvLock | None
    absent: PydraAbsent | None = None

    def given(self) -> dict[str, object]:
        """Return them as the node's inputs, `environment` only when it is keyed, `absent` only at plan time."""
        found: dict[str, object] = {"worker": self.worker, "call": self.call, "carried": self.carried}
        if self.environment is not None:
            found[ENVIRONMENT] = self.environment
        if self.absent is not None:
            found[ABSENT_AT_PLAN] = self.absent
        return found


def keyed_lock(backend: BackendSpec) -> str:
    """Return the lock sha of `backend`'s env read from its packaged lock file (`envs.lock_file_sha`), building nothing.

    Raises:
        KeyedLockUnreadable: no lock file of the env is named or readable (a host env with no lock included).
    """
    try:
        return lock_file_sha(packaged().env_lock(backend))
    except (LookupError, OSError) as err:
        raise KeyedLockUnreadable(
            f"backend {backend.name!r} keys its env, whose lock cannot be read ({err}): ship the env's lock, "
            f"or set its identity environment mode to context"
        ) from err


def node_inputs(placed: Plan, node: str, policy: IdentityPolicy) -> NodeInputs:
    """Return the inputs of node `node` of `placed` that its ports do not give, under identity policy `policy`.

    Raises:
        ValueError, UnpinnedModel: as `node_call`, `placement_of_record` or `call_identity_of`.
        KeyedLockUnreadable: as `keyed_lock`, for a keyed backend.
    """
    registry = packaged().registry
    call = node_call(placed, node, registry)
    record = placed.placement.nodes[node]
    placement = placement_of_record(record, call, registry)
    backend = placement.backend
    identity = call_identity_of(replace(call, service=service_of(backend, call.model)), placement)
    lock = keyed_lock(backend) if policy.environment_mode(backend.name) == "keyed" else None
    worker = WorkerSpec(
        backend=backend.name,
        backend_version=backend.version,
        model=identity.model,
        env=record.env,
        device=record.device,
    )
    return NodeInputs(
        provider=HOST if backend.env.kind == "host" else WORKER,
        worker=worker,
        call=identity,
        carried=Carried.of(record),
        environment=None if lock is None else environment_input(policy, placement, lock),
        absent=to_pydra(placed.absent[node].model_copy(update={"source": node})) if node in placed.absent else None,
    )


class SpanUnrecorded(ValueError, Refused):
    """A span-keyed port was given a reference whose value's span was never recorded: it is never keyed by frames."""


def source_keyed(value: object) -> object:
    """Return a port input of a source-keyed port (`TaskSpec.source_keyed`): as `span_keyed`, by its source file too."""
    return span_keyed(value, "source_keyed", 3)


def span_keyed(value: object, by: str = "span_keyed", parts: int = 2) -> object:
    """Return a port input of a span-keyed port (`TaskSpec.span_keyed`): a clip's reference keyed by its span.

    `by` is the field of the reference that is set, and `parts` how many of a `ClipSpanNs` that takes.

    A reference whose recorded span is None (a whole video), an `Absent` and any other value are returned unchanged.

    Raises:
        SpanUnrecorded: a reference whose result or binding recorded no span for its value, or not all `parts`.
    """
    if isinstance(value, InputRef | ElementRef | PortRef):
        span = {InputRef: "input_span_ns", ElementRef: "element_span_ns", PortRef: "port_span_ns"}[type(value)]
        held = getattr(value, span)
        if not value.span_recorded or (held is not None and len(held) < parts):
            raise SpanUnrecorded(
                f"a span-keyed port reads {type(value).__name__} {value.model_dump(mode='json')} whose span was never "
                "recorded; its result predates span records, so run its producer again"
            )
        if held is not None:
            return value.model_copy(update={by: True})
    return value


def left_out(convert: Callable[[object], object] | None = None) -> Callable[[object], object]:
    """Return the converter of an optional input port: `convert`'s value, or an unset field for None.

    pydra's record holds no unset field, so the checksum is that of a task without the port.
    """
    return lambda value: UNSET if value is None else value if convert is None else convert(value)


def joined_ports(graph: LeafGraph, node: str) -> frozenset[str]:
    """Return the ports of `node`, one run per group, that gather a per-element source and accept an `Absent`.

    Such a port is given one list per record, or that record's `Absent`, and reads them as one list (`joined_lists`).
    """
    held = next((n for n in graph.nodes if n.id == node), None)
    if held is None or held.over is None:
        return frozenset()
    axes, accepting = node_splits(graph), packaged().registry.spec(held.task).accepting
    return frozenset(
        port
        for e in edges_into(graph, node)
        for port in accepting & {split(e.target)[1]}
        if e.kind == "gather" and any(map(element_axis, axes.get(split(e.source)[0], ())))
    )


def joined_lists(lists: object) -> object:
    """Return the members of `lists`, one list per record, as one list, a record's `Absent` as one member."""
    if not isinstance(lists, list):
        return lists
    return [member for held in lists for member in (held if isinstance(held, list) else [held])]


def node_class(placed: Plan, node: str, given: NodeInputs) -> Any:  # noqa: ANN401 - a pydra task class
    """Return the pydra task class of node `node` of `placed`, whose inputs `given` (`node_inputs`) and ports are.

    Each port input takes an `Absent` in the mode its task declares for the port (`TaskSpec.absent`), and a
    span-keyed port's clip is keyed by its span (`span_keyed`), a source-keyed one's by its source file too. An
    optional port is None by default and `readonly`, which is how pydra runs a job with an unset field. The class
    declares its batched call (`run_nodes`) and each job's units (`node_units`); `senselab_unbatched` is the class
    without them, which a job is submitted through when its backend is not batched (`warm.batched`).
    """
    register_identity_digests()
    spec = packaged().registry.spec({n.id: n for n in placed.graph.nodes}[node].task)
    ports = {split(e.target)[1] for e in placed.graph.edges if split(e.target)[0] == node}
    converters: dict[str, Callable[[object], object]] = dict.fromkeys(spec.span_keyed, span_keyed)
    converters |= dict.fromkeys(spec.source_keyed, source_keyed)
    converters |= dict.fromkeys(joined_ports(placed.graph, node), joined_lists)
    optional = {p: {"default": None, "readonly": True} for p in spec.optional}
    converters |= {p: left_out(converters.get(p)) for p in optional}
    inputs: dict[str, Any] = {
        "worker": Annotated[WorkerSpec | dict, ProvidedBy(given.provider, keyed=False)],
        "call": CallIdentity,
        "carried": python.arg(type=Any, keyed=False),
        **{
            port_input(p): python.arg(
                type=Any, absent=spec.absent.get(p), converter=converters.get(p), **optional.get(p, {})
            )
            for p in sorted(ports | set(optional))
        },
    }
    if given.environment is not None:
        inputs[ENVIRONMENT] = EnvLock
    if given.absent is not None:
        inputs[ABSENT_AT_PLAN] = Any

    def define(**batching: Any) -> Any:  # noqa: ANN401 - `define` mutates the inputs it is given, so each takes a copy
        return python.define(
            run_node,
            version=NODE_VERSION,
            code_hash=CODE_HASH,
            inputs=dict(inputs),
            outputs=NodeOutputs.of(spec).declared(),
            name=NODE_NAME,
            **batching,
        )

    cls = define(batched=run_nodes, units=node_units)
    cls.senselab_unbatched = define()
    cls.senselab_node = cls.senselab_unbatched.senselab_node = node
    return cls


def checksum_of(task: object) -> str:
    """Return pydra's checksum of a compiled node's task whose inputs hold no `Absent`: its record's digest."""
    return typing.cast(str, record_checksum(task_record(task)))


InputRefs = Mapping[InputIdentity, InputRef | list[InputRef | PydraAbsent]]
"""The reference each graph input of a plan is keyed by, a list of them for a list, by its manifest identity
(`input_refs`)."""


def _input_key(
    manifest_identity: InputIdentity, value: object, policy: IdentityPolicy
) -> InputRef | list[InputRef | PydraAbsent]:
    """Return `graph_input_identity` of a graph input, or a list of them for a list bound as a `gather:`.

    A list has one reference per member, an `Absent` member pydra's own, as a gather of upstream results has.

    Raises:
        ValueError: as `content_identity`.
    """
    if isinstance(value, StoredRead):
        return value.key
    if not is_gather(manifest_identity):
        return graph_input_identity(manifest_identity, value, policy)
    assert isinstance(value, list)
    return [to_pydra(v) if isinstance(v, Absent) else graph_input_identity(input_identity(v), v, policy) for v in value]


def input_refs(placed: Plan, values: Mapping[InputIdentity, object]) -> InputRefs:
    """Return the reference of every graph input of `placed`, its value in `values`, under the plan's identity policy.

    Each is `_input_key` of the input's manifest identity and value.

    Raises:
        ValueError: `values` holds no value of an input of the manifest; as `keys.graph_input_identity`.
    """
    policy = plan_config(placed).identity_policy
    held = {identity for row in placed.manifest.rows for identity in row.inputs.values()}
    if missing := sorted(held - set(values)):
        raise ValueError(f"graph inputs {missing} have no value; bind them (`run.bind_sources`) before keying them")
    return {identity: _input_key(identity, values[identity], policy) for identity in sorted(held)}


def fragment_tasks(fragment: PlanFragment, placed: Plan, policy: IdentityPolicy, refs: InputRefs) -> list[Any]:
    """Return the compiled node task of each job of `fragment`, a node fed by graph inputs alone, keyed by `refs`.

    Raises:
        ValueError: the node reads an upstream node; as `node_inputs`.
    """
    if fragment.reads:
        raise ValueError(f"node {fragment.node!r} reads an upstream node; its checksums wait on its results")
    cls = node_class(placed, fragment.node, given := node_inputs(placed, fragment.node, policy))
    constant = given.given()
    return [cls(**constant, **{port_input(p): refs[i] for p, i in held.items()}) for held in fragment.inputs]


def fragment_checksums(fragment: PlanFragment, placed: Plan, policy: IdentityPolicy, refs: InputRefs) -> list[str]:
    """Return the checksum pydra gives each job of `fragment`, a node fed by graph inputs alone (`fragment_tasks`)."""
    return [checksum_of(task) for task in fragment_tasks(fragment, placed, policy, refs)]


@dataclass(frozen=True)
class PlannedNode:
    """A node's jobs and the checksum each has before anything runs, in the fragment's order."""

    fragment: PlanFragment
    keys: tuple[str, ...]


def plan_nodes(placed: Plan, refs: InputRefs) -> dict[str, PlannedNode]:
    """Return each node of `placed` whose job checksums are known before any job runs, with them.

    Each graph input is keyed by its reference in `refs` (`input_refs`).

    Those are the nodes fed by graph inputs alone (`awaiting` names the others), not absent at plan time, whose keyed
    env lock, if any, is readable. A node over a manifest of no record has no job and no checksum.

    Raises:
        ValueError: as `node_fragment` or `fragment_checksums`, for a node fed by graph inputs alone.
    """
    waiting = set(awaiting(placed))
    policy = plan_config(placed).identity_policy
    nodes: dict[str, PlannedNode] = {}
    for node in order(placed.graph):
        if node in waiting or node in placed.absent or not placed.manifest.rows:
            continue
        fragment = node_fragment(placed, node)
        try:
            nodes[node] = PlannedNode(fragment, tuple(fragment_checksums(fragment, placed, policy, refs)))
        except KeyedLockUnreadable:
            continue
    return nodes


def plan_keys(placed: Plan, refs: InputRefs) -> dict[tuple[str, tuple[int, ...]], str]:
    """Return the checksum of every job `plan_nodes` knows, by (node, element), its graph inputs keyed by `refs`."""
    return {
        (node, job.element): key
        for node, known in plan_nodes(placed, refs).items()
        for job, key in zip(known.fragment.jobs, known.keys, strict=True)
    }


def graph_inputs(placed: Plan) -> tuple[str, ...]:
    """Return the graph inputs an edge reads, each one output of the records node."""
    return tuple(sorted({split(e.source)[1] for e in placed.graph.edges if split(e.source)[0] == INPUT}))


def records_class(placed: Plan) -> Any:  # noqa: ANN401 - a pydra task class
    """Return the records node's class: a row of the manifest in a `GraphScope`, an `InputRef` per graph input."""
    register_identity_digests()
    cls = python.define(
        record_row,
        version=NODE_VERSION,
        code_hash=CODE_HASH,
        inputs={"scope": GraphScope, RECORD_FIELD: int},
        outputs={f"{GRAPH_INPUT}{g}": Any for g in graph_inputs(placed)},
        name=RECORDS,
    )
    cls.senselab_node = None
    return cls


def row_inputs(placed: Plan, row: int, refs: InputRefs) -> dict[str, object]:
    """Return the records node's outputs of `row`: each graph input's reference in `refs`, None for one left out."""
    held = placed.manifest.rows[row].inputs
    return {f"{GRAPH_INPUT}{g}": refs[held[g]] if g in held else None for g in graph_inputs(placed)}


def _spanned(form: dict[str, object], span: ClipSpanNs | None, ref: InputRef | ElementRef | PortRef) -> object:
    """Return `form` with the span a reference is keyed by, as `span_ns`, and the content root of its `source`."""
    if span is None or not (ref.span_keyed or ref.source_keyed):
        return form
    return {**form, "span_ns": list(span[:2])} | ({"source": source_of(span)} if ref.source_keyed else {})


def reference_form(value: object) -> object:
    """Return a node input's reference as a record reads it: `{identity, hasher}`, or a list of them for a gather.

    A clip keyed by its span (`span_keyed`) adds its `span_ns`, one keyed by its source file its `source` too.

    An accepted `Absent` is `{absent: <cause>}`, its pydra cause.
    """
    if isinstance(value, list):
        return [reference_form(v) for v in value]
    if isinstance(value, PydraAbsent):
        return {"absent": value.cause}
    if isinstance(value, InputRef):
        return _spanned({"identity": value.input_identity, "hasher": value.input_hasher}, value.input_span_ns, value)
    if isinstance(value, PortRef):
        return _spanned({"identity": value.port_identity, "hasher": value.port_hasher}, value.port_span_ns, value)
    if isinstance(value, ElementRef):
        return _spanned(
            {"identity": value.element_identity, "hasher": value.element_hasher}, value.element_span_ns, value
        )
    raise TypeError(f"a node's port input is a reference, got {type(value).__name__}")


def port_references(task: object) -> dict[str, object]:
    """Return each port input of a compiled node's task as `reference_form` gives it, by port, but those left out."""
    fields = attrs.asdict(task, recurse=False)  # type: ignore[arg-type]
    return {
        name.removeprefix(PORT_INPUT): reference_form(value)
        for name, value in sorted(fields.items())
        if name.startswith(PORT_INPUT) and value is not UNSET
    }
