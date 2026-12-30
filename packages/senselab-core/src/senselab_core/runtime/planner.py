"""The planner: a graph, or one task call, and the records it runs over resolved to a `LogicalPlan`, then placed.

`resolve` reads no execution profile and no hardware: it pins every model, cuts every declared profile slice and
builds the input manifest, so the plan and its hash are the same on every host. `plan` resolves and then places the
logical plan under an execution profile on this host (`runtime.placement`), giving a `Plan`.
"""

import functools
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from senselab_core.kernel import plan as kernel_plan
from senselab_core.kernel._base import thawed
from senselab_core.kernel.absent import UNFITTED, Absent
from senselab_core.kernel.built import BuiltWith
from senselab_core.kernel.dataset import CONTAINER_SOUND, DATA_LOSS, Dataset, IgnoredReason, InputManifest
from senselab_core.kernel.dataset_profile import FITTED_SLICE, DatasetProfile
from senselab_core.kernel.declare import Registry, TaskSpec, list_item
from senselab_core.kernel.graph import (
    INPUT,
    PATH_SEPARATOR,
    Edge,
    Graph,
    GraphIssue,
    LeafGraph,
    LoopNode,
    PipelineNode,
    RouteNode,
    TaskNode,
    element_axis,
    group_key,
    leaf_graph,
    map_tasks,
    node_splits,
    optional_inputs,
    split,
    task_node,
    validate,
    walk,
)
from senselab_core.kernel.identity import InputIdentity, ModelRef, ResolvedModel, ReusePolicy
from senselab_core.kernel.placement import NodePlacement, PlanPlacement
from senselab_core.kernel.plan import LogicalPlan, plan_hash, slice_identity
from senselab_core.kernel.refused import Refused
from senselab_core.kernel.split_rules import grouping_issues, hoisted_nodes
from senselab_core.runtime import clips
from senselab_core.runtime.calibration import Estimate, LengthProfile
from senselab_core.runtime.call import (
    ClocksGiven,
    RunConfig,
    TaskCall,
    env_license,
    host_hardware,
    packaged,
    pin_model,
)
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.datasets import OpenStored
from senselab_core.runtime.downloads import missing_text
from senselab_core.runtime.explain import (
    NodeSized,
    class_needs,
    explain,
    node_sizing,
    not_given_lines,
    sized_node,
    store_lines,
    undetermined_lines,
    waits,
    warn_partly_given,
)
from senselab_core.runtime.hardware import HardwareInfo
from senselab_core.runtime.keys import declared_slices, slice_identities
from senselab_core.runtime.license_gate import Refusal, plan_refusals, refusal_text, refuse
from senselab_core.runtime.licenses import laxer_than
from senselab_core.runtime.manifests import accepting_inputs, bind_manifest, placed_inputs
from senselab_core.runtime.measures import MeasureSource, MeasureUnit
from senselab_core.runtime.placement import (
    check_backend_params,
    check_companion_sources,
    companion_models,
    from_store,
    node_licenses,
    place_nodes,
)
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.revision import PROCESS_RESOLVER, Resolver, cache_root
from senselab_core.runtime.site_placement import (
    PlacementHook,
    PlacementRequest,
    PlacementValues,
    current_values,
    load_overrides,
)

if TYPE_CHECKING:
    from senselab_core.runtime.execution.executor import UpstreamRef
    from senselab_core.runtime.execution.run import Run
    from senselab_core.runtime.units import Unresolved

logger = logging.getLogger("senselab")

CALL_NODE = "call"
"""The id of the one node a task call is planned as."""


class IgnoredInputs(ValueError):
    """A dataset holds files that may be data and were not read (`DATA_LOSS`); `allow_ignored=True` allows them."""

    def __init__(self, ignored: Mapping[IgnoredReason, tuple[str, ...]]) -> None:
        """Name each ignored path with its reason."""
        self.ignored = ignored
        listed = "; ".join(f"{reason}: {', '.join(paths)}" for reason, paths in ignored.items())
        demux = f"; for {CONTAINER_SOUND}, read Dataset.files(where, demux=True)"
        super().__init__(
            f"the dataset has files that are not records ({listed}); pass allow_ignored=True to plan anyway"
            + (demux if CONTAINER_SOUND in ignored else "")
        )


class OtherProfile(ValueError, Refused):
    """A plan given another execution profile than the one it was placed under."""

    def __init__(self, plan_hash: str, remedy: str) -> None:
        """Name the plan and what to give instead."""
        super().__init__(f"plan {plan_hash} was placed under another execution profile; {remedy}")


class NotRunYet(ValueError):
    """A valid graph construct the runner does not run yet; `node` is where it is and `construct` what it is."""

    def __init__(self, node: str | None, construct: str) -> None:
        """Name the node and the construct."""
        where = "the graph" if node is None else f"node {node!r}"
        super().__init__(f"{where} uses {construct}, which is not run yet")
        self.node = node
        self.construct = construct


def check_runnable(graph: Graph) -> None:
    """Refuse what the runner does not run yet.

    That is a route or loop not at the root or one `leaf_graph` refuses, a pipeline in a pipeline or one reading
    its input by other than a plain edge or passing it through, an `input_absent` mode, a task's `fill` absent mode,
    an element split of any but the one shape run (one `map` edge, from a list port of a node not split per element),
    a gather over a per-element node not itself split over a list that reads several split nodes, a pipeline whose
    nodes read a per-record input beside a node split less than it (`_check_hoisted`), the reads
    `_check_groups` refuses, a route whose splits do not pair (`_check_routes`), and a loop `_check_loops` refuses. A
    pipeline's, route's and loop's nodes are checked inlined (`leaf_graph`).

    Raises:
        NotRunYet: naming the first such construct.
    """
    if graph.input_absent:
        raise NotRunYet(None, f"input_absent {dict(graph.input_absent)}")
    registry = packaged().registry
    for path, node in walk(graph):
        rooted = isinstance(node, (RouteNode, LoopNode)) and PATH_SEPARATOR not in path
        if not rooted and not isinstance(node, (TaskNode, PipelineNode)):
            raise NotRunYet(path, f"a {node.kind} node")
        if isinstance(node, TaskNode) and "fill" in registry.spec(node.task).absent.values():
            raise NotRunYet(path, f"absent modes {dict(registry.spec(node.task).absent)} hold fill")
    try:
        flat = leaf_graph(graph)
    except ValueError as err:
        raise NotRunYet(None, f"a pipeline, route or loop the runner does not inline ({err})") from err
    axes = node_splits(flat)
    element_splits = _check_element_splits(flat, axes)
    for e in flat.edges:
        target, source = split(e.target)[0], split(e.source)[0]
        if e.kind == "collect" and source == INPUT:
            raise NotRunYet(target, f"a collect of graph input {e.source}")
        while e.kind == "gather" and any(map(element_axis, axes.get(source, ()))) and source not in element_splits:
            read = {split(f.source)[0] for f in flat.edges if split(f.target)[0] == source}
            stateful = [n for n in read if n == INPUT or axes[n]]
            if len(stateful) > 1:
                raise NotRunYet(target, f"a gather over {source}, a per-element node that reads several split nodes")
            [source] = stateful
    _check_groups(graph, axes)
    _check_hoisted(graph, axes)
    _check_routes(graph, flat, axes)
    _check_loops(graph, flat, axes)


def _check_loops(graph: Graph, flat: LeafGraph, axes: Mapping[str, tuple[str, ...]]) -> None:
    """Refuse a loop the runner does not run: a body node split other than its loop, or a carried input no node reads.

    Raises:
        NotRunYet: naming the first such loop.
    """
    outer = node_splits(graph)
    for loop in (n for n in graph.nodes if isinstance(n, LoopNode)):
        prefix = loop.id + PATH_SEPARATOR
        for leaf in (n.id for n in flat.nodes if n.id.startswith(prefix)):
            if axes[leaf] != outer[loop.id]:
                raise NotRunYet(
                    leaf, f"a loop body node split over {list(axes[leaf])}, not its loop's {outer[loop.id]}"
                )
        read = {split(e.source)[1] for e in loop.body.edges if split(e.source)[0] == INPUT}
        unread = sorted(set(loop.carry) - read)
        if unread:
            raise NotRunYet(loop.id, f"a carry into inputs {unread}, which no node of the body reads")


def _check_routes(graph: Graph, flat: LeafGraph, axes: Mapping[str, tuple[str, ...]]) -> None:
    """Refuse a route whose splits do not pair.

    That is a gate split other than its branch node's split or a prefix of it, and a read of a route's output under
    `over`. A branch node's split is that of its reads, its gates aside.

    Raises:
        NotRunYet: naming the first such node.
    """
    routes = {n.id for n in graph.nodes if isinstance(n, RouteNode)}
    for e in graph.edges:
        target = next((n for n in graph.nodes if n.id == split(e.target)[0]), None)
        if split(e.source)[0] in routes and target is not None and target.over is not None:
            raise NotRunYet(target.id, f"a read of route output {e.source} under over={target.over!r}")
    own = node_splits(replace(flat, nodes=tuple(replace(leaf, gates=()) for leaf in flat.nodes)))
    for leaf in flat.nodes:
        for gate in leaf.gates:
            held = axes[split(gate)[0]]
            if own[leaf.id][: len(held)] != held:
                raise NotRunYet(
                    leaf.id, f"a route gate {gate} split over {list(held)}, not a prefix of {list(own[leaf.id])}"
                )


def _check_groups(graph: Graph, axes: Mapping[str, tuple[str, ...]]) -> None:
    """Refuse a read the runner does not run next to an `over` node.

    That is a pipeline or loop reading an `over` node or read by one, an `over` node fed by a graph input's `map` or a
    `collect` edge, and the leaf reads `_check_group_reads` refuses.

    Raises:
        NotRunYet: naming the first such read.
    """
    over = {n.id: n.over for n in graph.nodes if n.over is not None}
    nested = {n.id: n.kind for n in graph.nodes if isinstance(n, (PipelineNode, LoopNode))}
    for e in graph.edges:
        target, source = split(e.target)[0], split(e.source)[0]
        if source in over and target in nested:
            raise NotRunYet(target, f"a {e.kind} read of {e.source}, which runs per {over[source]} group")
        key = over.get(target)
        if key is None:
            continue
        if source in nested:
            raise NotRunYet(target, f"a read of {nested[source]} output {e.source} under over={key!r}")
        if (source == INPUT and e.kind == "map") or e.kind == "collect":
            raise NotRunYet(target, f"a {e.kind} of {e.source} under over={key!r}")
    _check_group_reads(leaf_graph(graph), axes)


def _check_group_reads(flat: LeafGraph, axes: Mapping[str, tuple[str, ...]]) -> None:
    """Refuse a gather of a node per group, and a per-record or per-element read of one.

    Raises:
        NotRunYet: naming the first such read.
    """
    for leaf in flat.edges:
        target, source = split(leaf.target)[0], split(leaf.source)[0]
        key = group_key(axes.get(source, ()))
        if key is not None and leaf.kind == "gather":
            raise NotRunYet(target, f"a gather read of {leaf.source}, which runs per {key} group")
        if key is not None and group_key(axes[target]) is None and axes[target]:
            raise NotRunYet(target, f"a per-record read of {leaf.source}, which runs per {key} group")


def output_issues(graph: Graph) -> list[GraphIssue]:
    """Return an `output_per_element` issue for each output of the root graph `graph` whose node splits per element."""
    axes = node_splits(graph)
    return [
        GraphIssue(
            code="output_per_element",
            node=node,
            port=port,
            message=f"output {name!r} runs per element; gather it to read it",
        )
        for name, ref in graph.outputs.items()
        for node, port in [split(ref)]
        if any(map(element_axis, axes.get(node, ())))
    ]


def record_groups(graph: Graph, manifest: InputManifest) -> dict[str, tuple[tuple[int, ...], ...]]:
    """Return, per key an `over` node of `graph` groups by, the rows of `manifest` in each group, by sorted key value.

    Raises:
        NotRunYet: a record holds no value of the key.
    """
    found: dict[str, dict[str, list[int]]] = {}
    for node in graph.nodes:
        if node.over is None or node.over in found:
            continue
        groups = found[node.over] = {}
        for row, record in enumerate(manifest.rows):
            if node.over not in record.entities:
                raise NotRunYet(node.id, f"over={node.over!r}, and record {record.id!r} holds no {node.over!r}")
            groups.setdefault(record.entities[node.over], []).append(row)
    return {key: tuple(tuple(rows[v]) for v in sorted(rows)) for key, rows in found.items()}


def _check_hoisted(graph: Graph, axes: Mapping[str, tuple[str, ...]]) -> None:
    """Refuse a pipeline whose nodes read both a split node it runs beside (`hoisted_nodes`) and a per-record input.

    Raises:
        NotRunYet: naming the first such pipeline.
    """
    for pipeline, hoisted in hoisted_nodes(graph).items():
        inner = next(n for n in graph.nodes if n.id == pipeline)
        assert isinstance(inner, PipelineNode)
        held = [e for e in inner.graph.edges if split(e.target)[0] not in hoisted]
        beside = [
            e.source
            for e in held
            if split(e.source)[0] in hoisted and axes[f"{pipeline}{PATH_SEPARATOR}{split(e.source)[0]}"]
        ]
        ports = {split(e.source)[1] for e in held if split(e.source)[0] == INPUT}
        fed = [e for e in graph.edges if e.kind == "map" and split(e.source)[0] == INPUT]
        records = sorted(
            split(e.target)[1] for e in fed if split(e.target)[0] == pipeline and split(e.target)[1] in ports
        )
        if beside and records:
            raise NotRunYet(
                pipeline,
                f"a read of {beside[0]}, split less than the pipeline, beside its per-record input {records[0]!r}",
            )


def _check_element_splits(graph: LeafGraph, axes: Mapping[str, tuple[str, ...]]) -> set[str]:
    """Return the element splits of `graph`; refuse any but one `map`, from a node not split per element.

    Raises:
        NotRunYet: naming the first such element split.
    """
    element_splits = {split(e.target)[0] for e in graph.edges if e.kind == "map" and split(e.source)[0] != INPUT}
    for node in (n.id for n in graph.nodes if n.id in element_splits):
        maps = [e for e in graph.edges if e.kind == "map" and split(e.target)[0] == node]
        if len(maps) != 1 or any(map(element_axis, axes.get(split(maps[0].source)[0], ()))):
            over = ", ".join(f"{e.source} -> {e.target}" for e in maps)
            raise NotRunYet(
                node, f"an element split over {over}; one runs over one list of a node not split per element"
            )
    return element_splits


class InvalidGraph(ValueError):
    """A graph `validate` finds issues in; `issues` holds them."""

    def __init__(self, issues: list[GraphIssue]) -> None:
        """Hold `issues` and name each in the message."""
        super().__init__("; ".join(i.message for i in issues))
        self.issues = issues


def one_node_graph(call: TaskCall, registry: Registry, *, every_port: bool = False) -> Graph:
    """Return the one-node graph of `call`: its first input port mapped over the record list, the rest per record.

    The node is `call`; the graph input of the first declared input port is `list[T]` and joined by a `map` edge,
    every other is `T` and joined by a plain edge, and each output port is a graph output of the same name. With
    `every_port`, every input port is a `list[T]` joined by a `map` edge, so each record binds every port. `T` is the
    port's declared type: a port that takes a list is given one list per record. The
    node holds the call's params, its per-backend `backend_params` and its model reference as given.
    """
    spec = registry.spec(call.task)
    ports = list(spec.inputs.items())
    for port, kind in ports:
        if list_item(list_item(kind) or "") is not None:
            raise ValueError(f"task {spec.name!r} input {port!r} is a {kind}; a call or .map gives one level of list")
    mapped = [every_port or i == 0 for i in range(len(ports))]
    inputs = {port: f"list[{kind}]" if m else kind for m, (port, kind) in zip(mapped, ports, strict=True)}
    edges = tuple(
        Edge(source=f"input.{port}", target=f"{CALL_NODE}.{port}", kind="map" if m else "plain")
        for m, (port, _) in zip(mapped, ports, strict=True)
    )
    node = task_node(
        CALL_NODE,
        task=call.task,
        task_version=call.task_version,
        params=call.params,
        backend_params=call.backend_params,
        model=call.model,
    )
    outputs = {port: f"{CALL_NODE}.{port}" for port in spec.outputs}
    return Graph(inputs=inputs, nodes=(node,), edges=edges, outputs=outputs, built=BuiltWith(name=spec.name))


def _completed(graph: Graph, registry: Registry) -> Graph:
    """Return `graph` with each task node's params, at every level, validated and completed with their defaults.

    Every `backend_params` entry is validated too, and kept as given.

    Raises:
        pydantic.ValidationError, InconsistentInputs: as `TaskCall.parse_params`.
        BackendParamsMismatch: as `check_backend_params`.
    """

    def completed(n: TaskNode) -> TaskNode:
        params = TaskCall.parse_params(n.task, n.params, registry)
        check_backend_params(n, registry)
        return n.model_copy(update={"params": params.model_dump(mode="json")})

    return map_tasks(graph, completed)


def _pinned(
    spec: TaskSpec, node: TaskNode, catalogue: Catalogue, resolver: Resolver, admit: Callable[[ModelRef], None] | None
) -> ResolvedModel | None:
    """Return the node's model pinned: a hub model's reference names the commit its identity is.

    Raises:
        UnpinnedModel: the model's identity does not pin its weights.
    """
    ref = None if node.model is None else ModelRef.parse(node.model)
    model, _ = pin_model(spec.name, ref, catalogue, resolver=resolver, admit=admit)
    if model is None:
        return None
    model.key_identity()
    if model.ref.source != "hf":
        return model
    ref = ModelRef(source="hf", id=model.ref.id, ref=model.identity)
    return ResolvedModel(ref=ref, identity=model.identity, license=model.license)


def plan_absent(logical: LogicalPlan) -> dict[str, Absent]:
    """Return each node of `logical` absent at plan time, by path.

    A node is `UNFITTED` when a fitted slice it reads holds None at or under its path, so is keyed as None
    (`keyed_value`).
    """
    unfitted = slice_identity(None)
    return {
        path: UNFITTED
        for path, slices in logical.profile_slices.items()
        if any(name.startswith(FITTED_SLICE) and found == unfitted for name, found in slices.items())
    }


@dataclass(frozen=True)
class Resolved:
    """A resolved plan with what it runs over: its input manifest, input sources, live values and slice values.

    `slice_values` maps each task node to the value of each profile slice it declares, by resolved name; `given` says
    what each input is, by identity.
    """

    logical: LogicalPlan
    manifest: InputManifest
    sources: Mapping[str, Any]
    live: Mapping[InputIdentity, object]
    slice_values: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    given: ClocksGiven = field(default_factory=dict)


def resolve(  # noqa: PLR0913 - the target and records, then keyword-only resolution inputs
    target: Graph | TaskCall,
    dataset: Dataset | None,
    *,
    config: RunConfig,
    dataset_profile: DatasetProfile | None = None,
    bind: Mapping[str, str] | None = None,
    inputs: Mapping[str, object] | None = None,
    resolver: Resolver = PROCESS_RESOLVER,
    admit: Callable[[ModelRef], None] | None = None,
    allow_ignored: bool = False,
) -> tuple[LogicalPlan, InputManifest]:
    """Return the logical plan of `target` over `dataset`, and the input manifest whose digest it holds.

    See `resolve_bound`, which also returns the input sources.
    """
    found = resolve_bound(
        target,
        dataset,
        config=config,
        dataset_profile=dataset_profile,
        bind=bind,
        inputs=inputs,
        resolver=resolver,
        admit=admit,
        allow_ignored=allow_ignored,
    )
    return found.logical, found.manifest


def resolve_bound(  # noqa: PLR0913 - as `resolve`
    target: Graph | TaskCall,
    dataset: Dataset | None,
    *,
    config: RunConfig,
    dataset_profile: DatasetProfile | None = None,
    bind: Mapping[str, str] | None = None,
    inputs: Mapping[str, object] | None = None,
    resolver: Resolver = PROCESS_RESOLVER,
    admit: Callable[[ModelRef], None] | None = None,
    allow_ignored: bool = False,
    open_stored: OpenStored | None = None,
) -> Resolved:
    """Return the logical plan of `target` over `dataset`, its input manifest and the sources of its inputs.

    A task call becomes `one_node_graph`; without a dataset its own inputs are the one record, `call`. Each node's
    params are completed with their declared defaults. Each node's model is the catalogue's pin, or `resolve()`d
    through `resolver` once `admit` (a source allowlist, raising to refuse) accepts its reference; a node naming none
    takes the task's catalogue default. Each node's declared profile slices, their `{param}` parts filled from its
    params, are cut from `config.settings` and `dataset_profile` (`keys.profile_slices`). Over a dataset each
    `list[T]` input fed only by `map` edges is bound from every record, zipped by record, and `bind` maps such an
    input to the record input it reads
    (`build_manifest`), or the one such input named for no record input binds to the records' single input
    (`record_bind`, recorded in the plan's `bind`); every other input is broadcast to every element, its one value
    given in `inputs`. The plan's reuse policy is `config.reuse`. Models and slices are resolved before any input is
    read.

    Raises:
        IgnoredInputs: `dataset.ignored` holds a `DATA_LOSS` reason and `allow_ignored` is False.
        InvalidGraph: the graph has issues against the packaged registry, has an output run per element
            (`output_issues`), or groups by a key that is not one of the dataset's entities.
        NotRunYet: the graph uses a construct the runner does not run yet (`check_runnable`), or a record holds no
            value of a key an `over` node groups by (`record_groups`).
        RecordBinding: over a dataset, no input is a record list fed only by `map` edges, a list is fed by both
            kinds, `inputs` does not give exactly the broadcast inputs, or `bind` names another input.
        ValueError: the records do not bind the graph's inputs, a call over a dataset gives inputs itself, or `bind`
            or `inputs` is given without a dataset.
        MissingProfileSlice: a declared profile slice is absent.
        BackendParamsMismatch: a `backend_params` entry its own backend rejects, whether or not that backend runs, or
            one naming a backend the task does not declare.
        UnpinnedModel, RevisionResolutionError, ModelResolutionError: a model cannot be pinned; or what `admit` raises.
    """
    if dataset is not None and not allow_ignored:
        if lost := {r: p for r, p in dataset.ignored.items() if r in DATA_LOSS}:
            raise IgnoredInputs(lost)
    registry, catalogue = packaged().registry, packaged().catalogue
    call = target if isinstance(target, TaskCall) else None
    spec = None if call is None else registry.spec(call.task)
    graph = one_node_graph(target, registry) if isinstance(target, TaskCall) else target
    issues = validate(graph, registry) + output_issues(graph)
    if dataset is not None and next(iter(dataset.records()), None) is not None:  # no record, no entity to check
        issues += grouping_issues(graph, dataset.entities())
    if issues:
        raise InvalidGraph(issues)
    check_runnable(graph)
    graph = _completed(graph, registry)
    leaves = leaf_graph(graph)
    nodes = leaves.nodes
    specs = {n.id: registry.spec(n.task) for n in nodes}
    models = {n.id: _pinned(specs[n.id], n.node, catalogue, resolver, admit) for n in nodes}
    values = {n.id: declared_slices(specs[n.id], config.settings, dataset_profile, n.node.params) for n in nodes}
    slices = {node: slice_identities(cut) for node, cut in values.items()}
    manifest, sources, live, bound, given = bind_manifest(
        *(graph, dataset, call, spec, bind or {}, inputs or {}),
        accepting=accepting_inputs(leaves, specs),
        placed=placed_inputs(leaves, specs),
        optional=optional_inputs(graph, registry),
        open_stored=open_stored,
    )
    record_groups(graph, manifest)
    plan = LogicalPlan(
        graph=graph,
        models=models,
        profile_slices=slices,
        manifest_digest=manifest.digest(),
        bind=bound,
        reuse=config.reuse,
    )
    return Resolved(plan, manifest, sources, live, {node: thawed(dict(cut)) for node, cut in values.items()}, given)


@dataclass(frozen=True)
class _Reading:
    """What a plan is read against: the measures, the store, the bound inputs (or why not) and the unit resolvers."""

    source: MeasureSource
    store: Any
    work: Path
    bound: Mapping[InputIdentity, object] | None
    unbound: str
    resolver: Any
    resolve: "Callable[[str], MeasureUnit | Unresolved]"
    roots: Any


@dataclass(frozen=True)
class _UnitReads:
    """What a node's unit is read through: the measures source, the roots, the resolver and the unit of a node."""

    source: MeasureSource
    roots: Any
    resolver: Any
    resolve: "Callable[[str], MeasureUnit | Unresolved]"


@dataclass(frozen=True)
class _NodeRead:
    """One node as read: its placement, estimate, lengths, why it has no estimate, its unit's label."""

    placed: NodePlacement
    estimate: Estimate | None
    work: LengthProfile | None
    why: str
    label: str | None


@dataclass(frozen=True)
class PlannedModel:
    """A model a plan runs: its pinned reference, the node, task and backend that run it, and its `role`.

    `role` is None for the model of the node's call, and names the companion for one the backend loads by itself.
    """

    ref: ModelRef
    node: str
    task: str
    backend: str
    role: str | None = None


@dataclass(frozen=True)
class Plan:
    """A placed plan: the logical plan and its manifest, its placement, and its hash, the run id (`plan_hash`).

    Beside the documents it holds what running it needs, none of which is part of its identity: the execution
    profile and run config it was placed under, the sources its inputs are read from (`_manifest`), the values
    of the inputs given as objects (`live`), which only this process holds, the stored output each of them is in a
    direct call, by port, where that is known (`origins`), and the values of the profile slices its nodes declare
    (`slice_values`, each held by the identity in `logical`). The explicit placement values
    (`overrides`) and the site's placement hook (`hook`, a callable or its `module:callable` path) are not part of its
    identity either; the pool's `Placer` resolves them with the profile's. A plan made on a session or with a store
    holds its result store (`store`) and run root (`run_root`), which `run`, `explain` and `placement_request` use by
    default (`roots`).
    """

    logical: LogicalPlan
    manifest: InputManifest
    placement: PlanPlacement
    hash: str
    execution: ExecutionProfile | None = field(default=None, compare=False, repr=False)
    config: RunConfig | None = field(default=None, compare=False, repr=False)
    sources: Mapping[str, Any] = field(default_factory=dict, compare=False, repr=False)
    live: Mapping[InputIdentity, object] = field(default_factory=dict, compare=False, repr=False)
    origins: "Mapping[str, UpstreamRef]" = field(default_factory=dict, compare=False, repr=False)
    slice_values: Mapping[str, Mapping[str, Any]] = field(default_factory=dict, compare=False, repr=False)
    overrides: Mapping[str, PlacementValues] = field(default_factory=dict, compare=False, repr=False)
    hook: PlacementHook | str | None = field(default=None, compare=False, repr=False)
    store: Path | None = field(default=None, compare=False, repr=False)
    run_root: Path | None = field(default=None, compare=False, repr=False)
    ignored: Mapping[IgnoredReason, tuple[str, ...]] = field(default_factory=dict, compare=False)

    @functools.cached_property
    def absent(self) -> Mapping[str, Absent]:
        """The `Absent` of each node absent at plan time, by path (`plan_absent`); pydra completes its jobs absent."""
        return plan_absent(self.logical)

    @functools.cached_property
    def not_given(self) -> dict[str, tuple[str, ...]]:
        """The ids of the records without each optional graph input (`optional_inputs`), by input, in order."""
        optional = sorted(optional_inputs(self.logical.graph, packaged().registry))
        return {name: tuple(r.id for r in self.manifest.rows if name not in r.inputs) for name in optional}

    @property
    def groups(self) -> dict[str, tuple[tuple[int, ...], ...]]:
        """Return the record rows of each group, per key an `over` node groups by (`record_groups`)."""
        return record_groups(self.logical.graph, self.manifest)

    @property
    def graph(self) -> LeafGraph:
        """Return the plan's graph with its pipelines inlined (`leaf_graph`): the task nodes it runs, by path."""
        return leaf_graph(self.logical.graph)

    @property
    def _run_config(self) -> RunConfig:
        return self.config if self.config is not None else RunConfig()

    @functools.cached_property
    def refusals(self) -> tuple[Refusal, ...]:
        """What the plan's license policy refuses, so that running it raises `LicenseRefused`; empty when nothing is."""
        return plan_refusals(self._run_config.license_policy, self.logical, self.placement)

    @property
    def refusal_text(self) -> str:
        """What the plan's license policy refuses, a line each, then the setting that allows it; else empty."""
        return refusal_text(self._run_config, self.refusals)

    def refuse_unlicensed(self) -> None:
        """Raise `LicenseRefused` when the plan's license policy refuses a model or tool it uses."""
        refuse(self._run_config, self.refusals)

    @property
    def missing_text(self) -> str:
        """What this plan needs that is not on this computer when it runs offline, and how to fetch it; else empty."""
        return "" if self.execution is None else missing_text(self, self.execution)

    def model_refs(self) -> tuple["PlannedModel", ...]:
        """Return each pinned model each node runs, in graph order: its own, if any, then its backend's companions.

        Raises:
            ValueError: the placement was written before it recorded companion models.
        """
        found = []
        for node in self.graph.nodes:
            placed, own = self.placement.nodes[node.id], self.logical.models[node.id]
            if placed.companions is None:
                raise ValueError(
                    f"companion models not recorded in the placement of node {node.id!r}; make the plan again"
                )
            refs: dict[str | None, ModelRef] = {} if own is None else {None: own.ref}
            refs |= {role: ModelRef.parse(text) for role, text in placed.companions.items()}
            found += [PlannedModel(ref, node.id, node.task, placed.backend, role) for role, ref in refs.items()]
        return tuple(found)

    def roots(self, store: Path | None = None, run_root: Path | None = None) -> tuple[Path | None, Path | None]:
        """Return the roots of the result store and of the run directory, each None for the cache's.

        `store` and `run_root` win over the plan's; a store given alone holds the run directory (`chosen_roots`).
        """
        from senselab_core.runtime.execution.events import chosen_roots  # noqa: PLC0415 - execution imports the planner

        if store is not None:
            return chosen_roots(store, run_root)
        return self.store, self.run_root if run_root is None else run_root

    def run(self, session: Any = None, *, store: Path | None = None) -> "Run":  # noqa: ANN401 - a PoolSession
        """Start this plan on a warm pool and return its `Run`, which runs in the background (`run.start`).

        `session` is a `PoolSession` its caller owns; with none, the run uses the process's default session for the
        plan's profile and store (`default_session`). `store` is the root of the result store the run's results go to
        and are read from, by default the plan's; the run directory is in it too, unless a session keeps it.

        Raises:
            ValueError: as `run.start`.
        """
        from senselab_core.runtime.execution.run import start  # noqa: PLC0415 - run imports this module

        return start(self, session, store=store)

    def explain(  # noqa: PLR0913 - what a plan is read against: its measures, units, lengths, hardware and store
        self,
        *,
        measures: MeasureSource | None = None,
        units: "Callable[[str], MeasureUnit | Unresolved] | None" = None,
        lengths: Mapping[str, LengthProfile] | None = None,
        hardware: HardwareInfo | None = None,
        store: Path | None = None,
        values: Mapping[InputIdentity, object] | None = None,
        root: Path | None = None,
    ) -> str:
        """Return, per node, the backend, stack, env, device, batch, resource class, partition, licenses and reason.

        The first lines give the plan hash, the envs to build and the cost, naming what is unmeasured. With the plan's
        profile, each node also gets its unit's digest label (`units`, by default the resolver over the env record
        and the hardware index, `UnitResolver`), then the wall time, GPU hours and peak memory `size` gives it from
        the estimate `measures` (by default the profile's roots) reads for that unit, never a
        probe, a download or a worker start, over `lengths[node]` or, with `values`, the lengths of the node's jobs.
        Each figure is labelled `measured` with its source or `unmeasured` with the reason the unit or estimate is
        missing, and a flag marks a batch-1 request over the class's memory cap. Each resource class says how many
        jobs the result store at `store` (by default the one a run uses, `roots`) would serve, how many it
        would compute, and which nodes are deferred, as pydra's `GraphRunner.plan` reads them (`store_counts`),
        its work under the run directory below `root` (`run_dir_of`; a session's `run_root`); `values` default to the
        plan's inputs bound from their sources. Inputs that cannot be bound, or a store that cannot be read without
        pydra, leave the counts undetermined, with the reason. The last lines name where measures are written and the
        waits on another run. Which class a node runs on is the pool's placement, made when its jobs are submitted.

        Raises:
            As `store_counts`.
        """
        said = functools.partial(
            explain,
            *(self.hash, self.logical, self.placement),
            absent=self.absent,
            ignored=self.ignored,
            empty=not self.manifest.rows,
            not_given=not_given_lines(self.not_given, len(self.manifest.rows)),
            refused=self.refusal_text,
        )
        profile = self.execution
        if profile is None:
            return said()
        from senselab_core.runtime.execution import plan_walk  # noqa: PLC0415 - plan_walk imports this module

        reading = self._reading(profile, measures, units, hardware, values, (store, root))
        estimates = self._estimates(reading)
        sizing = {}
        for node_id, read in self._read_nodes(reading, lengths, estimates).items():
            sizing[node_id] = node_sizing(
                self.placement.nodes[node_id],
                profile,
                read.estimate,
                read.work,
                hardware,
                why_no_estimate=read.why,
                unit_label=read.label,
                why_no_lengths=f"lengths unknown: {reading.unbound}" if reading.unbound else None,
            )
        found, bound, unbound, resolver = reading.store, reading.bound, reading.unbound, reading.resolver
        run = self.config if self.config is not None else RunConfig()
        unread = "the result store is read through pydra, which is not installed"
        counted = (
            undetermined_lines(self.placement, unbound if bound is None else unread)
            if bound is None or found is None
            else store_lines(
                plan_walk.store_counts(
                    self, bound, store=found, work=reading.work, run=run, profile=profile, envs=resolver.envs
                )
            )
        )
        return said(sizing=sizing, footer=[*counted, *waits(profile)], missing=self.missing_text)

    def _reading(  # noqa: PLR0913 - what a plan is read against
        self,
        profile: ExecutionProfile,
        measures: MeasureSource | None,
        units: "Callable[[str], MeasureUnit | Unresolved] | None",
        hardware: HardwareInfo | None,
        values: Mapping[InputIdentity, object] | None,
        roots: tuple[Path | None, Path | None],
    ) -> "_Reading":
        """Return what `explain` and `placement_request` read a plan against: measures, inputs, store and units.

        `roots` are the store's root and the run directory's (`run_dir_of`), each None for the one a run uses. The
        store is opened only where pydra is installed; without it, nothing is read from one (`store` is None).
        """
        from senselab_core.runtime.execution.events import run_dir_of  # noqa: PLC0415 - as above
        from senselab_core.runtime.execution.run import (  # noqa: PLC0415 - run imports this module
            InputChanged,
            InputsUnavailable,
            SourcesUnrecorded,
            bind_sources,
            results_root,
        )

        unit_reads = self._unit_reads(profile, measures, units, hardware)
        bound, unbound = values, ""
        if bound is None:
            try:
                bound = bind_sources(self)
            except (InputChanged, InputsUnavailable, SourcesUnrecorded) as err:
                unbound = str(err)
        from senselab_core.runtime.execution.portable import open_store  # noqa: PLC0415 - as above

        chosen, root = self.roots(*roots)
        store = chosen or results_root()
        work = run_dir_of(self.hash, root) / "private" / "work"
        return _Reading(
            unit_reads.source,
            open_store(store, work, run_root=root),
            work,
            bound,
            unbound,
            unit_reads.resolver,
            unit_reads.resolve,
            unit_reads.roots,
        )

    def _unit_reads(
        self,
        profile: ExecutionProfile,
        measures: MeasureSource | None,
        units: "Callable[[str], MeasureUnit | Unresolved] | None",
        hardware: HardwareInfo | None,
    ) -> "_UnitReads":
        """Return the measures, roots and unit resolvers a plan's nodes are read through."""
        from senselab_core.runtime.execution import plan_reads  # noqa: PLC0415 - plan_reads imports this module
        from senselab_core.runtime.units import (  # noqa: PLC0415 - units imports the executor, which imports this module
            UnitResolver,
            default_measures,
            measure_roots,
        )

        roots = measure_roots(profile)
        source = measures if measures is not None else default_measures(profile, roots)
        resolver = UnitResolver(profile, roots, hardware)
        return _UnitReads(source, roots, resolver, units or plan_reads.unit_of_node(self, resolver))

    def _estimates(
        self, reading: "_Reading | _UnitReads"
    ) -> "dict[str, tuple[MeasureUnit | Unresolved, Estimate | None]]":
        """Return each node's unit and the estimate its measures give, read once, never probed."""
        from senselab_core.runtime.units import Unresolved  # noqa: PLC0415 - units imports the executor

        found: dict[str, tuple[MeasureUnit | Unresolved, Estimate | None]] = {}
        for node_id in self.placement.nodes:
            unit = reading.resolve(node_id)
            found[node_id] = (unit, None if isinstance(unit, Unresolved) else reading.source.get(unit))
        return found

    def _read_nodes(
        self,
        reading: "_Reading",
        lengths: Mapping[str, LengthProfile] | None,
        estimates: "Mapping[str, tuple[MeasureUnit | Unresolved, Estimate | None]] | None" = None,
    ) -> "dict[str, _NodeRead]":
        """Return each node's unit, estimate, and lengths, read, never probed.

        `estimates` are what `_estimates` read, when the caller has them.
        """
        from senselab_core.runtime.execution import plan_reads  # noqa: PLC0415 - plan_reads imports this module
        from senselab_core.runtime.units import Unresolved  # noqa: PLC0415 - units imports the executor

        read = self._estimates(reading) if estimates is None else estimates
        found = {}
        for node_id, placed in self.placement.nodes.items():
            unit, estimate = read[node_id]
            work = (lengths or {}).get(node_id)
            if work is None and estimate is not None:
                work = plan_reads.node_work(self, node_id, reading.bound, estimate)
            found[node_id] = _NodeRead(
                placed,
                estimate,
                work,
                unit.reason if isinstance(unit, Unresolved) else "no estimate for its unit",
                None if isinstance(unit, Unresolved) else unit.label(),
            )
        return found

    def placement_request(  # noqa: PLR0913 - what a plan is read against, as `explain`
        self,
        *,
        measures: MeasureSource | None = None,
        units: "Callable[[str], MeasureUnit | Unresolved] | None" = None,
        lengths: Mapping[str, LengthProfile] | None = None,
        hardware: HardwareInfo | None = None,
        store: Path | None = None,
        values: Mapping[InputIdentity, object] | None = None,
        root: Path | None = None,
    ) -> PlacementRequest:
        """Return what each resource class of this plan needs, as `placement-request@1.0`: the figures `explain` prints.

        It is read as `explain` reads: from the measures that exist, never a probe, a download or a worker start,
        and each figure no measure supports is None and named as unmeasured with its reason.

        Raises:
            ValueError: the plan holds no execution profile.
            PlacementAnswerRefused: an explicit placement value is refused.
            As `count_items`.
        """
        profile = self.execution
        if profile is None:
            raise ValueError("a plan without its execution profile has no placement request")
        reading = self._reading(profile, measures, units, hardware, values, (store, root))
        sized: dict[str, list[NodeSized]] = {}
        for node_id, read in self._read_nodes(reading, lengths).items():
            sized.setdefault(read.placed.resource_class, []).append(
                sized_node(
                    read.placed,
                    profile,
                    read.estimate,
                    read.work,
                    hardware,
                    why_no_estimate=read.why,
                    why_no_lengths=f"lengths unknown: {reading.unbound}" if reading.unbound else None,
                )
            )
        current = current_values(profile.resource_classes, self.overrides)
        return PlacementRequest(
            classes=tuple(class_needs(name, profile, current[name], nodes) for name, nodes in sorted(sized.items()))
        )


def plan(  # noqa: PLR0913 - the target and records, then keyword-only run inputs
    target: Graph | TaskCall,
    dataset: Dataset | None = None,
    *,
    config: RunConfig | None = None,
    dataset_profile: DatasetProfile | None = None,
    execution: ExecutionProfile | None = None,
    bind: Mapping[str, str] | None = None,
    inputs: Mapping[str, object] | None = None,
    hardware: HardwareInfo | None = None,
    resolver: Resolver | None = None,
    placement: Mapping[str, Any] | Path | str | None = None,
    placement_hook: PlacementHook | str | None = None,
    session: Any = None,  # noqa: ANN401 - a PoolSession
    store: Path | None = None,
    allow_ignored: bool = False,
) -> Plan:
    """Return `target` over `dataset` resolved (`resolve`) and placed under `execution` on this host (`place`).

    Models are resolved through `resolver` (`None`: the process resolver under the profile's network policy) and
    the profile's source allowlist. `None` means `RunConfig()`, the `laptop` profile and this host's probed hardware
    (`host_hardware`). `placement` gives explicit values per resource class (`partition`, `time_s`, `max_workers`,
    `exclude`), a mapping or a YAML file, layered over the profile's; `placement_hook` is the site's hook, a callable
    or its `module:callable` path, and replaces the profile's `substrate.placement_hook`. The hook is called when a
    run submits workers, never here. `session` is the `PoolSession` the plan will run on: its store and run root are
    checked instead of the cache's (`check_storage_roots`), held by the plan, and the root of the default resolver's
    run manifest and model identities. `store`, with no session, is the root of the result store the plan will run on,
    which holds its run directory too. `allow_ignored` acknowledges the files of the dataset's source that may be
    data and are not records (`DATA_LOSS`); the plan holds every ignored file (`Plan.ignored`), outside its identity.
    A warning is logged when the Slurm job this process runs in already has too little time left to start a worker, and
    for each optional input that some records give and others do not (`Plan.not_given`).

    Raises:
        IgnoredInputs, InvalidGraph, NotRunYet, RecordBinding, ValueError, MissingProfileSlice, UnpinnedModel: as
            `resolve`.
        PlacementAnswerRefused: `placement` names no class of the profile or holds a refused value.
        UnlistedSource: a model's organisation is not an allowed source.
        BackendParamsMismatch, UnsupportedParams, NoBackend, NoDevice, LicenseConflict: as `place`.
        QosCapTooSmall: a resource class needs more CPUs than the substrate's QOS cap.
        UnsupportedInput: a call's input is a clip and its placed backend does not read clips (`clips.refuse_unread`).
        StorageUnsupported, LeaseBoundError: the store's or the run directory's root is refused (`check_storage_roots`).
    """
    config = config if config is not None else RunConfig()
    profile = execution if execution is not None else ExecutionProfile.load()
    from senselab_core.runtime.execution.events import chosen_roots  # noqa: PLC0415 - execution imports the planner
    from senselab_core.runtime.execution.stored_inputs import StoredInputs  # noqa: PLC0415 - as above
    from senselab_core.runtime.execution.warm import check_storage_roots  # noqa: PLC0415 - needs pydra

    store, root = chosen_roots(store, None, session)
    check_storage_roots(profile, store, root)
    if resolver is None:
        models = None if session is None else session.run_root
        resolver = replace(PROCESS_RESOLVER, network=profile.network, cache_root=models)
    catalogue = packaged().catalogue
    found = resolve_bound(
        target,
        dataset,
        config=config,
        dataset_profile=dataset_profile,
        bind=bind,
        inputs=inputs,
        resolver=resolver,
        admit=lambda ref: profile.check_source(ref, catalogue),
        allow_ignored=allow_ignored,
        open_stored=StoredInputs(store, config.identity_policy).open,
    )
    overrides = load_overrides(placement)
    placed = place(found.logical, profile, hardware or host_hardware(profile.sizing.device_query_s), config, overrides)
    if isinstance(target, TaskCall):
        [node] = placed.nodes.values()
        [backend] = [b for b in packaged().registry.backends(target.task) if b.name == node.backend]
        clips.refuse_unread(backend, target.inputs)
    _warn_too_short(profile, session)
    planned = Plan(
        logical=found.logical,
        manifest=found.manifest,
        placement=placed,
        hash=plan_hash(found.logical),
        execution=profile,
        config=config,
        sources=found.sources,
        live=found.live,
        slice_values=found.slice_values,
        overrides=overrides,
        hook=placement_hook,
        store=store,
        run_root=root,
        ignored={} if dataset is None else dict(dataset.ignored),
    )
    warn_partly_given(planned.not_given, len(planned.manifest.rows))
    return planned


def _warn_too_short(profile: ExecutionProfile, session: Any) -> None:  # noqa: ANN401 - a PoolSession
    """Log a warning when this process's Slurm job already has too little time left to start a worker."""
    from senselab_core.runtime.execution.warm import HostWorkers, substrate_of  # noqa: PLC0415 - needs pydra

    substrate = substrate_of(profile) if session is None else session.pool.substrate
    if isinstance(substrate, HostWorkers) and (short := substrate.too_short(again=True)) is not None:
        logger.warning("%s; run it in a job with more time, or lower %s", short.why, short.setting)


def place(  # noqa: PLR0913 - the plan, profile, hardware and config, then the explicit values
    logical: LogicalPlan,
    profile: ExecutionProfile,
    hardware: HardwareInfo,
    config: RunConfig,
    overrides: Mapping[str, PlacementValues] | None = None,
) -> PlanPlacement:
    """Return the placement of `logical` under `profile` on `hardware`; it reads the plan and resolves nothing.

    A node's partition is its class's under the explicit `overrides` (`current_values`) layered over the profile.

    Each node is placed (`place_nodes`) with its placed backend's params validated, gets its license set
    (`node_licenses`). What the run config's license policy refuses is said by the plan (`Plan.refusals`), not refused
    here. The envs not yet built are named.

    Raises:
        UnlistedSource: a model or a companion is not from an allowed source.
        BackendParamsMismatch: a node's backend params name an undeclared backend, or its placed backend rejects them.
        NoBackend, NoDevice: no backend or resource class runs a node; the error names the node.
        UnsupportedParams: a node's param value its placed backend does not support; names the node.
        LicenseConflict: one subject reaches a node with two license records.
        QosCapTooSmall: a placed resource class needs more CPUs than the substrate's QOS CPU cap.
        PlacementAnswerRefused: `overrides` names no class of the profile or holds a refused value.
    """
    registry, catalogue = packaged().registry, packaged().catalogue
    placed = place_nodes(logical, profile, hardware, registry, catalogue)
    current = current_values(profile.resource_classes, overrides or {})
    placed = {n: replace(p, partition=current[p.resource_class].partition) for n, p in placed.items()}
    params = {
        n.id: registry.spec(n.task).params.model_validate(dict(n.params)) for n in leaf_graph(logical.graph).nodes
    }
    companions = {n: companion_models(p.backend, params[n], catalogue) for n, p in placed.items()}
    backends = {n: p.backend for n, p in placed.items()}
    check_companion_sources(profile, catalogue, backends, companions)
    licenses = node_licenses(logical, backends, companions, env_license)
    builds = sorted(
        {
            p.env()
            for p in placed.values()
            if p.backend.env.kind != "host" and not packaged().env_built(p.backend, profile, p.device)
        }
    )
    profile.check_qos_cap({n: p.resource_class for n, p in placed.items()})
    return PlanPlacement(
        profile_digest=profile.identity_digest(),
        nodes={n: p.record(params[n]) for n, p in placed.items()},
        env_builds=tuple(builds),
        licenses=licenses,
    )


class NoRun(FileNotFoundError):
    """No run of the plan hash is on disk: `<run root>/2x/runs/<plan hash>/plan.json` is absent."""


def resume(  # noqa: PLR0913 - the plan hash, then keyword-only run inputs
    plan_hash: str,
    *,
    execution: ExecutionProfile | str | None = None,
    store: Path | None = None,
    session: Any = None,  # noqa: ANN401 - a PoolSession
    config: RunConfig | None = None,
    hardware: HardwareInfo | None = None,
    placement: Mapping[str, Any] | Path | str | None = None,
    placement_hook: PlacementHook | str | None = None,
) -> "Run":
    """Start the run of `plan_hash` again from its run directory, as a new attempt under a fresh placement.

    The logical plan, input manifest and input sources are read from `plan.json` and `inputs.json`; the plan's
    pinned models are run as they are and no model reference is resolved. The plan is placed (`place`) under
    `execution` (a profile, the name of a packaged one, or `None` for the packaged default) on `hardware` (`None`:
    this host, probed); every input is then bound again and checked against the manifest's identity, all before
    anything is written. The plan is started (`Plan.run`), the placement written to a new
    `placements/<attempt>.json`. The plan hash is unchanged; a node placed on another backend has another key and is
    computed again, and a job the store holds is served from it. `store` is the root of the store results are read
    and written in, which holds the run directory too; with none, that is in the cache, and the store is that of the
    run (`next_store`). `session` is as in `Plan.run`; the run directory is under its `run_root`.
    `config` defaults to `RunConfig()` under the plan's reuse policy and the license policy the run was started under;
    its license policy may not be laxer than the run's.
    `placement` and `placement_hook` are as in `plan`: a run a site refused continues from the store with
    corrected values.

    Raises:
        NoRun: no run of `plan_hash` is in the folder searched, which it names.
        ValueError: `plan.json` is not the plan `plan_hash` names, or `config` reuses under another policy.
        LaxerLicensePolicy: `config`'s license policy allows what the run's refuses.
        InputChanged: an input changed since the plan was made; it names every record, and nothing is written.
        InputsUnavailable: an input was held in memory by the process that planned the run.
        UnlistedSource, BackendParamsMismatch, UnsupportedParams, NoBackend, NoDevice, LicenseConflict: as `place`.
        LicenseRefused: as `run.start`.
    """
    from senselab_core.runtime.execution.events import (  # noqa: PLC0415 - execution imports the planner
        chosen_roots,
        run_dir_of,
    )
    from senselab_core.runtime.execution.run import (  # noqa: PLC0415 - as above
        Run,
        bind_sources,
        load_plan,
        next_store,
        start,
        stored_policy,
    )
    from senselab_core.runtime.execution.stored_inputs import reread  # noqa: PLC0415 - as above

    store, root = chosen_roots(store, None, session)
    run_dir = run_dir_of(plan_hash, root)
    try:
        stored = load_plan(run_dir)
    except FileNotFoundError as err:
        raise NoRun(f"there is no run of plan {plan_hash} in {run_dir.parent}; plan and run it first") from err
    if stored.hash != plan_hash or kernel_plan.plan_hash(stored.logical) != plan_hash:
        raise ValueError(f"the run directory of plan {plan_hash} holds another plan")
    if stored.manifest.digest() != stored.logical.manifest_digest:
        raise ValueError(f"the input manifest of plan {plan_hash} is not the one its plan holds")
    reuse, licensed = ReusePolicy(stored.logical.reuse), stored_policy(run_dir)
    config = config if config is not None else RunConfig(reuse=reuse, licenses=licensed)
    if config.reuse is not reuse:
        raise ValueError(f"plan {plan_hash} reuses under {reuse.value}, not {config.reuse.value}")
    if (laxer := laxer_than(config.licenses, licensed)) is not None:
        raise laxer
    profile = ExecutionProfile.load(execution) if isinstance(execution, str) else execution or ExecutionProfile.load()
    overrides = load_overrides(placement)
    with from_store():
        placed_at = place(
            stored.logical, profile, hardware or host_hardware(profile.sizing.device_query_s), config, overrides
        )
    if store is None:
        store, root = next_store(Run(run_dir)), cache_root()
    stored = replace(stored, sources=reread(stored, store, config.identity_policy))
    values = bind_sources(stored)
    placed = replace(
        stored,
        placement=placed_at,
        execution=profile,
        config=config,
        overrides=overrides,
        hook=placement_hook,
    )
    return start(placed, session, store=store, values=values, run_root=root)
