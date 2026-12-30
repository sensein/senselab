"""A placed plan compiled to a pydra workflow (`compile_plan`).

The workflow is a `records` node split over the manifest's rows, one node per graph node (a `map` edge reads the row,
so every mapped node shares the one record axis, and a node reads its stateful upstreams paired by state key, `paired`),
and, for each node a `gather` edge reads, a copy of it combined over its last split. Each task node is a compiled node
(`nodes`) and each pipeline node a nested workflow of them (`nodes.pipeline_class`), so pydra computes every job's
checksum from its record. An inner node split less than its pipeline (`hoisted_nodes`) runs beside it at the root. A
route's branch nodes run at the root, gated by pydra's `when=`/`unless=`, and each route output is pydra's `select(n)`.
"""

from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any

from senselab_core.kernel.absent import AbsentMode
from senselab_core.kernel.graph import (
    INPUT,
    PATH_SEPARATOR,
    Edge,
    Graph,
    Leaf,
    LeafEdge,
    LeafGraph,
    LoopNode,
    Node,
    PipelineNode,
    RouteNode,
    TaskNode,
    branches,
    element_axis,
    fan_out_issues,
    group_key,
    mapped_nodes,
    nested,
    node_splits,
    optional_ports,
    order,
    split,
)
from senselab_core.kernel.leaves import hoisted_nodes, leaf_graph, through
from senselab_core.kernel.rounds import ROUND, at_round, edges_into
from senselab_core.runtime.call import packaged
from senselab_core.runtime.execution.executor import GraphScope
from senselab_core.runtime.execution.nodes import (
    ELEMENTS,
    GRAPH_INPUT,
    PORT,
    RECORD_FIELD,
    RECORDS,
    SCALAR,
    InputRefs,
    KeyedLockUnreadable,
    NodeInputs,
    NodeOutputs,
    joined_ports,
    node_class,
    node_inputs,
    pipeline_class,
    plan_class,
    plan_config,
    port_input,
    records_class,
    row_inputs,
)
from senselab_core.runtime.planner import Plan, check_runnable
from senselab_core.vendor.pydra.compose import workflow
from senselab_core.vendor.pydra.compose.select import select
from senselab_core.vendor.pydra.engine.state import State
from senselab_core.vendor.pydra.engine.workflow import Workflow
from senselab_core.vendor.pydra.utils.general import get_fields
from senselab_core.vendor.pydra.utils.resources import ComputeResources

NODE = "n_"
"""The prefix of the pydra node of a graph node."""
GATHERED = "g_"
"""The prefix of the pydra node of a graph node's copy a `gather` edge reads."""
GROUPED = "o_"
"""The prefix of the pydra node of a graph node's copy an `over` node reads (`grouped_name`)."""
HOISTED = "-"
"""Joins a hoisted inner node's pipeline id to its own in its pydra node's name; no node id holds it."""
HOISTED_READ = "h_"
"""The prefix of a pipeline's input holding an output of one of its hoisted nodes."""
HELD_OUTPUT = "held"
"""The output of a pipeline whose outputs all come from hoisted nodes: its last own node's first, read by none."""
MERGED = "m_"
"""The prefix of the pydra `select(n)` node of a route's output (`merged_name`)."""
LISTED = "l_"
"""The prefix of the pydra `select(1)` node of a source's lists, one per record (`listed_name`)."""
EACH = "e_"
"""The prefix of the pydra `select(1)` node of the elements of a source's list, one per element (`each_name`)."""
ITEMS = "i_"
"""The prefix of the pydra `select(2)` node a gather of a second step per element reads (`items_name`)."""


@dataclass(frozen=True)
class Feed:
    """How one input port of a compiled node is fed: the graph edge and its source node (`input` for a graph input)."""

    port: str
    edge: Edge | LeafEdge
    source: str
    source_port: str


def _feeds(graph: Graph | LeafGraph, node: str) -> list[Feed]:
    edges: Sequence[Edge | LeafEdge] = (
        edges_into(graph, node)
        if isinstance(graph, LeafGraph)
        else [e for e in graph.edges if split(e.target)[0] == node]
    )
    return [Feed(split(e.target)[1], e, *split(e.source)) for e in edges]


def feeds(placed: Plan, node: str) -> list[Feed]:
    """Return how each input port of `node` (a path or a loop round's, `Plan.graph`) is fed, through any ports."""
    return _feeds(placed.graph, node)


def compile_plan(placed: Plan, refs: InputRefs) -> Any:  # noqa: ANN401 - a pydra workflow task
    """Return `placed` as a pydra workflow task of compiled nodes (`nodes.node_class`) and pipelines.

    Each graph input reads its reference in `refs` (`nodes.input_refs`).

    A node whose keyed env lock cannot be read is compiled unkeyed and its class holds the refusal as
    `senselab_refusal`: the driver fails its jobs with it, and every other node runs.

    A `map` edge from a graph input reads the `records` node's `input_<port>` output; a broadcast graph input is the
    one identity every row holds; a `map` edge from a node's list port is a split over that node's `elements_<port>`
    output; a node reads every stateful upstream paired by state key, beside its element field when it has one
    (`_wired`, `paired`); a `gather` edge reads a copy of its source combined over its last split (`_combined_over`).
    A pipeline node is a nested workflow taking its scope (`GraphScope` with its path) and its ports' references,
    whose outputs are its inner nodes' (`_Level`); an inner node split less than its pipeline is added beside it, and
    the pipeline reads its outputs as inputs paired by state key. A route's branch nodes are added at the root at
    their paths, case `k`'s with `when=` its gate and `unless=` the earlier gates, `otherwise`'s with `unless=` every
    gate; each route output is `select(n)` over the gates and the branches' outputs (`merged_name`). Each task node
    carries its resource class as a routing tag.

    Raises:
        ValueError: the graph has a nested fan-out (`fan_out_issues`).
        NotRunYet: the graph uses a construct the runner does not run yet (`check_runnable`).
    """
    flat = placed.graph
    refused = fan_out_issues(flat)
    if refused:
        raise ValueError("; ".join(i.message for i in refused))
    check_runnable(placed.logical.graph)
    policy = plan_config(placed).identity_policy
    given: dict[str, NodeInputs] = {}
    unreadable: dict[str, KeyedLockUnreadable] = {}
    for n in flat.nodes:
        try:
            given[n.id] = node_inputs(placed, n.id, policy)
        except KeyedLockUnreadable as error:
            unreadable[n.id] = error
            given[n.id] = node_inputs(placed, n.id, policy.model_copy(update={"environment": {"*": "context"}}))
    classes = {n.id: node_class(placed, n.id, given[n.id]) for n in flat.nodes}
    for node, refusal in unreadable.items():
        classes[node].senselab_refusal = refusal
    root = placed.logical.graph
    registry = packaged().registry
    first = {n.id: f"{PORT}{NodeOutputs.of(registry.spec(n.task)).ports[0]}" for n in flat.nodes}
    nested_nodes = [n for n in root.nodes if isinstance(n, (PipelineNode, LoopNode))]
    first |= {n.id: f"{PORT}{min(branches(n)[0].outputs)}" for n in nested_nodes}
    flat_axes, axes = node_splits(flat), node_splits(root)
    positions = {k: _positions(groups) for k, groups in placed.groups.items()}
    compiled = _Compiled(placed, refs, classes, given, flat_axes, first, hoisted_nodes(root), positions)
    for pipeline in nested_nodes:
        compiled.pipelines[pipeline.id] = _pipeline_class(compiled, pipeline, len(axes[pipeline.id]))
    records = records_class(placed)
    mapped = bool(mapped_nodes(flat))
    at_root = {**flat_axes, **{n.id: axes[n.id] for n in root.nodes if not isinstance(n, TaskNode)}}

    def construct(scope: GraphScope, rows: list[int]) -> Any:  # noqa: ANN401 - the lazy outputs pydra reads
        level = _Level(compiled, root, "", at_root, None)
        if mapped:
            level.added[RECORDS] = workflow.add(records(scope=scope).split(row=rows), name=RECORDS)
        level.build()
        return tuple(level.first(n) for n in order(root))

    cls = plan_class(construct, order(root))
    cls.senselab_nested = tuple(compiled.nested)
    return cls(scope=GraphScope(plan_hash=placed.hash), rows=list(range(len(placed.manifest.rows))))


@contextmanager
def compiled_plan(placed: Plan, refs: InputRefs) -> Iterator[Any]:
    """Yield `compile_plan(placed, refs)`; after the block pydra keeps no workflow it constructed of the plan.

    pydra keeps each constructed workflow by its class, and with it the plan and its inputs. No other class is touched.
    """
    task = compile_plan(placed, refs)
    try:
        yield task
    finally:
        for cls in (type(task), *type(task).senselab_nested):
            Workflow.clear_cache(cls)


def paired(task: Any, upstream: Mapping[str, State]) -> Any:  # noqa: ANN401 - a pydra task
    """Return `task` paired by state key over its stateful `upstream` nodes, given as the pydra state of each.

    When all are split over the records alone, the splitter names one of them, and pydra reads the others at its
    elements, on one record axis. A splitter of them all, or none for a list of them, holds that axis once per
    upstream, and pydra expands no reader of such a node per element.
    """
    names = tuple(f"_{u}" for u in sorted(upstream))
    return task.split(names[0] if _of_records(upstream) else names) if len(names) > 1 else task


def _of_records(states: Mapping[str, State]) -> bool:
    """Return whether each of `states`, by node, is a split over the records alone, with no gather or group before it.

    Each node before them is looked at once, whatever number of nodes read it.
    """
    seen, left = set(states), list(states.values())
    while left:
        state = left.pop()
        if state.splitter_rpn != [f"{RECORDS}.{RECORD_FIELD}"] or state.combiner:
            return False
        before = {name: held for name, (held, _) in state.other_states.items() if name not in seen}
        seen |= before.keys()
        left += before.values()
    return True


def _positions(groups: Sequence[Sequence[int]]) -> list[int]:
    """Return each record row's group in `groups` (the rows of each group), the `by` positions of pydra's combiner."""
    found = [0] * sum(map(len, groups))
    for group, rows in enumerate(groups):
        for row in rows:
            found[row] = group
    return found


def hoisted_paths(placed: Plan) -> frozenset[str]:
    """Return the path of each pipeline's inner node that runs beside it at the root (`hoisted_nodes`)."""
    found = hoisted_nodes(placed.logical.graph)
    return frozenset(f"{p}{PATH_SEPARATOR}{n}" for p, held in found.items() for n in held)


def node_name(node: str) -> str:
    """Return the pydra node of graph node `node`: an id at its level, or a hoisted node's path at the root."""
    return f"{NODE}{node.replace(PATH_SEPARATOR, HOISTED)}"


def gathered_name(node: str) -> str:
    """Return the pydra node of `node`'s copy a `gather` edge reads."""
    return f"{GATHERED}{node.replace(PATH_SEPARATOR, HOISTED)}"


def grouped_name(node: str, key: str, keys: Sequence[str]) -> str:
    """Return the pydra node of `node`'s copy grouped by `key`, one of the plan's grouping `keys`."""
    return f"{GROUPED}{list(keys).index(key)}{HOISTED}{node}"


def merged_name(route: str, port: str) -> str:
    """Return the pydra `select(n)` node of output `port` of route `route`."""
    return f"{MERGED}{route}{HOISTED}{port}"


def listed_name(node: str, port: str, key: str, keys: Sequence[str]) -> str:
    """Return the pydra node of `node`'s lists on output `port`, one per record, grouped by `key` of `keys`."""
    return f"{LISTED}{list(keys).index(key)}{HOISTED}{node}{HOISTED}{port}"


def each_name(node: str, port: str) -> str:
    """Return the pydra node of the elements of `node`'s list on output `port`, one per element."""
    return f"{EACH}{node.replace(PATH_SEPARATOR, HOISTED)}{HOISTED}{port}"


def items_name(node: str, port: str) -> str:
    """Return the pydra node of the values `node` gives on output `port` for the elements of a list, as one list."""
    return f"{ITEMS}{node.replace(PATH_SEPARATOR, HOISTED)}{HOISTED}{port}"


def passes(name: str) -> bool:
    """Whether the pydra node `name` gives its first value on as it is (`each_name`, `items_name`)."""
    return name.startswith((EACH, ITEMS))


def is_merge(task: object) -> bool:
    """Whether `task` is a pydra `select(n)` task: a route output's merge, or one of the other `select` nodes."""
    cases = sum(f.name.startswith("when_") for f in get_fields(task))
    return cases > 0 and type(task) is select(cases)


def own_outputs(placed: Plan, task: object, refs: InputRefs) -> dict[str, object]:
    """Return the outputs of `task`, a pydra node of no graph node, which the runner gives itself.

    A route's `select` gives what pydra's own function gives on its inputs; a `records` task its row's references
    in `refs`.
    """
    if not is_merge(task):
        return row_inputs(placed, int(task.row), refs)  # type: ignore[attr-defined]
    inputs = {f.name: getattr(task, f.name) for f in get_fields(task) if f.name != "function"}
    return {"out": task.function(**inputs)}  # type: ignore[attr-defined]


def record_elements(placed: Plan) -> dict[tuple[str, tuple[int, ...]], Collection[int]]:
    """Return the jobs known before any runs, in node order, each with its rows: one per record or group, or one.

    None is per element or of a loop's round.
    """
    graph = placed.graph
    axes = node_splits(graph)
    every = range(len(placed.manifest.rows))
    each = [(row,) for row in every]
    rows = {n: placed.groups[k] if (k := group_key(a)) is not None else each for n, a in axes.items()}
    return {
        (n, (i,) if axes[n] else ()): held
        for n in order(graph)
        if not any(map(element_axis, axes[n])) and n.split(PATH_SEPARATOR, 1)[0] not in graph.loops
        for i, held in enumerate(rows[n] if axes[n] else [every])
    }


def graph_node(names: Sequence[str], *, copies: bool = False) -> str | None:
    """Return the graph node (its path) of the pydra node at `names`: its enclosing workflow nodes', then its own.

    A loop round's node keeps its name, `r<k>`. None for the `records` node, and for a gather's or an `over` node's
    copy, or its lists per record or their elements, unless `copies`.
    """
    prefixes = (NODE, GATHERED, GROUPED, LISTED, EACH, ITEMS) if copies else (NODE,)
    parts = []
    for name in names:
        found = next((p for p in prefixes if name.startswith(p)), None)
        if ROUND.match(name):
            parts.append(name)
            continue
        if found is None:
            return None
        held = name[len(found) :].split(HOISTED, 1)[1] if found in (GROUPED, LISTED) else name[len(found) :]
        held = held.rsplit(HOISTED, 1)[0] if found in (LISTED, EACH, ITEMS) else held
        parts.append(held.replace(HOISTED, PATH_SEPARATOR))
    return PATH_SEPARATOR.join(parts)


def job_node(job: Any) -> str | None:  # noqa: ANN401 - a pydra job
    """Return the graph node a graph runner's job is of: its class's `senselab_node`, at its loop round if in one.

    None for a job of no graph node (the `records` node, a select).
    """
    node: str | None = getattr(type(job.task), "senselab_node", None)
    rounds = [name for name, _ in job.workflow_elements if ROUND.match(name)]
    return at_round(node, int(rounds[-1][1:])) if node is not None and rounds else node


@dataclass
class _Compiled:
    """What every level of a compiled plan reads: the plan, input references, task classes, splits, hoisted nodes.

    `refs` holds each graph input's reference (`nodes.input_refs`).
    `positions` holds, per grouping key, each record row's group (`Plan.groups`). `reads` holds, per pipeline, each
    (hoisted node, output) its nodes read, in the order of its `HOISTED_READ` inputs, and `ports` the pipeline's input
    ports they read. `nested` holds the class of each pipeline's own workflow, a loop's body.
    """

    placed: Plan
    refs: InputRefs
    classes: Mapping[str, Any]
    given: Mapping[str, NodeInputs]
    axes: Mapping[str, tuple[str, ...]]
    first: Mapping[str, str]
    hoisted: Mapping[str, tuple[str, ...]]
    positions: Mapping[str, list[int]]
    pipelines: dict[str, Any] = field(default_factory=dict)
    reads: dict[str, tuple[tuple[str, str], ...]] = field(default_factory=dict)
    ports: dict[str, frozenset[str]] = field(default_factory=dict)
    nested: list[Any] = field(default_factory=list)


def _pipeline_class(compiled: _Compiled, node: PipelineNode | LoopNode, outer: int) -> Any:  # noqa: ANN401
    """Return the nested workflow class of pipeline `node`, split `outer` times where it is added; a loop's, its loop.

    Its constructor adds the pipeline's nodes but the hoisted ones (`_Level`); its outputs are named as a task node's,
    per pipeline output from a node it holds, or are `HELD_OUTPUT` alone when it holds none. A loop's class is pydra's
    `workflow.loop` over its body's class: `until` its `scalar_` output, each carried `in_<port>` fed by `port_<out>`.
    The class whose constructor adds nodes holds, as `senselab_passed`, which of its inputs each reads (`_passed`).
    """
    graph = leaf_graph(branches(node)[0])
    prefix = node.id + PATH_SEPARATOR
    hoisted = compiled.hoisted.get(node.id, ())
    held = [n.id for n in graph.nodes if n.id not in hoisted]
    axes = {n: compiled.axes[prefix + n][outer:] for n in held}
    reads = sorted(
        {(f.source, f"{PORT}{f.source_port}") for n in held for f in _feeds(graph, n) if f.source in hoisted}
    )
    compiled.reads[node.id] = tuple(reads)
    ported = sorted({f.source_port for n in held for f in _feeds(graph, n) if f.source == INPUT})
    compiled.ports[node.id] = frozenset(ported)
    outputs = {name: ref for name, ref in graph.outputs.items() if split(ref)[0] not in hoisted}
    declared = [pair for name, ref in sorted(outputs.items()) for pair in _declared(graph, name, ref)]
    if not declared:
        last = [n for n in order(graph) if n in held][-1]
        declared = [(HELD_OUTPUT, (last, compiled.first[prefix + last]))]
    hoisted_inputs = [f"{HOISTED_READ}{i}" for i in range(len(reads))]
    modes = _input_modes(graph, held)

    def construct(**ports: Any) -> Any:  # noqa: ANN401 - the lazy outputs pydra reads
        given = {p: ports[port_input(p)] for p in ported}
        held = {read: ports[name] for read, name in zip(reads, hoisted_inputs, strict=True)}
        level = _Level(compiled, graph, prefix, axes, given, held)
        level.build()
        return tuple(getattr(level.added[node_name(inner)], output) for _, (inner, output) in declared)

    inputs = {port_input(p): modes.get((INPUT, p)) for p in ported}
    inputs |= {name: modes.get((s, o.removeprefix(PORT))) for (s, o), name in zip(reads, hoisted_inputs, strict=True)}
    optional = {port_input(p) for p in optional_ports(node, packaged().registry)}
    cls = pipeline_class(construct, inputs, [name for name, _ in declared], optional)
    cls.senselab_passed = _passed(graph, held, reads)
    compiled.nested.append(cls)
    if isinstance(node, PipelineNode):
        return cls
    carry = {port_input(p): f"{PORT}{output}" for p, output in node.carry.items()}
    return workflow.loop(cls, until=f"{SCALAR}{node.until}", carry=carry, max_rounds=node.max_rounds)


def _passed(
    graph: LeafGraph, held: Sequence[str], reads: Sequence[tuple[str, str]]
) -> dict[tuple[str, str], tuple[str | None, ...]]:
    """Return the pipeline's input that each source of each input of the `held` nodes of nested `graph` is.

    It is by the pydra node and its input, in position order, None for a source that is another held node. `reads` are
    the hoisted nodes' outputs the pipeline is given, in the order of its `HOISTED_READ` inputs.
    """
    hoisted = {read: f"{HOISTED_READ}{i}" for i, read in enumerate(reads)}
    found: dict[tuple[str, str], tuple[str | None, ...]] = {}
    for node in held:
        for feed in sorted(_feeds(graph, node), key=lambda f: f.edge.position or 0):
            port = feed.source_port
            name = port_input(port) if feed.source == INPUT else hoisted.get((feed.source, f"{PORT}{port}"))
            for copy in (node_name(node), gathered_name(node)):
                field = port_input(feed.port)
                found[copy, field] = (*found.get((copy, field), ()), name)
    return found


def _input_modes(graph: LeafGraph, held: Sequence[str]) -> dict[tuple[str, str], AbsentMode]:
    """Return `accept` for each source (node, port) of nested `graph` a `held` node reads in a mode not propagating.

    The pipeline's input passes an `Absent` in, and each of its nodes applies its own mode to it.
    """
    registry = packaged().registry
    tasks = {n.id: n.task for n in graph.nodes}
    return {
        (f.source, f.source_port): "accept"
        for n in held
        for f in _feeds(graph, n)
        if registry.spec(tasks[n]).absent.get(f.port) is not None
    }


def _declared(graph: LeafGraph, name: str, ref: str) -> list[tuple[str, tuple[str, str]]]:
    """Return the outputs nested output `name` from inner `ref` declares, each with the inner node and output read."""
    inner, port = split(ref)
    held = NodeOutputs.of(packaged().registry.spec(next(n.task for n in graph.nodes if n.id == inner)))
    found = [(PORT, True), (SCALAR, port in held.scalars), (ELEMENTS, port in held.lists)]
    return [(f"{kind}{name}", (inner, f"{kind}{port}")) for kind, declared in found if declared]


@dataclass
class _Level:
    """One level of the compiled workflow: the root graph, or a pipeline's inside its nested workflow.

    `axes` are each node's splits within the level; `inputs` are a pipeline's own inputs by port (None at the root),
    and `reads` its inputs holding a hoisted node's output, by node and output. The root holds each pipeline's hoisted
    nodes by path, added before it.
    """

    compiled: _Compiled
    graph: Graph | LeafGraph
    prefix: str
    axes: Mapping[str, tuple[str, ...]]
    inputs: Mapping[str, Any] | None
    reads: Mapping[tuple[str, str], Any] = field(default_factory=dict)
    added: dict[str, Any] = field(default_factory=dict)
    shared: set[tuple[str, str]] = field(default_factory=set)

    def build(self) -> None:
        """Add every node of the level, a combined copy of each node a `gather` edge reads, and each route's selects.

        A gather into an `over` node from a per-element source reads its grouped copy instead (`_grouped`).
        """
        nodes = self._nodes()
        routes = {node for node, held in nodes.items() if isinstance(held, RouteNode)}
        wiring = {node: self._feeds(node) for node in nodes if node not in routes}
        grouped = {n for n, held in nodes.items() if held.over is not None}
        gathered = {
            f.source
            for n, fed in wiring.items()
            for f in fed
            if f.edge.kind == "gather" and not (n in grouped and self._reads_grouped(n, f))
        }
        lists = [self._over(n) for n in gathered if n in wiring and self._second(n, wiring[n])]
        self.shared = {(f.source, f.source_port) for f in lists}
        makers = {node: self._maker(node, held) for node, held in nodes.items() if not isinstance(held, RouteNode)}
        for node, held in nodes.items():
            if isinstance(held, RouteNode):
                self._merge(held)
                continue
            self._listed(node, wiring[node])
            self._each(wiring[node])
            for source in self._grouped(node, wiring[node]):
                name = grouped_name(source, str(held.over), list(self.compiled.positions))
                if name not in self.added:
                    field = f"{RECORDS}.{RECORD_FIELD}"
                    by = {field: self.compiled.positions[str(held.over)]}
                    combiner = list(dict.fromkeys((self._combined_over(source, wiring[source]), field)))
                    grouped = self._wired(source, wiring[source], makers[source]).combine(combiner, by=by)
                    self.added[name] = workflow.add(grouped, name=name, resources=self._resources(source))
            gates, paired = self._gating(node)
            self.added[node_name(node)] = workflow.add(
                self._wired(node, wiring[node], makers[node], paired),
                name=node_name(node),
                resources=self._resources(node),
                **gates,
            )
            if node in gathered and self._second(node, wiring[node]):
                self._items(node, held)
            elif node in gathered:
                combined = self._wired(node, wiring[node], makers[node]).combine(
                    self._combined_over(node, wiring[node])
                )
                self.added[gathered_name(node)] = workflow.add(
                    combined, name=gathered_name(node), resources=self._resources(node)
                )
            if isinstance(held, LoopNode):
                self._stopped(held)

    def _resources(self, node: str) -> ComputeResources | None:
        """Return the routing tag of the level's `node`: its resource class, None for a node not placed."""
        record = self.compiled.placed.placement.nodes.get(self.prefix + node)
        return None if record is None else ComputeResources(tags=(record.resource_class,))

    def _grouped(self, node: str, fed: Sequence[Feed]) -> list[str]:
        """Return the sources an `over` node `node` reads through a grouped copy: per record plainly, or per element.

        A per-element source, which a gather reads, is combined over its element field and its records alike; a
        gather of a per-record source reads every record (`gathered_name`), and a port that accepts an `Absent` one list
        per record (`_listed`).
        """
        held = next((n for n in self.graph.nodes if n.id == node), None)
        if held is None or held.over is None:
            return []
        return [f.source for f in fed if self._reads_grouped(node, f)]

    def _listed(self, node: str, fed: Sequence[Feed]) -> None:
        """Add, per source an `over` node `node` reads as one list per record (`joined_ports`), those lists grouped.

        Each is the source's gathered copy, or its `Absent`, through a `select(1)`, which passes both on.
        """
        for feed in (f for f in fed if self._joins(node, f)):
            key = str(next(n.over for n in self.graph.nodes if n.id == node))
            name = listed_name(feed.source, feed.source_port, key, list(self.compiled.positions))
            if name not in self.added:
                value, _ = self._node_read(feed)
                by = {f"{RECORDS}.{RECORD_FIELD}": self.compiled.positions[key]}
                lists = select(1)(when_0=True, value_0=value).combine([f"{RECORDS}.{RECORD_FIELD}"], by=by)
                self.added[name] = workflow.add(lists, name=name)

    def _joins(self, node: str, feed: Feed) -> bool:
        """Whether `feed` is read as one list per record (`_listed`)."""
        return feed.edge.kind == "gather" and feed.port in joined_ports(self.compiled.placed.graph, self.prefix + node)

    def _reads_grouped(self, node: str, feed: Feed) -> bool:
        """Whether `feed`, into `over` node `node`, reads its source's grouped copy (`_grouped`)."""
        if self._joins(node, feed):
            return False
        axes = self.axes.get(feed.source, ()) if feed.source != INPUT else ()
        if not axes or group_key(axes) is not None:
            return False
        return feed.edge.kind == "plain" or (feed.edge.kind == "gather" and any(map(element_axis, axes)))

    def first(self, node: str) -> Any:  # noqa: ANN401 - a lazy output
        """Return `node`'s first output port, the plan workflow's output of it; a hoisted node's, if it gives it."""
        held = next(n for n in self.graph.nodes if n.id == node)
        if isinstance(held, (RouteNode, LoopNode)):
            return self.added[merged_name(node, min(branches(held)[0].outputs))].out
        if isinstance(held, PipelineNode):
            inner, port = split(leaf_graph(held.graph).outputs[min(held.graph.outputs)])
            if inner in self.compiled.hoisted[node]:
                return getattr(self.added[node_name(f"{node}{PATH_SEPARATOR}{inner}")], f"{PORT}{port}")
        return getattr(self.added[node_name(node)], self.compiled.first[self.prefix + node])

    def _nodes(self) -> dict[str, Node | Leaf]:
        """Return the nodes the level adds, in order, by key: an id, or a hoisted or branch node's path at the root.

        A route's branch nodes come before it, each branch's in its order.
        """
        by_id = {n.id: n for n in self.graph.nodes}
        hoisted = self.compiled.hoisted
        if self.inputs is not None:
            skipped = hoisted.get(self.prefix.removesuffix(PATH_SEPARATOR), ())
            return {n: by_id[n] for n in order(self.graph) if n not in skipped}
        nodes: dict[str, Node | Leaf] = {}
        for node in order(self.graph):
            held = by_id[node]
            if isinstance(held, PipelineNode):
                inner = {n.id: n for n in leaf_graph(held.graph).nodes}
                nodes |= {f"{node}{PATH_SEPARATOR}{n}": inner[n] for n in hoisted[node]}
            for segment, branch in nested(held) if isinstance(held, RouteNode) else ():
                leaves = leaf_graph(branch)
                tasks = {n.id: n for n in leaves.nodes}
                nodes |= {f"{node}{PATH_SEPARATOR}{segment}{n}": tasks[n] for n in order(leaves)}
            nodes[node] = held
        return nodes

    def _feeds(self, node: str) -> list[Feed]:
        """Return how each input port of the level's `node` is fed, each source a node the level adds.

        At the root, a pipeline output from a hoisted node is read from that node, and a hoisted node's read of its
        pipeline's input is the edge into that input.
        """
        if self.inputs is not None:
            return _feeds(self.graph, node)
        if node in self.compiled.ports:
            return [self._served(f) for f in _feeds(self.graph, node) if f.port in self.compiled.ports[node]]
        if PATH_SEPARATOR not in node:
            return [self._served(f) for f in _feeds(self.graph, node)]
        outer, prefix, graph = self._holding(node)
        found = []
        for feed in _feeds(graph, node.removeprefix(prefix)):
            if feed.source == INPUT:
                into = (f for f in _feeds(self.graph, outer) if f.port == feed.source_port)
                assert isinstance(feed.edge, LeafEdge)
                for served in map(self._served, into):
                    edge = through(served.edge, feed.edge, served.edge.source)
                    found.append(replace(served, port=feed.port, edge=edge))
            else:
                found.append(replace(feed, source=f"{prefix}{feed.source}"))
        return found

    def _holding(self, path: str) -> tuple[str, str, LeafGraph]:
        """Return the root node holding a hoisted or branch node at `path`, the path's prefix and its leaves."""
        outer = path.split(PATH_SEPARATOR, 1)[0]
        held = next(n for n in self.graph.nodes if n.id == outer)
        for segment, graph in () if isinstance(held, Leaf) else nested(held):
            prefix = f"{outer}{PATH_SEPARATOR}{segment}"
            if path.startswith(prefix):
                return outer, prefix, leaf_graph(graph)
        raise ValueError(f"no node of the root holds {path!r}")

    def _served(self, feed: Feed) -> Feed:
        """Return `feed` at the root, a pipeline output from a hoisted node read from that node."""
        held = next((n for n in self.graph.nodes if n.id == feed.source), None)
        if not isinstance(held, PipelineNode):
            return feed
        inner, port = split(leaf_graph(held.graph).outputs[feed.source_port])
        if inner not in self.compiled.hoisted[held.id]:
            return feed
        return replace(feed, source=f"{held.id}{PATH_SEPARATOR}{inner}", source_port=port)

    def _maker(self, node: str, held: Node | Leaf) -> Callable[[Mapping[str, Any]], Any]:
        """Return what makes the task of the level's `node` from its port inputs."""
        path = self.prefix + node
        if isinstance(held, (TaskNode, Leaf)):
            cls, constant = self.compiled.classes[path], self.compiled.given[path].given()
            return lambda values: cls(**constant, **values)
        cls = self.compiled.pipelines[path]
        scope = GraphScope(plan_hash=self.compiled.placed.hash, path=path)
        return lambda values: cls(scope=scope, **values)

    def _wired(
        self, node: str, fed: Sequence[Feed], make: Callable[[Mapping[str, Any]], Any], gated: Collection[str] = ()
    ) -> Any:  # noqa: ANN401 - a pydra task
        """Return a task of `node`, its ports wired to their lazy sources, its stateful upstreams paired in a splitter.

        A stateful upstream is the records, a split node, a gather copy still split, or an `over` node's grouped copy
        of a per-record source. The splitter is the scalar `(_u, ..., field)`, `field` the element field of a `map`
        from a node's list port; with no element field it is that of `paired`. pydra pairs them by state
        key and adds no axis. A port fed by `collect` edges is one list of its sources' outputs in position order. A
        pipeline's own input is its workflow's input, read whole, as is a hoisted node's output it holds; a pipeline at
        the root is also given each hoisted node's output its nodes read (`HOISTED_READ`). `gated` are the stateful
        nodes its gates read (`_gating`).
        """
        values, upstream = self._hoisted_reads(node)
        upstream |= set(gated)
        items: dict[str, Any] = {}
        held = next((n for n in self.graph.nodes if n.id == node), None)
        collected: dict[str, list[tuple[int, Any]]] = {}
        for feed in fed:
            name = port_input(feed.port)
            if self._splits_over(feed) and not self._by_element(fed):
                items[name] = getattr(self.added[node_name(feed.source)], f"{ELEMENTS}{feed.source_port}")
                continue
            over = None if held is None else held.over
            pair: str | None
            if over is not None and self._joins(node, feed):
                lists = listed_name(feed.source, feed.source_port, over, list(self.compiled.positions))
                value, pair = self.added[lists].out, lists
            else:
                value, pair = self._read(feed, over if over is not None and self._reads_grouped(node, feed) else None)
            if pair is not None:
                upstream.add(pair)
            if feed.edge.position is not None:
                collected.setdefault(name, []).append((feed.edge.position or 0, value))
            else:
                values[name] = value
        values |= {name: [v for _, v in sorted(read, key=lambda r: r[0])] for name, read in collected.items()}
        task = make(values)
        if items:
            names = tuple(f"_{u}" for u in sorted(upstream))
            return task.split((*names, *items) if names else next(iter(items)), **items)
        return paired(task, self._states(upstream))

    def _read(self, feed: Feed, key: str | None) -> tuple[Any, str | None]:
        """Return the lazy source of `feed`, not a node's element split, and the stateful upstream it reads, if any.

        `key` names the grouping of an `over` node's grouped copy the feed reads instead of its source.
        """
        held = self._held(feed)
        if held is not None:
            return held, None
        if self._splits_over(feed):
            name = each_name(feed.source, feed.source_port)
            return self.added[name].out, name
        if feed.source == INPUT and feed.edge.kind == "map":
            return getattr(self.added[RECORDS], f"{GRAPH_INPUT}{feed.source_port}"), RECORDS
        if feed.source == INPUT:
            rows = self.compiled.placed.manifest.rows
            held = rows[0].inputs.get(feed.source_port) if rows else None
            return (None if held is None else self.compiled.refs[held]), None
        if key is not None:
            name = grouped_name(feed.source, key, list(self.compiled.positions))
            return getattr(self.added[name], f"{PORT}{feed.source_port}"), name
        return self._node_read(feed)

    def _splits_over(self, feed: Feed) -> bool:
        """Whether `feed` is an element of a list of a node of the level."""
        return feed.edge.kind == "map" and feed.source != INPUT and self._held(feed) is None

    def _by_element(self, fed: Sequence[Feed]) -> bool:
        """Whether a node fed by `fed` reads its element from `each_name`.

        It does when it has it in a list or on two ports, or when a second step per element of that list is gathered.
        """
        over = [f for f in fed if self._splits_over(f)]
        return len(over) > 1 or any(
            f.edge.position is not None or (f.source, f.source_port) in self.shared for f in over
        )

    def _each(self, fed: Sequence[Feed]) -> None:
        """Add the elements a node fed by `fed` reads (`_by_element`), each through a `select(1)`."""
        for feed in (f for f in fed if self._splits_over(f) and self._by_element(fed)):
            name = each_name(feed.source, feed.source_port)
            if name not in self.added:
                items = getattr(self.added[node_name(feed.source)], f"{ELEMENTS}{feed.source_port}")
                each = select(1)(when_0=True).split("value_0", value_0=items)
                self.added[name] = workflow.add(each, name=name)

    def _second(self, node: str, fed: Sequence[Feed]) -> bool:
        """Whether per-element `node`, fed by `fed`, is not itself split over the list its splits are over."""
        direct = any(map(self._splits_over, fed)) and not self._by_element(fed)
        return any(map(element_axis, self.axes[node])) and not direct

    def _over(self, node: str) -> Feed:
        """Return the feed of the list per-element `node` runs over: its own, or that of a node before it."""
        fed = self._feeds(node)
        found = next((f for f in fed if self._splits_over(f)), None)
        return found or next(
            self._over(f.source)
            for f in fed
            if f.edge.kind != "gather" and any(map(element_axis, self.axes.get(f.source, ())))
        )

    def _items(self, node: str, held: Node | Leaf) -> None:
        """Add the lists of the values per-element `node` gives, one node per output a `gather` reads.

        Each is a `select(2)` of that value split over the list itself, so a record whose list is empty has its group.
        """
        over = self._over(node)
        ports = {split(e.source)[1] for e in self.graph.edges if e.kind == "gather" and split(e.source)[0] == held.id}
        for port in sorted(ports):
            items = getattr(self.added[node_name(over.source)], f"{ELEMENTS}{over.source_port}")
            value = getattr(self.added[node_name(node)], f"{PORT}{port}")
            made = select(2)(when_0=True, value_0=value, when_1=True)
            made = made.split((f"_{node_name(node)}", "value_1"), value_1=items).combine("value_1")
            self.added[items_name(node, port)] = workflow.add(made, name=items_name(node, port))

    def _node_read(self, feed: Feed) -> tuple[Any, str | None]:
        """Return the lazy output of the level's node `feed` reads, and that node's pydra name when it is split.

        A route's output is its `select` (`merged_name`), a `gather` its source's combined copy (`gathered_name`).
        """
        route = self._route(feed.source)
        if route is not None:
            name = merged_name(route.id, feed.source_port)
            return self.added[name].out, name if self._branch_axes(route, feed.source_port) else None
        if any(n.id == feed.source and isinstance(n, LoopNode) for n in self.graph.nodes):
            name = merged_name(feed.source, feed.source_port)
            return self.added[name].out, name if self.axes[feed.source] else None
        if feed.edge.kind == "gather" and (name := items_name(feed.source, feed.source_port)) in self.added:
            return self.added[name].out, name if self.axes[feed.source][:-1] else None
        if feed.edge.kind == "gather":
            name = gathered_name(feed.source)
            return getattr(self.added[name], f"{PORT}{feed.source_port}"), name if self.axes[feed.source][:-1] else None
        name = node_name(feed.source)
        return getattr(self.added[name], f"{PORT}{feed.source_port}"), name if self.axes[feed.source] else None

    def _route(self, node: str) -> RouteNode | None:
        """Return the level's route node `node`, None when it is not one."""
        held = next((n for n in self.graph.nodes if n.id == node), None)
        return held if isinstance(held, RouteNode) else None

    def _branch_axes(self, route: RouteNode, port: str) -> tuple[str, ...]:
        """Return the longest splits of the branch nodes giving `route`'s output `port`, its select's state."""
        return max((self.axes[split(ref)[0]] for _, ref in self._branch_outputs(route, port)), key=len)

    def _branch_outputs(self, route: RouteNode, port: str) -> list[tuple[str, str]]:
        """Return, per branch in order, `otherwise` last, its segment and the `<path>.<port>` giving output `port`."""
        prefix = f"{route.id}{PATH_SEPARATOR}"
        return [(segment, f"{prefix}{segment}{leaf_graph(graph).outputs[port]}") for segment, graph in nested(route)]

    def _scalar(self, gate: str) -> tuple[Any, set[str]]:
        """Return the lazy `bool` output gate `gate` (`<node>.<port>`) names, and its node when it is split."""
        node, port = split(gate)
        return getattr(self.added[node_name(node)], f"{SCALAR}{port}"), {node_name(node)} if self.axes[node] else set()

    def _gating(self, node: str) -> tuple[dict[str, Any], set[str]]:
        """Return the gates of the level's `node` as `workflow.add`'s `when`/`unless`, and the split nodes they read.

        Case `k`'s nodes are added with `unless=` the gates before it, in order, and `when=` its own; `otherwise`'s with
        `unless=` every gate. pydra consults them in that order, and the first that does not pass decides. Any other
        node has no gate.
        """
        route = self._route(node.split(PATH_SEPARATOR, 1)[0]) if PATH_SEPARATOR in node else None
        if route is None:
            return {}, set()
        segments = [segment for segment, _ in nested(route)]
        case = next(k for k, segment in enumerate(segments) if node.startswith(f"{route.id}{PATH_SEPARATOR}{segment}"))
        read = [self._scalar(c.when) for c in route.cases[: case + 1]]
        paired = {n for _, held in read for n in held}
        gates: dict[str, Any] = {"unless": [lazy for lazy, _ in read[:case]]} if case else {}
        if case < len(route.cases):
            gates["when"] = read[case][0]
        return gates, paired

    def _merge(self, route: RouteNode) -> None:
        """Add a `select(n)` node per output of `route`, over its gates in order and `otherwise` last.

        The first gate that is not false decides: a true one gives its branch's output, an `Absent` one itself. With
        no `otherwise`, every gate false gives `Absent("not-routed")`.
        """
        for port in sorted(route.cases[0].graph.outputs):
            inputs: dict[str, Any] = {}
            upstream: set[str] = set()
            for k, (_, ref) in enumerate(self._branch_outputs(route, port)):
                if k < len(route.cases):
                    inputs[f"when_{k}"], held = self._scalar(route.cases[k].when)
                    upstream |= held
                else:
                    inputs[f"when_{k}"] = True
                source, output = split(ref)
                inputs[f"value_{k}"] = getattr(self.added[node_name(source)], f"{PORT}{output}")
                if self.axes[source]:
                    upstream.add(node_name(source))
            name = merged_name(route.id, port)
            task = paired(select(len(inputs) // 2)(**inputs), self._states(upstream))
            self.added[name] = workflow.add(task, name=name)

    def _stopped(self, loop: LoopNode) -> None:
        """Add a `select(2)` node per output of `loop`: its last round's value, or its `Absent` `until` when it is one.

        The first case is gated on `converged`, true when `until` was, an `Absent` when it was absent; the second takes
        the value whatever the loop's stop.
        """
        added = self.added[node_name(loop.id)]
        for port in sorted(loop.body.outputs):
            value = getattr(added, f"{PORT}{port}")
            settled = select(2)(when_0=added.converged, value_0=value, when_1=True, value_1=value)
            self.added[merged_name(loop.id, port)] = workflow.add(settled, name=merged_name(loop.id, port))

    def _states(self, upstream: Collection[str]) -> dict[str, State]:
        """Return the pydra state of each of the added nodes `upstream`."""
        return {name: self.added[name]._node.state for name in upstream}

    def _hoisted_reads(self, node: str) -> tuple[dict[str, Any], set[str]]:
        """Return the `HOISTED_READ` inputs of pipeline `node` at the root, and the split nodes they read."""
        values: dict[str, Any] = {}
        paired: set[str] = set()
        for i, (inner, output) in enumerate(self.compiled.reads.get(node, ()) if self.inputs is None else ()):
            source = f"{node}{PATH_SEPARATOR}{inner}"
            values[f"{HOISTED_READ}{i}"] = getattr(self.added[node_name(source)], output)
            if self.axes[source]:
                paired.add(node_name(source))
        return values, paired

    def _held(self, feed: Feed) -> Any:  # noqa: ANN401 - a lazy field
        """Return what a pipeline's level holds for `feed`: its own input, or a hoisted node's output; else None."""
        if self.inputs is None:
            return None
        if feed.source == INPUT:
            return self.inputs[feed.source_port]
        return self.reads.get((feed.source, f"{PORT}{feed.source_port}"))

    def _combined_over(self, node: str, fed: Sequence[Feed]) -> str:
        """Return the field a gather copy of `node` is combined over: its element field, or `records.row`."""
        if not any(map(element_axis, self.axes[node])):
            return f"{RECORDS}.{RECORD_FIELD}"
        own = next((port_input(f.port) for f in fed if self._splits_over(f)), None)
        if own is not None:
            return own
        whole = (f.source for f in fed if f.edge.kind in ("plain", "collect"))
        source = next(s for s in whole if self.axes.get(s) == self.axes[node])
        held = self._combined_over(source, self._feeds(source))
        return held if "." in held else f"{node_name(source)}.{held}"
