"""Job formation over a placed plan: a node's jobs as a fragment, their inputs and units.

`node_fragment` names the jobs of one node with their input identities; `fragment_jobs` gives each its graph-input
values and upstream inputs. A job's checksum is pydra's, of its compiled node (`nodes`).
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import NamedTuple

from senselab_worker.units import NS_PER_S

from senselab_core.kernel.declare import InconsistentInputs, Registry, TaskSpec
from senselab_core.kernel.graph import INPUT, Leaf, LeafEdge, group_key, node_splits, order
from senselab_core.kernel.identity import InputIdentity, gather_identity, is_gather
from senselab_core.kernel.placement import NodePlacement
from senselab_core.kernel.rounds import edges_into, round_of
from senselab_core.kernel.time import AmbiguousClock, ClockFrame
from senselab_core.runtime.calibration import UnitKind
from senselab_core.runtime.call import TaskCall, packaged
from senselab_core.runtime.execution.executor import (
    AbsentRead,
    FaultRecord,
    GivenRead,
    JobRef,
    PlanFragment,
    Read,
    ResultRef,
    UpstreamRef,
)
from senselab_core.runtime.execution.job import Job, Upstream, job_length_ns, job_text_chars
from senselab_core.runtime.execution.outputs import InputClocks, JobClocks, job_clocks
from senselab_core.runtime.execution.stored_inputs import StoredRead, read_by
from senselab_core.runtime.keys import Call, Placement, request_components
from senselab_core.runtime.planner import Plan
from senselab_core.runtime.units import Unresolved, decoder_of

PLAN_AGAIN = "plan the run again over the same store; stored results that are still valid are reused"
"""How to go on with a plan that names what is no longer declared."""


def _source(edge: LeafEdge) -> tuple[str, str]:
    node, _, port = edge.source.partition(".")
    return node, port


def node_fragment(
    placed: Plan,
    node: str | None = None,
    *,
    reads: Mapping[tuple[int, ...], Mapping[str, Sequence[Read]]] | None = None,
    elements: Sequence[tuple[int, ...]] | None = None,
) -> PlanFragment:
    """Return the fragment of the jobs of `node`, a node's path or a loop round's (the plan's one node when None).

    A node fed by a graph input has one job per manifest record, its element the record's index when a `map` edge feeds
    it, without the inputs its record leaves out; an unmapped node fed only by broadcast inputs has one job. A node fed
    by upstream nodes has one job per element of `reads`, which gives what each reads of each upstream-fed port
    (`upstream_ref`), as pydra resolved it; a list port's reads (`gather`, `collect`, or an `over` node's of a
    per-record node) are its input, in order, as one `gather:` identity. An element reads its own record's graph inputs.
    `elements` selects some of the node's jobs; None selects every one.

    Raises:
        ValueError: `node` is None and the plan has more than one node; the node reads an upstream node and `reads`
            is None or misses one of its ports; the manifest holds no record, or records that differ in a broadcast
            input of an unmapped node; `elements` names a job the node lacks.
    """
    graph = placed.graph
    if node is None:
        if len(graph.nodes) != 1:
            raise ValueError(f"the plan has nodes {sorted(n.id for n in graph.nodes)}; name the node")
        node = graph.nodes[0].id
    leaf = round_of(graph, node)[0]
    feeds = {e.target.split(".", 1)[1]: e for e in edges_into(graph, node)}
    formed = formed_ports(placed, node)
    given = {p: _source(e)[1] for p, e in feeds.items() if p not in formed}
    upstream = {p: e for p, e in feeds.items() if p in formed}
    if upstream and reads is None:
        raise ValueError(
            f"node {node!r} reads nodes {sorted({s for fed in formed.values() for s, _ in fed})}; give reads"
        )
    every = list(reads or {}) if upstream else _elements(node, placed, {feeds[p].kind for p in given}, given)
    chosen = every if elements is None else [tuple(e) for e in elements]
    if not set(chosen) <= set(every):
        raise ValueError(f"node {node!r} has elements {every}; {sorted(set(chosen) - set(every))} are not among them")
    rows = placed.manifest.rows
    axes = node_splits(graph)
    per_record = axes[leaf][:1] == (INPUT,)
    over = next(n for n in graph.nodes if n.id == leaf).over is not None
    listed = {
        p
        for p, e in upstream.items()
        if e.kind == "gather" or e.position is not None or (over and _per_record(axes, e))
    }
    inputs: list[dict[str, str]] = []
    held_reads: list[dict[str, tuple[Read, ...]]] = []
    for element in chosen:
        held_inputs = rows[element[0] if per_record else 0].inputs if given else {}
        entry: dict[str, str] = {p: held_inputs[g] for p, g in given.items() if g in held_inputs}
        read = {p: tuple((reads or {})[element].get(p, ())) for p in upstream}
        for port, refs in read.items():
            if not refs and port not in listed:
                raise ValueError(f"node {node!r} element {element} is given no read of input {port!r}")
            held = [ref.port_identity for ref in refs]
            entry[port] = gather_identity(held) if port in listed else held[0]
        inputs.append(entry)
        held_reads.append(read)
    return PlanFragment(
        plan_hash=placed.hash,
        node=node,
        jobs=tuple(JobRef(plan_hash=placed.hash, node=node, element=e) for e in chosen),
        inputs=tuple(inputs),
        reads=tuple(held_reads) if upstream else (),
        placement=placed.placement.nodes[leaf],
    )


def _per_record(axes: Mapping[str, tuple[str, ...]], edge: LeafEdge) -> bool:
    """Whether `edge`'s source node runs per record and not per group (`node_splits`)."""
    source = axes[_source(edge)[0]]
    return bool(source) and group_key(source) is None


def _elements(node: str, placed: Plan, kinds: set[str], given: Mapping[str, str]) -> list[tuple[int, ...]]:
    """Return every element of `node`, fed by graph inputs alone: one per record under a `map`, else one.

    Raises:
        ValueError: the manifest holds no record under a `map`, or records that differ in a broadcast input.
    """
    rows = placed.manifest.rows
    if "map" in kinds:
        if not rows:
            raise ValueError(f"node {node!r} is mapped over a manifest of no record")
        return [(i,) for i in range(len(rows))]
    if given and (
        not rows or len({tuple(rows[i].inputs.get(g) for g in given.values()) for i in range(len(rows))}) > 1
    ):
        raise ValueError(f"node {node!r} has {len(rows)} records; an unmapped node reads one value of each input")
    return [()]


def absent_source(job: JobRef, port: str) -> str:
    """Return the source of the pydra `Absent` output port `port` of `job` gives: `<node>[<element>].<port>`."""
    return f"{job.node}{list(job.element)}.{port}"


class MergedFrames(NamedTuple):
    """The frames of one value that several jobs gave: its own, those of its members, and the clocks left unbound."""

    frame: ClockFrame
    items: tuple[ClockFrame, ...]
    unbound: tuple[str, ...]


def upstream_ref(
    ref: ResultRef,
    port: str,
    item: int | None,
    merged: MergedFrames | None = None,
) -> UpstreamRef:
    """Return where output port `port` of the upstream result `ref`, or its element `item`, is stored.

    The read carries the clocks the value carries, and each member of a list read whole its own, and their live
    anchors: those `merged` of several jobs when given (`reads.read_given`), else those of `ref`'s own frames.

    Raises:
        ValueError: the result failed, or records no such port or element.
    """
    if ref.entry is None or ref.output_identity is None or ref.lineage is None or port not in ref.port_identities:
        raise ValueError(f"result {ref.key_digest} records no output port {port!r}")
    if item is None:
        whole = ref.port(port)
        identity, hasher, own = whole.port_identity, whole.port_hasher, whole.clocks
    else:
        found = ref.element(port, item)
        identity, hasher, own = found.element_identity, found.element_hasher, found.clocks
    return UpstreamRef(
        entry=ref.entry,
        outputs=ref.output_identity,
        lineage=ref.lineage,
        port=port,
        item=item,
        port_identity=identity,
        port_hasher=hasher,
        length_ns=ref.lengths_ns.get(port) if item is None else _item_length(ref, port, item),
        clocks=ref.clocks_of(port, item),
        frame=own if merged is None else merged.frame,
        unbound=() if merged is None else merged.unbound,
        item_clocks=() if item is not None else ref.element_clocks.get(port, ()),
        item_frames=() if item is not None else ref.element_frames.get(port, ()) if merged is None else merged.items,
    )


def _item_length(ref: ResultRef, port: str, item: int) -> int | None:
    """Return the span of item `item` of list port `port` of `ref`, None when its items are not recordings."""
    lengths = ref.element_lengths_ns.get(port)
    return None if lengths is None else lengths[item]


def placement_of_record(record: NodePlacement, call: Call, registry: Registry) -> Placement:
    """Return the placement a `NodePlacement` records for a node that makes `call`, its backend params validated.

    Raises:
        ValueError: the task declares no such backend at that version, or one that loads other companion models for the
            call than the record names, or the params do not validate.
    """
    spec = call.task
    found = [b for b in registry.backends(spec.name) if b.name == record.backend]
    if not found or found[0].version != record.backend_version:
        raise ValueError(f"{spec.name!r} declares no backend {record.backend!r} at version {record.backend_version}")
    backend = found[0]
    companions = {c.role: str(c.model) for c in backend.companions_for(call.params)}
    if companions != (record.companions or {}):
        raise ValueError(
            f"backend {backend.name!r} of {spec.name!r} loads the companion models {sorted(companions.values())}, and"
            f" the plan names {sorted((record.companions or {}).values())}: {PLAN_AGAIN}"
        )
    return Placement(
        backend=backend,
        backend_params=backend.params.model_validate(dict(record.backend_params)),
        device=record.device,
        why=record.why,
        resource_class=record.resource_class,
        batch_size=record.batch_size,
        partition=record.partition,
        **request_components(backend),
    )


def _feeds(placed: Plan, node: str) -> dict[str, tuple[tuple[str, str], ...]]:
    """Return the (node, port) sources of each input port of `node`, `input` for a graph input, in position order."""
    found: dict[str, list[LeafEdge]] = {}
    for e in edges_into(placed.graph, node):
        found.setdefault(e.target.split(".", 1)[1], []).append(e)
    return {p: tuple(_source(e) for e in sorted(es, key=lambda e: e.position or 0)) for p, es in found.items()}


def formed_ports(placed: Plan, node: str) -> dict[str, tuple[tuple[str, str], ...]]:
    """Return the sources (`_feeds`) of each port of `node` that is formed from reads.

    Those are the ports fed by a node, and the lists made of graph inputs.
    """
    lists = {e.target.split(".", 1)[1] for e in edges_into(placed.graph, node) if e.position is not None}
    return {p: fed for p, fed in _feeds(placed, node).items() if p in lists or any(s != INPUT for s, _ in fed)}


def check_version(spec: TaskSpec, version: str) -> None:
    """Refuse a call or a plan's node that names another `version` of its task than the declared `spec`'s.

    Raises:
        ValueError: it does; the message says how to go on.
    """
    if version != spec.version:
        raise ValueError(f"{spec.name!r} is declared at version {spec.version!r}, not {version!r}: {PLAN_AGAIN}")


def node_call(placed: Plan, node_id: str, registry: Registry) -> Call:
    """Return the call node `node_id` (a loop round's too) of `placed` makes, its params parsed, before binding.

    Raises:
        ValueError: the plan has no such node, or names another version of its task than the declared one.
    """
    node_id = round_of(placed.graph, node_id)[0]
    nodes = {n.id: n for n in placed.graph.nodes}
    if node_id not in nodes:
        raise ValueError(f"plan {placed.hash} has no node {node_id!r}")
    node = nodes[node_id]
    spec = registry.spec(node.task)
    check_version(spec, node.task_version)
    params = TaskCall.parse_params(node.task, node.params, registry)
    return Call(
        spec,
        params,
        {},
        placed.logical.models[node_id],
        placed.logical.profile_slices[node_id],
        slice_values=placed.slice_values.get(node_id, {}),
    )


def awaiting(placed: Plan) -> list[str]:
    """Return the nodes of `placed` that read an upstream node or are gated: their checksums await results, in order."""
    return [n for n in order(placed.graph) if waits(placed, n)]


def waits(placed: Plan, node: str) -> bool:
    """Whether the checksums of `node` (a loop round's too) await results: it is gated, or has `formed_ports`."""
    gated = any(n.gates for n in placed.graph.nodes if n.id == round_of(placed.graph, node)[0])
    return gated or bool(formed_ports(placed, node))


def node_jobs(placed: Plan, node: str, values: Mapping[InputIdentity, object]) -> list[Job] | None:
    """Return the jobs of `node` of `placed` over the graph-input `values`; None while they wait on an upstream."""
    try:
        fragment = node_fragment(placed, node)
        return fragment_jobs(fragment, placed, values)[0]
    except ValueError:
        return None


def node_decoder(placed: Plan, node: str, values: Mapping[InputIdentity, object]) -> str | None | Unresolved:
    """Return the decoder the jobs of `node` read their file-backed inputs by; None when none is or they are unknown."""
    jobs = node_jobs(placed, node, values)
    return None if jobs is None else decoder_of(jobs)


UNIT_KINDS: tuple[UnitKind, ...] = ("audio_s", "chars")
"""The kinds a pool job's size is read in, in order (`JobCarry.units`): its recordings, else its held text."""


def job_units(job: Job, kind: UnitKind) -> float | None:
    """Return `job`'s input units of `kind`: recording seconds, held characters, or 0 for none; None when unknown."""
    if kind == "none":
        return 0.0
    length = job_length_ns(job) if kind == "audio_s" else job_text_chars(job)
    return None if length is None else length / NS_PER_S if kind == "audio_s" else float(length)


def fragment_jobs(
    fragment: PlanFragment, placed: Plan, values: Mapping[InputIdentity, object]
) -> tuple[list[Job], Placement]:
    """Return the jobs of `fragment` of `placed`, with their graph-input `values` and upstream inputs, and placement.

    Each job's clocks are formed from its graph inputs and its reads' references (`job_clocks`); a job they refuse
    holds the fault.

    Raises:
        ValueError: a job names an input no edge of its node feeds, or a graph input with no value.
    """
    registry = packaged().registry
    base = node_call(placed, fragment.node, registry)
    nodes = {n.id: n for n in placed.graph.nodes}
    feeds, formed = _feeds(placed, fragment.node), formed_ports(placed, fragment.node)
    jobs = []
    for index, (ref, identities) in enumerate(zip(fragment.jobs, fragment.inputs, strict=True)):
        held, upstream = {}, {}
        members: dict[InputIdentity, object] = {}
        reads = fragment.job_reads(index)
        for port, identity in identities.items():
            if port not in feeds:
                raise ValueError(f"{ref} names input {port!r}, which no edge of node {fragment.node!r} feeds")
            if port in formed:
                if port not in reads:
                    raise ValueError(
                        f"{ref} reads input {port!r} from node {feeds[port][0][0]!r}; the fragment says not where"
                    )
                outside = [
                    r for s, p in feeds[port] if s == INPUT and (r := read_by(placed, fragment.node, ref.element, p))
                ]
                upstream[port] = _upstream_input(reads[port], identity, feeds[port], nodes, registry, outside)
                own = [r.port_identity for r in reads[port] if isinstance(r, GivenRead)]
                if missing := [i for i in own if i not in values]:
                    raise ValueError(f"no value is admitted for {missing} in input {port!r} of {ref}")
                members |= {i: values[i] for i in own}
            elif (stored := read_by(placed, fragment.node, ref.element, feeds[port][0][1])) is not None:
                upstream[port] = stored.upstream
            elif identity in values:
                held[port] = values[identity]
            else:
                raise ValueError(f"no value is admitted for input {port!r} of {ref}")
        call = replace(base, inputs=dict(identities))
        origins = {port: placed.origins[port] for port in held if port in placed.origins}
        jobs.append(Job(ref, call, held, _clocks(base.task, held, upstream, members), upstream, members, origins))
    return jobs, placement_of_record(fragment.placement, base, registry)


def _clocks(
    spec: TaskSpec, held: Mapping[str, object], upstream: Mapping[str, Upstream], members: Mapping[str, object]
) -> JobClocks | FaultRecord:
    """Return a job's clocks from its graph inputs and its reads, or the fault that refuses it (`job_clocks`)."""
    inputs = {
        **{p: InputClocks.of_port(v) for p, v in held.items()},
        **{
            p: [
                c
                for r in up.refs
                if not isinstance(r, AbsentRead)
                for c in (
                    InputClocks.of_port(members[r.port_identity]) if isinstance(r, GivenRead) else _read_clocks(r)
                )
            ]
            for p, up in upstream.items()
        },
    }
    try:
        return job_clocks(spec, inputs)
    except (InconsistentInputs, AmbiguousClock) as exc:
        return FaultRecord.from_exception(exc)


def _read_clocks(ref: UpstreamRef) -> list[InputClocks]:
    """Return the clocks of what `ref` reads: of each member of a list read whole, else of the one value."""
    unbound = frozenset(ref.unbound)
    if not ref.item_clocks:
        return [InputClocks(ref.clocks, ref.frame, unbound)]
    frames = ref.item_frames or (ClockFrame(),) * len(ref.item_clocks)
    return [InputClocks(c, f, unbound) for c, f in zip(ref.item_clocks, frames, strict=True)]


def _upstream_input(  # noqa: PLR0913 - what is read, then the graph it is read from
    refs: Sequence[Read],
    identity: str,
    sources: tuple[tuple[str, str], ...],
    nodes: Mapping[str, Leaf],
    registry: Registry,
    stored: Sequence[StoredRead],
) -> Upstream:
    """Return the upstream input `identity`, read from `refs` of the ports `sources` (node, port) of the graph.

    One source gives every ref; `collect` sources give one ref each, in order, but those whose absent value the
    port's mode dropped; a route's output port is fed by its branches' sources, of which one gives the ref. An
    accepted `Absent` read and a graph input name no port. `stored` are the graph inputs among them that an earlier
    run stored.

    Raises:
        ValueError: a ref is of another port than its edge's.
    """
    outside: dict[Read, tuple[str, str]] = {r.ref: (r.task, r.declared) for r in stored}
    expected = iter([p for _, p in sources] * (len(refs) if len(sources) == 1 else 1))
    if not all(not isinstance(r, UpstreamRef) or r in outside or any(r.port == p for p in expected) for r in refs):
        raise ValueError(f"input {identity} reads ports {sources}, and is stored from others")
    node, port = next((s for s in sources if s[0] != INPUT), sources[0])
    if node == INPUT:
        return Upstream(tuple(refs), INPUT, "", gathered=True, outside=outside)
    task = nodes[node].task
    return Upstream(tuple(refs), task, registry.spec(task).outputs[port], is_gather(identity), outside)
