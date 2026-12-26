"""The recorded lineage of a stored entry: `ancestry` walks it back to its sources, reading recorded contexts alone."""

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Literal

from senselab_core.kernel.absent import AbsentClass
from senselab_core.kernel.identity import CallIdentity, ExecutionContext
from senselab_core.runtime.execution.executor import EntryAddress
from senselab_core.runtime.execution.lineage import (
    READS_FORM,
    AbsentValueRead,
    DroppedRead,
    InputRead,
    ValueRead,
    lineage_digest,
)
from senselab_core.runtime.execution.portable import (
    CALL,
    JOB,
    LINEAGE,
    READS,
    recorded_output,
    recorded_sections,
    stored_context,
)

ReadContext = Callable[[EntryAddress], Mapping[str, Any]]
"""Returns the recorded context of an entry; raises `FileNotFoundError` when the entry does not exist."""


@dataclass(frozen=True)
class Stored:
    """An entry as a reader names it: its address, and the output identity and lineage digest it must record."""

    entry: EntryAddress
    outputs: str
    lineage: str


@dataclass(frozen=True)
class Edge:
    """One value a job read on input port `port`: item `item` of output port `output` of node `node` of the lineage.

    `output` is None when `node` is a leaf, `item` when the whole port was read; `node` is an index of `Lineage.nodes`.
    """

    port: str
    output: str | None
    item: int | None
    node: int


@dataclass(frozen=True)
class EntryNode:
    """An entry of the lineage: its address and output identity, the call that made it and where, when and in what run.

    `run` is the `plan:<hash>` address of the run whose execution made it and `attempt` its attempt; `node` and
    `element` are its job's in that plan. `inputs` is what it read, in port and position order, and `dropped` the
    positions of the absent members each port dropped, none when a port's whole list was one `Absent`.
    """

    stored: Stored
    call: CallIdentity
    context: ExecutionContext
    run: str
    attempt: str
    node: str
    element: tuple[int, ...]
    started: datetime
    ended: datetime
    inputs: tuple[Edge, ...] = ()
    dropped: Mapping[str, tuple[int, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class SourceNode:
    """A graph input or a value given to a call: the identity it was bound under."""

    identity: str


@dataclass(frozen=True)
class AbsentNode:
    """An `Absent` no job stored: a gate's, or a node's absent when the plan was made."""

    cause_class: AbsentClass
    cause: str


@dataclass(frozen=True)
class UnrecordedNode:
    """Where the record of a lineage ends: at `entry`, or at an `Absent` whose producer was not named.

    `not-in-store`: the entry does not exist. `replaced`: it records another output identity or lineage digest than the
    entry that read it names, or its digest is not that of its reads.
    """

    reason: Literal["not-in-store", "replaced", "producer-unnamed"]
    entry: EntryAddress | None


Leaf = SourceNode | AbsentNode | UnrecordedNode
Node = EntryNode | Leaf
Followed = InputRead | ValueRead | AbsentValueRead
"""A read that has a node to follow."""


@dataclass(frozen=True)
class Lineage:
    """What made a result: `nodes` in order of first visit, depth first, the result's own entry first."""

    nodes: tuple[Node, ...]

    @property
    def complete(self) -> bool:
        """Whether every path ends at a source or an absence."""
        return not any(isinstance(n, UnrecordedNode) for n in self.nodes)


def ancestry(context: ReadContext, result: Stored) -> Lineage:
    """Return the lineage of `result`, following the entries `context` reads.

    An entry is one node, read once, per output identity and lineage digest it is named with.

    Raises:
        OSError, ValueError, LookupError: an entry exists and its context cannot be read.
    """
    walk = _Walk(context)
    walk.visit(result)
    while walk.open:
        index, reads, edges = walk.open[-1]
        read = next(reads, None)
        if read is None:
            walk.open.pop()
            node = walk.nodes[index]
            assert isinstance(node, EntryNode)
            walk.nodes[index] = replace(node, inputs=tuple(edges))
        else:
            edges.append(walk.edge(read))
    return Lineage(tuple(walk.nodes))


class _Walk:
    """The nodes found so far, and the entries whose reads are not all followed yet, the latest last."""

    def __init__(self, context: ReadContext) -> None:
        self.context = context
        self.nodes: list[Node] = []
        self.seen: dict[Stored | Node, int] = {}
        self.open: list[tuple[int, Iterator[Followed], list[Edge]]] = []

    def visit(self, found: Stored | Leaf) -> int:
        """Return the index of `found`, reading its entry when it is a stored one not seen before."""
        if found in self.seen:
            return self.seen[found]
        index = self.seen[found] = len(self.nodes)
        if isinstance(found, Stored):
            node, reads = _entry(self.context, found)
            if isinstance(node, EntryNode):
                self.open.append((index, iter(reads), []))
            self.nodes.append(node)
        else:
            self.nodes.append(found)
        return index

    def edge(self, read: Followed) -> Edge:
        """Return the edge of `read`, its node visited."""
        if isinstance(read, InputRead):
            return Edge(read.port, None, None, self.visit(SourceNode(read.port_identity)))
        given = read.producer
        if given is not None:
            return Edge(
                read.port, given.port, given.item, self.visit(Stored(given.entry, given.outputs, given.lineage))
            )
        assert isinstance(read, AbsentValueRead)
        leaf = UnrecordedNode("producer-unnamed", None) if read.unnamed else AbsentNode(read.cause_class, read.cause)
        return Edge(read.port, None, None, self.visit(leaf))


def _entry(read: ReadContext, named: Stored) -> tuple[EntryNode | UnrecordedNode, tuple[Followed, ...]]:
    """Return the node of entry `named` and the reads to follow from it, none when it is not the entry named."""
    try:
        context = read(named.entry)
    except FileNotFoundError:
        return UnrecordedNode("not-in-store", named.entry), ()
    section = recorded_sections(context)
    reads = READS_FORM.validate_python(section[READS])
    if (recorded_output(context), section[LINEAGE]) != (named.outputs, named.lineage):
        return UnrecordedNode("replaced", named.entry), ()
    if lineage_digest(named.entry, reads) != named.lineage:
        return UnrecordedNode("replaced", named.entry), ()
    job = context[JOB]
    node = EntryNode(
        stored=named,
        call=CallIdentity.model_validate(job[CALL]),
        context=stored_context(context),
        run=f"plan:{job['plan']}",
        attempt=job["attempt"],
        node=job["node"],
        element=tuple(job["element"]),
        started=datetime.fromisoformat(job["started"]),
        ended=datetime.fromisoformat(job["ended"]),
        dropped={r.port: r.positions for r in reads if isinstance(r, DroppedRead)},
    )
    return node, tuple(r for r in reads if not isinstance(r, DroppedRead))
