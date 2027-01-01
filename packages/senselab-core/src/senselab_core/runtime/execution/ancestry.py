"""The recorded lineage of a stored entry: `ancestry` walks it back to its sources, reading recorded contexts alone."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Literal, Protocol

from senselab_core.kernel.absent import AbsentClass
from senselab_core.kernel.identity import CallIdentity, ExecutionContext, ModelRef
from senselab_core.runtime.execution.executor import CutFile, DecodedStream, EntryAddress, Rounding, Stored
from senselab_core.runtime.execution.lineage import (
    READS_FORM,
    AbsentValueRead,
    DroppedRead,
    InputRead,
    ReadRecord,
    ValueRead,
    lineage_digest,
)
from senselab_core.runtime.execution.portable import (
    CALL,
    DECODED,
    JOB,
    READS,
    ROUNDING,
    DamagedEntry,
    recorded_cuts,
    recorded_sections,
    records,
    stored_context,
)
from senselab_core.runtime.execution.results import LeftOut

SHOWN = 12
"""The characters of a digest a lineage prints."""


ReadContext = Callable[[Stored], Mapping[str, Any]]
"""Returns the recorded context of an entry.

Raises `FileNotFoundError` when it does not exist, `DamagedEntry` when what is stored of it is damaged.
"""


@dataclass(frozen=True)
class Edge:
    """One value a job read on input port `port`: item `item` of output port `output` of node `node` of the lineage.

    `output` is None when `node` is a leaf, `item` when the whole port was read; `node` is an index of `Lineage.nodes`.
    `absent` is `<class>: <cause>` when the value was an `Absent`. `dropped` says that the port dropped it from its
    list, where it was at `position`, None when it stood for the whole list. `position` is also that of a member of a
    list given as an input.
    """

    port: str
    output: str | None
    item: int | None
    node: int
    absent: str | None = None
    dropped: bool = False
    position: int | None = None


@dataclass(frozen=True)
class EntryNode:
    """An entry of the lineage: its address and output identity, the call that made it and where, when and in what run.

    `run` is the `plan:<hash>` address of the run whose execution made it and `attempt` its attempt; `node` and
    `element` are its job's in that plan. `inputs` is what was read for the result asked about, by port, in position
    order, what a port dropped after what it kept. `first_inputs` is None, or, where the entry was served to a job that
    read something else of equal content, what the execution that made it read. `left_out` is each list the job it was
    given to read nothing of, when that job runs for a group. `roundings` is how the sound of each output was rounded,
    `decoded` which stream of its container its sound was, and `cut` each file it read that ends too early.
    `node` and `element` are of the run that first stored the entry; `asked` is the node and element of the asker's
    job it was given to, None when the asker ran no job for it.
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
    first_inputs: tuple[Edge, ...] | None = None
    left_out: tuple[LeftOut, ...] = ()
    roundings: tuple[Rounding, ...] = ()
    decoded: tuple[DecodedStream, ...] = ()
    cut: tuple[CutFile, ...] = ()
    asked: tuple[str, tuple[int, ...]] | None = None


@dataclass(frozen=True)
class SourceNode:
    """A graph input or a value given to a call: the identity it was bound under, and what the asker knows it by.

    `name` is None for a source of the run that first made an entry.
    """

    identity: str
    name: str | None = None


@dataclass(frozen=True)
class AbsentNode:
    """An `Absent` no job stored: a gate's, a node's absent when the plan was made, or one given as an input."""

    cause_class: AbsentClass
    cause: str


@dataclass(frozen=True)
class UnrecordedNode:
    """Where a lineage ends for want of a record: at `entry`, or at an `Absent` whose producer was not named.

    `not-in-store`: the entry does not exist. `damaged`: what is stored of it, or was moved to the store's quarantine,
    fails its checks. `replaced`: it records another output identity or lineage digest than the entry that read it
    names, or its digest is not that of its reads, or a later attempt of the run read something else.
    `job-unknown`: which of the asker's jobs gave it cannot be told.
    """

    reason: Literal["not-in-store", "damaged", "replaced", "producer-unnamed", "job-unknown"]
    entry: EntryAddress | None


Leaf = SourceNode | AbsentNode | UnrecordedNode
Node = EntryNode | Leaf


@dataclass(frozen=True)
class Lineage:
    """What made a result: `nodes` in order of first visit, depth first, the result's own entry first.

    `str()` of it lists each entry with what it read.
    """

    nodes: tuple[Node, ...]

    @property
    def complete(self) -> bool:
        """Whether every path ends at a source or an absence. A value given to a call is a source, whatever made it."""
        return not any(isinstance(n, UnrecordedNode) for n in self.nodes)

    @property
    def reused(self) -> bool:
        """Whether an entry was served to a job that read something else of equal content than what it was made from."""
        return any(isinstance(n, EntryNode) and n.first_inputs is not None for n in self.nodes)

    def __str__(self) -> str:
        """Return the entries numbered in order, each with its call, its run and, per value read, where it came from."""
        numbers = {i: n for n, i in enumerate((i for i, n in enumerate(self.nodes) if isinstance(n, EntryNode)), 1)}
        lines: list[str] = []
        for index, node in enumerate(self.nodes):
            if isinstance(node, EntryNode):
                lines.append(f"{numbers[index]}. {_made(node)}")
                lines += [f"   {self._edge(e, numbers)}" for e in node.inputs]
                lines += [f"   {gone.port}: {gone}" for gone in node.left_out]
                lines += [
                    f"   read stream {d.stream} of the file with {d.decoder} {d.version}"
                    + ("; the file has a picture too" if d.picture else "")
                    for d in node.decoded
                ]
                lines += [
                    f"   a file it read ends too early: {c.held:,} of {c.stated:,} bytes are there" for c in node.cut
                ]
                lines += [
                    f"   {r.port}: rounded to 24 bits, a sample moved by at most {r.moved:.1e}"
                    for r in node.roundings
                    if r.moved
                ]
                if node.first_inputs is not None:
                    lines.append("   the same content was first made from:")
                    lines += [f"     {self._edge(e, numbers)}" for e in node.first_inputs]
        if not lines:
            lines.append(_named(self.nodes[0]))
        if not self.complete:
            lines.append("not complete: some of what was read is not recorded in this store")
        return "\n".join(lines)

    def _edge(self, edge: Edge, numbers: Mapping[int, int]) -> str:
        node = self.nodes[edge.node]
        if isinstance(node, EntryNode):
            origin = f"{edge.output}{'' if edge.item is None else f'[{edge.item}]'} of {numbers[edge.node]}"
        else:
            origin = _named(node)
        port = edge.port if edge.dropped or edge.position is None else f"{edge.port}[{edge.position}]"
        if edge.absent is None:
            return f"{port}: {origin}"
        origin = "no job stored it" if isinstance(node, AbsentNode) else origin
        if not edge.dropped:
            return f"{port}: absent ({edge.absent}): {origin}"
        where = "the whole list" if edge.position is None else f"position {edge.position}"
        return f"{port}: dropped {where}, absent ({edge.absent}): {origin}"


def _made(node: EntryNode) -> str:
    call = node.call
    models = [] if call.model is None else [f"{call.model.id}@{call.model.identity[:SHOWN]}"]
    if node.context.companions is None:
        models.append("companion models not recorded")
    else:
        companions = {role: ModelRef.parse(text) for role, text in node.context.companions.items()}
        models += [f"{role} {ref.id}@{ref.ref[:SHOWN]}" for role, ref in companions.items()]
    model = f" with {', '.join(models)}" if models else ""
    at = "" if not node.element else str(list(node.element))
    digest = node.stored.entry.checksum.rpartition("-")[2][:SHOWN]
    return (
        f"{call.task} {call.task_version} by {call.backend} {call.backend_version}{model}, "
        f"node {node.node}{at} of {node.run[: len('plan:') + SHOWN]}, {node.ended:%Y-%m-%d %H:%M:%S %Z}, entry {digest}"
    )


def _named(node: Node) -> str:
    if isinstance(node, SourceNode):
        shown = f"{node.identity.rpartition(':')[2][:SHOWN]}"
        return f"{node.name or 'a value given to the run that made it'} ({shown})"
    if isinstance(node, AbsentNode):
        return f"absent ({node.cause_class}: {node.cause}), no job stored it"
    assert isinstance(node, UnrecordedNode)
    entry = "" if node.entry is None else f" (entry {node.entry.checksum.rpartition('-')[2][:SHOWN]})"
    return f"not recorded: {node.reason}{entry}"


Followed = tuple[ReadRecord, "Step | Outside | UnrecordedNode | None", "str | None"]
"""What a job read, the job of whoever asks that gave it, and the name of the source it is.

Without a job, None, an entry is followed as it is recorded; where the asker cannot tell the job, its lineage ends.
"""


class Step(Protocol):
    """A job of whoever asks for a lineage: what it read, which an entry served to it need not have been made from."""

    def reads(self) -> Sequence[Followed]:
        """Return each value the job read, in the order an entry records them."""

    def left_out(self) -> Sequence[LeftOut]:
        """Return each list of the job's group it read nothing of."""

    def asked(self) -> tuple[str, tuple[int, ...]] | None:
        """Return the job's node and element, None when it is no job of a run."""


GIVEN_TO_CALL = "a value given to the call"
NOT_KNOWN = f"{GIVEN_TO_CALL}; no earlier result is known for it"
"""What a lineage calls a source of a direct call."""


@dataclass(frozen=True, eq=False)
class GivenToCall:
    """The job of a direct call: every input is a value given to the call. `given` is what it read of them.

    `behind` is, by input port, the call that gave the value, where it is known to be an earlier result.
    """

    given: tuple[ReadRecord, ...]
    behind: Mapping[str, "GivenToCall"] = field(default_factory=dict)

    def reads(self) -> Sequence[Followed]:
        """Return each input with the call that gave it, where one is known."""
        return [(read, self.behind.get(read.port), NOT_KNOWN) for read in self.given]

    def left_out(self) -> Sequence[LeftOut]:
        """Return nothing: a call has no group."""
        return ()

    def asked(self) -> None:
        """Return None: a call is no job of a run."""
        return None


class Outside:
    """A job the asker did not run, whose entry a job of the asker read or was served: what it read is not known.

    Its entry records what it was first made from, and every entry behind it is followed as one of such a job.
    """


OUTSIDE = Outside()


def ancestry(context: ReadContext, result: Stored, step: Step | None = None) -> Lineage:
    """Return the lineage of `result`, following the entries `context` reads.

    `step` is the asker's job `result` was given to: the walk follows what it and the asker's other jobs read, and
    beside it what an entry was first made from when that is something else. With None it follows what each entry
    records. An entry is one node, read once, per output identity and lineage digest it is named with and job it is
    followed for. The digest an entry is checked against covers its address and its reads, not its run, node or times.

    Raises:
        OSError, ValueError, LookupError: an entry exists and its context cannot be read for another cause than damage.
    """
    walk = _Walk(context)
    walk.visit(result, step)
    while walk.open:
        current = walk.open[-1]
        found = next(current.left, None)
        if found is None:
            walk.open.pop()
            node = walk.nodes[current.index]
            assert isinstance(node, EntryNode)
            edges = tuple(current.edges)
            first = None if current.own is None else edges[current.own :]
            walk.nodes[current.index] = replace(node, inputs=edges[: current.own], first_inputs=first)
        else:
            current.edges.append(walk.edge(*found))
    return Lineage(tuple(walk.nodes))


@dataclass
class _Open:
    """An entry whose reads are not all followed: those left, the edges found, and how many are the asker's own.

    `own` is None when the entry was made from what the asker's job read.
    """

    index: int
    left: Iterator[Followed]
    own: int | None
    edges: list[Edge]


class _Walk:
    """The nodes found so far, and the entries whose reads are not all followed yet, the latest last."""

    def __init__(self, context: ReadContext) -> None:
        self.context = context
        self.entries: dict[Stored, tuple[EntryNode | UnrecordedNode, tuple[ReadRecord, ...]]] = {}
        self.nodes: list[Node] = []
        self.seen: dict[tuple[Stored, Step | Outside | None] | Leaf, int] = {}
        self.open: list[_Open] = []

    def visit(self, found: Stored | Leaf, step: Step | Outside | None = None) -> int:
        """Return the index of `found`, a stored entry's as it was given to job `step`."""
        key = (found, step) if isinstance(found, Stored) else found
        if key in self.seen:
            return self.seen[key]
        index = self.seen[key] = len(self.nodes)
        if not isinstance(found, Stored):
            self.nodes.append(found)
            return index
        if found not in self.entries:
            self.entries[found] = _entry(self.context, found)
        node, recorded = self.entries[found]
        if isinstance(node, EntryNode) and step is not None and not isinstance(step, Outside):
            node = replace(node, left_out=tuple(step.left_out()), asked=step.asked())
        self.nodes.append(node)
        if isinstance(node, EntryNode):
            first: list[Followed] = [(read, None if step is None else OUTSIDE, None) for read in recorded]
            own = first if step is None else [] if isinstance(step, Outside) else list(step.reads())
            same = tuple(read for read, *_ in own) == recorded
            self.open.append(_Open(index, iter(own if same else [*own, *first]), None if same else len(own), []))
        return index

    def edge(self, read: ReadRecord, step: "Step | Outside | UnrecordedNode | None", name: str | None) -> Edge:
        """Return the edge of `read`, its node visited."""
        if isinstance(read, InputRead):
            return Edge(read.port, None, None, self.visit(SourceNode(read.port_identity, name)), position=read.position)
        given = read.producer
        if isinstance(step, UnrecordedNode):
            edge = Edge(read.port, None, None, self.visit(step))
        elif given is not None:
            edge = Edge(read.port, given.port, given.item, self.visit(Stored.of(given), step))
        else:
            assert isinstance(read, AbsentValueRead | DroppedRead)
            named = AbsentNode(read.cause_class, read.cause)
            leaf = UnrecordedNode("producer-unnamed", None) if read.unnamed else named
            edge = Edge(read.port, None, None, self.visit(leaf))
        if isinstance(read, ValueRead):
            return edge
        dropped = isinstance(read, DroppedRead)
        return replace(edge, absent=f"{read.cause_class}: {read.cause}", dropped=dropped, position=read.position)


def _entry(read: ReadContext, named: Stored) -> tuple[EntryNode | UnrecordedNode, tuple[ReadRecord, ...]]:
    """Return the node of entry `named` and what it records it read, nothing when it is not the entry named."""
    try:
        context = read(named)
    except FileNotFoundError:
        return UnrecordedNode("not-in-store", named.entry), ()
    except DamagedEntry:
        return UnrecordedNode("damaged", named.entry), ()
    section = recorded_sections(context)
    reads = READS_FORM.validate_python(section[READS])
    if not records(context, named.outputs, named.lineage):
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
        roundings=tuple(Rounding.model_validate(r) for r in job.get(ROUNDING, ())),
        decoded=tuple(DecodedStream.model_validate(d) for d in job.get(DECODED, ())),
        cut=tuple(CutFile.model_validate(c) for c in recorded_cuts(context)),
    )
    return node, reads
