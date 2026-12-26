"""The lineage of an output of a run as the run read it: `RunLineage`, over its events, provenance and store."""

import functools
import itertools
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import cast

from senselab_core.kernel import prov as kprov
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.graph import INPUT, PATH_SEPARATOR, LeafEdge, split
from senselab_core.kernel.rounds import at_round, edges_into, round_of
from senselab_core.runtime.execution.ancestry import (
    AbsentNode,
    Followed,
    Lineage,
    UnrecordedNode,
    ancestry,
)
from senselab_core.runtime.execution.events import Event
from senselab_core.runtime.execution.executor import EntryAddress, Stored
from senselab_core.runtime.execution.lineage import READS_ATTRIBUTE, READS_FORM, InputRead, ReadRecord
from senselab_core.runtime.execution.portable import LINEAGE_ATTRIBUTE, StoredContexts
from senselab_core.runtime.execution.records import ELEMENT_ATTRIBUTE
from senselab_core.runtime.execution.results import JobReader
from senselab_core.runtime.planner import Plan
from senselab_core.runtime.provenance import ProvStore

Job = tuple[str, tuple[int, ...]]
"""A job of the run: its node's path and its element."""


@dataclass(frozen=True)
class Recorded:
    """What the run's provenance records of one job: what it read and the lineage digest of its entry."""

    reads: tuple[ReadRecord, ...]
    lineage: str


@dataclass(frozen=True)
class RunStep:
    """A job of the run `run` follows (an `ancestry.Step`)."""

    run: "RunLineage"
    job: Job

    def reads(self) -> Sequence[Followed]:
        """Return what the job read, each value with the job that gave it and each graph input with its name."""
        return self.run.followed(self.job)


Gave = tuple[EntryAddress, str | None]
"""An entry and the output port of it that was read; None for a port that is not known."""
Giver = RunStep | UnrecordedNode
"""The job that gave a value, or that it cannot be told."""
Member = dict[Gave, Giver]
"""Who gave what one job a port reads may have given it."""


def _root(path: str) -> str:
    """Return the node of the graph that the node or output at `path` is, or is in."""
    return path.partition(".")[0].split(PATH_SEPARATOR, 1)[0]


@dataclass
class _Given:
    """Who gave each value a port was given, in position order, taken as the reads of it are followed."""

    of: dict[Gave, list[Giver]] = field(default_factory=dict)
    met: Counter[tuple[Gave, int | None]] = field(default_factory=Counter)

    def next(self, gave: Gave, item: int | None) -> Giver | None:
        """Return who gave the next read of `gave`, at list index `item` if any; None when no other job did."""
        among = self.of.get(gave) or self.of.get((gave[0], None), [])
        at = self.met[gave, item]
        self.met[gave, item] += 1
        return among[at] if at < len(among) else None


class RunLineage:
    """The lineages of the outputs of the run in `run_dir`, of plan `placed`, whose jobs `jobs` holds."""

    def __init__(self, placed: Plan, jobs: JobReader, run_dir: Path, contexts: StoredContexts) -> None:
        """Read the run's provenance when a lineage is first asked for, and entries from `contexts`."""
        self.placed = placed
        self.jobs = jobs
        self.run_dir = run_dir
        self.contexts = contexts
        self.givers: dict[Job, Giver] = {}
        self.leaves = {n.id: n for n in placed.graph.nodes}

    @functools.cached_property
    def recorded(self) -> Mapping[Job, Recorded]:
        """What each job's latest activity records."""
        found: dict[Job, tuple[datetime, Recorded]] = {}
        for activity in ProvStore.read(self.run_dir).activities():
            node = activity.node()
            if READS_ATTRIBUTE not in node:
                continue
            [association] = cast("list[dict[str, dict[str, str]]]", node["prov:qualifiedAssociation"])
            element = cast("list[int]", kprov.literal_value(node[ELEMENT_ATTRIBUTE]))
            job = association["prov:hadRole"]["senselab:nodeId"], tuple(element)
            ended = cast(datetime, kprov.literal_value(node["prov:endedAtTime"]))
            if job not in found or found[job][0] <= ended:
                reads = READS_FORM.validate_python(kprov.literal_value(node[READS_ATTRIBUTE]))
                found[job] = ended, Recorded(reads, str(kprov.literal_value(node[LINEAGE_ATTRIBUTE])))
        return {job: held for job, (_, held) in found.items()}

    @functools.cached_property
    def by_name(self) -> Mapping[str, Event]:
        """Each job's terminal event by the job's name in the source of an `Absent`: `<node>[<element>]`."""
        return {f"{node}{list(element)}": event for (node, element), event in self.jobs.latest.items()}

    def of(self, event: Event) -> Lineage:
        """Return the lineage of the result whose terminal event is `event`: its entry's, or what made it absent.

        Raises:
            LookupError: the run's provenance does not record the job that gave it.
            As `ancestry`.
        """
        if event.absent is not None:
            named = self._named(event.absent)
            if named is None:
                return Lineage((AbsentNode(event.absent.cause_class, event.absent.cause),))
            giver = self._giver(event, named)
            if isinstance(giver, UnrecordedNode):
                return Lineage((giver,))
            event = self.jobs.latest[giver.job]
        assert event.job is not None and event.entry is not None and event.output is not None
        job = event.job.node, event.job.element
        if job not in self.recorded:
            raise LookupError(f"the run's provenance records no activity of {job[0]}{list(job[1])}")
        result = Stored(event.entry, event.output, self.recorded[job].lineage)
        return ancestry(self.contexts, result, RunStep(self, job))

    def _named(self, absent: Absent) -> Gave | None:
        """Return the entry and output port that hold `absent`, None when no job stored it.

        Its source names the first of the jobs that share the entry, not the one whose reader became absent.
        """
        if absent.source is None:
            return None
        name, _, port = absent.source.rpartition(".")
        found = self.by_name.get(name)
        return None if found is None or found.entry is None else (found.entry, port)

    def _giver(self, event: Event, named: Gave) -> Giver:
        """Return the job that stored `named`, the `Absent` the job of `event` became absent by without running.

        It is followed along what that job reads, where a port takes the first `Absent` of its list. A job in a
        pipeline, route or loop may instead have become absent with all of it, by anything it reads from outside. It
        cannot be told when more than one job may have given it.
        """
        assert event.job is not None
        job = event.job.node, event.job.element
        if job not in self.givers:
            found: set[Giver] = set()
            for edges in self._ports(job[0]).values():
                found.update(self._stored(job, edges, named, first=True))
            leaf, k = round_of(self.jobs.graph, job[0])
            for other in (o for o in self.leaves if o != leaf and _root(o) == _root(leaf)):
                alike = self.jobs.axes.get(other) == self.jobs.axes.get(leaf)
                of = job[1] if alike else job[1][:1] if self.jobs.kind(other) == self.jobs.kind(leaf) else ()
                for edges in self._ports(other if k is None else at_round(other, k)).values():
                    outside = [e for e in edges if _root(e.source) != _root(leaf) or e in self._carried(leaf)]
                    found.update(self._stored((other if k is None else at_round(other, k), of), outside, named, alike))
            self.givers[job] = found.pop() if len(found) == 1 else UnrecordedNode("job-unknown", named[0])
        return self.givers[job]

    def _stored(self, job: Job, edges: Sequence[LeafEdge], named: Gave, first: bool) -> Iterator[Giver]:
        """Yield the jobs that may have given `job` the `Absent` that `named` holds by `edges`, into one port.

        They are in position order; only the first when `first`.
        """
        members = (member for edge in edges for member in self._members(job, edge))
        found = (giver for m in members if (giver := m.get(named) or m.get((named[0], None))) is not None)
        yield from itertools.islice(found, 1 if first else None)

    def _carried(self, leaf: str) -> Sequence[LeafEdge]:
        return self.jobs.graph.loops.get(_root(leaf), ())

    def _ports(self, node: str) -> dict[str, list[LeafEdge]]:
        """Return the edges into each port of `node`, in position order, and each gate of it as an edge."""
        found: dict[str, list[LeafEdge]] = {}
        for edge in sorted(edges_into(self.jobs.graph, node), key=lambda e: e.position or 0):
            found.setdefault(split(edge.target)[1], []).append(edge)
        for gate in self.leaves[round_of(self.jobs.graph, node)[0]].gates:
            found[f"gate {gate}"] = [LeafEdge(gate, gate)]
        return found

    def followed(self, job: Job) -> list[Followed]:
        """Return what `job` read, in the recorded order: each with the job that gave it, or a graph input's name.

        Equal values of several jobs or records are told apart by their order on the port they were read on.
        """
        into = self._ports(job[0])
        names = {port: self._names(job, held) for port, held in into.items()}
        given = {port: self._given(job, held) for port, held in into.items()}
        found: list[Followed] = []
        for read in self.recorded[job].reads:
            if isinstance(read, InputRead):
                found.append((read, None, next(names[read.port].get(read.port_identity, iter(())), None)))
            elif read.producer is None:
                found.append((read, None, None))
            else:
                key, item = (read.producer.entry, read.producer.port), read.producer.item
                untold = UnrecordedNode("job-unknown", key[0])
                found.append((read, given[read.port].next(key, item) or untold, None))
        return found

    def _names(self, job: Job, edges: Sequence[LeafEdge]) -> dict[str, Iterator[str]]:
        """Return the names of the graph inputs `edges` read for `job`, by their identity, in position order."""
        found: dict[str, list[str]] = {}
        for edge in edges:
            if split(edge.source)[0] == INPUT:
                for identity, name in self._inputs(job, edge):
                    found.setdefault(identity, []).append(name)
        return {identity: iter(held) for identity, held in found.items()}

    def _given(self, job: Job, edges: Sequence[LeafEdge]) -> "_Given":
        """Return who gave each value that `edges`, into one port of `job`, give it, in position order."""
        found = _Given()
        for edge in edges:
            for member in self._members(job, edge):
                for gave, giver in member.items():
                    found.of.setdefault(gave, []).append(giver)
        return found

    def _members(self, job: Job, edge: LeafEdge) -> Iterator[Member]:
        """Yield, for each job that `job` reads by `edge`, by element, who gave what it may have read of it."""
        if split(edge.source)[0] == INPUT:
            return
        port, loop = split(edge.source)[1], _root(edge.source)
        ended = loop in self.jobs.graph.loops and loop != _root(job[0])
        for event in self._read(job, edge):
            assert event.job is not None
            if event.entry is not None:
                yield {
                    **(self._round(loop, event.job.element) if ended else {}),
                    (event.entry, port): self._step((event.job.node, event.job.element), event.entry),
                }
            elif event.absent is not None and (named := self._named(event.absent)) is not None:
                yield {named: self._giver(event, named)}

    def _round(self, loop: str, element: tuple[int, ...]) -> Member:
        """Return the jobs of the last round of `loop` at `element`: one of them gave the `Absent` that ended it."""
        found: Member = {}
        for leaf in (leaf for leaf in self.leaves if _root(leaf) == loop):
            event = self.jobs.by_node.get(leaf, {}).get(element)
            if event is not None and event.entry is not None and event.job is not None:
                step = self._step((event.job.node, element), event.entry)
                twin = UnrecordedNode("job-unknown", event.entry)
                found[event.entry, None] = twin if (event.entry, None) in found else step
        return found

    def _step(self, job: Job, entry: EntryAddress) -> Giver:
        """Return `job`, which gave `entry`, when the run's provenance records it."""
        return RunStep(self, job) if job in self.recorded else UnrecordedNode("job-unknown", entry)

    def _inputs(self, job: Job, edge: LeafEdge) -> Iterator[tuple[str, str]]:
        """Yield each record's identity of the graph input `edge` reads for `job`, and what a user knows it by."""
        port = split(edge.source)[1]
        records = self.jobs.records(*job)
        rows = self.placed.manifest.rows
        for row in range(len(rows)) if records is None else records:
            if port in rows[row].inputs:
                shared = records is None and edge.kind != "gather"
                of = "" if shared else f" of record {rows[row].id!r}"
                yield rows[row].inputs[port], f"input {port!r}{of}"

    def _read(self, job: Job, edge: LeafEdge) -> Iterator[Event]:
        """Yield the terminal events of the jobs that `job` reads by `edge`, by element."""
        graph, (node, element) = self.jobs.graph, job
        leaf, k = round_of(graph, node)
        source = split(edge.source)[0]
        loop = _root(source)
        if k is not None and loop == _root(leaf):
            source = at_round(source, k - 1 if edge in graph.loops[loop] else k)
        for parent, pattern in self.jobs.reads(node, element):
            if parent == round_of(graph, source)[0]:
                yield from self.jobs.matching(source, pattern)
