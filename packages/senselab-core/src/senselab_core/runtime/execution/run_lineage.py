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
from senselab_core.kernel.graph import INPUT, PATH_SEPARATOR, LeafEdge, LoopNode, split
from senselab_core.kernel.identity import is_gather
from senselab_core.kernel.rounds import at_round, edges_into, round_of
from senselab_core.runtime.execution.ancestry import (
    OUTSIDE,
    AbsentNode,
    Followed,
    Lineage,
    UnrecordedNode,
    ancestry,
)
from senselab_core.runtime.execution.events import RESULTS, Event
from senselab_core.runtime.execution.executor import EntryAddress, Stored
from senselab_core.runtime.execution.lineage import READS_ATTRIBUTE, READS_FORM, InputRead, ReadRecord
from senselab_core.runtime.execution.portable import EXTERNAL_ATTRIBUTE, LINEAGE_ATTRIBUTE, StoredContexts
from senselab_core.runtime.execution.records import ELEMENT_ATTRIBUTE
from senselab_core.runtime.execution.results import JobReader, LeftOut, Pattern
from senselab_core.runtime.execution.run import latest_attempt
from senselab_core.runtime.planner import Plan
from senselab_core.runtime.provenance import ProvStore, document_job

Job = tuple[str, tuple[int, ...]]
"""A job of the run: its node's path and its element."""


@dataclass(frozen=True)
class Recorded:
    """What the run's provenance records of one job: what it read and the lineage digest of its entry.

    `external` is the entries it read that an earlier run stored.
    """

    reads: tuple[ReadRecord, ...]
    lineage: str
    external: frozenset[EntryAddress] = frozenset()


@dataclass(frozen=True)
class RunStep:
    """A job of the run `run` follows (an `ancestry.Step`)."""

    run: "RunLineage"
    job: Job

    def reads(self) -> Sequence[Followed]:
        """Return what the job read, each value with the job that gave it and each graph input with its name."""
        return self.run.followed(self.job)

    def left_out(self) -> Sequence[LeftOut]:
        """Return each list of the job's group that is absent or empty in the run."""
        return tuple(self.run.jobs.left_out(*self.job))

    def asked(self) -> Job:
        """Return the job."""
        return self.job


Gave = tuple[EntryAddress, str]
"""An entry and the output port of it that was read."""
Giver = RunStep | UnrecordedNode
"""The job that gave a value, or that it cannot be told."""
Member = dict[Gave, Giver]
"""Who gave what one job a port reads may have given it."""


def _named(job: Job) -> str:
    """Return the name of `job` in the source of an `Absent`: `<node>[<element>]`."""
    return f"{job[0]}{list(job[1])}"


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
        among = self.of.get(gave, [])
        at = self.met[gave, item]
        self.met[gave, item] += 1
        return among[at] if at < len(among) else None


def input_name(port: str, record: str | None) -> str:
    """Return what a user knows input `port` of a run by, `record` its record, or None when it is one for the run."""
    return f"input {port!r}{'' if record is None else f' of record {record!r}'}"


def external_reads(node: Mapping[str, object]) -> frozenset[EntryAddress]:
    """Return the entries that the job of the activity `node` read and an earlier run stored."""
    listed = kprov.literal_value(node[EXTERNAL_ATTRIBUTE]) if EXTERNAL_ATTRIBUTE in node else []
    return frozenset(EntryAddress.model_validate(e) for e in cast("list[object]", listed))


def stated_job(node: Mapping[str, object]) -> Job:
    """Return the job the activity `node` says it is of, by its association's role and its element."""
    associations = cast("list[dict[str, dict[str, str]]]", node["prov:qualifiedAssociation"])
    [name] = {a["prov:hadRole"]["senselab:nodeId"] for a in associations}
    return name, tuple(cast("list[int]", kprov.literal_value(node[ELEMENT_ATTRIBUTE])))


class WrongDocument(ValueError):
    """A document of a run's provenance is about another job than its name says."""


class RunLineage:
    """The lineages of the outputs of the run in `run_dir`, of plan `placed`, whose jobs `jobs` holds."""

    def __init__(self, placed: Plan, jobs: JobReader, run_dir: Path) -> None:
        """Read what the run's provenance has of a job when it is first asked for."""
        self.placed = placed
        self.jobs = jobs
        self.run_dir = run_dir
        self.replaced: set[Job] = set()
        self._recorded: dict[Job, Recorded | None] = {}
        self.leaves = {n.id: n for n in placed.graph.nodes}
        loops = [n for n in placed.logical.graph.nodes if isinstance(n, LoopNode)]
        self.until = {n.id: f"{n.id}{PATH_SEPARATOR}{n.body.outputs[n.until]}" for n in loops}

    @functools.cached_property
    def _documents(self) -> Mapping[str, Sequence[str]]:
        return ProvStore.by_job(self.run_dir)

    @functools.cached_property
    def _latest_attempt(self) -> str:
        return latest_attempt(self.run_dir)

    def recorded(self, job: Job) -> Recorded | None:
        """Return what the latest activity of `job` records, None for none: only the documents about it are read.

        `replaced` then holds it when its activities differ and the latest may be of a later attempt than its event.

        Raises:
            WrongDocument: a document named for `job` is about another one.
        """
        if job not in self._recorded:
            self._recorded[job] = self._read_recorded(job)
        return self._recorded[job]

    def _read_recorded(self, job: Job) -> Recorded | None:
        names = self._documents.get(document_job(*job), [])
        found: list[tuple[datetime, Recorded]] = []
        for activity in ProvStore.from_documents(ProvStore.read_documents(self.run_dir, names)).activities():
            node = activity.node()
            if (stated := stated_job(node)) != job:
                raise WrongDocument(f"a document named for {_named(job)} is about {_named(stated)}: {', '.join(names)}")
            reads = READS_FORM.validate_python(kprov.literal_value(node[READS_ATTRIBUTE]))
            held = Recorded(reads, str(kprov.literal_value(node[LINEAGE_ATTRIBUTE])), external_reads(node))
            found.append((cast(datetime, kprov.literal_value(node["prov:endedAtTime"])), held))
        if not found:
            return None
        event = self.jobs.latest.get(job)
        if any(held != found[0][1] for _, held in found) and event and event.attempt != self._latest_attempt:
            self.replaced.add(job)
        return max(reversed(found), key=lambda f: f[0])[1]

    @functools.cached_property
    def by_name(self) -> Mapping[str, Event]:
        """Each job's terminal event by the job's name in the source of an `Absent`: `<node>[<element>]`."""
        return {_named(job): event for job, event in self.jobs.latest.items()}

    def of(self, event: Event, contexts: StoredContexts) -> Lineage:
        """Return the lineage of the result whose terminal event is `event`: its entry's, or what made it absent.

        Entries are read from `contexts`.

        Raises:
            LookupError: the run's provenance has no document about a job that is followed.
            WrongDocument: a document is about another job than its name says.
            As `ancestry`.
        """
        if event.absent is not None:
            stored = self._stored(event.absent)
            if stored is None:
                return Lineage((AbsentNode(event.absent.cause_class, event.absent.cause),))
            event, _ = stored
        assert event.job is not None and event.entry is not None and event.output is not None
        job = event.job.node, event.job.element
        recorded = self._required(job)
        if job in self.replaced:
            return Lineage((UnrecordedNode("replaced", event.entry),))
        result = Stored(event.entry, event.output, recorded.lineage)
        return ancestry(contexts, result, RunStep(self, job))

    def _required(self, job: Job) -> Recorded:
        """Return `recorded` of `job`.

        Raises:
            LookupError: there is none.
        """
        if (recorded := self.recorded(job)) is None:
            raise LookupError(
                f"the run's provenance has no document about {_named(job)}; one of an earlier version of senselab "
                "does not name the job it is about"
            )
        return recorded

    def misnamed(self) -> Iterator[str]:
        """Yield, as one sentence, each producer or source of an `Absent` the run records that its job does not read.

        A job with a result and no document of its own, or with one that is about another job, is one too.
        """
        yield from dict.fromkeys(self._misnamed_reads())
        for (node, element), event in sorted(self.jobs.latest.items()):
            absent = event.absent
            stored = None if absent is None else self._stored(absent)
            if absent is None or stored is None:
                continue
            read_by = self._upstream((node, element))
            if not any(e is stored[0] or (e.absent is not None and e.absent.source == absent.source) for e in read_by):
                yield f"{node}{list(element)} is absent by {absent.source}, which it does not read"

    def _misnamed_reads(self) -> Iterator[str]:
        """Yield what `misnamed` says of the documents: each job's own, and the producers it names."""
        for job, event in sorted(self.jobs.latest.items()):
            try:
                yield from list(self._misread_by(job, event))
            except WrongDocument as wrong:
                yield str(wrong)

    def _misread_by(self, job: Job, event: Event) -> Iterator[str]:
        """Yield what `misnamed` says of the document of `job`, whose terminal event is `event`."""
        if (recorded := self.recorded(job)) is None:
            if event.kind in RESULTS:
                yield f"{_named(job)} has no document of its own"
            return
        given = self._given_to(job)
        for read in recorded.reads:
            if isinstance(read, InputRead) or read.producer is None:
                continue
            entry, port = read.producer.entry, read.producer.port
            if entry in recorded.external:
                continue
            if given[read.port].next((entry, port), read.producer.item) is None:
                named = f"entry {entry.checksum}/{entry.fingerprint} on {read.port!r}"
                yield f"{_named(job)} read {named}, which no job it reads gave"

    def _upstream(self, job: Job) -> Iterator[Event]:
        """Yield the terminal events of the jobs that `job`, or a node skipped with it, reads.

        They are with those `_read` yields.
        """
        leaf, k = round_of(self.jobs.graph, job[0])
        for other in (o for o in self.leaves if _root(o) == _root(leaf)):
            axes = itertools.zip_longest(job[1], self.jobs.axes[leaf], self.jobs.axes[other])
            at = tuple(index if own == its else None for index, own, its in axes)[: len(self.jobs.axes[other])]
            node = other if k is None else at_round(other, k)
            for edge in itertools.chain.from_iterable(self._ports(node).values()):
                yield from (event for made in self._read((node, at), edge) for event, _ in made)

    def _stored(self, absent: Absent) -> tuple[Event, str] | None:
        """Return the terminal event of the job that stored `absent` and the output port, None when no job did."""
        if absent.source is None:
            return None
        name, _, port = absent.source.rpartition(".")
        found = self.by_name.get(name)
        return None if found is None or found.entry is None else (found, port)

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
        names = {port: self._names(job, held) for port, held in self._ports(job[0]).items()}
        given = self._given_to(job)
        found: list[Followed] = []
        recorded = self._required(job)
        for read in recorded.reads:
            if isinstance(read, InputRead):
                bound = names[read.port]
                own = read.position is None or read.port_identity in bound
                identity = read.port_identity if own else next(filter(is_gather, bound), "")
                found.append((read, None, next(bound.get(identity, iter(())), None)))
            elif read.producer is None:
                found.append((read, None, None))
            else:
                key, item = (read.producer.entry, read.producer.port), read.producer.item
                outside = key[0] in recorded.external
                untold = OUTSIDE if outside else UnrecordedNode("job-unknown", key[0])
                found.append((read, given[read.port].next(key, item) or untold, None))
        return found

    def _names(self, job: Job, edges: Sequence[LeafEdge]) -> dict[str, Iterator[str]]:
        """Return the names of the graph inputs `edges` read for `job`, by their identity, in position order.

        A list bound member by member has one name for all of them.
        """
        found: dict[str, list[str]] = {}
        for edge in edges:
            if split(edge.source)[0] == INPUT:
                for identity, name in self._inputs(job, edge):
                    found.setdefault(identity, []).append(name)
        return {i: itertools.repeat(held[0]) if is_gather(i) else iter(held) for i, held in found.items()}

    def _given_to(self, job: Job) -> dict[str, "_Given"]:
        """Return who gave each value each port of `job` was given."""
        return {port: self._given(job, held) for port, held in self._ports(job[0]).items()}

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
        for held in self._read(job, edge):
            found: Member = {}
            for made, port in held:
                stored = (made, port) if made.absent is None else self._stored(made.absent)
                if stored is not None and stored[0].entry is not None and stored[0].job is not None:
                    entry, of = stored[0].entry, stored[0].job
                    found[entry, stored[1]] = self._step((of.node, of.element), entry)
            yield found

    def _step(self, job: Job, entry: EntryAddress) -> Giver:
        """Return `job`, which gave `entry`, when the run's provenance records it and no later attempt replaced it."""
        if self.recorded(job) is None:
            return UnrecordedNode("job-unknown", entry)
        return UnrecordedNode("replaced", entry) if job in self.replaced else RunStep(self, job)

    def _inputs(self, job: Job, edge: LeafEdge) -> Iterator[tuple[str, str]]:
        """Yield each record's identity of the graph input `edge` reads for `job`, and what a user knows it by."""
        port = split(edge.source)[1]
        records = self.jobs.records(*job)
        rows = self.placed.manifest.rows
        for row in range(len(rows)) if records is None else records:
            if port in rows[row].inputs:
                shared = records is None and edge.kind != "gather"
                yield rows[row].inputs[port], input_name(port, None if shared else rows[row].id)

    def _read(self, job: tuple[str, Pattern], edge: LeafEdge) -> Iterator[list[tuple[Event, str]]]:
        """Yield, for each job that `job` reads by `edge`, by element, its terminal event and the port read.

        An event that may have made it absent is with it: of the node that ended the loop it is in, before it; and in
        place of a node that has no element, as its list is absent, the events of what that node reads.
        """
        graph, (node, element) = self.jobs.graph, job
        leaf, k = round_of(graph, node)
        source, port = split(edge.source)
        loop = _root(source)
        if k is not None and loop == _root(leaf):
            source = at_round(source, k - 1 if edge in graph.loops[loop] else k)
        until, done = split(self.until[loop]) if loop in self.until and loop != _root(leaf) else (None, "")
        for parent, pattern in self.jobs.reads(node, element) if source != INPUT else ():
            if parent != round_of(graph, source)[0]:
                continue
            events = self.jobs.matching(source, pattern)
            for event in events:
                assert event.job is not None
                last = None if until is None else self.jobs.by_node.get(until, {}).get(event.job.element)
                yield [*([] if last is None else [(last, done)]), (event, port)]
            if not events and self.jobs.per_element(source):
                into = itertools.chain.from_iterable(self._ports(source).values())
                yield [made for fed in into for held in self._read((source, pattern), fed) for made in held]
