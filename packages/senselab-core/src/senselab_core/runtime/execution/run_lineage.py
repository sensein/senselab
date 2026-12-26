"""The lineage of an output of a run as the run read it: `RunLineage`, over its events, provenance and store."""

import functools
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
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
    Stored,
    StoredContexts,
    ancestry,
)
from senselab_core.runtime.execution.events import Event
from senselab_core.runtime.execution.executor import EntryAddress
from senselab_core.runtime.execution.lineage import READS_ATTRIBUTE, READS_FORM, InputRead, ReadRecord
from senselab_core.runtime.execution.portable import LINEAGE_ATTRIBUTE
from senselab_core.runtime.execution.records import ELEMENT_ATTRIBUTE
from senselab_core.runtime.execution.results import JobReader
from senselab_core.runtime.planner import Plan
from senselab_core.runtime.provenance import ProvStore
from senselab_core.vendor.pydra.engine.portable.store import PortableStore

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


class RunLineage:
    """The lineages of the outputs of the run in `run_dir`, of plan `placed`, whose jobs `jobs` holds."""

    def __init__(self, placed: Plan, jobs: JobReader, run_dir: Path, store: PortableStore) -> None:
        """Read the run's provenance when a lineage is first asked for, and entries from `store`."""
        self.placed = placed
        self.jobs = jobs
        self.run_dir = run_dir
        self.contexts = StoredContexts(store)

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
            giver = self._giver(event.absent)
            if giver is None:
                return Lineage((AbsentNode(event.absent.cause_class, event.absent.cause),))
            event = giver
        assert event.job is not None and event.entry is not None and event.output is not None
        job = event.job.node, event.job.element
        if job not in self.recorded:
            raise LookupError(f"the run's provenance records no activity of {job[0]}{list(job[1])}")
        result = Stored(event.entry, event.output, self.recorded[job].lineage)
        return ancestry(self.contexts, result, RunStep(self, job))

    def _giver(self, absent: Absent) -> Event | None:
        """Return the terminal event of the job that stored `absent`, None when no job did."""
        found = None if absent.source is None else self.by_name.get(absent.source.rpartition(".")[0])
        return found if found is not None and found.entry is not None else None

    def followed(self, job: Job) -> list[Followed]:
        """Return what `job` read, in the recorded order: each with the job that gave it, or a graph input's name.

        Equal values of several jobs or records are told apart by their order on the port they were read on.
        """
        node, element = job
        edges = sorted(edges_into(self.jobs.graph, node), key=lambda e: e.position or 0)
        given = {port: self._given(job, [e for e in edges if split(e.target)[1] == port]) for port in self._ports(job)}
        met: Counter[tuple[str, EntryAddress | str, int | None]] = Counter()
        found: list[Followed] = []
        for read in self.recorded[job].reads:
            producer = None if isinstance(read, InputRead) else read.producer
            value: EntryAddress | str
            if isinstance(read, InputRead):
                value, item = read.port_identity, None
            elif producer is not None:
                value, item = producer.entry, producer.item
            else:
                found.append((read, None, None))
                continue
            among = given[read.port].get(value, ())
            at = min(met[read.port, value, item], len(among) - 1)
            met[read.port, value, item] += 1
            giver = among[at] if among else None
            found.append((read, None, giver) if isinstance(giver, str) else (read, giver, None))
        return found

    def _ports(self, job: Job) -> set[str]:
        return {read.port for read in self.recorded[job].reads}

    def _given(self, job: Job, edges: Sequence[LeafEdge]) -> dict[EntryAddress | str, list[RunStep | str]]:
        """Return what `edges`, into one port of `job`, give it, in position order: who gave each entry and input.

        An entry is by its address, given by a job; a graph input is by its identity, given by its name.
        """
        found: dict[EntryAddress | str, list[RunStep | str]] = {}
        for edge in edges:
            if split(edge.source)[0] == INPUT:
                for identity, name in self._inputs(job, edge):
                    found.setdefault(identity, []).append(name)
                continue
            for event in self._read(job, edge):
                giver = event if event.absent is None else self._giver(event.absent)
                if giver is not None and giver.entry is not None and giver.job is not None:
                    at = giver.job.node, giver.job.element
                    if at in self.recorded:
                        found.setdefault(giver.entry, []).append(RunStep(self, at))
        return found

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
        loop = source.split(PATH_SEPARATOR, 1)[0]
        if k is not None and loop == leaf.split(PATH_SEPARATOR, 1)[0]:
            source = at_round(source, k - 1 if edge in graph.loops[loop] else k)
        for parent, pattern in self.jobs.reads(node, element):
            if parent == round_of(graph, source)[0]:
                yield from self.jobs.matching(source, pattern)
