"""What a run gave: each record's and each group's outputs, fault or not-run, read lazily from its events and store.

`read_results` scopes each graph output by how its node runs: per record (its elements included), per group of an
`over` key, or once.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from senselab_core.kernel.dataset import Record
from senselab_core.kernel.graph import (
    INPUT,
    PATH_SEPARATOR,
    LeafGraph,
    element_axis,
    group_key,
    node_splits,
    order,
    split,
)
from senselab_core.kernel.refused import Refused
from senselab_core.kernel.rounds import round_of
from senselab_core.kernel.time import ClockFrame
from senselab_core.runtime.call import packaged
from senselab_core.runtime.execution.events import Event, LoopEnd, terminal_events
from senselab_core.runtime.execution.executor import EntryAddress, FaultRecord
from senselab_core.runtime.execution.outputs import served_form
from senselab_core.runtime.planner import Plan

if TYPE_CHECKING:
    from senselab_core.runtime.execution.run import Run


class MissingExtra(ImportError, Refused):
    """An optional package a call needs is not installed; `extra` names it."""

    def __init__(self, extra: str) -> None:
        """Name the missing package."""
        super().__init__(f"this needs {extra!r}, which is not installed; install it to use this")
        self.extra = extra


@dataclass(frozen=True)
class Output:
    """What one record gave: each graph output's value by name, with the entry and output identity it came from.

    A graph output whose job completed absent is its kernel `Absent`, from no entry. `loops` holds how each loop node
    ended for the record (or the run's, for a loop not per record).
    """

    outputs: Mapping[str, object]
    entries: Mapping[str, EntryAddress] = field(default_factory=dict)
    identities: Mapping[str, str] = field(default_factory=dict)
    loops: Mapping[str, LoopEnd] = field(default_factory=dict)


@dataclass(frozen=True)
class NotRun:
    """A record some job of which did not run: `blocked` (by `because`), `cancelled` or still `pending`."""

    kind: Literal["blocked", "cancelled", "pending"]
    because: FaultRecord | None = None


@dataclass(frozen=True)
class Group:
    """The records an `over` node runs once for: its grouping `key`, the key's `value` and the records' ids in order."""

    key: str
    value: str
    records: tuple[str, ...]


@dataclass(frozen=True)
class OnceJob:
    """A job run once for the run rather than per record or group: its node and its element (`()` for the one)."""

    node: str
    element: tuple[int, ...]


Given = Output | FaultRecord | NotRun
"""What one record or group gave."""
Item = tuple[Record, Given]
"""One record and what it gave."""
Entry = tuple[Record, "Given | Callable[[], Given]"]
GroupEntry = tuple[Group, "Given | Callable[[], Given]"]


class ResultSet:
    """The results of a run over records: `(record, output, fault or not-run)` in record order, read when asked.

    An entry may be given as a callable, which is called once, on first access; a `Run`'s results read each record's
    outputs from the result store that way. `shared` holds the graph outputs of nodes that run once for every record
    (a gather and what follows it); `groups` holds, per grouping key, the graph outputs of its nodes and each group's
    `(Group, what it gave)` in key value order. `once_failed` holds each job run once that failed, with its fault. `run`
    is the `Run` they belong to, if any.
    """

    def __init__(
        self,
        entries: Sequence[Entry],
        shared: Mapping[str, "Given | Callable[[], Given]"] | None = None,
        groups: Mapping[str, tuple[Sequence[str], Sequence[GroupEntry]]] | None = None,
        *,
        once_failed: Sequence[tuple[OnceJob, FaultRecord]] = (),
        run: "Run | None" = None,
    ) -> None:
        """Hold `entries` in the order given."""
        self._entries = list(entries)
        self._shared = dict(shared or {})
        self._groups = {key: list(held) for key, (_, held) in (groups or {}).items()}
        self._grouped = {name: key for key, (names, _) in (groups or {}).items() for name in names}
        self._once_failed = list(once_failed)
        self.run = run

    def _given(self, index: int) -> Item:
        record, held = self._entries[index]
        if callable(held):
            held = held()
            self._entries[index] = (record, held)
        return record, held

    @property
    def shared(self) -> Mapping[str, Given]:
        """The graph outputs of the nodes that run once, by name."""
        for name, held in self._shared.items():
            if callable(held):
                self._shared[name] = held()
        return dict(self._shared)  # type: ignore[arg-type]

    @property
    def groups(self) -> Mapping[str, list[tuple[Group, Given]]]:
        """What each group gave, per grouping key, in key value order."""
        found: dict[str, list[tuple[Group, Given]]] = {}
        for key, held in self._groups.items():
            for i, (group, given) in enumerate(held):
                read = given() if callable(given) else given
                held[i] = (group, read)
                found.setdefault(key, []).append((group, read))
        return found

    def __iter__(self) -> Iterator[Item]:
        """Iterate `(record, what it gave)` in record order."""
        return (self._given(i) for i in range(len(self._entries)))

    def __len__(self) -> int:
        """Return the number of records."""
        return len(self._entries)

    def __getitem__(self, index: int) -> Item:
        """Return the `index`-th record and what it gave."""
        return self._given(index)

    @property
    def failures(self) -> list[tuple[Record | Group | OnceJob, FaultRecord]]:
        """The records that failed, then the groups, then the jobs run once, with their faults."""
        held = [*self, *(item for items in self.groups.values() for item in items)]
        return [*((r, o) for r, o in held if isinstance(o, FaultRecord)), *self._once_failed]

    def outputs(self, port: str) -> dict[str, object]:
        """Return output `port` of each record by its id, or of each group by its key value, as `port` runs.

        A fault or `NotRun` stands in for a record or group that gave no outputs.

        Raises:
            KeyError: a record or group that gave outputs has no output `port`.
        """
        key = self._grouped.get(port)
        held = [(r.id, o) for r, o in self] if key is None else [(g.value, o) for g, o in self.groups[key]]
        return {name: o.outputs[port] if isinstance(o, Output) else o for name, o in held}

    def to_frame(self) -> Any:  # noqa: ANN401 - a pandas DataFrame
        """Return a data frame of the records: an `id` column, a column per output, `fault` and `not_run` columns.

        The index is the records' entities, one level per entity name; records with no entities are indexed by id.

        Raises:
            MissingExtra: pandas is not installed.
        """
        try:
            import pandas  # noqa: PLC0415 - optional
        except ImportError as err:
            raise MissingExtra("pandas") from err
        items = list(self)
        ports = sorted({p for _, o in items if isinstance(o, Output) for p in o.outputs})
        names = sorted({n for r, _ in items for n in r.entities})
        if names:
            index = pandas.MultiIndex.from_tuples(
                [tuple(r.entities.get(n) for n in names) for r, _ in items], names=names
            )
        else:
            index = pandas.Index([r.id for r, _ in items], name="id")
        columns: dict[str, list[object]] = {"id": [r.id for r, _ in items]}
        for port in ports:
            columns[port] = [o.outputs.get(port) if isinstance(o, Output) else None for _, o in items]
        columns["fault"] = [o.fault if isinstance(o, FaultRecord) else None for _, o in items]
        columns["not_run"] = [o.kind if isinstance(o, NotRun) else None for _, o in items]
        return pandas.DataFrame(columns, index=index)


_Pattern = tuple[int | None, ...]
"""A job's element, None for an index any job matches."""

Reader = Callable[[EntryAddress, str], "Mapping[str, object] | None"]
"""Reads stored outputs by entry and output identity."""


@dataclass(frozen=True)
class _Scope:
    """The jobs one read covers: the run's (`row` None), a record's (`row`) or a group's (`row` its index, `key`)."""

    row: int | None = None
    key: str | None = None


def _parents(graph: LeafGraph) -> dict[str, set[str]]:
    """Return the nodes each node of `graph` reads: by edge, by route gate, and by a loop's round before."""
    parents: dict[str, set[str]] = {}
    carried = (edge for edges in graph.loops.values() for edge in edges)
    for edge in (*graph.edges, *carried):
        if (source := split(edge.source)[0]) != INPUT:
            parents.setdefault(split(edge.target)[0], set()).add(source)
    for gated in graph.nodes:
        parents.setdefault(gated.id, set()).update(split(gate)[0] for gate in gated.gates)
    return parents


class _Reader:
    """Reads the graph outputs of one record, one group or the run from the terminal event of each job."""

    def __init__(
        self, graph: LeafGraph, events: Sequence[Event], read: "Reader", groups: Mapping[str, Sequence[Sequence[int]]]
    ) -> None:
        self.graph = graph
        self.axes = node_splits(graph)
        self.groups = groups
        self.read = read
        self.latest = terminal_events(events)
        self.rounds: dict[tuple[str, tuple[int, ...]], list[Event]] = {}
        for (node, element), event in sorted(self.latest.items()):
            leaf, k = round_of(graph, node)
            if k is not None:
                self.rounds.setdefault((leaf, element), []).append(event)
        self.loops: dict[tuple[int, ...], dict[str, LoopEnd]] = {}
        ended = (e for e in events if e.kind == "loop" and e.job is not None and e.loop is not None)
        for event in sorted(ended, key=lambda e: (e.epoch, e.ordinal, e.writer, e.seq)):
            assert event.job is not None and event.loop is not None
            self.loops.setdefault(event.job.element, {})[event.job.node] = event.loop
        self.elements: dict[tuple[str, tuple[int, ...]], list[Event]] = {}
        for (node, element), event in sorted(self.latest.items()):
            if self.per_element(node):
                self.elements.setdefault((node, element[: 0 if self.kind(node).row is None else 1]), []).append(event)
        self.failed = [
            (node, element, e.failure)
            for (node, element), e in sorted(self.latest.items())
            if e.kind == "failed" and e.failure is not None
        ]
        self.failed_at: dict[tuple[str, _Pattern], list[tuple[tuple[int, ...], FaultRecord]]] = {}
        for node, element, failure in self.failed:
            leaf = round_of(graph, node)[0]
            for at in {(leaf, element[:1]), (leaf, ())}:
                self.failed_at.setdefault(at, []).append((element, failure))
        for held in self.failed_at.values():
            held.sort(key=lambda found: found[0])
        self.parents = _parents(graph)
        self.group_of = {key: {row: g for g, rows in enumerate(found) for row in rows} for key, found in groups.items()}
        self.position = {node: i for i, node in enumerate(order(graph))}
        self.held: dict[tuple[EntryAddress, str], Mapping[str, object] | None] = {}

    def _splits(self, node: str) -> tuple[str, ...]:
        return self.axes.get(round_of(self.graph, node)[0], ())

    def kind(self, node: str) -> _Scope:
        """Return the kind of scope `node`'s jobs fall in, `row` 0 standing for any record or group."""
        axes = self._splits(node)
        key = group_key(axes)
        return _Scope(0) if axes[:1] == (INPUT,) else _Scope() if key is None else _Scope(0, key)

    def per_element(self, node: str) -> bool:
        """Whether `node` runs per element of a list."""
        return any(map(element_axis, self._splits(node)))

    def _ended(self, node: str, scope: _Scope) -> Sequence[Event | None]:
        """Return the terminal event of `node`'s job in `scope`, or of each element or round; None for none."""
        element = () if scope.row is None else (scope.row,)
        if self.per_element(node):
            return self.elements.get((node, element), [])
        if node.split(PATH_SEPARATOR, 1)[0] not in self.graph.loops:
            return [self.latest.get((node, element))]
        return self.rounds.get((node, element)) or [None]

    def _reads(self, node: str, element: _Pattern) -> Iterator[tuple[str, _Pattern]]:
        """Return the jobs that job `element` of `node` reads, by edge, route gate or loop round, as patterns.

        A pattern holds a job's element with None for each index not fixed: a job run once reads every job of a node.
        """
        axes = self._splits(node)
        key = group_key(axes)
        head = element[0] if element and (axes[:1] == (INPUT,) or key is not None) else None
        rows = None if head is None else (head,) if key is None else self.groups[key][head]
        fixed = {axis: at for axis, at in zip(axes, element, strict=False) if element_axis(axis) and at is not None}
        for parent in self.parents.get(round_of(self.graph, node)[0], ()):
            splits = self._splits(parent)
            tail = tuple(fixed.get(axis) for axis in splits if element_axis(axis))
            over = group_key(splits)
            if splits[:1] != (INPUT,) and over is None:
                yield parent, tail
            elif rows is None:
                yield parent, (None, *tail)
            else:
                heads = rows if over is None else sorted({self.group_of[over][r] for r in rows})
                yield from ((parent, (h, *tail)) for h in heads)

    def _failure(self, node: str, pattern: _Pattern) -> tuple[tuple[int, ...], FaultRecord] | None:
        """Return the first failed job of `node`, by element, that `pattern` matches."""
        head = pattern[:1] if pattern[:1] != (None,) else ()
        for element, failure in self.failed_at.get((node, head), []):
            if all(want is None or want == at for want, at in zip(pattern, element, strict=False)):
                return element, failure
        return None

    def _because(self, node: str, element: tuple[int, ...]) -> FaultRecord | None:
        """Return the failure of the nearest failed job upstream of job `element` of `node`, if one failed.

        Upstream jobs are searched breadth first; among the failed ones at one distance, the first in graph order and
        then by element is named.
        """
        level: list[tuple[str, _Pattern]] = [(round_of(self.graph, node)[0], element)]
        seen = set(level)
        while level:
            reached = (read for job in level for read in self._reads(*job))
            level = [read for read in dict.fromkeys(reached) if read not in seen]
            seen.update(level)
            failed = [(self.position[n], *found) for n, pattern in level if (found := self._failure(n, pattern))]
            if failed:
                return min(failed, key=lambda found: found[:2])[2]
        return None

    def _stopped(self, event: Event | None) -> Given | None:
        """Return why the job whose terminal event is `event` gave nothing, or None if it gave something."""
        if event is None:
            return NotRun("pending")
        if event.kind == "failed":
            return event.failure
        if event.kind == "blocked":
            return NotRun("blocked", None if event.job is None else self._because(event.job.node, event.job.element))
        return NotRun("cancelled") if event.kind == "cancelled" else None

    def gave(self, name: str, scope: _Scope) -> tuple[EntryAddress | None, str | None, object] | Given:
        """Return graph output `name` of `scope` as (entry, output identity, value), or why it is not.

        A job that completed absent gives its kernel `Absent`, from no entry. A value is served on its port's frame in
        the run and each list item on its own (the event's `port_frames` and `element_frames`), so twins that share an
        entry are each served on their own clocks.
        """
        node, port = split(self.graph.outputs[name])
        event = self.latest.get((node, () if scope.row is None else (scope.row,)))
        stopped = self._stopped(event)
        if stopped is not None:
            return stopped
        if event is not None and event.kind == "absent" and event.absent is not None:
            return None, None, event.absent
        assert event is not None and event.entry is not None and event.output is not None
        wanted = (event.entry, event.output)
        if wanted not in self.held:
            self.held[wanted] = self.read(*wanted)
        found = self.held[wanted]
        if found is None or port not in found:
            return FaultRecord.gap_of("MissingOutput", f"output {port!r} of {node!r} is not in the result store")
        frame, items = event.port_frames.get(port, ClockFrame()), event.element_frames.get(port, ())
        if not frame.pairs and not any(f.pairs for f in items):
            return event.entry, event.output, found[port]
        task = next(n.task for n in self.graph.nodes if n.id == round_of(self.graph, node)[0])
        declared = packaged().registry.spec(task).outputs[port]
        return event.entry, event.output, served_form(task, port, declared, found[port], frame, items)

    def collect(self, names: Sequence[str], scope: _Scope) -> Given:
        """Return the graph outputs `names` of `scope`, or why it gave none.

        A scope any of whose jobs, per element included, failed, was blocked or cancelled gives that even when outputs
        are held.
        """
        kind = _Scope(None if scope.row is None else 0, scope.key)
        for node in order(self.graph):
            if self.kind(node) == kind:
                for event in self._ended(node, scope):
                    stopped = self._stopped(event)
                    if stopped is not None:
                        return stopped
        values: dict[str, object] = {}
        entries: dict[str, EntryAddress] = {}
        identities: dict[str, str] = {}
        for name in names:
            found = self.gave(name, scope)
            if isinstance(found, Output | FaultRecord | NotRun):
                return found
            entry, identity, values[name] = found
            if entry is not None and identity is not None:
                entries[name], identities[name] = entry, identity
        ended = {} if scope.key is not None else self.loops.get(() if scope.row is None else (scope.row,), {})
        return Output(values, entries, identities, ended)


def _later(reader: _Reader, names: Sequence[str], scope: _Scope) -> Callable[[], Given]:
    """Return a read of graph outputs `names` of `scope`, to be made when the result is asked for."""
    return lambda: reader.collect(names, scope)


def read_results(placed: Plan, events: Sequence[Event], read: Reader, run: "Run | None" = None) -> ResultSet:
    """Return what each record and each group of `placed` gave by `events`, its outputs read by `read` when asked.

    A graph output is read per record, per group of its node's key or once, as its node runs.
    """
    graph, rows, grouping = placed.graph, placed.manifest.rows, placed.groups
    reader = _Reader(graph, events, read, grouping)
    named: dict[_Scope, list[str]] = {}
    for name in sorted(graph.outputs):
        named.setdefault(reader.kind(split(graph.outputs[name])[0]), []).append(name)
    entries: list[Entry] = [
        (Record(id=row.id, entities=row.entities), _later(reader, named.get(_Scope(0), []), _Scope(i)))
        for i, row in enumerate(rows)
    ]
    shared = {name: _later(reader, [name], _Scope()) for name in named.get(_Scope(), [])}
    groups = {
        key: (
            names := named.get(_Scope(0, key), []),
            [
                (
                    Group(key, rows[held[0]].entities[key], tuple(rows[i].id for i in held)),
                    _later(reader, names, _Scope(g, key)),
                )
                for g, held in enumerate(found)
            ],
        )
        for key, found in grouping.items()
    }
    once = [(OnceJob(node, element), fault) for node, element, fault in reader.failed if reader.kind(node) == _Scope()]
    return ResultSet(entries, shared, groups, once_failed=once, run=run)
