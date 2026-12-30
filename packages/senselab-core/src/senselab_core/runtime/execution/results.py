"""What a run gave: each record's and each group's outputs, fault or not-run, read lazily from its events and store.

`read_results` scopes each graph output by how its node runs: per record (its elements included), per group of an
`over` key, or once.
"""

import functools
import itertools
import logging
import sys
import threading
import weakref
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple

import numpy

from senselab_core.kernel._base import Frozen
from senselab_core.kernel.absent import Absent, AbsentClass
from senselab_core.kernel.dataset import Record, StoredInput
from senselab_core.kernel.declare import TaskSpec, UnknownTask, list_item
from senselab_core.kernel.graph import (
    INPUT,
    PATH_SEPARATOR,
    LeafGraph,
    _accepts,
    element_axis,
    group_key,
    node_splits,
    order,
    split,
)
from senselab_core.kernel.refused import Refused
from senselab_core.kernel.rounds import edges_into, round_of
from senselab_core.kernel.time import ClockFrame
from senselab_core.kernel.wire import from_wire_form, json_form, wire_form
from senselab_core.runtime.audio_io import READER
from senselab_core.runtime.call import packaged
from senselab_core.runtime.execution.absence import ENVIRONMENT, UNREADABLE, Absences, absences_in
from senselab_core.runtime.execution.events import Event, LoopEnd, terminal_events
from senselab_core.runtime.execution.executor import CutFile, EntryAddress, FaultRecord
from senselab_core.runtime.execution.nodes import joined_ports
from senselab_core.runtime.execution.outputs import StoredPort, as_stored
from senselab_core.runtime.execution.stored_inputs import stored_read
from senselab_core.runtime.execution.table import Table, rows_of
from senselab_core.runtime.planner import Plan
from senselab_core.runtime.store import output_identity

logger = logging.getLogger("senselab")

KEPT_BYTES: Final = 64 * 2**20  # invariant: a bound on memory that changes how often the store is read and no value
"""The most of the values read from the store that a run's results keep, beside the one read last."""

EVERY_RECORD: Final = "all records"
"""The one key of `ResultSet.outputs` for an output made once for the run, where others have a record or a group."""

if TYPE_CHECKING:
    from senselab_core.runtime.execution.ancestry import Lineage
    from senselab_core.runtime.execution.portable import StoredContexts
    from senselab_core.runtime.execution.run import Run
    from senselab_core.runtime.execution.run_lineage import RunLineage


class MissingExtra(ImportError, Refused):
    """An optional package a call needs is not installed; `extra` names it."""

    def __init__(self, extra: str) -> None:
        """Name the missing package."""
        super().__init__(f"this needs {extra!r}, which is not installed; install it to use this")
        self.extra = extra


@dataclass(frozen=True)
class LeftOut:
    """A `record` of a group, or an `element` of it, that the group's job read no value of on input `port`.

    `source` is the output that is absent or empty, `<node>[<element>].<port>`. `cause_class` and `cause` are None for
    an empty list, and for one of which the store no longer holds what it was (`gone`). `element` is `()` for the
    record's whole list or its one value. On a port that accepts an `Absent`, only one of an `environment` cause is
    named, or one whose file is `unreadable`: the job read that in the place of the value.

    With `unread` it is a file of the record itself that could not be read, by the step whose input `port` is. `input`
    names the record's input, None where that step has several and does not say which it was.
    """

    record: str
    port: str
    source: str
    cause_class: AbsentClass | None = None
    cause: str | None = None
    gone: bool = False
    element: tuple[int, ...] = ()
    unread: bool = False
    input: str | None = None

    def __str__(self) -> str:
        """Return the record or its element, why it was not read and the output that says so."""
        if self.unread:
            which = "an input" if self.input is None else f"input {self.input!r}"
            return f"{which} of {self.record!r}: {self.cause} ({self.source})"
        untold = "why is not known, the store no longer has its list" if self.gone else "its list is empty"
        return f"{self.without}: {self.cause or untold} ({self.source})"

    @property
    def without(self) -> str:
        """What was not read, as `computed without <record or element>`."""
        return f"computed without {f'element {list(self.element)} of ' if self.element else ''}{self.record!r}"

    @property
    def step(self) -> str:
        """The job whose output `source` is, `<node>[<element>]`."""
        return self.source.rpartition(".")[0]


class Values(Mapping[str, object]):
    """What one record gave by output name: each value is read from its stored form when asked for, and kept then."""

    def __init__(self, held: Mapping[str, object]) -> None:
        """Hold `held`, each a value or a `StoredPort`."""
        self._held = dict(held)
        self.size = sum(_size(v.form if isinstance(v, StoredPort) else v) for v in held.values())

    def __getitem__(self, name: str) -> object:
        """Return the value of output `name`.

        Raises:
            KeyError: there is none.
            As `StoredPort.served`.
        """
        held = self._held[name]
        if isinstance(held, StoredPort):
            held = self._held[name] = held.served()
        return held

    def __iter__(self) -> Iterator[str]:
        """Iterate the names of the outputs."""
        return iter(self._held)

    def __len__(self) -> int:
        """Return the number of outputs."""
        return len(self._held)

    def __repr__(self) -> str:
        """Return the values by name."""
        return repr(dict(self))


@dataclass(frozen=True)
class Output:
    """What one record gave: each graph output's value by name, with the entry and output identity it came from.

    A value is of the type a single call gives; one whose job completed absent is its kernel `Absent`, from no entry.
    `loops` holds how each loop node ended for the record (or the run's, for a loop not per record). `left_out` holds
    each record of a group, or element of it, that is absent, so that the group's outputs were computed without it in
    this run (`LeftOut`). `not_given` names the
    optional graph inputs that no record it was computed from gave.
    """

    outputs: Mapping[str, object]
    entries: Mapping[str, EntryAddress] = field(default_factory=dict)
    identities: Mapping[str, str] = field(default_factory=dict)
    loops: Mapping[str, LoopEnd] = field(default_factory=dict)
    left_out: tuple[LeftOut, ...] = ()
    not_given: tuple[str, ...] = ()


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


@dataclass(frozen=True)
class ReplyNote:
    """What was left out of a model's replies, or changed in them, when one step was run for one recording.

    `changed` maps the name of each such count to its number, and `senselab.describe(task)` says what the names mean.
    `not_described` is how many more counts there are, which the task does not declare: their names are not given, as a
    tool may count by what a model said. `record` is None for a job that ran once for the run;
    `step` is the id of the plan's node and `element` its job. It holds no text of a reply.
    """

    record: str | None
    step: str
    element: tuple[int, ...]
    task: str
    changed: Mapping[str, int]
    not_described: int


class CutInput(NamedTuple):
    """An input whose file ends before its header says it does: what is computed from it is of the part that is there.

    For an input that is a stored output, it is the file its job read. `record` is None for an input given to every
    record; `stated` and `held` are in bytes.
    """

    record: str | None
    port: str
    stated: int
    held: int


def cut_inputs_of(placed: Plan, files: Iterable[CutFile]) -> list[CutInput]:
    """Return each input of `placed` that one of `files` is, or that a job made from a cut file, by record."""
    cut: dict[str, dict[CutFile, None]] = {}
    for file in files:
        cut.setdefault(file.input, {})[file] = None
    shared, rows = placed.sources.get("shared", {}), placed.manifest.rows
    found: dict[CutInput, None] = {}
    for row, sources in zip(rows, placed.sources.get("rows", [{}] * len(rows)), strict=True):
        for port, identity in row.inputs.items():
            stored = stored_read(sources.get(port))
            for file in (*cut.get(identity, ()), *(stored.cut if stored else ())):
                found[CutInput(None if port in shared else row.id, port, file.stated, file.held)] = None
    return list(found)


Given = Output | FaultRecord | NotRun
"""What one record or group gave."""
Item = tuple[Record, Given]
"""One record and what it gave."""
Entry = tuple[Record, "Given | Callable[[], Given]"]
GroupEntry = tuple[Group, "Given | Callable[[], Given]"]


class ByKey(Mapping[str, object]):
    """One output of a run by record, group or `EVERY_RECORD`: each is read when it is asked for."""

    def __init__(self, port: str, read: Mapping[str, Callable[[], object]]) -> None:
        """Give what each of `read` returns, by its key."""
        self._port, self._reads = port, read

    def __getitem__(self, key: str) -> object:
        """Return the output of `key`, or the fault or `NotRun` in its place."""
        return self._reads[key]()

    def __iter__(self) -> Iterator[str]:
        """Iterate the keys, with nothing read."""
        return iter(self._reads)

    def __len__(self) -> int:
        """Return the number of keys."""
        return len(self._reads)

    def __repr__(self) -> str:
        """Return the output's name and the first keys, with nothing read."""
        shown = ", ".join([*map(repr, itertools.islice(self, SHOWN)), *(["..."] if len(self) > SHOWN else [])])
        return f"<output {self._port!r} of {len(self)}: {shown}>"


class ResultSet:
    """The results of a run over records: `(record, output, fault or not-run)` in record order, read when asked.

    An entry may be given as a callable, which is called when it is asked for. A `Run`'s results read each record's
    outputs from the result store that way, and keep the ones read last, up to 64 MB of them and at least one: a loop
    over long recordings holds one at a time. A value that was let go is read again, so the store must still be there.
    `shared` holds the graph outputs of nodes that run once for every record (a gather and what follows it); `groups`
    holds, per grouping key, the graph outputs of its nodes and each group's `(Group, what it gave)` in key value order.
    `once_failed` holds each job run once that failed, with its fault. `run` is the `Run` they belong to, if any.
    `remark` is a line that whoever returns the results adds to how they print.
    """

    def __init__(  # noqa: PLR0913 - what a run gave, by how it is scoped
        self,
        entries: Sequence[Entry],
        shared: Mapping[str, "Given | Callable[[], Given]"] | None = None,
        groups: Mapping[str, tuple[Sequence[str], Sequence[GroupEntry]]] | None = None,
        *,
        once_failed: Sequence[tuple[OnceJob, FaultRecord]] = (),
        run: "Run | None" = None,
        traced: "Callable[[str, _Scope], Lineage] | None" = None,
        stored: "Callable[[str, _Scope], StoredInput | Absent | FaultRecord | NotRun] | None" = None,
        unread: Callable[[], Iterable[LeftOut]] = tuple,
        cut_inputs: Sequence[CutInput] = (),
        names: Iterable[str] = (),
        reply_notes: Callable[[], Iterable[ReplyNote]] = tuple,
    ) -> None:
        """Hold `entries` in the order given.

        `traced` gives the lineage of a graph output in a scope, `stored` where one is and `unread` the input files
        that could not be read;
        `cut_inputs` are those that were cut. `names` are the graph outputs there are; without it, those given.
        `reply_notes` gives what was left out of models' replies.
        """
        self._reply_notes = reply_notes
        self._cut_inputs = list(cut_inputs)
        self._entries = list(entries)
        self._shared = dict(shared or {})
        self._groups = {key: list(held) for key, (_, held) in (groups or {}).items()}
        self._grouped = {name: key for key, (names, _) in (groups or {}).items() for name in names}
        self._once_failed = list(once_failed)
        self._names = frozenset(names)
        self.run = run
        self.remark = ""
        self._kept: dict[Callable[[], Given], tuple[Given, int]] = {}
        self._kept_bytes = 0
        self._alive: weakref.WeakValueDictionary[Callable[[], Given], Given] = weakref.WeakValueDictionary()
        self._lock = threading.Lock()
        self._traced, self._stored = traced, stored
        self._unread = unread

    def __repr__(self) -> str:
        """Return the number of records and, when there are any, of those with a file that was not read or was cut.

        A line for each task follows whose models' replies had something left out or changed. The
        `remark` comes last, on its own line.
        """
        if not self._entries:
            return "<results of 0 records: there were none to run over>"
        unread, cut = len({gone.record for gone in self._unread()}), len({short.record for short in self._cut_inputs})
        said = [f"{unread} unreadable: see results.left_out"] * bool(unread)
        said += [f"{cut} cut short: see results.cut_inputs"] * bool(cut)
        size = f"{len(self)} record{'' if len(self) == 1 else 's'}"
        lines = "".join(_reply_lines(self.reply_notes))
        remark = f"\n{self.remark}" if self.remark else ""
        return f"<results of {', '.join([size, *said])}{lines}>{remark}"

    def _read(self, held: "Given | Callable[[], Given]") -> Given:
        """Return what `held` is or gives, called again if what it gave was let go and nothing else holds it."""
        if not callable(held):
            return held
        with self._lock:
            if (known := self._alive.get(held)) is not None:
                return known
            while self._kept_bytes > KEPT_BYTES:
                self._kept_bytes -= self._kept.pop(next(iter(self._kept)))[1]
        given = held()
        size = _size(given.outputs) if isinstance(given, Output) else 0
        with self._lock:
            given = self._alive.setdefault(held, given)
            if held not in self._kept:
                self._kept[held], self._kept_bytes = (given, size), self._kept_bytes + size
        return given

    def _given(self, index: int) -> Item:
        record, held = self._entries[index]
        return record, self._read(held)

    def _each_group(self) -> Iterator[tuple[Group, Given]]:
        """Yield each group and what it gave, one at a time."""
        for group, held in (item for items in self._groups.values() for item in items):
            yield group, self._read(held)

    def each(self) -> Iterator[tuple[Record | Group | None, Given]]:
        """Yield what each record gave, then each group, then each output made once (None), one at a time."""
        yield from self
        yield from self._each_group()
        yield from ((None, self._read(held)) for held in self._shared.values())

    @property
    def shared(self) -> Mapping[str, Given]:
        """The graph outputs of the nodes that run once, by name."""
        return {name: self._read(held) for name, held in self._shared.items()}

    @property
    def groups(self) -> Mapping[str, list[tuple[Group, Given]]]:
        """What each group gave, per grouping key, in key value order."""
        found: dict[str, list[tuple[Group, Given]]] = {key: [] for key in self._groups}
        for group, held in self._each_group():
            found[group.key].append((group, held))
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
        """The records that failed, then the groups, then the jobs run once, with their faults.

        A group whose outputs were computed without a record or an element of it, for an environment cause, is listed
        too, once for each (`ComputedWithout`): `groups` and `outputs` give its result, and another run may take it in.
        """
        failed: list[tuple[Record | Group | OnceJob, FaultRecord]]
        failed = [(record, held) for record, held in self if isinstance(held, FaultRecord)]
        without: list[tuple[Group, FaultRecord]] = []
        for group, held in self._each_group():
            if isinstance(held, FaultRecord):
                failed.append((group, held))
            elif isinstance(held, Output):
                gone = (g for g in held.left_out if g.cause_class == "environment")
                without += [(group, _without(group, g)) for g in gone]
        return [*failed, *without, *self._once_failed]

    @property
    def cut_inputs(self) -> list[CutInput]:
        """The inputs whose file ends before its header says it does, by record: the run read the part that is there.

        It is noted when a job reads the file, and kept with the job's result. A file no job gave a result of is not
        listed. The run's warning names only the first three and counts the rest.
        """
        return list(self._cut_inputs)

    @property
    def reply_notes(self) -> list[ReplyNote]:
        """What was left out of the models' replies, or changed in them, for each recording that had any, by step.

        A result served from the store has the same note as when it was made. Only the run's events are read.
        """
        return list(self._reply_notes())

    @property
    def left_out(self) -> list[LeftOut]:
        """What the run did without, each once: the input files it could not read, then what each group went without.

        A file is named by its record and input, however many steps read it, also where no group did. Where a step has
        several inputs and does not say which it was, the line has the record and the step. What a group went without
        is in its `Output.left_out`.
        """
        groups = (held for _, held in self._each_group() if isinstance(held, Output))
        files, notes = list(self._unread()), [gone for held in groups for gone in held.left_out]
        said = {(gone.record, gone.step, gone.cause) for gone in files}
        found: dict[tuple[object, ...], LeftOut] = {}
        for gone in files:
            found.setdefault((gone.record, gone.input or (gone.step,)), gone)
        for gone in notes:
            if (step := (gone.record, gone.step, gone.cause)) not in said:
                found.setdefault(step, gone)
        return list(found.values())

    def outputs(self, port: str) -> Mapping[str, object]:
        """Return output `port` of each record by its id, of each group by its key value, or of all records.

        Each is the value a single call gives, read from the store when it is asked for: a loop over long recordings
        holds one at a time, and `dict(...)` reads them all. An output made once for the run, such as by a step that
        reads every record, has the one key `"all records"`. A fault or `NotRun` stands in for what gave no outputs.

        Raises:
            KeyError: there is no output `port`; the message lists those there are.
        """
        return self._by_key(port, lambda value: value)

    def json_forms(self, port: str) -> Mapping[str, object]:
        """Return `outputs(port)` with each value as JSON that reads back as the same value (`json_form`).

        A task takes such a form as an input. A fault or `NotRun` stands in as it does in `outputs`.

        Raises:
            KeyError: as `outputs`.
        """
        return self._by_key(port, functools.partial(json_form, reader=READER))

    def _by_key(self, port: str, form: Callable[[object], object]) -> ByKey:
        """Return `form` of output `port`, by the keys of `outputs`."""
        if self._names and port not in self._names:
            raise _no_output(port, self._names)
        if port in self._shared:
            held = {EVERY_RECORD: self._shared[port]}
        elif port in self._grouped:
            held = {group.value: given for group, given in self._groups[self._grouped[port]]}
        else:
            held = {record.id: given for record, given in self._entries}
        if not self._names:
            gave = [o.outputs for o in map(self._read, held.values()) if isinstance(o, Output)]
            if any(port not in outputs for outputs in gave):
                raise _no_output(port, {*self._shared, *self._grouped}.union(*gave))

        def read(key: str) -> object:
            given = self._read(held[key])
            return form(given.outputs[port]) if isinstance(given, Output) else given

        return ByKey(port, {key: functools.partial(read, key) for key in held})

    def stored(self, port: str) -> "dict[str, StoredInput | Absent | FaultRecord | NotRun]":
        """Return where output `port` of each record is stored, by its id, with no value read.

        A record can be given it as an input, in a run on the same store. An `Absent`, a fault or `NotRun` stands in
        for a record that has none.

        Raises:
            LookupError: the results are not of a run, or no output `port` is made per record.
        """
        if self._stored is None or port in self._shared or port in self._grouped:
            raise LookupError(f"these results hold no stored output {port!r} per record")
        return {record.id: self._stored(port, _Scope(i)) for i, (record, _) in enumerate(self._entries)}

    def table(self, port: str) -> Table:
        """Return output `port` as rows: the key that `outputs` gives it by, then the output's columns.

        Each interval, event or text span is a row, as is each segment of a transcript, without the times of the words
        in it, and a single value such as a metric is one. Times are in seconds, a column measured with a unit is in
        that unit, and a missing value is None. A record that failed or has no output has no row, and a warning counts
        them; one whose output is there and empty, such as a recording without speech, has no row and is not counted. A
        `Table` is a list of mappings, which `pandas.DataFrame` takes as it is, and `to_csv` writes it.

        Raises:
            KeyError: as `outputs`.
            TypeError: the output is of a type without rows, such as sound or an embedding.
        """
        held, key = self.outputs(port), self._grouped.get(port, "record")
        gone, columns = 0, {key: None}
        rows: list[dict[str, Any]] = []
        for name, output in held.items():
            if isinstance(output, FaultRecord | NotRun | Absent):
                gone += 1
                continue
            try:
                found = rows_of(output, {key: name})
            except TypeError as err:
                raise TypeError(f"output {port!r} is of type {err}, not rows; outputs({port!r}) gives it") from None
            rows += found
            columns |= dict.fromkeys(found.columns)
        if gone:
            logger.warning(
                "%d of %d %ss have no %r and so no row: see results.failures and results.left_out",
                *(gone, len(held), key, port),
            )
        return Table(rows, columns)

    def lineage(self, output: str, of: str | None = None) -> "Lineage":
        """Return what made graph output `output`, back to the run's inputs; print it to read.

        `of` is the id of the record or, for an output of a grouped node, the value of the group; it is left out for
        an output that is made once for the run (`shared`). Each value is followed to the job of this run that gave it,
        whichever run stored its entry; where an entry was first made from something else of equal content, that is
        given beside it (`EntryNode.first_inputs`). For an absent output it is the lineage of the entry that stored the
        absence. It is read from the run's provenance and the recorded contexts of its store, with no output opened.

        Raises:
            LookupError: there is no such output or `of`, it gave nothing, or the results are not of a run on disk.
            FileNotFoundError: the store is gone.
            OSError, ValueError: an entry exists and its context cannot be read.
        """
        if self._traced is None:
            raise LookupError("these results are not of a run on disk, which holds the lineage")
        if output in self._shared:
            if of is not None:
                raise LookupError(f"output {output!r} is made once for the run; ask for it without {of!r}")
            return self._traced(output, _Scope())
        key = self._grouped.get(output)
        names = [r.id for r, _ in self._entries] if key is None else [g.value for g, _ in self._groups[key]]
        if of not in names:
            raise LookupError(f"output {output!r} has no {key or 'record'} {of!r}; it has {names[:SHOWN]}")
        return self._traced(output, _Scope(names.index(of), key))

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


def _no_output(port: str, names: Iterable[str]) -> KeyError:
    return KeyError(f"no output {port!r}; there are {sorted(names)}")


def _without(group: Group, gone: LeftOut) -> FaultRecord:
    """Return the entry of `failures` for `group`, computed without what `gone` names."""
    message = f"group {group.value!r} was {gone.without}: {gone.cause}; run again"
    return FaultRecord.gap_of("ComputedWithout", message)


Pattern = tuple[int | None, ...]
"""A job's element, None for an index any job matches."""

Reader = Callable[[EntryAddress, str], "Mapping[str, object] | None"]
"""Reads stored outputs by entry and output identity."""


@dataclass(frozen=True)
class _Scope:
    """The jobs one read covers: the run's (`row` None), a record's (`row`) or a group's (`row` its index, `key`)."""

    row: int | None = None
    key: str | None = None


def _size(value: object) -> int:
    """Return about how many bytes of memory `value`, outputs or one of them, takes."""
    if isinstance(value, Values):
        return value.size
    if isinstance(value, Frozen):
        return _size(dict(value))
    if isinstance(value, numpy.ndarray):
        return value.nbytes
    if isinstance(value, Mapping):
        return sum(map(_size, value.values()))
    return sum(map(_size, value)) if isinstance(value, list | tuple) else sys.getsizeof(value)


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


def _matches(pattern: Pattern, element: tuple[int, ...]) -> bool:
    return all(want is None or want == at for want, at in zip(pattern, element, strict=False))


def _unreadable_outputs(spec: TaskSpec) -> str:
    """Return the output identity of a job of `spec` whose every output is `UNREADABLE`."""
    absent = wire_form(Absent(cause_class="content", cause=UNREADABLE))
    return output_identity(as_stored(spec, dict.fromkeys(spec.outputs, absent), frozenset())[1])


def _told(absent: Absent) -> bool:
    """Whether `absent` says nothing of the recording: a value another run may have, or a file that is not readable."""
    return absent.cause_class == ENVIRONMENT or absent.cause == UNREADABLE


class JobReader:
    """Reads the graph outputs of one record, one group or the run from the terminal event of each job."""

    def __init__(  # noqa: PLR0913 - the run, then its two readers of the store
        self,
        graph: LeafGraph,
        events: Sequence[Event],
        read: "Reader",
        groups: Mapping[str, Sequence[Sequence[int]]],
        ids: Sequence[str],
        absences: Callable[[EntryAddress, str], Absences | None] | None = None,
        not_given: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        """Read what `events` says of the jobs of `graph` over the records `ids`, grouped as `groups`.

        Stored outputs are read with `read`, and what an entry records of its absences with `absences`. `not_given` are
        the records without each optional graph input (`Plan.not_given`).
        """
        self.not_given = not_given or {}
        self.ids = ids
        self.graph = graph
        self.axes = node_splits(graph)
        self.groups = groups
        self.read = read
        self.absences = absences or (lambda *_: None)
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
        self.failed_at: dict[tuple[str, Pattern], list[tuple[tuple[int, ...], FaultRecord]]] = {}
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
        self.unmade: dict[tuple[EntryAddress, str], Absent | None] = {}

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

    def reads(self, node: str, element: Pattern) -> Iterator[tuple[str, Pattern]]:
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

    @functools.cached_property
    def by_node(self) -> Mapping[str, Mapping[tuple[int, ...], Event]]:
        """The terminal events of each node's jobs by element, in its order; a loop's leaf has each one's last round."""
        found: dict[str, dict[tuple[int, ...], Event]] = {}
        jobs = [(round_of(self.graph, node), node, element, e) for (node, element), e in self.latest.items()]
        for (leaf, k), node, element, event in sorted(jobs, key=lambda j: (j[2], j[0][1] or 0)):
            found.setdefault(node, {})[element] = event
            if k is not None:
                found.setdefault(leaf, {})[element] = event
        return found

    def matching(self, node: str, pattern: Pattern) -> Sequence[Event]:
        """Return the terminal events of `node`'s jobs that `pattern` matches, by element.

        `node` is a leaf or a round's; a leaf of a loop gives each element's last round.
        """
        held = self.by_node.get(node, {})
        fixed = tuple(at for at in pattern if at is not None)
        if len(fixed) == len(pattern):
            return [held[fixed]] if fixed in held else []
        return [event for element, event in held.items() if _matches(pattern, element)]

    def records(self, node: str, element: tuple[int, ...]) -> Sequence[int] | None:
        """Return the rows of the records job `element` of `node` runs for, None when it runs once for the run."""
        axes = self._splits(node)
        key = group_key(axes)
        if key is not None:
            return self.groups[key][element[0]]
        return element[:1] if axes[:1] == (INPUT,) else None

    def left_out(self, node: str, element: tuple[int, ...]) -> Iterator[LeftOut]:
        """Yield each record of the group `node`'s job `element` runs for whose list has no element, by port and record.

        A `gather` into such a node is of one list per record, which its source is split over. An absent one on a port
        that accepts it is a member of what the job read (`joined_ports`), so it is not named here.
        """
        key = group_key(self._splits(node))
        for edge in [] if key is None else edges_into(self.graph, node):
            source = split(edge.source)[0]
            if edge.kind != "gather" or not self.per_element(source):
                continue
            maker, port = split(self._splits(source)[-1])
            for row in self.groups[str(key)][element[0]]:
                *_, event = self._ended(maker, _Scope(row))
                if event is None or event.job is None or self._ended(source, _Scope(row)):
                    continue
                value = event.absent or self._port(event, port)
                absent = value if isinstance(value, Absent) else None
                accepted = self._declared(node) and split(edge.target)[1] in joined_ports(self.graph, node)
                if absent is not None and accepted:
                    continue
                made = f"{maker}{list(event.job.element)}.{port}"
                named = LeftOut(self.ids[row], split(edge.target)[1], made, gone=value is None)
                if absent is not None:
                    named = replace(
                        named, source=absent.source or made, cause_class=absent.cause_class, cause=absent.cause
                    )
                yield named

    def awaited(self, node: str, element: tuple[int, ...]) -> Iterator[LeftOut]:
        """Yield each absence of `_told` that the group's job `element` of `node` read, by port and record.

        They are those on the ports that do not propagate an `Absent`; every port of a task that is not declared here.
        """
        key, spec = group_key(self._splits(node)), self._declared(node)
        for edge in [] if key is None else edges_into(self.graph, node):
            (source, port), into = split(edge.source), split(edge.target)[1]
            if spec is not None and spec.absent.get(into, "propagate") == "propagate":
                continue
            if self._splits(source)[:1] != (INPUT,):
                continue
            for row in self.groups[str(key)][element[0]]:
                for event, given in self._of_record(source, port, row):
                    absent = event.absent or self._unmade(event, given)
                    if event.job is None or absent is None or not _told(absent):
                        continue
                    made = absent.source or f"{event.job.node}{list(event.job.element)}.{given}"
                    held = absent.cause_class, absent.cause
                    yield LeftOut(self.ids[row], into, made, *held, element=event.job.element[1:])

    def unread(self) -> Iterator[LeftOut]:
        """Yield each record's input file that is `UNREADABLE`, as the events of the steps that read the inputs say.

        Such a step gives nothing but that absence, whose output identity its event holds, so nothing is read from the
        store, but for a task that is not declared here. The input is the only one of the step, or the only one that
        can be a `Video`, the one type whose file a step is the first to decode; otherwise it is not named.
        """
        for node in order(self.graph):
            given = [e for e in edges_into(self.graph, node) if split(e.source)[0] == INPUT]
            if not given or self.kind(node) != _Scope(0):
                continue
            single = len(edges_into(self.graph, node)) == 1
            files = given if single else [e for e in given if self._may_be_video(split(e.source)[1])]
            read = (files if len(files) == 1 else given)[0]
            into, name = split(read.target)[1], split(read.source)[1] if len(files) == 1 else None
            unreadable = self._unreadable(node)
            for row, record in enumerate(self.ids):
                for event in filter(None, self._ended(node, _Scope(row))):
                    if event.job is not None and (port := unreadable(event)) is not None:
                        made = f"{event.job.node}{list(event.job.element)}.{port}"
                        yield LeftOut(record, into, made, "content", UNREADABLE, unread=True, input=name)

    def reply_notes(self) -> Iterator[ReplyNote]:
        """Yield the note of each job, by node, element, and record; each round of a loop has its own."""
        noted = [
            (round_of(self.graph, node)[0], node, element, event.validation)
            for (node, element), event in self.latest.items()
            if event.validation
        ]
        specs = {leaf: self._declared(leaf) for leaf in {leaf for leaf, *_ in noted}}
        for leaf, node, element, notes in sorted(noted, key=lambda n: (self.position[n[0]], *n[1:3])):
            spec, counts = specs[leaf], Counter[str]()
            for note in notes:
                counts.update(note.counts)
            changes, others = ({}, {}) if spec is None else (spec.reply_changes, spec.other_counts)
            changed = {name: n for name, n in counts.items() if name in changes}
            unknown = len(counts.keys() - changes.keys() - others.keys())
            if changed or unknown:
                rows = self.records(node, element)
                for record in (None,) if rows is None else [self.ids[row] for row in rows]:
                    yield ReplyNote(record, node, element, self._task(leaf), changed, unknown)

    def _may_be_video(self, name: str) -> bool:
        """Whether graph input `name` is of a type that a `Video` is one of."""
        declared = self.graph.inputs[name]
        return _accepts("Video", list_item(declared) or declared)

    def _task(self, node: str) -> str:
        """Return the name of the task of `node`."""
        return next(n.task for n in self.graph.nodes if n.id == node)

    def _declared(self, node: str) -> TaskSpec | None:
        """Return the task of `node`, None when it is not declared here or another replaced it."""
        try:
            return packaged().registry.spec(self._task(node))
        except UnknownTask:
            return None

    def _unreadable(self, node: str) -> Callable[[Event], str | None]:
        """Return what gives the first output of a job of `node`, by its event, if its outputs are `UNREADABLE`."""
        if (spec := self._declared(node)) is not None:
            port, told = next(iter(spec.outputs)), _unreadable_outputs(spec)
            return lambda event: port if event.output == told else None

        def noted(event: Event) -> str | None:
            held = event.entry and event.output and self.absences(event.entry, event.output)
            return next((port for port, a in held.ports.items() if a.cause == UNREADABLE), None) if held else None

        return noted

    def _of_record(self, source: str, port: str, row: int) -> Iterator[tuple[Event, str]]:
        """Yield the terminal event of each job of `source` for record `row`, and the port of it that is read.

        For a record whose list has no element, it is that of the job that gave the list.
        """
        ended = self._ended(source, _Scope(row))
        if not ended and self.per_element(source):
            source, port = split(self._splits(source)[-1])
            ended = self._ended(source, _Scope(row))
        yield from ((event, port) for event in ended if event is not None)

    def _unmade(self, event: Event, port: str) -> Absent | None:
        """Return an absence of `_told` the job of `event` stored on `port`, None when there is none or no entry.

        The value is read only where the entry records such an absence and `port` is not wholly absent, or records
        nothing. Only the absences are kept, as the values of every element of a group may not fit in memory.
        """
        if event.entry is None or event.output is None:
            return None
        if (event.entry, port) not in self.unmade:
            noted = self.absences(event.entry, event.output)
            held: object = None
            if noted is not None and port in noted.ports:
                held = noted.ports[port]
            elif noted is None or noted.environment:
                held = (self.read(event.entry, event.output) or {}).get(port)
            found = (absent for absent in absences_in(held) if _told(absent))
            self.unmade[event.entry, port] = next(found, None)
        return self.unmade[event.entry, port]

    def _without(self, scope: _Scope) -> Iterator[LeftOut]:
        """Yield what each node that ran for the group `scope` is did without, in graph order."""
        if scope.key is None or scope.row is None:
            return
        for node in order(self.graph):
            ran = self.kind(node) == _Scope(0, scope.key) and self._ended(node, scope)
            if any(event is not None and event.absent is None for event in ran or ()):
                yield from self.left_out(node, (scope.row,))
                yield from self.awaited(node, (scope.row,))

    def _port(self, event: Event, port: str) -> object:
        """Return what list output `port` of the job of `event` is, a list or its `Absent`; None if it is not stored."""
        if event.entry is None or event.output is None:
            return None
        held = (self._stored(event.entry, event.output) or {}).get(port)
        return from_wire_form(held) if isinstance(held, Mapping) else held

    def _stored(self, entry: EntryAddress, output: str) -> Mapping[str, object] | None:
        """Return the stored outputs of `entry`; only the last ones read are kept, as those of a run may be large."""
        found = self.held.get((entry, output))
        if found is None:
            self.held.clear()
            found = self.held[entry, output] = self.read(entry, output)
        return found

    def _failure(self, node: str, pattern: Pattern) -> tuple[tuple[int, ...], FaultRecord] | None:
        """Return the first failed job of `node`, by element, that `pattern` matches."""
        head = pattern[:1] if pattern[:1] != (None,) else ()
        for element, failure in self.failed_at.get((node, head), []):
            if _matches(pattern, element):
                return element, failure
        return None

    def _because(self, node: str, element: tuple[int, ...]) -> FaultRecord | None:
        """Return the failure of the nearest failed job upstream of job `element` of `node`, if one failed.

        Upstream jobs are searched breadth first; among the failed ones at one distance, the first in graph order and
        then by element is named.
        """
        level: list[tuple[str, Pattern]] = [(round_of(self.graph, node)[0], element)]
        seen = set(level)
        while level:
            reached = (read for job in level for read in self.reads(*job))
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

    def ended(self, name: str, scope: _Scope) -> Event | None:
        """Return the terminal event of the job that gives graph output `name` of `scope`, None when it has none."""
        return self.latest.get((split(self.graph.outputs[name])[0], () if scope.row is None else (scope.row,)))

    def stored(self, name: str, scope: _Scope) -> StoredInput | Absent | FaultRecord | NotRun:
        """Return where graph output `name` of `scope` is stored, its `Absent`, or why it is not."""
        port, event = split(self.graph.outputs[name])[1], self.ended(name, scope)
        stopped = self._stopped(event)
        if stopped is not None:
            assert not isinstance(stopped, Output)
            return stopped
        assert event is not None
        if event.entry is None or event.output is None:
            assert event.absent is not None
            return event.absent
        noted = self.absences(event.entry, event.output)
        if noted is not None and port in noted.ports:
            return noted.ports[port]
        entry, frame = event.entry, event.port_frames.get(port, ClockFrame())
        address = {"checksum": entry.checksum, "fingerprint": entry.fingerprint}
        items = event.element_frames.get(port, ())
        return StoredInput(**address, outputs=event.output, port=port, frame=frame, item_frames=items)

    def gave(self, name: str, scope: _Scope) -> tuple[EntryAddress | None, str | None, object] | Given:
        """Return graph output `name` of `scope` as (entry, output identity, `StoredPort`), or why it is not.

        A job that completed absent gives its kernel `Absent`, from no entry. A value is served on its port's frame in
        the run and each list item on its own (the event's `port_frames` and `element_frames`), so twins that share an
        entry are each served on their own clocks.
        """
        port, event = split(self.graph.outputs[name])[1], self.ended(name, scope)
        stopped = self._stopped(event)
        if stopped is not None:
            return stopped
        if event is not None and event.kind == "absent" and event.absent is not None:
            return None, None, event.absent
        assert event is not None
        return self.value(port, event)

    def value(self, port: str, event: Event) -> tuple[EntryAddress, str, StoredPort] | FaultRecord:
        """Return output `port` of the job that ended as `event` with a stored result, as `gave` returns one."""
        assert event.job is not None and event.entry is not None and event.output is not None
        node = event.job.node
        found = self._stored(event.entry, event.output)
        if found is None or port not in found:
            return FaultRecord.gap_of("MissingOutput", f"output {port!r} of {node!r} is not in the result store")
        frame, items = event.port_frames.get(port, ClockFrame()), event.element_frames.get(port, ())
        task = self._task(round_of(self.graph, node)[0])
        return event.entry, event.output, StoredPort(task, port, found[port], frame, items)

    def collect(self, names: Sequence[str], scope: _Scope, of: str) -> Given:
        """Return the graph outputs `names` of `scope`, which errors call `of`, or why it gave none.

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
        missed = dict.fromkeys(gone for gone in self._without(scope) if gone.gone or gone.cause is not None)
        values: dict[str, object] = {}
        entries: dict[str, EntryAddress] = {}
        identities: dict[str, str] = {}
        for name in names:
            found = self.gave(name, scope)
            if isinstance(found, Output | FaultRecord | NotRun):
                return found
            entry, identity, value = found
            values[name] = replace(value, of=of) if isinstance(value, StoredPort) else value
            if entry is not None and identity is not None:
                entries[name], identities[name] = entry, identity
        ended = {} if scope.key is not None else self.loops.get(() if scope.row is None else (scope.row,), {})
        self.held.clear()
        return Output(Values(values), entries, identities, ended, tuple(missed), self._not_given(scope))

    def _not_given(self, scope: _Scope) -> tuple[str, ...]:
        """Return the optional graph inputs that no record of `scope` gives."""
        rows: Sequence[int] = range(len(self.ids)) if scope.row is None else [scope.row]
        if scope.key is not None and scope.row is not None:
            rows = self.groups[scope.key][scope.row]
        held = {self.ids[row] for row in rows}
        return tuple(name for name, lacking in self.not_given.items() if held <= set(lacking))


def _later(reader: JobReader, names: Sequence[str], scope: _Scope, of: str) -> Callable[[], Given]:
    """Return a read of graph outputs `names` of `scope`, called `of`, to be made when the result is asked for."""
    return lambda: reader.collect(names, scope, of)


SHOWN = 5
"""The most record ids an error names."""


def _tracer(placed: Plan, reader: JobReader, run: "Run") -> "Callable[[str, _Scope], Lineage]":
    """Return what gives the lineage of an output of `run`, its provenance read once, when first asked."""

    @functools.cache
    def opened() -> "tuple[RunLineage, StoredContexts]":
        from senselab_core.runtime.execution.portable import (  # noqa: PLC0415 - needs pydra
            StoredContexts,
            reading_store,
        )
        from senselab_core.runtime.execution.run_lineage import RunLineage  # noqa: PLC0415 - as above

        return RunLineage(placed, reader, run.run_dir), StoredContexts(reading_store(Path(run.store().path)))

    def traced(name: str, scope: _Scope) -> "Lineage":
        event = reader.ended(name, scope)
        if event is None or event.kind in ("failed", "blocked", "cancelled"):
            raise LookupError(f"output {name!r} was not made: {'it did not run' if event is None else event.kind}")
        lineage, contexts = opened()
        return lineage.of(event, contexts)

    return traced


def _reply_lines(notes: Sequence[ReplyNote]) -> Iterator[str]:
    """Yield a line for each task of `notes` with a changed reply, and one for each with counts it does not declare."""
    for task in dict.fromkeys(note.task for note in notes):
        of = [note for note in notes if note.task == task]
        changed, unknown = [n for n in of if n.changed], [n for n in of if n.not_described]
        jobs = {(note.step, note.element): note for note in of}.values()
        if changed:
            total = sum((Counter(note.changed) for note in jobs), Counter[str]())
            counts = ", ".join(f"{name} {total[name]}" for name in sorted(total))
            yield f"\n  {task}: part of a model's reply was left out or changed ({counts}) for {_records(changed)}"
        if unknown:
            size = sum(note.not_described for note in jobs)
            yield f"\n  {task}: counts that are not described ({size}) for {_records(unknown)}"


def _records(notes: Sequence[ReplyNote]) -> str:
    """Return how many recordings `notes` are of, and where to see them."""
    records = {note.record for note in notes} - {None}
    size = f"{len(records)} record{'' if len(records) == 1 else 's'}" if records else "the run"
    return f"{size}: see results.reply_notes"


def read_results(placed: Plan, events: Sequence[Event], read: Reader, run: "Run | None" = None) -> ResultSet:
    """Return what each record and each group of `placed` gave by `events`, its outputs read by `read` when asked.

    A graph output is read per record, per group of its node's key or once, as its node runs.
    """
    graph, rows, grouping = placed.graph, placed.manifest.rows, placed.groups
    ids = [row.id for row in rows]
    reader = JobReader(graph, events, read, grouping, ids, None if run is None else run.absences, placed.not_given)
    named: dict[_Scope, list[str]] = {}
    for name in sorted(graph.outputs):
        named.setdefault(reader.kind(split(graph.outputs[name])[0]), []).append(name)
    entries: list[Entry] = [
        (
            Record(id=row.id, entities=row.entities),
            _later(reader, named.get(_Scope(0), []), _Scope(i), f"record {row.id!r}"),
        )
        for i, row in enumerate(rows)
    ]
    shared = {name: _later(reader, [name], _Scope(), EVERY_RECORD) for name in named.get(_Scope(), [])}
    groups = {
        key: (
            names := named.get(_Scope(0, key), []),
            [
                (
                    Group(key, rows[held[0]].entities[key], tuple(rows[i].id for i in held)),
                    _later(reader, names, _Scope(g, key), f"{key} {rows[held[0]].entities[key]!r}"),
                )
                for g, held in enumerate(found)
            ],
        )
        for key, found in grouping.items()
    }
    once = [(OnceJob(node, element), fault) for node, element, fault in reader.failed if reader.kind(node) == _Scope()]
    traced = None if run is None else _tracer(placed, reader, run)
    cut = cut_inputs_of(placed, (file for event in events for file in event.cut))
    return ResultSet(
        entries,
        shared,
        groups,
        once_failed=once,
        run=run,
        traced=traced,
        stored=reader.stored,
        unread=reader.unread,
        cut_inputs=cut,
        names=graph.outputs,
        reply_notes=reader.reply_notes,
    )
