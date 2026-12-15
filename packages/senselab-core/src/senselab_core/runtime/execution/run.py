"""A run's lifecycle and its results: `start` a plan, follow it as a `Run`, read its `ResultSet`.

A run lives in `<cache root>/2x/runs/<plan hash>/`: `plan.json` (the logical plan and its input manifest, written
once), `inputs.json` (what each record's inputs are read from, merged across attempts), `manifest.json` (the plan hash,
the result store and the pool the latest attempt used), `placements/<attempt>.json` (one per attempt, never
overwritten), `attempts/<n>` (the attempt id claimed `n`-th), `events/<writer>.jsonl` (`EventLog`) and `prov/` (the
provenance documents). A run given no session runs on the process's default one, under `<cache root>/2x/pools/`.
A `Run` over a directory derives its status and its results from the events and the result store,
and binds its input values from `inputs.json`, so it works from a run another process started, unless an input was
held in memory by the process that planned it.
"""

import dataclasses
import functools
import json
import logging
import os
import re
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar, cast

from senselab_worker.canonical import jcs_dumps

from senselab_core.kernel.dataset import IgnoredReason, InputManifest, Record
from senselab_core.kernel.dataset_profile import keyed_value
from senselab_core.kernel.formats import PLACEMENT_FORMAT, RETIRED_PLACEMENT_FORMATS, FormatVerdict, check
from senselab_core.kernel.graph import PATH_SEPARATOR, LeafGraph, mapped_nodes, order, split
from senselab_core.kernel.identity import ExecutionContext, InputIdentity, ReusePolicy
from senselab_core.kernel.placement import PlanPlacement
from senselab_core.kernel.plan import LogicalPlan, slice_identity
from senselab_core.kernel.refused import Refused
from senselab_core.kernel.rounds import round_of
from senselab_core.kernel.signals import StaleSource
from senselab_core.runtime import locks
from senselab_core.runtime.call import InputUnreadable, bind_input
from senselab_core.runtime.clock import Clock, SystemClock
from senselab_core.runtime.execution.events import (
    Event,
    EventLog,
    LoopEnd,
    RunStatus,
    read_events,
    run_dir_of,
    scan_events,
    status_from,
    terminal_events,
)
from senselab_core.runtime.execution.executor import EntryAddress, FaultRecord, RunCancelled
from senselab_core.runtime.execution.records import add_plan_entity, record_ignored
from senselab_core.runtime.execution.telemetry import Actuals, Placements
from senselab_core.runtime.execution_settings import JobLease
from senselab_core.runtime.licenses import LicensePolicy, laxer_than, policy_digest, policy_document, policy_of
from senselab_core.runtime.planner import OtherProfile, Plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.provenance import ProvStore
from senselab_core.runtime.revision import cache_root, fresh_attempt_id
from senselab_core.runtime.site_placement import PlacementRequest, Placer
from senselab_core.runtime.storage import PRIVATE_DIR, private_dir, publish, write_atomically

PLAN_FILE = "plan.json"
IGNORED_SUFFIX = ".ignored"
"""The suffix of the file beside an attempt's placement holding the ignored files its plan acknowledged."""
INPUTS_FILE = f"{PRIVATE_DIR}/inputs.json"
MANIFEST_FILE = f"{PRIVATE_DIR}/manifest.json"
PLACEMENTS_DIR = f"{PRIVATE_DIR}/placements"
PYDRA_DIR = f"{PRIVATE_DIR}/pydra"
"""The pydra runner's job and error pickles, which hold the store path and tracebacks."""
LICENSES_FILE = "licenses.json"
"""The run's license policy, written once at its first start (`run-licenses@1`)."""
RESULTS_DIR = "2x/results"
"""The default result store, `<cache root>/2x/results`."""
ATTEMPTS_DIR = "attempts"
POOL_DIRS = ("prov",)
_LIST = re.compile(r"^list\[(.+)\]$")

logger = logging.getLogger("senselab")
T = TypeVar("T")


class MissingExtra(ImportError, Refused):
    """An optional package a call needs is not installed; `extra` names it."""

    def __init__(self, extra: str) -> None:
        """Name the missing package."""
        super().__init__(f"this needs {extra!r}, which is not installed; install it to use this")
        self.extra = extra


class RunPrivate(PermissionError):
    """Another account's run: its private state (manifest, inputs, placement) is not readable here."""

    def __init__(self, run_dir: Path) -> None:
        """Name the run directory and the argument that names its result store."""
        super().__init__(
            f"run {Path(run_dir).name}'s private state belongs to another account; name its result store with "
            "Run(run_dir, store=<its result store's root>)"
        )
        self.run_dir = Path(run_dir)


class InputChanged(StaleSource, Refused):
    """Inputs no longer of the identity the plan was made with, or unreadable; `changed` is (record, port)."""

    def __init__(self, changed: Sequence[tuple[str, str]]) -> None:
        """Name the records and ports whose inputs changed."""
        self.changed = tuple(changed)
        ports = sorted({port for _, port in self.changed})
        records = sorted({record for record, _ in self.changed})
        super().__init__(f"inputs {ports} of records {records[:5]} changed since the plan was made; plan them again")


class RunFileUnreadable(ValueError, Refused):
    """A file of a run directory that is not the document it should be; `path` is the file."""

    def __init__(self, path: Path, cause: Exception) -> None:
        """Name the file and why it was refused."""
        why = " ".join(str(cause).split()) or type(cause).__name__
        super().__init__(f"{path} is unreadable ({why}); plan and run it again")
        self.path = path


class OtherPlan(ValueError, Refused):
    """A run directory that holds the document of another plan than the one written to it."""

    def __init__(self, path: Path, held: object, given: object) -> None:
        """Name the directory, the plan it holds and the plan given."""
        super().__init__(f"{path.parent.name} holds the plan {held}, not {given}; run each plan in its own directory")


def _parsed(path: Path, parse: Callable[[Any], T]) -> T:
    """Return `parse` of the JSON document at `path`.

    Raises:
        RunFileUnreadable: it is not JSON, or `parse` refuses it with a ValueError, KeyError or TypeError that is
            not a `Refused`.
    """
    try:
        return parse(json.loads(path.read_text(encoding="utf-8")))
    except Refused:
        raise
    except (ValueError, KeyError, TypeError) as err:
        raise RunFileUnreadable(path, err) from err


class ConflictingSources(ValueError, Refused):
    """Two durable sources of one input read different contents; `conflicts` is (record, port), record `*` if shared."""

    def __init__(self, conflicts: Sequence[tuple[str, str]]) -> None:
        """Name the records and ports whose recorded and given sources differ."""
        self.conflicts = tuple(conflicts)
        super().__init__(
            f"inputs {sorted({p for _, p in self.conflicts})} of records {sorted({r for r, _ in self.conflicts})[:5]}"
            " are recorded with a source that now reads other content than the one given; this run is not that plan's"
        )


class InputsUnavailable(ValueError, Refused):
    """Inputs held in memory by the process that planned the run are not in this one; `missing` is (record, port)."""

    def __init__(self, missing: Sequence[tuple[str, str]]) -> None:
        """Name the records and ports whose inputs are missing."""
        self.missing = tuple(missing)
        ports = sorted({port for _, port in self.missing})
        records = sorted({record for record, _ in self.missing})
        super().__init__(
            f"inputs {ports} of records {records[:5]} were held in memory by the process that planned the run; run the"
            " plan in that process, or give them as paths or JSON values"
        )


class SourcesUnrecorded(ValueError, Refused):
    """The plan records no sources of its inputs, as one read from a run directory without its inputs file."""

    def __init__(self) -> None:
        """State that no input sources are recorded."""
        super().__init__("the plan records no input sources")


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


Given = Output | FaultRecord | NotRun
"""What one record gave."""
Item = tuple[Record, Given]
"""One record and what it gave."""
Entry = tuple[Record, "Given | Callable[[], Given]"]


class ResultSet:
    """The results of a run over records: `(record, output, fault or not-run)` in record order, read when asked.

    An entry may be given as a callable, which is called once, on first access; a `Run`'s results read each record's
    outputs from the result store that way. `shared` holds the graph outputs of nodes that run once for every record
    (a gather and what follows it); `run` is the `Run` they belong to, if any.
    """

    def __init__(
        self,
        entries: Sequence[Entry],
        shared: Mapping[str, "Given | Callable[[], Given]"] | None = None,
        *,
        run: "Run | None" = None,
    ) -> None:
        """Hold `entries` in the order given."""
        self._entries = list(entries)
        self._shared = dict(shared or {})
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
    def failures(self) -> list[tuple[Record, FaultRecord]]:
        """The records that failed, with their faults."""
        return [(r, o) for r, o in self if isinstance(o, FaultRecord)]

    def outputs(self, port: str) -> dict[str, object]:
        """Return output `port` of each record by its id, a record's fault or `NotRun` standing in for it.

        Raises:
            KeyError: a record that gave outputs has no output `port`.
        """
        return {r.id: o.outputs[port] if isinstance(o, Output) else o for r, o in self}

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


def _write(path: Path, document: object) -> None:
    """Write `document` as JSON to `path` atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomically(path, json.dumps(document, sort_keys=True, indent=1, default=_source).encode())


def _source(value: object) -> str:
    """Return a path input as text; any other value that is not JSON cannot be run from disk."""
    if isinstance(value, os.PathLike):
        return str(os.fspath(value))
    raise ValueError(
        f"an input of type {type(value).__name__} cannot be written to the run directory; give a path or a JSON value"
    )


class PlacementFormatRetired(ValueError, Refused):
    """A run directory holds a placement of a format this build does not read: the run was made by an older build."""

    def __init__(self, found: str, path: Path) -> None:
        """Name the declared format and the run."""
        super().__init__(
            f"run {path.parent.parent.name} holds a placement of the retired format {found}, which this build does not"
            f" read ({PLACEMENT_FORMAT} is current); it was made by an older build, so plan and run it again"
        )
        self.found = found


def read_placement(path: Path) -> PlanPlacement:
    """Return the placement written at `path`.

    Raises:
        PlacementFormatRetired: it is of a retired format.
        RunFileUnreadable: it is not a placement document.
    """
    return _parsed(path, lambda document: _placement_of(document, path))


def _placement_of(document: object, path: Path) -> PlanPlacement:
    found = document.get("format") if isinstance(document, dict) else None
    if check(PLACEMENT_FORMAT, found, RETIRED_PLACEMENT_FORMATS) is FormatVerdict.RETIRED:
        raise PlacementFormatRetired(str(found), path)
    return PlanPlacement.model_validate(document)


def latest_placement(run_dir: Path) -> PlanPlacement:
    """Return the placement of the run's latest claimed attempt, `placements/<attempt>.json`.

    Raises:
        FileNotFoundError: the run has no claimed attempt.
        PlacementFormatRetired: the placement is of a retired format.
    """
    return read_placement(Path(run_dir) / PLACEMENTS_DIR / f"{latest_attempt(run_dir)}.json")


def latest_attempt(run_dir: Path) -> str:
    """Return the id of the run's latest claimed attempt.

    Raises:
        FileNotFoundError: the run has no claimed attempt.
    """
    directory = Path(run_dir) / ATTEMPTS_DIR
    claimed = sorted((int(p.name), p) for p in directory.iterdir() if p.name.isdigit()) if directory.is_dir() else []
    for _, path in reversed(claimed):
        if attempt := path.read_text(encoding="utf-8"):
            return attempt
    raise FileNotFoundError(f"run {Path(run_dir).name} has no claimed attempt")


def latest_ignored(run_dir: Path) -> dict[IgnoredReason, tuple[str, ...]]:
    """Return the ignored files the run's latest attempt was prepared with, by reason (`placements/<attempt>.ignored`).

    Raises:
        FileNotFoundError: the run has no claimed attempt.
        RunFileUnreadable: the file is not a JSON object.
    """
    path = Path(run_dir) / PLACEMENTS_DIR / f"{latest_attempt(run_dir)}{IGNORED_SUFFIX}"
    if not path.is_file():
        return {}
    return _parsed(path, lambda d: {cast(IgnoredReason, r): tuple(paths) for r, paths in d.items()})


def load_plan(run_dir: Path) -> Plan:
    """Return the plan written in `run_dir` under its latest attempt's placement, with the sources of its inputs.

    It carries no profile or run config.

    Raises:
        FileNotFoundError: the run has no `plan.json`, or no claimed attempt.
        RunPrivate: the run is another account's, so its placement and inputs are not readable.
        RunFileUnreadable: `plan.json` or `inputs.json` is not the document it should be.
    """
    logical, manifest, plan_hash, slices = _parsed(Path(run_dir) / PLAN_FILE, _plan_parts)
    inputs = Path(run_dir) / INPUTS_FILE
    try:
        return Plan(
            logical=logical,
            manifest=manifest,
            placement=latest_placement(run_dir),
            hash=plan_hash,
            sources=_parsed(inputs, lambda document: document) if inputs.is_file() else {},
            slice_values=slices,
            ignored=latest_ignored(run_dir),
        )
    except PermissionError as err:
        raise RunPrivate(run_dir) from err


def _plan_parts(
    document: Mapping[str, Any],
) -> tuple[LogicalPlan, InputManifest, str, dict[str, dict[str, Any]]]:
    logical = LogicalPlan.model_validate(document["logical"])
    manifest = InputManifest.model_validate(document["manifest"])
    return logical, manifest, document["plan_hash"], _slice_values(document["slices"], logical)


def _slice_values(stored: Mapping[str, Mapping[str, Any]], logical: LogicalPlan) -> dict[str, dict[str, Any]]:
    """Return `stored`, each node's slice values by name, after checking each has the identity `logical` holds.

    Raises:
        ValueError: a node's slices are not the plan's, or a value does not have its identity.
    """
    found = {node: dict(values) for node, values in stored.items()}
    for node, identities in logical.profile_slices.items():
        values = found.get(node, {})
        if set(values) != set(identities):
            raise ValueError(f"node {node!r} stores slices {sorted(values)}, the plan declares {sorted(identities)}")
        for name, value in values.items():
            if slice_identity(keyed_value(name, value)) != identities[name]:
                raise ValueError(f"the stored value of slice {name!r} of node {node!r} is not the planned one")
    return found


def _memory(source: object) -> str | None:
    """Return the identity a `{"memory": <identity>}` source names, None for a path or JSON value."""
    if isinstance(source, Mapping) and set(source) == {"memory"} and isinstance(source["memory"], str):
        return source["memory"]
    return None


def port_types(placed: Plan) -> dict[str, str]:
    """Return the type one record gives of each graph input of `placed`."""
    return {
        port: (found[1] if (found := _LIST.match(declared)) else declared)
        for port, declared in placed.graph.inputs.items()
    }


def recorded_sources(placed: Plan) -> tuple[Sequence[Mapping[str, object]], Mapping[str, object]]:
    """Return the per-record sources of `placed`'s inputs and the shared ones.

    Raises:
        SourcesUnrecorded: the plan records no sources.
    """
    if "rows" not in placed.sources:
        raise SourcesUnrecorded
    return placed.sources["rows"], placed.sources["shared"]


def bind_sources(placed: Plan) -> dict[InputIdentity, object]:
    """Return the value of each input identity of `placed`, bound from its sources and its live values.

    A path or JSON source is bound again (`bind_input`) and must give the identity the manifest holds, so a file
    changed since planning is refused; a `{"memory": <identity>}` source takes the value `placed.live` holds. Every
    record is checked before anything is raised.

    Raises:
        InputChanged: inputs have another identity than the manifest's, or cannot be read; it names every one, and the
            first `InputUnreadable` is its cause.
        InputsUnavailable: an input held in memory is not in `placed.live`.
        SourcesUnrecorded: the plan records no sources.
    """
    types = port_types(placed)
    rows, shared = recorded_sources(placed)
    values: dict[InputIdentity, object] = {}
    missing: list[tuple[str, str]] = []
    changed: list[tuple[str, str]] = []
    unreadable: list[InputUnreadable] = []
    for row, read in zip(placed.manifest.rows, rows, strict=True):
        for port, expected in row.inputs.items():
            if port in shared and expected in values:
                continue
            source = read[port] if port in read else shared[port]
            held = _memory(source)
            if held is not None and held == expected and held not in placed.live:
                missing.append((row.id, port))
                continue
            bound = _bound(port, types[port], source, placed.live) if held in (None, expected) else None
            if isinstance(bound, InputUnreadable):
                unreadable.append(bound)
            if not isinstance(bound, tuple) or bound[0] != expected:
                changed.append((row.id, port))
                continue
            values[expected] = bound[1]
    if changed:
        raise InputChanged(changed) from next(iter(unreadable), None)
    if missing:
        raise InputsUnavailable(missing)
    return values


def _bound(
    port: str, kind: str, source: object, live: Mapping[InputIdentity, object]
) -> tuple[str, object] | InputUnreadable:
    """Return the identity and value of an input read from `source`, else why its file cannot be read.

    A `{"memory": <identity>}` source is that identity's value in `live`, which holds it.
    """
    held = _memory(source)
    if held is not None:
        return held, live[held]
    try:
        identity, value, _ = bind_input(port, kind, source)
    except InputUnreadable as err:
        return err
    return identity, value


def bind_inputs(run_dir: Path) -> dict[InputIdentity, object]:
    """Return the value of each input identity of the plan in `run_dir` (`bind_sources` of `load_plan`).

    Raises:
        InputChanged, InputsUnavailable, SourcesUnrecorded: as `bind_sources`; an input held in memory is never on disk.
        FileNotFoundError: the run has no plan.
    """
    return bind_sources(load_plan(run_dir))


class _Reader:
    """Reads the graph outputs of one record, or of the run, from the terminal event of each job."""

    def __init__(self, graph: LeafGraph, events: Sequence[Event], read: "Reader") -> None:
        self.graph = graph
        self.mapped = mapped_nodes(graph)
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
        self.held: dict[tuple[EntryAddress, str], Mapping[str, object] | None] = {}

    def _ended(self, node: str, element: tuple[int, ...]) -> Sequence[Event | None]:
        """Return the terminal event of `node`'s job at `element`; of a loop body node, each round's; None for none."""
        if node.split(PATH_SEPARATOR, 1)[0] not in self.graph.loops:
            return [self.latest.get((node, element))]
        return self.rounds.get((node, element)) or [None]

    def _because(self, index: int | None) -> FaultRecord | None:
        """Return the failure of a job of record `index` (any, for None) that failed, if one did."""
        for _, event in sorted(self.latest.items()):
            if event.kind == "failed" and event.failure is not None and event.job is not None:
                if index is None or event.job.element == (index,):
                    return event.failure
        return None

    def _stopped(self, event: Event | None, index: int | None) -> Given | None:
        """Return why the job whose terminal event is `event` gave nothing, or None if it gave something."""
        if event is None:
            return NotRun("pending")
        if event.kind == "failed":
            return event.failure
        if event.kind == "blocked":
            return NotRun("blocked", self._because(index))
        return NotRun("cancelled") if event.kind == "cancelled" else None

    def gave(self, name: str, index: int | None) -> tuple[EntryAddress | None, str | None, object] | Given:
        """Return graph output `name` of record `index` as (entry, output identity, value), or why it is not.

        A job that completed absent gives its kernel `Absent`, from no entry.
        """
        node, port = split(self.graph.outputs[name])
        event = self.latest.get((node, (index,) if index is not None and node in self.mapped else ()))
        stopped = self._stopped(event, index)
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
        return event.entry, event.output, found[port]

    def collect(self, names: Sequence[str], index: int | None) -> Given:
        """Return the graph outputs `names` of record `index` (the run's, for None), or why the record gave none.

        A record any of whose jobs failed, was blocked or cancelled gives that even when outputs are held.
        """
        for node in order(self.graph):
            if (index is None) != (node in self.mapped):
                for event in self._ended(node, () if index is None else (index,)):
                    stopped = self._stopped(event, index)
                    if stopped is not None:
                        return stopped
        values: dict[str, object] = {}
        entries: dict[str, EntryAddress] = {}
        identities: dict[str, str] = {}
        for name in names:
            found = self.gave(name, index)
            if isinstance(found, Output | FaultRecord | NotRun):
                return found
            entry, identity, values[name] = found
            if entry is not None and identity is not None:
                entries[name], identities[name] = entry, identity
        return Output(values, entries, identities, self.loops.get(() if index is None else (index,), {}))


def _later(reader: _Reader, names: Sequence[str], index: int | None) -> Callable[[], Given]:
    """Return a read of graph outputs `names` of record `index`, to be made when the result is asked for."""
    return lambda: reader.collect(names, index)


class Run:
    """A run of a plan over the directory `run_dir`: its status, its wait, its results and its cancel.

    A run `start` made runs in a background thread; one opened over a directory (`Run(run_dir)`) reads what is on
    disk, written by any process. `store` is the root of the result store the results are read from, by default the
    one the manifest names. `epoch` is the coordinator epoch of the pool the attempt `start` made runs on, None for a
    run opened over a directory.
    """

    def __init__(
        self,
        run_dir: Path,
        *,
        store: Path | None = None,
        profile: ExecutionProfile | None = None,
        clock: Clock = SystemClock(),  # noqa: B008 - stateless
    ) -> None:
        """Open the run in `run_dir`; `wait` and its liveness reads are timed on `clock`.

        `profile` is the one the run is under: its `pool.event_poll_s` paces `wait`; None reads the packaged
        profile's.
        """
        self.run_dir = Path(run_dir)
        self._store, self._clock = store, clock
        self._opened: Any = None
        self._profile = profile if profile is not None else ExecutionProfile.packaged()
        self._pool = self._profile.pool
        self._thread: threading.Thread | None = None
        self.epoch: int | None = None
        self._ended = threading.Event()
        self._cancel = threading.Event()
        self._error: BaseException | None = None

    @property
    def plan(self) -> Plan:
        """The plan written in the run directory (`load_plan`)."""
        return load_plan(self.run_dir)

    def manifest(self) -> dict[str, Any]:
        """Return the manifest (plan hash, result store and pool), `{}` if the run has none.

        Raises:
            RunPrivate: the run is another account's, so its manifest is not readable.
            RunFileUnreadable: the manifest is not JSON.
        """
        try:
            found = _parsed(self.run_dir / MANIFEST_FILE, lambda document: document)
        except FileNotFoundError:
            return {}
        except PermissionError as err:
            raise RunPrivate(self.run_dir) from err
        return found if isinstance(found, dict) else {}

    def events(self) -> list[Event]:
        """Return the run's events, from every writer, in order."""
        return read_events(self.run_dir)

    def status(self) -> RunStatus:
        """Return the status derived from the run's events, the lines refused and the holds of its pool (`pool_holds`).

        The latest attempt of a job wins. The holds are those of the queues of the run's resource classes in the pool's
        newest epoch; a run of another account, or with no claimed attempt, reads without them.
        """
        scan = scan_events(self.run_dir)
        status = status_from(scan.events, quarantined=len(scan.quarantined))
        try:
            pool = self._pool_root()
            classes = {n.resource_class for n in latest_placement(self.run_dir).nodes.values()}
        except (RunPrivate, PermissionError, FileNotFoundError):
            return status
        if pool is None:
            return status
        from senselab_core.runtime.execution.warm import pool_holds  # noqa: PLC0415 - needs pydra

        return dataclasses.replace(status, holds=pool_holds(pool, classes))

    def _pool_root(self) -> Path | None:
        """Return the root of the pool the run's latest attempt opened, None when it has none yet."""
        pool = self.manifest().get("pool")
        return Path(pool) if isinstance(pool, str) and (Path(pool) / "pool.json").is_file() else None

    def wait(self, timeout: float | None = None, *, poll: float | None = None) -> RunStatus:
        """Wait up to `timeout` seconds for the run to be done and return its status.

        A run started here is waited on through its thread; any run is then polled, reading the event log every `poll`
        seconds (`pool.event_poll_s` by default), until its events say it is done, so a run another process drives
        can be waited for. While no thread of this `Run` is alive, a run whose pool has no live coordinator
        (`coordinator_live`) is not waited for further: its status is returned with `interrupted` set.

        Raises:
            BaseException: the error that stopped a run started here, other than its cancellation.
        """
        poll = self._pool.event_poll_s if poll is None else poll
        deadline = None if timeout is None else self._clock.now() + timeout
        thread = self._thread
        if thread is not None:
            if timeout is None:
                self._ended.wait()
            else:
                self._clock.wait(self._ended, timeout)
            if not thread.is_alive() and self._error is not None:
                raise self._error
        status = self.status()
        while not status.done and (deadline is None or self._clock.now() < deadline):
            if (thread is None or not thread.is_alive()) and self._stopped():
                return dataclasses.replace(self.status(), interrupted=True)
            self._clock.sleep(poll if deadline is None else max(0.0, min(poll, deadline - self._clock.now())))
            status = self.status()
        return status

    def _stopped(self) -> bool:
        """Return whether the pool the run's latest attempt opened has no live coordinator; one not open yet has."""
        pool = self._pool_root()
        if pool is None:
            return False
        from senselab_core.runtime.execution.warm import coordinator_live  # noqa: PLC0415 - needs pydra

        return not coordinator_live(pool)

    @property
    def cancelled(self) -> threading.Event:
        """The event `cancel` sets, which the runner reads."""
        return self._cancel

    def fail(self, error: BaseException) -> None:
        """Hold `error`, the first one that stopped the run, for `wait` to raise."""
        if self._error is None:
            self._error = error

    def launch(self, thread: threading.Thread) -> None:
        """Start `thread`, the run's body, and hold it for `wait`."""
        self._thread = thread
        thread.start()
        threading.Thread(target=self._signal_end, args=(thread,), name="senselab-run-ended", daemon=True).start()

    def _signal_end(self, thread: threading.Thread) -> None:
        thread.join()
        self._ended.set()

    def cancel(self) -> None:
        """Stop releasing jobs: jobs the pool has not started are withdrawn; no other is sent."""
        self._cancel.set()

    def results(self) -> ResultSet:
        """Return what each record gave, read from the result store as each is asked for.

        The events are read now (`status`); a record whose job failed, was blocked or cancelled gives that, and an
        earlier attempt's result is served only under the key the attempt gives its job.

        Raises:
            FileNotFoundError: the run has no `plan.json`.
        """
        placed = self.plan
        graph = placed.graph
        reader = _Reader(graph, self.events(), self._read)
        per_record = [n for n in order(graph) if n in reader.mapped]
        outputs = sorted(graph.outputs)
        mine = [name for name in outputs if split(graph.outputs[name])[0] in per_record]
        entries: list[Entry] = [
            (Record(id=row.id, entities=row.entities), _later(reader, mine, i))
            for i, row in enumerate(placed.manifest.rows)
        ]
        shared = {name: _later(reader, [name], None) for name in outputs if name not in mine}
        return ResultSet(entries, shared, run=self)

    def store(self) -> Any:  # noqa: ANN401 - a PortableStore; pydra is imported only here
        """Return the result store the run's results are read from, opened once."""
        from senselab_core.runtime.execution.portable import open_store  # noqa: PLC0415 - needs pydra

        if self._opened is None:
            root = self._store if self._store is not None else results_root(self.manifest().get("store"))
            self._opened = open_store(root, private_dir(self.run_dir / PRIVATE_DIR) / "work")
        return self._opened

    def _read(self, entry: EntryAddress, identity: str) -> Mapping[str, object] | None:
        """Return the stored outputs of `entry` when it records output identity `identity`, or None."""
        found = self.entry(entry, identity)
        return None if found is None else found[0]

    def entry(self, entry: EntryAddress, identity: str) -> "tuple[dict[str, object], ExecutionContext] | None":
        """Return the stored outputs and context of `entry` when it records output identity `identity`, or None."""
        from senselab_core.runtime.execution.portable import read_entry  # noqa: PLC0415 - needs pydra

        return read_entry(self.store(), entry, identity)

    def reused(self, key: str) -> ReusePolicy | None:
        """Return the policy a stored result of key digest `key` was served under, None when it was computed."""
        found = [e for e in self.events() if e.key == key and e.kind in {"finished", "cache_hit"}]
        latest = max(found, key=lambda e: (e.ordinal, e.seq), default=None)
        return None if latest is None or latest.reuse is None else ReusePolicy(latest.reuse)


Reader = Callable[[EntryAddress, str], "Mapping[str, object] | None"]
"""Reads stored outputs by entry and output identity."""


def results_root(named: object = None) -> Path:
    """Return the root of the result store at `named` (a manifest's `store`), else the cache's (`RESULTS_DIR`)."""
    return Path(named) if isinstance(named, str) else cache_root() / RESULTS_DIR


Resolved = tuple[int, str, Any, Any, Any]
"""What a `Placer` hands its recorder: the epoch, the class, its needs, the hook's reference and its placement."""


def _placements(placed: Plan, request: Callable[[], PlacementRequest]) -> tuple[dict[str, Any], list[Resolved]]:
    """Return each class of the plan placed by the profile, the explicit values and the site's hook, and the records.

    The hook is asked once per class, with the plan's `request`. The records are appended to the attempt's log once it
    is open (`_record_placements`).

    Raises:
        PlacementAnswerRefused: an explicit value or the hook's answer is refused.
    """
    execution = placed.execution
    if execution is None:
        return {}, []
    held: list[Resolved] = []
    placer = Placer(
        execution,
        placed.overrides,
        placed.hook,
        request=request,
        record=lambda *given: held.append(given),
    )
    names = sorted({p.resource_class for p in placed.placement.nodes.values()})
    return {name: placer.for_class(name, 0) for name in names}, held


def _record_placements(
    placed: Plan, request: Callable[[], PlacementRequest], log: EventLog, epoch: int, held: Sequence[Resolved]
) -> Callable[[], None]:
    """Append each class's placement, as the session's worker classes apply it, to `log` under the pool's `epoch`.

    Return what closes the attempt: it appends each class's record again with the run's wall time beside the request.
    """
    execution = placed.execution
    if execution is None:
        return lambda: None
    actuals = Actuals(SystemClock())
    ledger = Placements(
        log,
        request,
        actuals,
        lambda name: execution.resource_classes[name].device == "cuda",
    )
    names = []
    for _, name, needs, hook, placement in held:
        ledger.record(epoch, name, needs, hook, placement)
        actuals.began(name)
        names.append(name)

    def close() -> None:
        for name in names:
            actuals.landed(name, ())
        ledger.close()

    return close


def _claim_ordinal(run_dir: Path, attempt: str) -> int:
    """Return the next free ordinal `n` of the run's attempts, claimed by creating `attempts/<n>` holding `attempt`."""
    directory = run_dir / ATTEMPTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    ordinal = 1 + sum(1 for p in directory.iterdir() if p.name.isdigit())
    while not publish(directory / str(ordinal), attempt.encode()):
        ordinal += 1
    return ordinal


def _claim_attempt(run_dir: Path, placement: PlanPlacement) -> tuple[str, int]:
    """Return a fresh attempt id and its ordinal, its placement file written and never replaced (a taken id: `-<n>`)."""
    private_dir(run_dir / PRIVATE_DIR)
    directory = run_dir / PLACEMENTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    base, n = fresh_attempt_id(), 0
    while True:
        attempt = base if n == 0 else f"{base}-{n}"
        document = json.dumps(placement.model_dump(mode="json"), sort_keys=True, indent=1).encode()
        if publish(directory / f"{attempt}.json", document):
            return attempt, _claim_ordinal(run_dir, attempt)
        n += 1


def _write_once(path: Path, document: Mapping[str, object]) -> None:
    """Write `document` as JSON to `path` unless a file is there; one that is must name the same `plan_hash`.

    Raises:
        OtherPlan: `path` holds the document of another plan.
        RunFileUnreadable: the file there is not a JSON object.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if not publish(path, json.dumps(document, sort_keys=True, indent=1).encode()):
        held = _parsed(path, lambda found: found.get("plan_hash"))
        if held != document["plan_hash"]:
            raise OtherPlan(path, held, document["plan_hash"])


def _durable(source: object) -> object:
    """Return `source` as it is written to `inputs.json`: a path as text, a JSON value as itself."""
    return json.loads(json.dumps(source, default=_source))


def _kept(old: object, new: object, port: str, kind: str, expected: InputIdentity) -> object | None:
    """Return the source an input keeps, `old` recorded and `new` given; None when the two durable ones conflict.

    A durable source (a path or JSON value) is never replaced by a `{"memory": ...}` marker, and replaces one. Two
    different durable sources keep the new one unless the old one still reads, as another identity than `expected`.
    """
    if old is None or old == new or _memory(old) is not None:
        return new
    if _memory(new) is not None:
        return old
    try:
        identity = bind_input(port, kind, old)[0]
    except InputUnreadable:
        return new
    return new if identity == expected else None


def merged_sources(placed: Plan, run_dir: Path) -> dict[str, Any]:
    """Return the input sources of `placed` merged, per record and port, over those `run_dir` records (`_kept`).

    Raises:
        ConflictingSources: a recorded durable source reads another identity than the one the plan holds.
    """
    given = cast("dict[str, Any]", _durable(dict(placed.sources)))
    path = Path(run_dir) / INPUTS_FILE
    if not path.is_file():
        return given
    held = json.loads(path.read_text(encoding="utf-8"))
    types = port_types(placed)
    rows, conflicts = placed.manifest.rows, []
    merged_rows = []
    for row, old, new in zip(rows, held["rows"], given["rows"], strict=True):
        kept = {p: _kept(old.get(p), s, p, types[p], row.inputs[p]) for p, s in new.items()}
        conflicts += [(row.id, p) for p, s in kept.items() if s is None]
        merged_rows.append(kept)
    shared = {p: _kept(held["shared"].get(p), s, p, types[p], rows[0].inputs[p]) for p, s in given["shared"].items()}
    conflicts += [("*", p) for p, s in shared.items() if s is None]
    if conflicts:
        raise ConflictingSources(conflicts)
    return {"rows": merged_rows, "shared": shared}


def record_sources(placed: Plan, run_dir: Path) -> None:
    """Merge the input sources of `placed` into `run_dir`'s `inputs.json` (`merged_sources`) under its lease.

    The lease, taken under the plan's profile's `lease` section, is proven before the write, so two coordinators
    starting one plan merge one after the other and neither loses a durable source. A merge whose proof failed is
    made again, up to `lease.record_attempts` times.

    Raises:
        ConflictingSources: as `merged_sources`; nothing is written.
        LeaseLost: the merge's lease was taken over on every attempt.
        LeaseTimeout: as `locks.lease`.
    """
    lease = _lease_of(placed)
    private_dir(run_dir / PRIVATE_DIR)
    path = run_dir / INPUTS_FILE
    for _ in range(lease.record_attempts):
        with locks.lease(path, settings=locks.settings_on(lease, run_dir.parent), mode=lease.mode) as held:
            sources = merged_sources(placed, run_dir)
            if held.prove():
                _write(run_dir / INPUTS_FILE, sources)
                return
    raise locks.LeaseLost(f"the lease on {path} was taken over on every merge", locks.lockfile(path))


def prepare(placed: Plan, run_dir: Path, store: Path, pool: Path) -> tuple[str, int]:
    """Write the run's plan, input sources, manifest (store and pool roots) and license policy; claim an attempt.

    The digest of the stored policy is written beside the attempt's placement (`<attempt>.licenses`), and the plan's
    ignored files, by reason, as `<attempt>.ignored`: a later attempt of the same plan records its own.

    Nothing here is visible to a reader of the run's status. Returns the attempt id and its ordinal.

    Raises:
        ValueError: `run_dir` holds another plan.
        ConflictingSources, LeaseLost, LeaseTimeout: as `record_sources`; a source conflicts only with a
            recorded run, whose plan is already written, so nothing is written.
        LaxerLicensePolicy: the plan's policy allows what the run's stored policy refuses.
    """
    _write_once(run_dir / PLAN_FILE, _plan_document(placed))
    record_sources(placed, run_dir)
    record_ignored(placed.hash, placed.ignored, run_dir)
    for name in POOL_DIRS:
        (run_dir / name).mkdir(exist_ok=True)
    _write(run_dir / MANIFEST_FILE, {"plan_hash": placed.hash, "store": str(store), "pool": str(pool)})
    digest = record_policy(run_dir, None if placed.config is None else placed.config.licenses)
    attempt, ordinal = _claim_attempt(run_dir, placed.placement)
    publish(run_dir / PLACEMENTS_DIR / f"{attempt}.licenses", digest.encode())
    ignored = {reason: list(paths) for reason, paths in placed.ignored.items()}
    publish(run_dir / PLACEMENTS_DIR / f"{attempt}{IGNORED_SUFFIX}", json.dumps(ignored, sort_keys=True).encode())
    return attempt, ordinal


def stored_policy(run_dir: Path) -> LicensePolicy | None:
    """Return the license policy the run in `run_dir` was started under, None when it has none or none was written.

    Raises:
        RunFileUnreadable: `licenses.json` is not a `run-licenses@1` document.
    """
    try:
        return _parsed(Path(run_dir) / LICENSES_FILE, policy_of)
    except FileNotFoundError:
        return None


def record_policy(run_dir: Path, given: LicensePolicy | None) -> str:
    """Write `given` as the run's license policy unless one is written, and refuse one laxer than the stored.

    A policy at least as strict as the stored one is used for the attempt and does not replace it. Returns the digest
    of the stored policy.

    Raises:
        LaxerLicensePolicy: `given` allows what the stored policy refuses.
    """
    publish(Path(run_dir) / LICENSES_FILE, jcs_dumps(policy_document(given)))
    stored = stored_policy(run_dir)
    if (laxer := laxer_than(given, stored)) is not None:
        raise laxer
    return policy_digest(stored)


def _lease_of(placed: Plan) -> JobLease:
    return (placed.execution if placed.execution is not None else ExecutionProfile.load()).lease


def _plan_document(placed: Plan) -> dict[str, object]:
    return {
        "plan_hash": placed.hash,
        "logical": placed.logical.model_dump(mode="json"),
        "manifest": placed.manifest.model_dump(mode="json"),
        "slices": {node: dict(values) for node, values in placed.slice_values.items() if values},
    }


def _session_for(
    session: Any,  # noqa: ANN401 - a PoolSession
    profile: ExecutionProfile,
    store: Path,
    placements: Mapping[str, Any],
) -> Any:  # noqa: ANN401 - a PoolSession
    """Return `session`, refused if it places a class of `placements` otherwise; else the process's default session.

    Raises:
        ValueError: the session's worker class of a placed class differs from the one `placements` give.
    """
    from senselab_core.runtime.execution.warm import default_session, worker_classes  # noqa: PLC0415 - needs pydra

    if session is None:
        return default_session(profile, store, placements)
    wanted = {c.name: c for c in worker_classes(profile, placements)}
    if differ := sorted(c.name for c in session.classes if c.name in placements and wanted[c.name] != c):
        raise ValueError(
            f"the session's worker classes {differ} were opened with other placement values than the plan's; "
            "open a session with `placements=` or run without one"
        )
    return session


def _claimed(
    placed: Plan,
    run_dir: Path,
    store: Path,
    opened: Any,  # noqa: ANN401 - a PoolSession
    hand_back: Callable[[], None],
) -> tuple[str, int]:
    """Claim the run's attempt on `opened` (`prepare`); on a refusal, `hand_back` is called."""
    try:
        claimed = prepare(placed, run_dir, store, opened.pool.root)
    except BaseException:
        hand_back()
        raise
    return claimed


def _hand_back(default: Any) -> Callable[[], None]:  # noqa: ANN401 - a PoolSession
    """Return what ends a run's use of `default`, a default session (`release_default`); nothing for a caller's."""
    if default is None:
        return lambda: None
    from senselab_core.runtime.execution.warm import release_default  # noqa: PLC0415 - needs pydra

    return lambda: release_default(default)


def start(
    placed: Plan,
    session: Any = None,  # noqa: ANN401 - a PoolSession; pydra is imported only once a run starts
    *,
    store: Path | None = None,
    values: Mapping[InputIdentity, object] | None = None,
) -> Run:
    """Start `placed` on a warm pool in a background thread, as a new attempt, and return its `Run`.

    `session` is a `PoolSession` its caller owns, whose workers and models stay resident after the run; with none, the
    run uses this process's default session for the plan's profile and store (`default_session`), opened on first use
    and closed at exit; its worker classes are placed by the plan's explicit values and the site's hook. A session given
    must have been opened with the same placement of each class the plan uses. `store` is the root of the result store
    the run's results go to and are read from: the session's, else the cache's (`results_root`); the run directory is
    under the session's `run_root`, else the cache root (`run_dir_of`). The input values are bound (`bind_sources`)
    before anything is written: from their paths or JSON values, or from the values the plan holds in memory; `values`
    gives them already bound. The sources are merged into `inputs.json` under its lease (`record_sources`), also before
    anything else is written. The run claims its attempt (`prepare`); its thread then runs the plan.

    Raises:
        OtherProfile: the plan was placed under another profile than the session's or the packaged default's.
        ValueError: `store` is not the session's store, or the session places a class of the plan otherwise.
        PlacementAnswerRefused: an explicit placement value or the site hook's answer is refused.
        InputChanged: an input changed since the plan was made.
        InputsUnavailable: an input held in memory is not held by `placed` (a plan read from disk).
        ConflictingSources: a source the run records reads other content than the plan's.
        LeaseLost, LeaseTimeout: as `record_sources`.
        StorageUnsupported, LeaseBoundError: the default session's storage check refuses (`warm.check_storage`).
    """
    from senselab_core.runtime.execution.runner import PydraRunner  # noqa: PLC0415 - imports this module

    default = session.profile if session is not None else ExecutionProfile.load()
    profile = placed.execution if placed.execution is not None else default
    if profile.identity_digest() != placed.placement.profile_digest:
        raise OtherProfile(placed.hash, "give the session to run on")
    run_root = session.run_root if session is not None else None
    run_dir = run_dir_of(placed.hash, run_root)
    if session is not None:
        if store is not None and Path(store).absolute() != Path(session.store.path):
            raise ValueError(f"the session stores its results in {session.store.path}, not {store}")
        store = Path(session.store.path)
    store = Path(store) if store is not None else results_root()
    store.mkdir(parents=True, exist_ok=True)
    values = bind_sources(placed) if values is None else values
    request = functools.partial(placed.placement_request, values=values, store=store, root=run_root)
    placements, held = _placements(placed, request)
    opened = _session_for(session, profile, store, placements)
    hand_back = _hand_back(opened if session is None else None)
    attempt, ordinal = _claimed(placed, run_dir, store, opened, hand_back)
    runner = PydraRunner(profile=profile, work_dir=run_dir / PYDRA_DIR)
    run = Run(run_dir, store=store, profile=profile)
    provenance = ProvStore()
    add_plan_entity(provenance, placed.hash)
    log = EventLog(run_dir, attempt, ordinal)

    def body() -> None:
        close_placements: Callable[[], None] = lambda: None  # noqa: E731 - replaced once the placements are recorded
        try:
            run.epoch = opened.epoch
            close_placements = _record_placements(placed, request, log, opened.epoch, held)
            runner.run_plan(placed, opened, values=values, events=log, cancel=run.cancelled)
        except BaseException as err:  # noqa: BLE001 - held for `wait`
            if not isinstance(err, RunCancelled):
                run.fail(err)
        finally:
            close_placements()
        try:
            provenance.write(run_dir)
        except Exception as err:  # noqa: BLE001 - held for `wait`
            run.fail(err)
        finally:
            hand_back()

    run.launch(threading.Thread(target=body, name=f"senselab-run-{placed.hash[:8]}", daemon=True))
    return run
