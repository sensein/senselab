"""A run's lifecycle and its results: `start` a plan, follow it as a `Run`, read its `ResultSet`.

A run lives in `2x/runs/<plan hash>/` under its run root, which is the chosen store or the cache root: `plan.json` (the
logical plan and its input manifest, written once), `inputs.json` (what each record's inputs are read from, merged
across attempts), `manifest.json` (the plan hash, the result store and the pool the latest attempt used),
`placements/<attempt>.json` (one per attempt, never overwritten), `<attempt>.ended` (that the attempt is over, and why
its pool held its jobs), `attempts/<n>` (the attempt id claimed `n`-th), `events/<writer>.jsonl` (`EventLog`) and
`prov/` (the provenance documents).
A run given no session runs on the process's default one, under `2x/pools/` of the same root.
A `Run` over a directory derives its status and its results from the events and the result store,
and binds its input values from `inputs.json`, so it works from a run another process started, unless an input was
held in memory by the process that planned it.
"""

import dataclasses
import functools
import json
import logging
import os
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar, cast

from senselab_worker.canonical import jcs_dumps

from senselab_core.kernel.dataset import IgnoredReason, InputManifest
from senselab_core.kernel.dataset_profile import keyed_value
from senselab_core.kernel.declare import list_item
from senselab_core.kernel.formats import PLACEMENT_FORMAT, RETIRED_PLACEMENT_FORMATS, FormatVerdict, check
from senselab_core.kernel.identity import InputIdentity, ReusePolicy
from senselab_core.kernel.media import Video
from senselab_core.kernel.placement import PlanPlacement
from senselab_core.kernel.plan import LogicalPlan, slice_identity
from senselab_core.kernel.refused import Refused
from senselab_core.kernel.signals import Recording, RegularGroup, StaleSource
from senselab_core.runtime import locks
from senselab_core.runtime.call import InputUnreadable, bind_input, bind_shared, input_binding
from senselab_core.runtime.clock import Clock, SystemClock
from senselab_core.runtime.cut_files import cut
from senselab_core.runtime.downloads import refuse_missing
from senselab_core.runtime.execution.events import (
    CHOSEN_STORE,
    Event,
    EventLog,
    PoolHold,
    RunStatus,
    chosen_roots,
    read_events,
    run_dir_of,
    scan_events,
    status_from,
)
from senselab_core.runtime.execution.executor import EntryAddress, QueueHeld, RunCancelled
from senselab_core.runtime.execution.records import add_plan_entity, record_ignored
from senselab_core.runtime.execution.results import JobReader, ResultSet, read_results
from senselab_core.runtime.execution.stored_inputs import stored_read
from senselab_core.runtime.execution.telemetry import Actuals, Placements
from senselab_core.runtime.execution_settings import JobLease
from senselab_core.runtime.licenses import LicensePolicy, laxer_than, policy_digest, policy_document, policy_of
from senselab_core.runtime.planner import OtherProfile, Plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.provenance import ProvStore
from senselab_core.runtime.revision import cache_root, fresh_attempt_id
from senselab_core.runtime.site_placement import PlacementRequest, Placer
from senselab_core.runtime.storage import PRIVATE_DIR, private_dir, publish, write_atomically

if TYPE_CHECKING:
    from senselab_core.runtime.execution.absence import Absences
    from senselab_core.runtime.execution.portable import HeldEntry

PLAN_FILE = "plan.json"
IGNORED_SUFFIX = ".ignored"
"""The suffix of the file beside an attempt's placement holding the ignored files its plan acknowledged."""
ENDED_SUFFIX = ".ended"
"""The suffix of the end mark of an attempt, in the run's private directory: its pool may be gone once it is there."""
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

logger = logging.getLogger("senselab")
T = TypeVar("T")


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
            " plan in that process, or give them as paths or JSON values (`json_form` of each value)"
        )


class SourcesUnrecorded(ValueError, Refused):
    """The plan records no sources of its inputs, as one read from a run directory without its inputs file."""

    def __init__(self) -> None:
        """State that no input sources are recorded."""
        super().__init__("the plan records no input sources")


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
    """Return the type one record gives of each graph input of `placed`: `T` of a `list[T]` a `map` edge reads."""
    mapped = {e.source for e in placed.graph.edges if e.kind == "map"}
    return {
        port: (list_item(declared) or declared) if f"input.{port}" in mapped else declared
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


NAMED_CUT = 3
"""How many cut files the warning of a run names; `Run.cut_inputs` gives every one."""


class CutInput(NamedTuple):
    """An input whose file ends before its header says it does: what is computed from it is of the part that is there.

    `record` is None for an input given to every record; `stated` and `held` are in bytes.
    """

    record: str | None
    port: str
    stated: int
    held: int


def cut_inputs(placed: Plan, threads: int) -> list[CutInput]:
    """Return each input of `placed` read from a file that is cut (`cut_files.cut`), in the order of the records.

    `threads` files are looked at at once. An opened recording or video is seen only in the process that planned the
    run.
    """
    if "rows" not in placed.sources:
        return []
    types = port_types(placed)
    rows, shared = recorded_sources(placed)
    given = [*((row.id, read) for row, read in zip(placed.manifest.rows, rows, strict=True)), (None, shared)]
    files = [
        (record, port, path)
        for record, sources in given
        for port, source in sources.items()
        for path in _files(source, types[port], placed.live)
    ]
    with ThreadPoolExecutor(max_workers=threads) as pool:
        ends = pool.map(cut, (path for *_, path in files))
        return [CutInput(record, port, *found) for (record, port, _), found in zip(files, ends, strict=True) if found]


def _as_planned(placed: Plan, found: CutInput) -> bool:
    """Whether the input `found` names still reads as the manifest of `placed` says: its file is there and the same."""
    rows, shared = recorded_sources(placed)
    at = 0 if found.record is None else [row.id for row in placed.manifest.rows].index(found.record)
    source = shared[found.port] if found.record is None else rows[at][found.port]
    bound = _bound(found.port, port_types(placed)[found.port], source, placed.live, found.record is None)
    return isinstance(bound, tuple) and bound[0] == placed.manifest.rows[at].inputs[found.port]


def _files(source: object, kind: str, live: Mapping[InputIdentity, object]) -> Iterator[str | os.PathLike[str]]:
    """Yield the files the input `source` of a port of type `kind` is read from, each member's of a list."""
    held = _memory(source)
    value, kind = source if held is None else live.get(held), list_item(kind) or kind
    for member in value if isinstance(value, list | tuple) else [value]:
        if isinstance(member, Recording):
            yield from (g.source for g in member.groups.values() if isinstance(g, RegularGroup) and g.source)
        elif isinstance(member, Video):
            yield member.source
        elif isinstance(member, str | os.PathLike) and input_binding(kind) == "path":
            yield member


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
            if (stored := stored_read(source)) is not None:
                values.setdefault(expected, stored)
                continue
            held = _memory(source)
            if held is not None and held == expected and held not in placed.live:
                missing.append((row.id, port))
                continue
            bound = _bound(port, types[port], source, placed.live, port in shared) if held in (None, expected) else None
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
    port: str, kind: str, source: object, live: Mapping[InputIdentity, object], shared: bool
) -> tuple[str, object] | InputUnreadable:
    """Return the identity and value of an input read from `source`, else why its file cannot be read.

    A `{"memory": <identity>}` source is that identity's value in `live`, which holds it; a `shared` input is bound by
    `bind_shared`.
    """
    held = _memory(source)
    if held is not None:
        return held, live[held]
    try:
        identity, value, _ = (bind_shared if shared else bind_input)(port, kind, source)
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


class Run:
    """A run of a plan over the directory `run_dir`: its status, its wait, its results and its cancel.

    A run `start` made runs in a background thread; one opened over a directory (`Run(run_dir)`) reads what is on
    disk, written by any process. `store` is the root of the result store the results are read from, by default the
    one the manifest names. `epoch` is the coordinator epoch of the pool the attempt `start` made runs on, None for a
    run opened over a directory, as is `attempt`, the id of that attempt.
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
        self.cut_held: list[CutInput] | None = None
        """`cut_inputs` once the files were looked at, None before."""
        self.epoch: int | None = None
        self.attempt: str | None = None
        self._ended = threading.Event()
        self._cancel = threading.Event()
        self._error: BaseException | None = None

    @property
    def cut_inputs(self) -> list[CutInput]:
        """The inputs whose file was cut, as the run found them.

        For a run opened over a directory the files are looked at now: one that is gone, was moved or was replaced since
        the run was planned is not named, whether or not it was cut then.
        """
        if self.cut_held is None:
            placed = self.plan
            self.cut_held = [c for c in cut_inputs(placed, self._pool.admit_threads) if _as_planned(placed, c)]
        return self.cut_held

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

    def events(self, *, own: bool = False) -> list[Event]:
        """Return the run's events, from every writer, in order; with `own` those of the attempt started here alone."""
        return [e for e in read_events(self.run_dir) if not own or e.attempt == self.attempt]

    def status(self) -> RunStatus:
        """Return the status derived from the run's events, the lines refused and the holds of its pool (`pool_holds`).

        The latest attempt of a job wins. The holds are those of the queues of the run's resource classes in the pool's
        newest epoch, or where the pool is not visible those the latest attempt ended with; a run of another account, or
        with no claimed attempt, reads without them.
        """
        scan = scan_events(self.run_dir)
        status = status_from(scan.events, quarantined=len(scan.quarantined))
        try:
            pool, end = self._pool_root(), self._end()
            if end is not None:
                holds = tuple(PoolHold.model_validate(h) for h in end["holds"])
                status = dataclasses.replace(status, held=end["held"], holds=holds)
            if pool is None:
                return status
            classes = {n.resource_class for n in latest_placement(self.run_dir).nodes.values()}
            from senselab_core.runtime.execution.warm import pool_holds  # noqa: PLC0415 - needs pydra

            holds = pool_holds(pool, classes)
        except (RunPrivate, PermissionError, FileNotFoundError):
            return status
        return dataclasses.replace(status, holds=holds)

    def _pool_root(self) -> Path | None:
        """Return the root of the pool the run's latest attempt opened, None when none is visible here."""
        pool = self.manifest().get("pool")
        return Path(pool) if isinstance(pool, str) and (Path(pool) / "pool.json").is_file() else None

    def _end(self) -> dict[str, Any] | None:
        """Return the end mark of the run's latest attempt (`mark_ended`), None while it has none."""
        try:
            return _parsed(_end_file(self.run_dir, latest_attempt(self.run_dir)), _end_mark)
        except FileNotFoundError:
            return None

    def mark_ended(self) -> None:
        """Write that the attempt started here is over, with the holds of its pool when they ended it."""
        holds = [h.model_dump(mode="json") for h in self.status().holds] if self.held else []
        mark = {"held": str(self._error) if self.held else None, "holds": holds}
        _write(_end_file(self.run_dir, cast(str, self.attempt)), mark)

    def wait(self, timeout: float | None = None, *, poll: float | None = None) -> RunStatus:
        """Wait up to `timeout` seconds for the run to be done and return its status.

        A run started here is waited on through its thread; any run is then polled, reading the event log every `poll`
        seconds (`pool.event_poll_s` by default), until its events say it is done, so a run another process drives
        can be waited for. While no thread of this `Run` is alive, a run whose latest attempt has its end mark, or whose
        pool has no live coordinator (`coordinator_live`), is not waited for further: its status is returned with
        `interrupted` set. A pool that is not visible here says nothing: when its machine is gone, the wait never ends,
        so give a `timeout`.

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
                status = self.status()
                return dataclasses.replace(status, interrupted=not status.done)
            self._clock.sleep(poll if deadline is None else max(0.0, min(poll, deadline - self._clock.now())))
            status = self.status()
        return status

    def _stopped(self) -> bool:
        """Return whether the run's latest attempt has its end mark, or its pool is visible with no live coordinator."""
        pool = self._pool_root()
        if self._end() is not None:
            return True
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

    @property
    def held(self) -> bool:
        """Whether the run started here ended because its pool held its jobs (`QueueHeld`)."""
        return isinstance(self._error, QueueHeld)

    def note_cut(self, placed: Plan) -> None:
        """Hold the cut files `placed` reads (`cut_inputs`) and log one warning for them, naming the first ones."""
        found = self.cut_held = cut_inputs(placed, self._pool.admit_threads)
        if not found:
            return
        named = "; ".join(
            f"input {c.port!r}{'' if c.record is None else f' of record {c.record!r}'} states {c.stated:,} bytes and"
            f" holds {c.held:,}"
            for c in found[:NAMED_CUT]
        )
        logger.warning(
            "input files that end before their header says they do: %d; results are for the part that is there: %s%s",
            len(found),
            named,
            "" if len(found) <= NAMED_CUT else "; the rest is in `results.cut_inputs`",
        )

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

    def results(self, *, own: bool = False) -> ResultSet:
        """Return what each record and each group gave, read from the result store as each is asked for.

        A graph output is read per record, per group of its node's key or once, as its node runs. The events are read
        now (`status`); a record or group whose job failed, was blocked or cancelled gives that, and an earlier
        attempt's result is served only under the key the attempt gives its job. With `own`, no other attempt's is.

        Raises:
            FileNotFoundError: the run has no `plan.json`.
        """
        return read_results(self.plan, self.events(own=own), self._read, self)

    def jobs(self) -> JobReader:
        """Return a reader of what each job of the run gave, graph output or not. The events are read now."""
        plan = self.plan
        ids = [row.id for row in plan.manifest.rows]
        return JobReader(plan.graph, self.events(), self._read, plan.groups, ids, self.absences)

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
        return None if found is None else found.outputs

    def absences(self, entry: EntryAddress, identity: str) -> "Absences | None":
        """Return what `entry` records of its absences when it records output identity `identity`, or None."""
        from senselab_core.runtime.execution.portable import read_absences  # noqa: PLC0415 - needs pydra

        return read_absences(self.store(), entry, identity)

    def entry(self, entry: EntryAddress, identity: str) -> "HeldEntry | None":
        """Return `entry` as the store holds it when it records output identity `identity`, or None."""
        from senselab_core.runtime.execution.portable import read_entry  # noqa: PLC0415 - needs pydra

        return read_entry(self.store(), entry, identity)

    def reused(self, key: str) -> ReusePolicy | None:
        """Return the policy a stored result of key digest `key` was served under, None when it was computed."""
        found = [e for e in self.events() if e.key == key and e.kind in {"finished", "cache_hit"}]
        latest = max(found, key=lambda e: (e.ordinal, e.seq), default=None)
        return None if latest is None or latest.reuse is None else ReusePolicy(latest.reuse)


def _end_file(run_dir: Path, attempt: str) -> Path:
    return run_dir / PRIVATE_DIR / f"{attempt}{ENDED_SUFFIX}"


def _end_mark(document: Any) -> dict[str, Any]:  # noqa: ANN401 - any JSON value
    """Return the end mark `document` is, refused by a KeyError or TypeError when it is none."""
    return {"held": document["held"], "holds": list(document["holds"])}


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


def _kept(  # noqa: PLR0913 - the two sources, then what they are bound as
    old: object, new: object, port: str, kind: str, expected: InputIdentity, *, shared: bool = False
) -> object | None:
    """Return the source an input keeps, `old` recorded and `new` given; None when the two durable ones conflict.

    A durable source (a path or JSON value) is never replaced by a `{"memory": ...}` marker, and replaces one. Two
    different durable sources keep the new one unless the old one still reads, as another identity than `expected`.
    """
    if old is None or old == new or _memory(old) is not None:
        return new
    if _memory(new) is not None:
        return old
    if stored_read(old) or stored_read(new):
        return new
    try:
        identity = (bind_shared if shared else bind_input)(port, kind, old)[0]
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
    shared = {
        p: _kept(held["shared"].get(p), s, p, types[p], rows[0].inputs[p], shared=True)
        for p, s in given["shared"].items()
    }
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
    run_root: Path | None,
) -> Any:  # noqa: ANN401 - a PoolSession
    """Return `session`, refused if it places a class of `placements` otherwise; else the process's default session.

    Raises:
        ValueError: the session's worker class of a placed class differs from the one `placements` give.
    """
    from senselab_core.runtime.execution.warm import default_session, worker_classes  # noqa: PLC0415 - needs pydra

    if session is None:
        return default_session(profile, store, placements, run_root)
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
    hand_back: Callable[..., None],
) -> tuple[str, int]:
    """Claim the run's attempt on `opened` (`prepare`); on a refusal, `hand_back` is called."""
    try:
        claimed = prepare(placed, run_dir, store, opened.pool.root)
    except BaseException:
        hand_back()
        raise
    return claimed


def _hand_back(default: Any) -> Callable[..., None]:  # noqa: ANN401 - a PoolSession
    """Return what ends a run's use of `default`, a default session (`release_default`); nothing for a caller's."""
    if default is None:
        return lambda **_: None
    from senselab_core.runtime.execution.warm import release_default  # noqa: PLC0415 - needs pydra

    return functools.partial(release_default, default)


def _over(run: Run, hand_back: Callable[..., None]) -> None:
    """Write the end mark of `run`, then hand back its session, whose pool may be deleted only when it was written."""
    marked = False
    try:
        run.mark_ended()
        marked = True
    except Exception as err:  # noqa: BLE001 - the run ends as it did
        logger.warning("the end of run %s could not be written, so its pool is not deleted: %s", run.run_dir, err)
    finally:
        hand_back(held=run.held, keep=not marked)


def _computed(
    placed: Plan,
    values: Mapping[InputIdentity, object],
    store: Path,
    run_root: Path | None,
    profile: ExecutionProfile,
) -> frozenset[str]:
    """Return the nodes of `placed` whose results `store` may not all hold."""
    from senselab_core.runtime.execution.plan_walk import nodes_to_compute  # noqa: PLC0415 - imports this module

    if not store.is_dir():
        return frozenset(placed.placement.nodes)
    return nodes_to_compute(placed, values, store, run_root, profile)


def _warn_other_store(placed: Plan) -> None:
    """Log a warning when `placed` keeps another store than the one chosen in this context (`CHOSEN_STORE`)."""
    chosen = CHOSEN_STORE.get()
    if chosen is None or placed.store == Path(chosen).absolute():
        return
    kept = cache_root() if placed.store is None else placed.store
    logger.warning(
        "this plan was made for the store in %s and writes its inputs and results there, not in %s from sl.use; "
        "make the plan inside sl.use, or give plan.run(store=...)",
        kept,
        chosen,
    )


def start(
    placed: Plan,
    session: Any = None,  # noqa: ANN401 - a PoolSession; pydra is imported only once a run starts
    *,
    store: Path | None = None,
    values: Mapping[InputIdentity, object] | None = None,
    run_root: Path | None = None,
) -> Run:
    """Start `placed` on a warm pool in a background thread, as a new attempt, and return its `Run`.

    `session` is a `PoolSession` its caller owns, whose workers and models stay resident after the run; with none, the
    run uses this process's default session for the plan's profile and store (`default_session`), opened on first use
    and closed at exit; its worker classes are placed by the plan's explicit values and the site's hook. A session given
    must have been opened with the same placement of each class the plan uses. `store` is the root of the result store
    the run's results go to and are read from: the session's, else the plan's, else the cache's (`results_root`); the
    run directory is under `run_root`: the session's, else `store`, else the plan's, else the cache root
    (`Plan.roots`). The input values are bound (`bind_sources`) before anything is written, after its license policy is
    checked: from their paths or JSON values, or from the values the plan holds in memory; `values` gives them already
    bound. The sources are merged into `inputs.json` under its lease (`record_sources`), also before anything else is
    written. The run claims its attempt (`prepare`); its thread then runs the plan.

    Raises:
        LicenseRefused: the plan's license policy refuses a model or tool it uses (`Plan.refusals`).
        NotOnThisComputer: the run is offline and lacks an env, or a model of a node `store` does not serve.
        OtherProfile: the plan was placed under another profile than the session's or the packaged default's.
        ValueError: `store` or `run_root` is not the session's, or the session places a class of the plan otherwise.
        PlacementAnswerRefused: an explicit placement value or the site hook's answer is refused.
        InputChanged: an input changed since the plan was made.
        InputsUnavailable: an input held in memory is not held by `placed` (a plan read from disk).
        ConflictingSources: a source the run records reads other content than the plan's.
        LeaseLost, LeaseTimeout: as `record_sources`.
        StorageUnsupported, LeaseBoundError: the default session's storage check refuses (`warm.check_storage`).
    """
    from senselab_core.runtime.execution.runner import PydraRunner  # noqa: PLC0415 - imports this module

    placed.refuse_unlicensed()
    default = session.profile if session is not None else ExecutionProfile.load()
    profile = placed.execution if placed.execution is not None else default
    if profile.identity_digest() != placed.placement.profile_digest:
        raise OtherProfile(placed.hash, "give the session to run on")
    if session is None and store is None:
        _warn_other_store(placed)
    store, run_root = placed.roots(store, run_root) if session is None else chosen_roots(store, run_root, session)
    run_dir = run_dir_of(placed.hash, run_root)
    store = Path(store) if store is not None else results_root()
    values = bind_sources(placed) if values is None else values
    refuse_missing(placed, profile, functools.partial(_computed, placed, values, store, run_root, profile))
    store.mkdir(parents=True, exist_ok=True)
    request = functools.partial(placed.placement_request, values=values, store=store, root=run_root)
    placements, held = _placements(placed, request)
    opened = _session_for(session, profile, store, placements, run_root)
    hand_back = _hand_back(opened if session is None else None)
    attempt, ordinal = _claimed(placed, run_dir, store, opened, hand_back)
    runner = PydraRunner(profile=profile, work_dir=run_dir / PYDRA_DIR)
    run = Run(run_dir, store=store, profile=profile)
    run.attempt = attempt
    run.note_cut(placed)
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
            _over(run, hand_back)

    run.launch(threading.Thread(target=body, name=f"senselab-run-{placed.hash[:8]}", daemon=True))
    return run
