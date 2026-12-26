"""Pydra pool helpers for tests and benchmarks.

A pool served on threads (`served`, `session_root`, `Served`, `POOL_PROFILE`,
`NEVER_IDLE`), pydra's batch probe and memory bound over
measured values (`probe_size`, `device_fit`, `memory_bound`), each worker's peak from the calibration samples
(`worker_peaks`), a pydra cache migration (`migrate_pickle_cache`), and two host models through a pool class capped for
one (`resident_cycles`, `resident_verdict`).
"""

import contextlib
import gc
import json
import math
import statistics
import tempfile
import threading
import time
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from senselab_worker.device_peak import cuda_in_use

from senselab_core.runtime.call import TaskCall
from senselab_core.runtime.execution.calls import call
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.runtime.execution.providers import model_of
from senselab_core.runtime.execution.results import NotRun, Output
from senselab_core.runtime.execution.warm import PoolSession, classify, worker_classes
from senselab_core.runtime.host_worker import HostWorker
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.vendor.pydra.compose import python
from senselab_core.vendor.pydra.engine import resident
from senselab_core.vendor.pydra.engine.portable.entry import EntryRef
from senselab_core.vendor.pydra.engine.portable.layout import cdir_for
from senselab_core.vendor.pydra.engine.portable.migrate import migrate
from senselab_core.vendor.pydra.engine.portable.store import PortableStore
from senselab_core.vendor.pydra.engine.procgroup import gpu_memory_by_pid
from senselab_core.vendor.pydra.engine.store import PickleStore
from senselab_core.vendor.pydra.engine.submitter import Submitter
from senselab_core.vendor.pydra.utils.resources import ComputeResources
from senselab_core.vendor.pydra.workers.pool.calibration import (
    DirectoryCalibration,
    HardwareClass,
    MemoryFit,
    Sample,
    TimeRecord,
    hardware_of,
)
from senselab_core.vendor.pydra.workers.pool.classes import WorkerClass
from senselab_core.vendor.pydra.workers.pool.fit import MeasuredFit, probe_batch
from senselab_core.vendor.pydra.workers.pool.placement import FitRequest
from senselab_core.vendor.pydra.workers.pool.samples import host_memory, read_hardware
from senselab_core.vendor.pydra.workers.pool.settings import PoolSettings
from senselab_core.vendor.pydra.workers.pool.substrate import ExternalSubstrate
from senselab_core.vendor.pydra.workers.pool.worker import Worker

NEVER_IDLE = 10**9
"""An `idle_polls` no test reaches (decades of polls at `poll_s` 0.05): a worker under it ends only when stopped."""
POOL_PROFILE = ExecutionProfile.load(
    "laptop",
    {
        "devices": ["cpu"],
        "resource_classes": {"cpu": {"device": "cpu", "mem_bytes": 2**30, "max_workers": 1}},
        "pool": {"poll_s": 0.05, "first_poll_s": 0.05, "quantum_items": 8, "quantum_s": 60, "idle_polls": NEVER_IDLE},
        "lease": {"stale_after_s": 4.0, "renew_fraction": 0.2, "attribute_delay_s": 0, "wait_s": 10.0},
    },
)
"""A one-class CPU profile with fast polls and a short lease, whose workers never idle out."""


Memory = Callable[[], tuple[int | None, int | None]]
"""Reads host bytes: resident now and at the peak, None where the host does not say."""


def since_start(read: Memory) -> Memory:
    """Return a reader of the bytes `read` gives above the resident bytes it gives now, each at least 0."""
    base = read()[0]

    def gained() -> tuple[int | None, int | None]:
        current, peak = (None if v is None or base is None else max(v - base, 0) for v in read())
        return current, peak

    return gained


class Served:
    """Pool workers of a session run on threads of this process, started by `serve`, stopped by `close`.

    Each class `serve` was called with is kept: while a queue of the class has waiting tickets and no worker of the
    class is live, a watcher thread starts another.
    """

    def __init__(
        self,
        session: PoolSession,
        hardware: Callable[[], HardwareClass] = read_hardware,
        memory: Memory = host_memory,
    ) -> None:
        """Serve `session`'s pool; its workers read their hardware with `hardware` and host bytes with `memory`.

        Each worker reads the bytes `memory` gained since it started (`since_start`): the workers share the process
        with the caller, whose own bytes are no worker's.
        """
        self.session = session
        self.hardware, self.memory = hardware, memory
        self.threads: list[threading.Thread] = []
        self.workers: list[Worker] = []
        self.codes: list[int] = []
        self.kept: dict[str, WorkerClass] = {}
        self._live: dict[str, threading.Thread] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._watcher: threading.Thread | None = None

    def serve(self, name: str | None = None) -> None:
        """Start one worker of class `name` (the profile's first) on a thread and keep the class served."""
        classes = {c.name: c for c in worker_classes(self.session.profile)}
        cls: WorkerClass = classes[name] if name is not None else next(iter(classes.values()))
        with self._lock:
            self.kept[cls.name] = cls
            self._start(cls)
            if self._watcher is None:
                self._watcher = threading.Thread(target=self._watch, name="pool-watcher", daemon=True)
                self._watcher.start()

    def _start(self, cls: WorkerClass) -> None:
        worker = Worker(
            self.session.pool.root,
            cls,
            providers=self.session.pool.providers,
            classify=classify,
            settings=self.session.pool.settings,
            hardware=self.hardware,
            memory=since_start(self.memory),
            device_memory=lambda: None,
        )
        thread = threading.Thread(target=lambda: self.codes.append(worker.run()), name=f"pool-worker-{cls.name}")
        thread.start()
        self.workers.append(worker)
        self.threads.append(thread)
        self._live[cls.name] = thread

    def waiting(self, name: str) -> int:
        """Return an upper bound on the tickets of class `name`'s queues without a final outcome for every job."""
        root = self.session.pool.pool
        return sum(root.depth(q) for q in root.queues() if q == name or q.startswith(name + "#"))

    def _watch(self) -> None:
        poll_s = self.session.profile.pool.poll_s
        while not self._stop.wait(poll_s):
            with self._lock:
                if self._stop.is_set():
                    return
                for name, cls in self.kept.items():
                    if not self._live[name].is_alive() and self.waiting(name) > 0:
                        self._start(cls)

    def stop_watching(self) -> None:
        """Stop starting workers; return once the watcher has exited."""
        with self._lock:
            self._stop.set()
        if self._watcher is not None:
            self._watcher.join()

    def close(self) -> None:
        """Stop the watcher, then every worker: each exits once its current claim ends."""
        self.stop_watching()
        for worker in self.workers:
            worker.stop.set()
        profile = self.session.profile
        bound = profile.pool.poll_s + profile.lease.stale_after_s
        for thread in self.threads:
            thread.join(bound)


def session_root(root: Path) -> Path:
    """Return the root of the session `served(root)` opens: its pool, work and run directories (`run_root`)."""
    return root / "session"


@contextlib.contextmanager
def served(  # noqa: PLR0913 - the root, profile, workers and store, then keyword-only worker readers
    tmp_path: Path,
    profile: ExecutionProfile = POOL_PROFILE,
    workers: int = 1,
    store: Path | None = None,
    *,
    here: bool = True,
    hardware: Callable[[], HardwareClass] = read_hardware,
    memory: Memory = host_memory,
    run_root: Path | None = None,
) -> Iterator[tuple[PoolSession, Served]]:
    """Open a session over `tmp_path` whose pool workers run here, `workers` of the first class, closed after.

    Its results are in the store at `store` (`<tmp_path>/store` when None), its runs' directories under `run_root`
    (`session_root(tmp_path)` when None). `here` false makes the session one whose
    workers its coordinator treats as on other hosts, as a Slurm pool's are. Workers read their hardware and host
    bytes with `hardware` and `memory`, each the bytes gained since it started (`Served`). The process's resident
    set is closed before and after, so a test's loads are its own.
    """
    resident.close_process_set()
    root = store if store is not None else tmp_path / "store"
    session = PoolSession(
        profile, session_root(tmp_path), root, substrate=ExternalSubstrate(), here=here, run_root=run_root
    )
    pool = Served(session, hardware, memory)
    with contextlib.ExitStack() as closing:  # last in, first out; each runs whatever another raises
        closing.callback(resident.close_process_set)
        closing.callback(pool.close)
        closing.callback(session.close)
        closing.callback(pool.stop_watching)
        for _ in range(workers):
            pool.serve()
        yield session, pool


class Poller:
    """The settings a pool's coordinator or worker polls by, noting its polls and waits in `log`.

    An entry is `(time, kind, value)`: `progress`, the waits start again; `step`, the backoff's next wait; `poll`, a
    poll that listed, with the least wait its listing cost asks for; `wait`, the wait taken.
    """

    def __init__(self, settings: PoolSettings) -> None:
        """Poll by `settings`."""
        self.settings = settings
        self.log: list[tuple[float, str, float]] = []

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 - any setting
        """Return the setting `name`."""
        return getattr(self.settings, name)

    def note(self, kind: str, value: float) -> float:
        """Log `value` as `kind` now, and return it."""
        self.log.append((time.time(), kind, value))
        return value

    def polling(self) -> "_Steps":
        """Return the settings' waits after progress, each noted as it is taken."""
        self.note("progress", 0.0)
        return _Steps(self)

    def cost_wait(self, cost: float) -> float:
        """Return the settings' least wait after a poll whose listings took `cost` seconds."""
        return self.note("poll", self.settings.cost_wait(cost))


class _Steps:
    """The backoff waits of a `Poller`'s settings."""

    def __init__(self, poller: Poller) -> None:
        self.poller, self.tries = poller, poller.settings.polling()

    def next_wait(self) -> float:
        return self.poller.note("step", self.tries.next_wait())


class _Wake(threading.Event):
    """An event whose waits a `Poller` notes."""

    def __init__(self, poller: Poller) -> None:
        super().__init__()
        self.poller = poller

    def wait(self, timeout: float | None = None) -> bool:
        self.poller.note("wait", math.inf if timeout is None else timeout)
        return super().wait(timeout)


def noted_polls(pool: Served) -> tuple[Poller, Poller]:
    """Start `pool`'s first worker; return the `Poller` it polls by and its coordinator's. The pool has no job yet."""
    warm = pool.session.pool
    worker, coordinator = Poller(warm.settings), Poller(warm.settings)
    warm.settings = worker  # what the worker started next polls by
    pool.serve()
    pool.workers[0].stop = _Wake(worker)
    warm.settings, warm._wake = coordinator, _Wake(coordinator)
    return worker, coordinator


def probe_size(per_unit_s: Mapping[int, Sequence[float]], bound: int, samples: int, gain: float) -> int:
    """Return pydra's `probe_batch` size from seconds per unit measured at each batch size (median per size)."""
    times = [TimeRecord(b, statistics.median(v), len(v)) for b, v in per_unit_s.items() if v]
    return int(probe_batch(times, bound, samples, gain))


@dataclass(frozen=True)
class _OneFit:
    """A pydra `Calibration` holding one memory fit, or none."""

    fit: MemoryFit | None

    def memory(self, key: str, hardware: object, task: str | None = None) -> MemoryFit | None:  # noqa: ARG002
        """Return the fit."""
        return self.fit

    def unfit(self, key: str) -> list[object]:  # noqa: ARG002
        """Return no unfit record."""
        return []

    def times(self, key: str, hardware: object, task: str | None = None) -> list[TimeRecord]:  # noqa: ARG002
        """Return no time record."""
        return []


@dataclass(frozen=True)
class DeviceFit:
    """Device memory measured for one residency: resident bytes, and the peak above them as `m0 + m1 × units`."""

    resident: int
    m0: float
    m1: float | None
    n: int


MEASURED = "measured"
"""The residency key and worker token the measured device calls are recorded under."""


def _measured_class(device_bytes: int, profile: ExecutionProfile) -> WorkerClass:
    """Return a one-GPU class of `device_bytes` whose `quantum_jobs` is the profile's `quantum_items`."""
    return WorkerClass(
        name=MEASURED, device="cuda", gpus=1, gpu_mem=device_bytes, quantum_jobs=profile.pool.quantum_items
    )


def device_fit(
    calls: Sequence[tuple[float, int]], resident: int, device_bytes: int, profile: ExecutionProfile
) -> DeviceFit | None:
    """Return pydra's own device-memory fit (`DirectoryCalibration.memory`) of calls, or None where it fits nothing.

    Each call is `(units, peak bytes above resident)`, recorded as a warm sample on a one-GPU class of `device_bytes`.
    """
    hardware = hardware_of(_measured_class(device_bytes, profile))
    with tempfile.TemporaryDirectory() as root:
        calibration = DirectoryCalibration(root)
        for units, extra in calls:
            calibration.record(
                Sample(
                    wall_s=0.0,
                    claim_s=0.0,
                    batch_size=1,
                    units=units,
                    baseline_bytes=None,
                    resident_bytes=None,
                    peak_bytes=None,
                    device_baseline_bytes=0,
                    device_bytes=resident,
                    device_peak_bytes=resident + extra,
                    load_s=0.0,
                    cold=False,
                    since_load=1,
                    reload=False,
                    worker=MEASURED,
                    ended=0.0,
                    key=MEASURED,
                    hardware=hardware,
                )
            )
        fit = calibration.memory(MEASURED, hardware)
    return None if fit is None else DeviceFit(fit.resident, fit.m0, fit.m1, fit.n)


def memory_bound(fit: DeviceFit | None, device_bytes: int, profile: ExecutionProfile, longest: float) -> int:
    """Return pydra's `MeasuredFit.memory_bound` of `fit` on a one-GPU class of `device_bytes` under `profile`.

    The headroom is the profile's `memory_headroom`; `longest` is the longest job's units; no fit gives 1.
    """
    cls = _measured_class(device_bytes, profile)
    request = FitRequest(residency=(), resources=ComputeResources(), units=longest, key=MEASURED)
    measured = None if fit is None else MemoryFit(fit.resident, fit.m0, fit.m1, fit.n)
    rule = MeasuredFit(_OneFit(measured), headroom=profile.sizing.memory_headroom)
    return int(rule.memory_bound(request, cls, [longest]))


def _double(x: int) -> int:
    return 2 * x


def migrate_pickle_cache(cache: Path, store: PortableStore) -> list[tuple[str, str]]:
    """Run one task into a pydra `PickleStore` at `cache`, migrate the cache into `store`, return each slot's status."""
    with Submitter(worker="debug", store=PickleStore(cache), telemetry=False) as submitter:
        submitter(python.define(_double)(x=3))
    return [(s.checksum, s.status) for s in migrate(cache, store, trust_source=True).slots]


def entry_contexts(run: Any) -> list[Mapping[str, Any]]:  # noqa: ANN401 - a Run
    """Return the recorded context of each distinct entry the results of `run` name (`Output.entries`), records first.

    Each context is read alone from the run's store (`outputs=()`), its recorded-only sections kept; a fault or a
    not-run record names no entry.

    Raises:
        TypeError: a result is neither an `Output`, a `FaultRecord` nor a `NotRun`.
    """
    store = run.store()
    seen: set[tuple[str, str]] = set()
    found = []
    results = run.results()
    for _, given in [*results, *(item for items in results.groups.values() for item in items)]:
        if isinstance(given, FaultRecord | NotRun):
            continue
        if not isinstance(given, Output):
            raise TypeError(f"a run result is an Output, a FaultRecord or a NotRun, not {type(given).__name__}")
        for entry in given.entries.values():
            if (entry.checksum, entry.fingerprint) in seen:
                continue
            seen.add((entry.checksum, entry.fingerprint))
            ref = EntryRef(store.path, cdir_for(entry.checksum), entry.fingerprint)
            found.append(store.read(ref, None, outputs=()).context)
    return found


def worker_peaks(roots: Sequence[Path], since: float, until: float) -> dict[str, int]:
    """Return each pool worker's highest host peak bytes over the calibration samples under `roots`.

    Only samples that settled in `[since, until]` (`time.time()` seconds) count, so a shared calibration root's other
    runs are left out; a sample with no per-call peak is skipped.
    """
    peaks: dict[str, int] = {}
    for root in roots:
        for path in sorted(Path(root).glob("**/samples/*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
                if not line.endswith("\n"):
                    break
                sample = Sample.from_json(json.loads(line))
                if sample.peak_bytes is not None and since <= sample.ended <= until:
                    peaks[sample.worker] = max(peaks.get(sample.worker, 0), sample.peak_bytes)
    return peaks


def device_bytes(pid: int) -> int:
    """Return the device bytes process `pid` holds, by pydra's `gpu_memory_by_pid`; 0 for none or without a GPU."""
    return int((gpu_memory_by_pid([pid]) or {}).get(pid, 0))


def resident_cycles(
    session: PoolSession, pool: Served, step_call: Callable[[int, int], TaskCall], cycles: int
) -> dict[str, Any]:
    """Call host model 1 alone, then `cycles` rounds of model 0 and model 1, one call at a time on `session`.

    `step_call(model, step)` is step `step`'s call of model 0 or 1; each step's inputs are its own, so no result is
    reused and every call runs on `pool`'s worker, through its class's resident budget (`worker_classes`, pydra's
    `check_hardware`). After each call this process's resident set is read: the residencies held, torch's allocated
    and reserved bytes, and whether the state the previous call used is dead. Returns model 1 alone's reading
    (`solo`), each round's (`cycles`: model 1's reading, with `first_resident` the residencies after model 0's call),
    and the pool workers `pool` started (`workers`).

    Raises:
        CallFailed: as `call`.
    """
    order = [1] + [model for _ in range(cycles) for model in (0, 1)]
    read: list[dict[str, Any]] = []
    previous: weakref.ref[object] | None = None
    for step, model in enumerate(order):
        call(step_call(model, step), profile=session.profile, session=session)
        gc.collect()
        held = resident.process_set().items()
        newest = model_of(held[-1][1]).worker
        assert isinstance(newest, HostWorker)
        cuda = cuda_in_use()
        read.append(
            {
                "resident": len(held),
                "previous_dead": None if previous is None else previous() is None,
                "allocated": None if cuda is None else int(cuda.memory_allocated()),
                "reserved": None if cuda is None else int(cuda.memory_reserved()),
            }
        )
        previous = weakref.ref(newest.state)
        del held, newest
    rounds = [{**read[2 + 2 * c], "first_resident": read[1 + 2 * c]["resident"]} for c in range(cycles)]
    return {"solo": read[0], "cycles": rounds, "workers": len(pool.workers)}


LARGE_SEGMENT = 20 * 2**20  # invariant: torch's kLargeBuffer, the CUDA caching allocator's large-segment size
"""The packing slack of a no-growth check: one large segment of torch's CUDA caching allocator."""


def resident_verdict(record: Mapping[str, Any], charges: Sequence[int]) -> dict[str, bool]:
    """Return each check of a `resident_cycles` record of models charged `charges`.

    The checks: one worker, each load evicting the other, no state kept. Allocated bytes after each eviction are model
    1 alone's within half the smaller charge (a kept state is at least one model). A figure does not grow when the
    later half of the rounds reaches at most the earlier half's most plus one `LARGE_SEGMENT`.
    """
    rounds = record["cycles"]
    solo = record["solo"]["allocated"]
    allocated = [r["allocated"] for r in rounds]
    reserved = [r["reserved"] for r in rounds]
    half = (len(rounds) + 1) // 2

    def steady(figures: list[int | None]) -> bool:
        known = [f for f in figures if f is not None]
        return len(rounds) > 1 and len(known) == len(figures) and max(known[half:]) <= max(known[:half]) + LARGE_SEGMENT

    return {
        "torch's CUDA is in use": solo is not None,
        "one pool worker ran every step": record["workers"] == 1,
        "each load evicts the other model": all(r["first_resident"] == 1 and r["resident"] == 1 for r in rounds),
        "model 0's state is dead after each eviction": all(r["previous_dead"] for r in rounds),
        "allocated after each eviction is model 1 alone's, within half a model": solo is not None
        and None not in allocated
        and all(abs(a - solo) < min(charges) / 2 for a in allocated),
        "allocated does not grow with the rounds": steady(allocated),
        "reserved does not grow with the rounds": steady(reserved),
    }
