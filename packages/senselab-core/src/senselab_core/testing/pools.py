"""Pydra pool helpers for tests and benchmarks.

A pool served on threads (`served`, `Served`, `POOL_PROFILE`), pydra's batch probe and memory bound over measured values
(`probe_size`, `device_fit`, `memory_bound`), each worker's peak from the calibration samples (`worker_peaks`), a
pydra cache migration (`migrate_pickle_cache`), and two models over a resident budget for one (`evict_one_of_two`).
"""

import contextlib
import json
import os
import statistics
import tempfile
import threading
from collections.abc import Iterator, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from senselab_worker.device_peak import cuda_in_use

from senselab_core.runtime.execution.warm import PoolSession, classify, worker_classes
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.vendor.pydra.compose import python
from senselab_core.vendor.pydra.engine import resident
from senselab_core.vendor.pydra.engine.portable.migrate import migrate
from senselab_core.vendor.pydra.engine.portable.store import PortableStore
from senselab_core.vendor.pydra.engine.procgroup import gpu_memory_by_pid
from senselab_core.vendor.pydra.engine.store import PickleStore
from senselab_core.vendor.pydra.engine.submitter import Submitter
from senselab_core.vendor.pydra.utils.resources import ComputeResources
from senselab_core.vendor.pydra.workers.pool.calibration import (
    DirectoryCalibration,
    MemoryFit,
    Sample,
    TimeRecord,
    hardware_of,
)
from senselab_core.vendor.pydra.workers.pool.classes import WorkerClass
from senselab_core.vendor.pydra.workers.pool.fit import MeasuredFit, probe_batch
from senselab_core.vendor.pydra.workers.pool.placement import FitRequest
from senselab_core.vendor.pydra.workers.pool.substrate import ExternalSubstrate
from senselab_core.vendor.pydra.workers.pool.worker import Worker

POOL_PROFILE = ExecutionProfile.load(
    "laptop",
    {
        "devices": ["cpu"],
        "resource_classes": {"cpu": {"device": "cpu", "mem_bytes": 2**30, "max_workers": 1}},
        "pool": {"poll_s": 0.05, "quantum_items": 8, "quantum_s": 60, "idle_polls": 40},
        "lease": {"stale_after_s": 4.0, "renew_fraction": 0.2, "attribute_delay_s": 0, "wait_s": 10.0},
    },
)
"""A one-class CPU profile with fast polls and a short lease."""


class Served:
    """Pool workers of a session run on threads of this process, started by `serve`, stopped by `close`.

    Each class `serve` was called with is kept: while a queue of the class has waiting tickets and no worker of the
    class is live, a watcher thread starts another.
    """

    def __init__(self, session: PoolSession) -> None:
        """Serve `session`'s pool."""
        self.session = session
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
            classify=classify,
            settings=self.session.pool.settings,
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


@contextlib.contextmanager
def served(
    tmp_path: Path,
    profile: ExecutionProfile = POOL_PROFILE,
    workers: int = 1,
    store: Path | None = None,
    *,
    here: bool = True,
) -> Iterator[tuple[PoolSession, Served]]:
    """Open a session over `tmp_path` whose pool workers run here, `workers` of the first class, closed after.

    Its results are in the store at `store` (`<tmp_path>/store` when None). `here` false makes the session one whose
    workers its coordinator treats as on other hosts, as a Slurm pool's are. The process's resident set is closed
    before and after, so a test's loads are its own.
    """
    resident.close_process_set()
    root = store if store is not None else tmp_path / "store"
    session = PoolSession(profile, tmp_path / "session", root, substrate=ExternalSubstrate(), here=here)
    pool = Served(session)
    for _ in range(workers):
        pool.serve()
    try:
        yield session, pool
    finally:
        pool.stop_watching()
        session.close()
        pool.close()
        resident.close_process_set()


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


def evict_one_of_two(provider: Any, specs: Sequence[Mapping[str, Any]], fits_one: float) -> dict[str, Any]:  # noqa: ANN401 - a pydra provider
    """Load `specs[0]` on cuda, budget the process set at `fits_one` times its device bytes, load `specs[1]`, then 0.

    Each spec is first loaded and closed once outside the set, so the baseline holds the device memory the load paths
    leave in the process (kernels loaded, library workspaces) and no model state. Each then loads through `provider`
    into this process's pydra `ResidentSet` as pydra's `bound` does, keyed by its position. Returns the first's charged
    bytes, the budget, this process's device bytes at the baseline, with the first resident and after the second's
    load, torch's allocated bytes at those two points (None without CUDA in use), and the keys resident after the
    second load and after the first's reload.
    """
    for spec in specs:
        provider.close(provider.load(spec, None))
    resident.set_process_device(resident.Device("cuda", 0))
    rs, pid = resident.process_set(), os.getpid()

    def take(position: int) -> resident.ResidentKey:
        key, spec = resident.ResidentKey("provider", provider.name, str(position)), specs[position]
        rs.get(key, lambda: provider.load(spec, None), close=provider.close, measure=provider.measure)
        rs.release(key)
        return key

    record: dict[str, Any] = {"baseline_bytes": device_bytes(pid)}
    charged = rs.footprint(take(0))
    record["charged_device_bytes"] = None if charged is None else charged.device
    record["one_model_bytes"], record["one_model_allocated"] = device_bytes(pid), _allocated()
    record["budget_device_bytes"] = int((record["charged_device_bytes"] or 0) * fits_one)
    resident.set_process_budget(resident.Footprint(device=record["budget_device_bytes"]))
    take(1)
    record["resident_after_second"] = [k.spec for k in rs.keys()]
    record["after_eviction_bytes"], record["after_eviction_allocated"] = device_bytes(pid), _allocated()
    take(0)
    record["resident_after_reload"] = [k.spec for k in rs.keys()]
    resident.close_process_set()
    resident.set_process_budget(None)
    resident.set_process_device(None)
    return record


def _allocated() -> int | None:
    cuda = cuda_in_use()
    return None if cuda is None else int(cuda.memory_allocated())


ALLOCATOR_CONF = "PYTORCH_CUDA_ALLOC_CONF"
"""The variable torch's CUDA caching allocator reads its options from, as comma-separated `key:value`."""


def with_expandable_segments(environ: MutableMapping[str, str]) -> None:
    """Append `expandable_segments:True` to `environ[ALLOCATOR_CONF]`, unless it sets `expandable_segments` itself.

    Call before CUDA is first used; with it, the allocator returns freed pages inside a segment another model shares.
    """
    given = environ.get(ALLOCATOR_CONF, "")
    keys = {option.split(":", 1)[0].strip() for option in given.split(",") if option.strip()}
    if "expandable_segments" not in keys:
        environ[ALLOCATOR_CONF] = ",".join(filter(None, [given, "expandable_segments:True"]))
