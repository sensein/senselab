"""senselab on pydra's warm pool: its node jobs' call, its profile as worker classes and budgets, and `PoolSession`.

A pool job is the job of a compiled node (`nodes`), the graph runner's own, its provided field the backend's model
worker and its `carried` field the `JobCarry` (`PoolSession.job`): pydra's checksum of it is the node's. Its worker
reads its inputs and calls the model (`call_node`, or `call_nodes` for a batched call); its outputs are each port's
stored form, each `bool` port's value and each list port's element identities. `PoolSession` owns a `WarmPool`, which
reports each job by its entry (`by_reference`), and the `Submitter(worker=pool)` its jobs are made under; whoever made
it closes it, so its workers and their models stay resident from one run to the next, and several runs may use it at
once.
"""

import atexit
import contextlib
import errno
import functools
import json
import logging
import math
import os
import re
import secrets
import shutil
import threading
import time
import typing
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

import attrs
from pydantic import BaseModel
from senselab_worker.codec import from_wire
from senselab_worker.device_check import DeviceUnusable
from senselab_worker.faults import ContentFault, FaultClass, ProtocolError, UnsupportedInput, classification

from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import backend_label
from senselab_core.kernel.media import clip_span
from senselab_core.kernel.refused import Refused
from senselab_core.runtime import blobs, clips, flac_entries, locks
from senselab_core.runtime.call import host_hardware, packaged
from senselab_core.runtime.catalogue import backend_params_digest
from senselab_core.runtime.execution.absence import classes_in
from senselab_core.runtime.execution.events import PoolHold, runs_root
from senselab_core.runtime.execution.executor import (
    NOTE,
    NOTED,
    REFUSED_ITEM,
    AllocationTooShort,
    FaultRecord,
    LanguageNote,
    NoProgress,
    Unplaced,
    with_raised,
)
from senselab_core.runtime.execution.job import Job, cut_files_of, read_inputs, recording_span_ns
from senselab_core.runtime.execution.nodes import NodeOutputs
from senselab_core.runtime.execution.outputs import (
    PORTS,
    OutputTypeMismatch,
    as_stored,
    as_wire,
    held_value,
    recordings_in,
    result_identities,
    value_clocks,
    wire_formats_in,
)
from senselab_core.runtime.execution.portable import (
    ELEMENT_CLOCKS,
    ELEMENT_LENGTHS,
    ELEMENT_SPANS,
    LANGUAGE,
    LENGTHS,
    PORT_CLOCKS,
    PORT_SPANS,
    ROUNDING,
    CarriedJob,
    JobCarry,
    open_store,
    ran,
    stored_port,
)
from senselab_core.runtime.execution.providers import (
    Loader,
    SenselabHost,
    SenselabWorker,
    model_of,
)
from senselab_core.runtime.execution.workers import WorkerLoadFailed
from senselab_core.runtime.execution_settings import ResourceClass, is_service_class
from senselab_core.runtime.keys import MIXED, Call, request_components
from senselab_core.runtime.launch import OPT_OUTS
from senselab_core.runtime.licenses import LicenseRefused
from senselab_core.runtime.measures import resolve_roots
from senselab_core.runtime.model_languages import language_notes
from senselab_core.runtime.network import network_variables
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.revision import cache_root
from senselab_core.runtime.site_placement import ClassPlacement
from senselab_core.runtime.storage import StorageUnsupported
from senselab_core.runtime.store import output_identity
from senselab_core.runtime.worker_client import WorkerFatal, WorkerLost
from senselab_core.vendor.pydra.engine.job import Job as PydraJob
from senselab_core.vendor.pydra.engine.lease import LeaseSettings, newest_mark
from senselab_core.vendor.pydra.engine.portable.store import PortableStore
from senselab_core.vendor.pydra.engine.submitter import Submitter
from senselab_core.vendor.pydra.utils.general import asdict as pydra_fields
from senselab_core.vendor.pydra.utils.resources import ComputeResources
from senselab_core.vendor.pydra.workers.pool import probe as pool_probe
from senselab_core.vendor.pydra.workers.pool.calibration import DirectoryCalibration
from senselab_core.vendor.pydra.workers.pool.classes import WorkerClass
from senselab_core.vendor.pydra.workers.pool.faults import FaultBudgets
from senselab_core.vendor.pydra.workers.pool.faults import FaultRecord as PoolFault
from senselab_core.vendor.pydra.workers.pool.faults import attach as pool_attach
from senselab_core.vendor.pydra.workers.pool.fit import MeasuredFit
from senselab_core.vendor.pydra.workers.pool.pool import WarmPool
from senselab_core.vendor.pydra.workers.pool.pool import _queue_class as queue_class
from senselab_core.vendor.pydra.workers.pool.settings import PoolSettings
from senselab_core.vendor.pydra.workers.pool.storage import HEADER as POOL_HEADER
from senselab_core.vendor.pydra.workers.pool.substrate import LocalSubstrate, SlurmSubstrate, Substrate, WorkerHandle
from senselab_core.vendor.pydra.workers.pool.worker import allocation_end, claims_fit

logger = logging.getLogger("senselab")

CALIBRATION_DIR = "pydra-directory-calibration@1"
"""Under a measures root, the directory the pool's `DirectoryCalibration` keeps its samples and unfit records in."""
POOLS_DIR = "2x/pools"
"""Under the cache root, the directory each process's default sessions are opened in (`default_session`)."""
_GRES = re.compile(r"^gpu:(?:(?P<type>[\w.-]+):)?(?P<count>[0-9]+)$")
JOB_END_VARIABLE = "SLURM_JOB_END_TIME"
"""Where Slurm tells a job its end, and `HostWorkers` a worker."""
ALLOC_CONFS = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")
"""torch's allocator settings variables, in the order it reads them; a cuda worker gets them (`cuda_env`)."""
EXPANDABLE_SEGMENTS = "expandable_segments:True"
"""The allocator setting `cuda_env` adds: torch maps freed device segments back for reuse instead of keeping them."""


class ItemFailed(RuntimeError):
    """The backend failed the job's item; `failure` is its record, with its fault class (`classify` reports it)."""

    def __init__(self, failure: FaultRecord) -> None:
        """Hold the failure; the message is its type and message."""
        super().__init__(f"{failure.type}: {failure.message}")
        self.failure = failure

    @property
    def carried_raised(self) -> dict[str, typing.Any]:
        """The class and the place the record states, empty when it states none."""
        return {} if self.failure.raised is None else self.failure.raised.model_dump(mode="json")

    def __reduce__(self) -> tuple[type["ItemFailed"], tuple[FaultRecord]]:
        """Pickle by the record."""
        return (type(self), (self.failure,))


class InputGap(ItemFailed):
    """The job's inputs cannot be read as its references name them: its terminal failure, uncharged, never retried."""


_STORES: dict[tuple[Path, Path], PortableStore] = {}
_STORES_LOCK = threading.Lock()


def worker_store(root: Path, work: Path) -> PortableStore:
    """Return the store at `root` (work under `work`) this process reads upstream entries from, opened once."""
    with _STORES_LOCK:
        found = _STORES.get((root, work))
        if found is None:
            found = _STORES[(root, work)] = open_store(root, work)
    return found


def recorded_spans(
    read: Mapping[str, object], lists: set[str]
) -> tuple[dict[str, list[list[object] | None]], dict[str, list[object] | None]]:
    """Return each clip's span on its source's clock and that source's content (`clip_span`), by port.

    They are those of each item of each port of `lists` in `read`, and of each other port.

    A value that is not a clip (a whole video, an `Absent`, any other type) has None, so every item and port of a
    result has a recorded span or a recorded None.
    """

    def listed(span: tuple[object, ...] | None) -> list[object] | None:
        return None if span is None else list(span)

    elements = {p: [listed(clip_span(v)) for v in typing.cast(list[object], read[p])] for p in sorted(lists)}
    return elements, {p: listed(clip_span(v)) for p, v in read.items() if p not in lists}


def read_held(locator: Path) -> object:
    """Return the graph input the file `locator` holds, its arrays read from beside it (`runner.HeldInputs`)."""
    held = Path(locator)
    return held_value(from_wire(json.loads(held.read_bytes()), array_dir=held.parent))


def call_node(worker: object, carry: object) -> object:
    """Run a compiled node's job in its pool worker: its one element of `call_nodes`.

    Raises:
        InputGap, ItemFailed: as the element `call_nodes` gives the job.
    """
    [found] = call_nodes(worker, [carry])
    if isinstance(found, BaseException):
        raise found
    return found


def call_nodes(worker: object, carried: Sequence[object]) -> list[object]:
    """Run compiled nodes' jobs in their pool worker as one request per params: read, call the model, settle each job.

    Each job's inputs are read here (`job.read_inputs`) from the store and graph-input files its `JobCarry` names. The
    jobs whose inputs read go to the model together; each job's element is the outputs `NodeOutputs.of_call` gives
    (one value for a node of one output) or the exception it fails with, carrying `classify`'s record (`_failed`); its
    output identity, port identities, recording lengths and absences are noted for its own entry's context (`ran`).

    Raises:
        ItemFailed: an item of a request answered a resource fault: the whole request ran out of memory.
    """
    found: list[object] = [None] * len(carried)
    sent: dict[str, list[tuple[int, JobCarry, Job]]] = {}
    for index, carry in enumerate(carried):
        assert isinstance(carry, JobCarry)
        store = worker_store(carry.store, carry.work)
        policy = carry.run.identity_policy
        job = read_inputs(
            carry.job, carry.inputs, functools.partial(stored_port, store), read_held, policy, carry.members
        )
        if isinstance(job, FaultRecord):
            found[index] = _failed((InputGap if job.gap else ItemFailed)(job))
            continue
        try:
            clips.refuse_unread(carry.placement.backend, job.values)
        except UnsupportedInput as exc:
            found[index] = _failed(ItemFailed(FaultRecord.from_exception(exc, item=True)))
            continue
        params = request_params(job.call, carry.placement.backend_params.model_dump(mode="json"))
        sent.setdefault(json.dumps(params, sort_keys=True), []).append((index, carry, job))
    for request, members in sent.items():
        started = datetime.now(timezone.utc)
        items = [
            {"id": str(i), "inputs": item_inputs(j, host=c.placement.backend.env.kind == "host")} for i, c, j in members
        ]
        first = members[0][1]
        send, incoming = blobs.request_params(
            members[0][2].call.task, json.loads(request), worker_store(first.store, first.work)
        )
        try:
            results = model_of(worker).run(items, send)
            failures = [FaultRecord.of(r["error"]) for r in results if "error" in r]
            if (oom := next((f for f in failures if f.fault_class is FaultClass.RESOURCE), None)) is not None:
                raise ItemFailed(oom)
            for (index, carry, job), result in zip(members, results, strict=True):
                found[index] = _settled(carry, job, result, started, incoming)
        finally:
            if incoming is not None:
                blobs.discard(worker_store(first.store, first.work), incoming)
    return found


def item_inputs(job: Job, *, host: bool) -> dict[str, object]:
    """Return the inputs of `job` as its worker's item holds them, None for each optional one that is left out."""
    given = job.values if host else as_wire(job.values)
    return {**given, **{p: None for p in job.call.task.optional if p not in given}}


def request_params(call: Call, backend_params: Mapping[str, typing.Any]) -> dict[str, typing.Any]:
    """Return the params of a request for `call`: its task params, `backend_params`, and its `slices` if it has any."""
    return {
        **call.params.model_dump(mode="json"),
        "backend_params": dict(backend_params),
        **({"slices": dict(call.slice_values)} if call.slice_values else {}),
    }


def _failed(exc: ItemFailed) -> ItemFailed:
    """Return `exc` with the pool fault `classify` gives it at the call attached, as pydra reads a failed element."""
    pool_attach(exc, classify(exc, "call"))
    return exc


def _settled(
    carry: JobCarry, job: Job, result: Mapping[str, typing.Any], started: datetime, incoming: Path | None = None
) -> object:
    """Return one job's outputs from its item's `result`, noting its run facts (`ran`), or the `ItemFailed` it is.

    The files of its video ports, written under `incoming`, are kept in the store (`blobs.keep_ports`), and its entry
    holds them as blobs (`blobs.as_entry`).
    """
    if "error" in result:
        return _failed(ItemFailed(FaultRecord.of(result["error"])))
    policy = carry.run.identity_policy
    try:
        given = [NOTE.validate_python(n) for n in result.get("notes", ())]
    except ValueError as exc:
        return _failed(ItemFailed(FaultRecord.from_exception(exc)))
    notes = [n.model_dump(mode="json") for n in given if isinstance(n, Unplaced)]
    reported = {key: [n.model_dump(mode="json") for n in given if isinstance(n, kind)] for key, kind in NOTED.items()}
    worker_notes = [n for n in given if isinstance(n, LanguageNote)]
    entry, name = packaged().catalogue.entry_of(job.call.model), carry.placement.backend.name
    reported[LANGUAGE] += language_notes(job.call, name, job.language, entry, worker_notes)
    store = worker_store(carry.store, carry.work)
    sources = recordings_in(job.values.values())
    try:
        wired = as_wire(result["outputs"])
        if incoming is not None:
            wired = blobs.keep_ports(job.call.task, store, incoming, wired)
        read, outputs, roundings = as_stored(job.call.task, wired, sources)
        identities = result_identities(job.call.task, outputs, policy)
        outputs = blobs.as_entry(store, outputs)
        held = flac_entries.as_entry(outputs)
    except (OutputTypeMismatch, ContentFault) as exc:
        return _failed(ItemFailed(FaultRecord.from_exception(exc)))
    lists = {p for p, v in read.items() if isinstance(v, list) and p in identities.elements}
    lengths: dict[str, Mapping[str, object]] = {
        LENGTHS: {p: n for p, v in read.items() if (n := recording_span_ns(v)) is not None},
        ELEMENT_LENGTHS: {
            p: [recording_span_ns(v) for v in typing.cast(list[object], read[p])]
            for p in lists
            if all(recording_span_ns(v) is not None for v in typing.cast(list[object], read[p]))
        },
        PORT_CLOCKS: {p: value_clocks(v, sources).model_dump(mode="json") for p, v in read.items()},
        ELEMENT_CLOCKS: {
            p: [value_clocks(v, sources).model_dump(mode="json") for v in typing.cast(list[object], read[p])]
            for p in lists
        },
    }
    lengths[ELEMENT_SPANS], lengths[PORT_SPANS] = recorded_spans(read, lists)
    absent = {p: v.model_dump(mode="json") for p, v in read.items() if isinstance(v, Absent)}
    ran(
        carry.key_digest,
        started,
        output_identity(outputs),
        identities.form()[PORTS],
        lengths,
        classes_in(outputs),
        absent,
        notes,
        reported={**reported, ROUNDING: [r.model_dump(mode="json") for r in roundings]},
        cut=cut_files_of(job),
        blobs=blobs.listed(outputs),
        formats=wire_formats_in(held),
        outside=CarriedJob(None, carry).outside,
    )
    outputs_of = NodeOutputs.of(job.call.task).of_call(held, identities)
    return outputs_of[0] if len(outputs_of) == 1 else outputs_of


def batched(loader: Loader, backend_params: BaseModel) -> bool:
    """Whether the jobs `loader`'s worker runs, sent with `backend_params`, go through their node's batched class.

    They do when its backend's formation is `mixed` (I-3) and the packaged catalogue holds a passing batch-invariance
    run of this configuration: the backend's label and version, the model's revision, the env's lock, the device and
    the backend params (`Catalogue.batch_evidence`).
    """
    backend, found = loader.backend, packaged()
    return request_components(backend)["batch_formation"] == MIXED and found.catalogue.batch_evidence(
        backend_label(found.registry, backend),
        backend.version,
        None if loader.model is None else loader.model.identity,
        loader.env.lock_sha,
        loader.device,
        backend_params_digest(backend_params),
    )


def classify(exc: BaseException, phase: str) -> PoolFault:
    """Senselab's fault classifier for the pool: an item's own record, the worker's verdicts, then the fault table.

    A worker whose env cannot use its device (`DeviceUnusable`, carried in a load's chain) is a resource fault of no
    memory, so the job moves up its ladder or fails `Unplaceable` and no unfit load is recorded. Every exception the
    table does not classify is an infrastructure fault (a gap), never the job's own. An item's own record keeps its
    type, message and gap; an `InputGap` is a `policy` gap, which the pool fails at once, uncharged
    (`FaultRecord.from_pool` reads it back as the infrastructure gap it is). The message ends with the class and the
    place of the exception (`with_raised`).
    """
    fault = _classified(exc, phase)
    return attrs.evolve(fault, message=with_raised(fault.message, exc))


def _classified(exc: BaseException, phase: str) -> PoolFault:
    name = type(exc).__name__
    message = str(exc)[:2000]
    if isinstance(exc, InputGap):
        return PoolFault("policy", exc.failure.type, exc.failure.message, phase, gap=True)
    if isinstance(exc, ItemFailed):
        failure = exc.failure
        reason = REFUSED_ITEM if failure.refusal else None
        return _of(failure.fault_class, failure.gap, failure.type, failure.message, phase, reason)
    if isinstance(exc, LicenseRefused):
        return PoolFault("policy", name, message, phase)
    if isinstance(exc, WorkerLoadFailed) or (isinstance(exc, WorkerFatal) and exc.from_load):
        return _at_load(exc, name, message)
    if isinstance(exc, (WorkerLost, ProtocolError, WorkerFatal)):
        return PoolFault("infrastructure", name, message, phase, reason="crash")
    return _of(*classification(exc), name, message, phase)


def _at_load(exc: WorkerLoadFailed | WorkerFatal, name: str, message: str) -> PoolFault:
    if _device_unusable(exc):
        return PoolFault("resource", name, message, "load")
    return _of(*exc.carried_class, name, message, "load")


def _device_unusable(exc: BaseException) -> bool:
    """Whether `exc` or what it was raised from is a `DeviceUnusable`, raised here or reported by a worker."""
    link: BaseException | None = exc
    while link is not None:
        if isinstance(link, DeviceUnusable) or (
            isinstance(link, WorkerFatal) and link.error.get("type") == DeviceUnusable.__name__
        ):
            return True
        link = link.__cause__
    return False


def _of(  # noqa: PLR0913 - the parts of a pool fault
    fault: FaultClass, gap: bool, name: str, message: str, phase: str, reason: str | None = None
) -> PoolFault:
    """Return the pool's fault of a senselab class; `reason` is that of a content fault of a call."""
    if fault is FaultClass.RESOURCE:
        return PoolFault("resource", name, message, phase, reason="oom", gap=gap)
    if fault is FaultClass.CONTENT and phase == "call":
        return PoolFault("content", name, message, phase, reason=reason, gap=gap)
    return PoolFault("infrastructure", name, message, phase, gap=gap)


def _gpus(resource: ResourceClass) -> tuple[int, str | None]:
    """Return a class's GPUs and GPU type: from its `gres` when it names one, its `gpu_type` otherwise; an `mps` one.

    Raises:
        ValueError: `gres` is not `gpu:[<type>:]<n>`, or names another type than `gpu_type`.
    """
    if resource.device == "mps":
        return 1, None
    if resource.device != "cuda":
        return 0, None
    if resource.gres is None:
        return 1, resource.gpu_type
    found = _GRES.match(resource.gres)
    if found is None:
        raise ValueError(f"gres {resource.gres!r} is not gpu:[<type>:]<count>")
    kind = found["type"] or resource.gpu_type
    if resource.gpu_type is not None and kind != resource.gpu_type:
        raise ValueError(f"gres {resource.gres!r} names another GPU type than gpu_type {resource.gpu_type!r}")
    return int(found["count"]), kind


def cuda_env() -> dict[str, str]:
    """Return the `ALLOC_CONFS` a cuda worker runs with: expandable segments added to the first the user set.

    A user value that sets `expandable_segments` is left to be inherited; with neither set, both carry the setting.
    """
    name, given = next(((n, v) for n in ALLOC_CONFS if (v := os.environ.get(n, "").strip())), (None, ""))
    if name is None:
        return dict.fromkeys(ALLOC_CONFS, EXPANDABLE_SEGMENTS)
    if any(item.partition(":")[0].strip() == "expandable_segments" for item in given.split(",")):
        return {}
    return {name: f"{given},{EXPANDABLE_SEGMENTS}"}


class ClassTimeTooShort(ValueError, Refused):
    """A Slurm resource class whose `time_s` leaves its workers no time in which they take work."""

    def __init__(self, resource_class: str, time_s: float, need_s: float, setting: str) -> None:
        """Name the class, its time, the time a worker needs and the setting that asks for it."""
        super().__init__(
            f"resource class {resource_class!r} gives a worker {time_s:g} s, and a worker takes work only with"
            f" {need_s:g} s left ({setting}): raise its time_s above that, or lower {setting}"
        )


def time_needed(profile: ExecutionProfile) -> tuple[float, str]:
    """Return the seconds a worker's Slurm job must have left for it to take work, and the setting that asks for them.

    It is the larger of `pool.quantum_s` and `timeouts.request_s`, as pydra's `claims_fit` judges.
    """
    return max((profile.pool.quantum_s, "pool.quantum_s"), (profile.timeouts.request_s or 0, "timeouts.request_s"))


def worker_classes(
    profile: ExecutionProfile, placements: Mapping[str, ClassPlacement] | None = None
) -> list[WorkerClass]:
    """Return the profile's resource classes as pydra worker classes: devices, typed GPUs, memory, time, partition.

    A class in `placements` takes its placed partition, time, worker cap and excluded nodes (`ClassPlacement.grant`);
    any other its profile's values and the profile's excluded nodes. A class names its partition and excluded nodes
    as substrate arguments; nothing names a QOS. Each is tagged with its device, so a job is placed on classes of its
    own device alone. A class's memory bounds its workers' resident set; a class of a local substrate that states
    none has the host's (`host_hardware`), and a Slurm one leaves it to its workers, which read their allocation's
    share; every class requires its memory (`mem_required`), so a worker that reads none exits at start. A GPU
    class's `memory_cap_bytes` is each worker's device grant, so its device memory is the cap times
    `workers_per_device`; without a cap, the worker reads its
    card's. A cuda class's workers, a service class's aside, run with `cuda_env`, and all with `network_variables`.

    Raises:
        ClassTimeTooShort: the time Slurm gives the workers of a class in `placements`, `time_s` in whole minutes, is
            not above what they need to take work (`time_needed`).
    """
    need_s, setting = time_needed(profile)
    found = []
    placed = placements or {}
    for name, given in profile.resource_classes.items():
        resource = placed[name].grant(given) if name in placed else given
        if name in placed and profile.substrate.kind == "slurm" and resource.time_s is not None:
            granted_s = 60 * max(1, math.ceil(int(resource.time_s) / 60))  # invariant: pydra asks sbatch for minutes
            if granted_s <= need_s:
                raise ClassTimeTooShort(name, granted_s, need_s, setting)
        mem = resource.mem_bytes
        allocator = cuda_env() if resource.device == "cuda" and not is_service_class(name) else {}
        if mem is None and profile.substrate.kind == "local":
            mem = host_hardware(profile.sizing.device_query_s).memory_bytes
        exclude = placed[name].exclude if name in placed else profile.substrate.exclude_nodes
        gpus, gpu_type = _gpus(resource)
        cap = resource.memory_cap_bytes
        args = {"partition": resource.partition} if resource.partition else {}
        if exclude:
            args["exclude"] = ",".join(exclude)
        found.append(
            WorkerClass(
                name=name,
                device=resource.device,
                gpus=gpus,
                gpu_type=gpu_type,
                gpu_mem=None if cap is None or not gpus else cap * resource.workers_per_device,
                workers_per_device=resource.workers_per_device,
                cpus=resource.cpus,
                mem=mem,
                mem_required=True,
                time=None if resource.time_s is None else int(resource.time_s),
                max_workers=resource.max_workers,
                substrate_args=args,
                env={**allocator, **OPT_OUTS, **network_variables(profile.network)},
                tags=frozenset({resource.device}),
                quantum_jobs=profile.pool.quantum_items,
                quantum_s=profile.pool.quantum_s,
            )
        )
    return found


def request(profile: ExecutionProfile, resource_class: str) -> ComputeResources:
    """Return what a job placed on `resource_class` asks: its device, GPUs and type, and its memory; never less."""
    resource = profile.resource_classes[resource_class]
    gpus, gpu_type = _gpus(resource)
    mem = None if resource.mem_bytes is None else f"{max(1, resource.mem_bytes // 1024)}K"
    return ComputeResources(gpus=gpus or None, gpu_type=gpu_type if gpus else None, mem=mem, tags=(resource.device,))


def budgets(profile: ExecutionProfile) -> FaultBudgets:
    """Return the profile's fault budgets as the pool's: a failed start counts against the infrastructure budget."""
    faults = profile.faults
    infrastructure = max(1, faults.infrastructure_replacements)
    return FaultBudgets(
        content_attempts=faults.content_attempts,
        resource_moves=faults.resource_replacements,
        infrastructure_replacements=infrastructure,
        crashes_charged=faults.crashes_charged,
        start_failures=infrastructure,
    )


def check_storage(profile: ExecutionProfile, *roots: Path) -> float:
    """Return the attribute delay a run's leases take on `roots`, refusing a root pydra's pool could not hold.

    Each root is probed once in this process (`locks.probe`), waiting at most the lease's `stale_after_s` to see a
    change; the delay is `locks.settings`' at the greatest measured one. The check is reached by a run and by `plan`.

    Raises:
        StorageUnsupported: pydra's `refusal` refuses a root; the message is pydra's.
        LeaseBoundError: as `locks.settings`.
    """
    found = {Path(root).absolute(): locks.probe(root, limit=profile.lease.stale_after_s) for root in roots}
    measured = max((r.mtime_delay for r in found.values() if r.mtime_delay is not None), default=0.0)
    delay = float(locks.settings(profile.lease, measured).attribute_delay)
    for key, result in found.items():
        if why := pool_probe.refusal(result, delay):
            raise StorageUnsupported(errno.ENOTSUP, f"cannot hold a pool here: {why}", str(key))
    return delay


def check_storage_roots(profile: ExecutionProfile, store: Path | None = None, run_root: Path | None = None) -> None:
    """Refuse the result store's root and the run directory root as a run's storage check would.

    They are `store` and the runs under `run_root`, each the cache's when None. A check makes a folder in the root, and
    a store is laid out in an empty one, so the store is laid out first. Runs kept in `store` are not checked again.

    A root whose nearest existing ancestor this process cannot write is not judged, so a plan over a read-only shared
    cache still reads it; a run fails where it writes.

    Raises:
        StorageUnsupported, LeaseBoundError: as `check_storage`.
        StoreIdentityMismatch, StoreLayoutMismatch: as `open_store`.
    """
    from senselab_core.runtime.execution.run import results_root  # noqa: PLC0415 - run imports this module

    results = results_root() if store is None else Path(store)
    if _writable(results):
        open_store(results, results)
    roots = {results, results if store is not None and run_root == store else runs_root(run_root)}
    check_storage(profile, *(root for root in sorted(roots) if _writable(root)))


def _writable(root: Path) -> bool:
    ancestor = root
    while not ancestor.exists():
        ancestor = ancestor.parent
    return os.access(ancestor, os.W_OK | os.X_OK)


def recorded_delay(pool: Path, delay: float) -> float:
    """Return the attribute delay to open the pool at `pool` under: the one its header records, else `delay`.

    `delay` is `check_storage`'s, the larger of the profile's floor and the measured one. A header whose contents
    pydra cannot read is left to pydra's open, which refuses it.

    Raises:
        StorageUnsupported: `delay` exceeds the recorded delay, naming both; or the header is a symlink or cannot be
            read.
    """
    header = pool / POOL_HEADER
    if header.is_symlink():
        raise StorageUnsupported(errno.ELOOP, "the pool header is a symlink; open a new pool root", str(header))
    try:
        data = header.read_bytes()
    except FileNotFoundError:
        return delay
    except OSError as err:
        raise StorageUnsupported(
            err.errno, f"the pool header cannot be read ({err.strerror}); open a new pool root", str(header)
        ) from err
    try:
        recorded = float(json.loads(data)["lease"]["attribute_delay"])
    except (ValueError, KeyError, TypeError):
        return delay
    if delay > recorded:
        raise StorageUnsupported(
            errno.ENOTSUP,
            f"this process leases at an attribute delay of {delay:g} s (the larger of the profile's floor and the "
            f"measured delay), above the {recorded:g} s the pool was opened under; open a new pool root",
            str(pool),
        )
    return recorded


def settings(profile: ExecutionProfile, measured: float) -> PoolSettings:
    """Return the profile's pool settings: its lease at `measured`, polls, wall target and unmeasured workers.

    `timeouts.request_s` is the pool's `call_timeout`, the one bound on a call: the worker client has none.
    """
    return PoolSettings(
        lease=locks.settings(profile.lease, measured),
        poll_s=profile.pool.poll_s,
        first_poll_s=profile.pool.first_poll_s,
        poll_cost_factor=profile.pool.poll_cost_factor,
        idle_polls=profile.pool.idle_polls,
        call_timeout=profile.timeouts.request_s,
        **({} if profile.pool.timeout_grace_s is None else {"timeout_grace": profile.pool.timeout_grace_s}),
        target_wall_s=profile.sizing.target_wall_s,
        unmeasured_workers=profile.calibration.unmeasured_workers,
        recheck_fraction=0.0,
        start_deadline_s=profile.pool.start_deadline_s,
        start_deadline_failures=profile.pool.start_deadline_failures,
    )


class JobEnd:
    """When the Slurm job this process runs in ends (`at`): None outside one, or when nothing tells."""

    def __init__(self, environ: Mapping[str, str], squeue: Callable[[list[str]], str] | None = None) -> None:
        """Read it as pydra's `allocation_end` does: from `environ`, else by `squeue`."""
        self.environ, self.squeue = dict(environ), squeue
        self.at: float | None = allocation_end(environ, squeue)

    def again(self) -> None:
        """Ask `squeue` for the end now, as a job can be extended; what was read stays when it does not tell."""
        told = {k: v for k, v in self.environ.items() if k != JOB_END_VARIABLE}
        now: float | None = allocation_end(told, self.squeue)
        self.at = self.at if now is None else now


@functools.lru_cache(maxsize=1)
def _job_end(given: tuple[tuple[str, str], ...]) -> JobEnd:
    return JobEnd(dict(given))


def job_end() -> JobEnd:
    """Return the end of the job this process runs in, read once in the process."""
    return _job_end(tuple((k, os.environ[k]) for k in (JOB_END_VARIABLE, "SLURM_JOB_ID") if k in os.environ))


class HostWorkers(LocalSubstrate):  # type: ignore[misc]  # pydra is untyped here
    """Worker processes on this host, none started once this process's Slurm job has too little time left for one."""

    def __init__(self, profile: ExecutionProfile, *, job: JobEnd, clock: Callable[[], float] = time.time) -> None:
        """Start workers under `profile`, in a job that ends as `job` says, on `clock`."""
        super().__init__()
        self.profile, self.job, self.clock = profile, job, clock

    def too_short(self, *, again: bool = False, died: Sequence[str] = (), unread: int = 0) -> AllocationTooShort | None:
        """Return the refusal of a worker started now, naming the `died` and `unread`; None when it could take work.

        With `again` the job's end is read again before a refusal.
        """
        for look in range(1 + again):
            if look:
                self.job.again()
            now, ends_at = self.clock(), self.job.at
            if claims_fit(ends_at, now, self.profile.pool.quantum_s, self.profile.timeouts.request_s):
                return None
        assert ends_at is not None
        return AllocationTooShort(ends_at - now, *time_needed(self.profile), died, unread)

    def start(self, cls: WorkerClass, n: int) -> list[WorkerHandle]:
        """Start up to `n` workers of `cls`, each told the job's end; none when they could take no work."""
        if self.too_short() is not None:
            return []
        end = {} if self.job.at is None else {JOB_END_VARIABLE: str(self.job.at)}
        return list(super().start(attrs.evolve(cls, env={**cls.env, **end}), n))

    def gone(self) -> dict[str, str]:
        """Return why each worker that ended did, by its token."""
        return {h.token: h.cause for h in self.handles if h.cause is not None}


def substrate_of(profile: ExecutionProfile) -> Substrate:
    """Return the substrate that starts the profile's workers: processes on this host, or one Slurm job each."""
    if profile.substrate.kind == "local":
        return HostWorkers(profile, job=job_end())
    commands = profile.substrate.commands
    timeouts = {} if commands is None else {"submit_timeout": commands.timeout_s, "squeue_timeout": commands.timeout_s}
    return SlurmSubstrate(per_user_cpu_cap=profile.substrate.qos_cpu_cap, **timeouts)


def calibration_root(profile: ExecutionProfile) -> Path | None:
    """Return where every session of the profile keeps the pool's calibration: under its first writable measures root.

    The roots are the profile's `calibration.measures_roots` (`resolve_roots`), so a later session, over any pool
    root, reads the samples and unfit records an earlier one wrote. Under `calibration.trust: own` the directory is
    the reader's own (named by its uid), so another user's records never steer its placement; under `group` it is
    shared. None (logged) when no root is writable.
    """
    own = profile.calibration.trust == "own"
    for root in resolve_roots(profile.calibration.measures_roots, cache_root()):
        found = root / CALIBRATION_DIR / str(os.geteuid()) if own else root / CALIBRATION_DIR
        try:
            found.parent.mkdir(parents=True, exist_ok=True)
            found.mkdir(mode=0o700 if own else 0o777, exist_ok=True)
        except OSError as err:
            logger.info("measures root %s takes no pool calibration: %s", root, err)
            continue
        if os.access(found, os.W_OK):
            return found
    logger.warning("no measures root is writable; the pool's calibration is kept under its session root")
    return None


def claim_leases(pool: Path, classes: Iterable[str]) -> list[Path]:
    """Return the claim leases of the tickets on the queues of `classes` in the pool at `pool`.

    The paths are pydra's documented pool layout (worker-protocol reference): `queues/<label>/name` holds the queue's
    name, `<class>` or `<class>#<residency digest>`, and `queues/<label>/claims/<ticket digest>.lease/` each claim.
    """
    wanted = set(classes)
    found: list[Path] = []
    for queue in sorted((pool / "queues").glob("*/name")):
        try:
            name = queue.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if name.split("#", 1)[0] in wanted:
            found += sorted((queue.parent / "claims").glob("*.lease"))
    return found


class PoolSession:
    """A warm pool whoever makes it closes: its `WarmPool`, its store and the submitter its jobs are made under.

    `root` holds the pool (`<root>/pool`) and the jobs' work directories (`<root>/private/work`), on storage every
    node sees; `store` is the result store's root; the run directories of its runs are under `run_root`
    (`run_dir_of(plan_hash, run_root)`). The pool's calibration is shared by every session of the profile
    (`calibration_root`). The pool's workers and their models stay resident until `close`, whatever runs use it, one
    after another or at once.
    """

    def __init__(  # noqa: PLR0913 - the profile and two roots, then keyword-only pool parts
        self,
        profile: ExecutionProfile,
        root: Path,
        store: Path,
        *,
        substrate: Substrate | None = None,
        placements: Mapping[str, ClassPlacement] | None = None,
        here: bool | None = None,
        run_root: Path | None = None,
    ) -> None:
        """Open the pool at `root` over the store at `store`, its workers started by `substrate` (the profile's).

        Its runs' directories are under `run_root`, by default `root`.

        Its worker classes are the profile's, each class in `placements` placed with those values (`worker_classes`).
        `here` says the workers run on this host; when None, whether the substrate is a `LocalSubstrate`.

        `root`, `store` and the runs under `run_root` are probed (`check_storage`) once the store is laid out; the
        store's leases and the pool's take the delay measured, or the one an existing pool at `root` records when the
        measurement is within it (`recorded_delay`).

        Raises:
            NodeLocalStorage: the substrate refuses `root` (pydra's `SlurmSubstrate.check_root`): it is on storage
                only this node sees. Nothing is written.
            StorageUnsupported, LeaseBoundError: as `check_storage` and `recorded_delay`.
        """
        chosen = substrate if substrate is not None else substrate_of(profile)
        chosen.check_root(Path(root))
        self.here = isinstance(chosen, LocalSubstrate) if here is None else here
        self.profile = profile
        self.classes = worker_classes(profile, placements)
        self.root = Path(root).absolute()
        self.run_root = Path(run_root).absolute() if run_root is not None else self.root
        self.work = work = self.root / "private" / "work"
        open_store(Path(store), work)  # laid out before its root is probed or holds the pool, else it is refused
        work.mkdir(parents=True, exist_ok=True, mode=0o700)
        (self.root / "private").chmod(0o700)
        probed = check_storage(profile, self.root, Path(store), runs_root(self.run_root))
        delay = recorded_delay(self.root / "pool", probed)
        self.store = open_store(Path(store), work, locks.settings(profile.lease, delay), self.run_root)
        calibration = DirectoryCalibration(calibration_root(profile) or self.root / "pool" / "calibration")
        self.calibration = calibration
        self.providers = (SenselabWorker(), SenselabHost())
        self.pool = WarmPool(
            self.root / "pool",
            self.classes,
            chosen,
            store=self.store,
            fit=MeasuredFit(calibration, headroom=profile.sizing.memory_headroom),
            calibration=calibration,
            providers=self.providers,
            faults=budgets(profile),
            classify=classify,
            settings=settings(profile, delay),
            probe=False,
            by_reference=True,
        )
        self.submitter = Submitter(worker=self.pool, providers=list(self.providers), telemetry=False)
        self.kept = False
        """Whether its directory stays when a default session is closed (`release_default`)."""
        self._beats: dict[Path, float] = {}

    @property
    def epoch(self) -> int:
        """The pool's coordinator epoch."""
        assert self.pool.epoch is not None
        return int(self.pool.epoch)

    def too_short(
        self, *, again: bool = False, before: Iterable[str] = (), unread: int = 0
    ) -> AllocationTooShort | None:
        """Return why no worker is started for want of time (`HostWorkers.too_short`), None when there is time.

        With `again` the job's end is read again first, and the workers that died in a call are named, but those
        `before` (`gone`), and the `unread` outcomes.
        """
        substrate = self.pool.substrate
        if not isinstance(substrate, HostWorkers):
            return None
        ended = {t: why for t, why in substrate.gone().items() if t not in set(before)} if again else {}
        died = [why for token, why in ended.items() if self.pool.pool.in_flight(token) is not None]
        return substrate.too_short(again=again, died=died, unread=unread)

    def gone(self) -> frozenset[str]:
        """Return the tokens of the workers on this host that ended."""
        substrate = self.pool.substrate
        return frozenset(substrate.gone()) if isinstance(substrate, HostWorkers) else frozenset()

    def stalled(self, quiet_s: float, no_progress_s: float, waiting: Mapping[str, str], before: Iterable[str]) -> bool:
        """Whether a run quiet for `quiet_s` reached its bound, with the pool at work for its jobs or able to be.

        `waiting` names the resource class of each of its open jobs by the job's key. The bound is `no_progress_s`, or
        one poll when no worker can be started for want of time in the Slurm job. An outcome that a worker left is then
        waited for until the run was quiet for `lease.stale_after_s`. `before` are the workers that ended before the
        run (`gone`).

        Raises:
            NoProgress: the pool is not at work.
            AllocationTooShort: nor can it start a worker, for want of time in the Slurm job.
        """
        short = self.too_short()
        if quiet_s < (no_progress_s if short is None else self.profile.pool.poll_s):
            return False
        classes = tuple(sorted(set(waiting.values())))
        if self.working(classes):
            return True
        if short is None:
            raise NoProgress(no_progress_s, classes)
        unread = self._unread(waiting, before)
        if unread and quiet_s < self.profile.lease.stale_after_s:
            return False
        if (short := self.too_short(again=True, before=before, unread=unread)) is not None:
            raise short
        return True

    def _unread(self, waiting: Mapping[str, str], before: Iterable[str]) -> int:
        """Return how many jobs still `waiting` have an outcome from a worker that ended, not one of `before`."""
        pool, found = self.pool.pool, 0
        for token in self.gone().difference(before):
            for _, call, _ in reversed(pool.calls(token)):
                jobs = [(j["checksum"], j["fingerprint"]) for j in call["jobs"] if j["checksum"] in waiting]
                if not jobs:
                    break
                for job in jobs:
                    newest = pool.newest(*job)
                    if newest and pool.read_outcome(call["queue"], newest[1]["ticket"], job, newest[1]["attempt"]):
                        found += 1
        return found

    def working(self, classes: Iterable[str]) -> bool:
        """Whether the pool is at work for `classes` since this was last asked.

        It is when the substrate lists a worker of one of `classes` (ready or starting: a submitted Slurm job still
        queued is starting), or when a claim lease on one of their queues (`claim_leases`) has beaten: its
        `newest_mark` differs from the one seen at the last call, or it is seen for the first time. A claim seen at
        the last call and gone now ended its ticket, whose outcome is on its way, so it counts too.
        A listing that raises (an `squeue` that times out) counts as working, logged.
        """
        wanted = set(classes)
        try:
            listed = self.pool.substrate.live()
        except Exception as err:  # noqa: BLE001 - an unknown state is not a stall; the next look is a bound later
            logger.warning("listing the substrate's workers failed; the pool counts as working: %s", err)
            return True
        if any(h.worker_class in wanted for h in listed):
            return True
        beats = {lease: newest_mark(lease) for lease in claim_leases(self.pool.root, wanted)}
        current = {lease: newest for lease, newest in beats.items() if newest is not None}
        moved = set(self._beats) != set(current) or any(self._beats[k] != v for k, v in current.items())
        self._beats = current
        return moved

    def job(self, job: PydraJob, carry: JobCarry, loader: Loader, name: str) -> PydraJob:
        """Return the graph runner's `job` as this pool's, `carry` carried and its model worker the one `loader` loads.

        `carried` is unkeyed (`Job.on`). `worker` is keyed by its `WorkerSpec`'s backend, version and model, which the
        loader's spec holds too; the spec is the provider's resident key, so it is set after `Job.on`, and the job keeps
        the record and checksum it carries. Its task is of the node's batched class when its backend is `batched`, else
        of its unbatched class (`nodes.node_class`), chosen here. It asks for its plan class's resources.
        """
        resources = request(self.profile, carry.placement.resource_class)
        found = job.on(self.submitter, task=attrs.evolve(job.task, carried=carry), name=name, resources=resources)
        given = {k: v for k, v in pydra_fields(found.task).items() if k != "function"}
        cls = (
            type(found.task) if batched(loader, carry.placement.backend_params) else type(found.task).senselab_unbatched
        )
        found.task = cls(**{**given, "worker": loader.spec})
        return found

    def close(self) -> None:
        """Close the pool, stopping the workers it started."""
        with contextlib.suppress(Exception):
            self.submitter.close()
        self.pool.close()

    def __enter__(self) -> "PoolSession":
        """Return the session, closed when the block ends."""
        return self

    def __exit__(self, *_: object) -> None:
        """Close the session."""
        self.close()


_DEFAULTS: dict[tuple[str, str, str, str], PoolSession] = {}
_RETIRED: list[PoolSession] = []
"""Default sessions a key change replaced while runs were live on them; each is closed when its last run ends."""
_LIVE: dict[int, int] = {}
"""The live runs on each default session, by `id` of the session."""
_DEFAULTS_LOCK = threading.Lock()
_OPENER: list[int] = []
"""The pid of the process that opened the default sessions; another process never closes them."""


def _forget_defaults() -> None:
    """In a forked child: drop the parent's default sessions without closing them, so the child opens its own."""
    global _DEFAULTS_LOCK  # noqa: PLW0603 - a forked child's lock may be held by a parent thread that is gone
    _DEFAULTS_LOCK = threading.Lock()
    _DEFAULTS.clear()
    _RETIRED.clear()
    _LIVE.clear()
    _OPENER.clear()


os.register_at_fork(after_in_child=_forget_defaults)


def default_session(
    profile: ExecutionProfile,
    store: Path,
    placements: Mapping[str, ClassPlacement] | None = None,
    run_root: Path | None = None,
) -> PoolSession:
    """Return this process's default session for `profile` over `store`, its classes placed by `placements`.

    It counts one more live run on it; the run hands it back with `release_default`. Its root is a directory of its own
    in `2x/pools` under `run_root`, by default the cache root, and its runs' directories are under `run_root`; it is
    closed at exit by the process that opened it, and a forked child opens its own. Every run started without a session,
    and every call, uses it, so a model stays resident from one to the next for the profile's idle window. A process
    holds one current session: a run of another profile, store, run root or worker classes retires it (no new run goes
    to it), as does a run that ends held (`QueueHeld`), so that the next run is a fresh attempt, and as does the
    deletion of its directory. A retired session is closed, and its directory deleted, once its last live run ends.
    Callers that ask at once for a key with no session wait for the one that opens it.
    """
    runs = Path(run_root).absolute() if run_root is not None else cache_root()
    key = (
        profile.canonical_digest(),
        str(Path(store).absolute()),
        str(runs),
        repr(worker_classes(profile, placements)),
    )
    idle: list[PoolSession] = []
    try:
        with _DEFAULTS_LOCK:
            found = _DEFAULTS.get(key)
            if found is None or not found.root.is_dir():
                for held in _DEFAULTS.values():
                    (_RETIRED if _LIVE.get(id(held), 0) else idle).append(held)
                _DEFAULTS.clear()
                root = runs / POOLS_DIR / f"{os.getpid()}-{secrets.token_hex(4)}"
                found = PoolSession(profile, root, Path(store), placements=placements, run_root=runs)
                if not _OPENER:
                    atexit.unregister(close_default_sessions)
                    atexit.register(close_default_sessions)
                _OPENER[:] = [os.getpid()]
                _DEFAULTS[key] = found
            _LIVE[id(found)] = _LIVE.get(id(found), 0) + 1
    finally:
        for held in idle:
            _remove(held)
    return found


def release_default(found: PoolSession, *, held: bool = False, keep: bool = False) -> None:
    """Hand back one live run of the default session `found`; a retired session is closed when its last run ends.

    With `held`, its pool held jobs of the run: the session is retired, so that the next run gets new worker processes.
    With `keep`, the directory of the session is not deleted when it is closed.
    """
    with _DEFAULTS_LOCK:
        found.kept |= keep
        if held and found in _DEFAULTS.values():
            _DEFAULTS.clear()
            _RETIRED.append(found)
        left = _LIVE.get(id(found), 0) - 1
        if left > 0:
            _LIVE[id(found)] = left
            return
        _LIVE.pop(id(found), None)
        retired = any(held is found for held in _RETIRED)
        if retired:
            _RETIRED[:] = [held for held in _RETIRED if held is not found]
    if retired:
        _remove(found)


def _close(found: PoolSession) -> bool:
    """Close a default session, and return whether that worked."""
    try:
        found.close()
    except Exception as err:  # noqa: BLE001 - a failed close must not keep the next session from opening
        logger.warning("closing the default pool session at %s failed: %s", found.root, err)
        return False
    return True


def _remove(found: PoolSession) -> None:
    """Close a default session whose every run has ended and delete its directory, unless it is `kept`.

    The results are in the store.
    """
    if _close(found) and not found.kept:
        shutil.rmtree(found.root, ignore_errors=True)
        if found.root.exists():
            logger.warning("the directory of the closed pool session at %s could not be deleted", found.root)


def close_default_session_in(folder: Path) -> None:
    """Close the current default session if its directory is in `folder` and no run is live on it, and delete it."""
    with _DEFAULTS_LOCK:
        found = [s for s in _DEFAULTS.values() if s.root.is_relative_to(folder) and not _LIVE.get(id(s), 0)]
        if found:
            _DEFAULTS.clear()
    for held in found:
        _remove(held)


def close_default_sessions() -> None:
    """Close the default sessions this process opened, current and retired, stopping their workers; elsewhere none."""
    with _DEFAULTS_LOCK:
        if _OPENER != [os.getpid()]:
            return
        opened = [*_DEFAULTS.values(), *_RETIRED]
        _DEFAULTS.clear()
        _RETIRED.clear()
        _LIVE.clear()
        _OPENER.clear()
    for found in opened:
        _close(found)


@contextlib.contextmanager
def session(profile: ExecutionProfile, root: Path, store: Path) -> Iterator[PoolSession]:
    """Open a `PoolSession` for the block and close it after."""
    opened = PoolSession(profile, root, store)
    try:
        yield opened
    finally:
        opened.close()


_HELD = re.compile(
    r"(?P<label>\w+) held on queue '(?P<queue>[^']+)' after (?P<count>\d+) infrastructure faults"
    r" in coordinator epoch (?P<epoch>\d+)"
)
"""Where the pool's reason for holding a residency names it, its queue, how many faults it had and their epoch."""


def pool_holds(root: Path, classes: Iterable[str]) -> tuple[PoolHold, ...]:
    """Return the holds of the queues of resource `classes` in the newest epoch of the pool at `root`.

    One listing per queue (`PoolRoot.holds`); no ticket, segment or worker record is read.
    """
    from senselab_core.vendor.pydra.workers.pool.storage import PoolRoot  # noqa: PLC0415 - read only here

    wanted = set(classes)
    settings = LeaseSettings.from_json(json.loads((Path(root) / "pool.json").read_bytes())["lease"])
    with PoolRoot.open(root, settings, create=False, probe=False) as pool:
        queues = sorted(q for q in pool.queues() if queue_class(q) in wanted)
        return tuple(
            PoolHold(queue=queue, residency=label, epoch=epoch)
            for queue in queues
            for label, epoch in sorted(pool.holds(queue).items())
        )


def fault_jobs(root: Path, reason: str) -> frozenset[str]:
    """Return the checksums of the jobs of the ticket whose fault gave `reason` to a hold of the pool at `root`.

    It is empty when `reason` counts no faults or the records cannot be read.
    """
    from senselab_core.vendor.pydra.workers.pool.storage import PoolRoot, queue_label  # noqa: PLC0415 - read only here

    held = _HELD.search(reason)
    if held is None:
        return frozenset()
    label, queue, count, epoch = held["label"], held["queue"], int(held["count"]), held["epoch"]
    try:
        settings = LeaseSettings.from_json(json.loads((Path(root) / "pool.json").read_bytes())["lease"])
        with PoolRoot.open(root, settings, create=False, probe=False) as pool:
            faults = pool.path / "queues" / queue_label(queue) / "faults" / f"{epoch}-{label}"
            ticket = pool.ticket(queue, json.loads((faults / str(count - 1)).read_bytes())["ticket"])
    except (OSError, ValueError, KeyError, TypeError) as err:
        logger.warning("the fault that held jobs of the pool at %s cannot be read: %s", root, err)
        return frozenset()
    return frozenset() if ticket is None else frozenset(job.checksum for job in ticket.jobs)


def coordinator_live(root: Path) -> bool:
    """Whether the newest coordinator of the pool at `root` is live: not ended, its lease held and not stale."""
    from senselab_core.vendor.pydra.engine.lease import LeaseTimeout  # noqa: PLC0415 - read only here
    from senselab_core.vendor.pydra.workers.pool.storage import PoolRoot  # noqa: PLC0415 - read only here

    header = Path(root) / "pool.json"
    if not header.is_file():
        return False
    settings = LeaseSettings.from_json(json.loads(header.read_bytes())["lease"])
    with PoolRoot.open(root, settings, create=False, probe=False) as pool:
        epochs = pool.epochs()
        if not epochs or (Path(root) / "coordinator" / str(epochs[-1]) / "ended").exists():
            return False
        lease = pool.coordinator_lease(epochs[-1], beat="external")
        try:
            wait = lease.try_take()
        except LeaseTimeout:
            return True
        if wait is None:
            lease.__exit__(None, None, None)
            return False
        return True
