"""The sections of an execution profile that size and pace a run.

Classes, substrate, pool, calibration, leases, faults and timeouts. Each is a `Frozen` value the profile holds;
`ExecutionProfile` checks that each resource class's name matches its device.
"""

import os
from collections.abc import Iterable
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, model_validator

from senselab_core.kernel._base import Frozen, NonEmptyStr
from senselab_core.kernel.refused import Refused

PositiveInt = Annotated[int, Field(ge=1)]
PositiveSeconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]
PositiveFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]


CACHE_ROOT_VARIABLE = "cache_root"
"""The variable of a profile's `measures_roots` that stands for the cache root; profile loading leaves it unexpanded."""
CACHE_ROOT_TOKEN = f"${{{CACHE_ROOT_VARIABLE}}}"
"""Stands for the cache root at the start of a `measures_roots` entry, as a whole path segment."""
_PLACEHOLDER_CACHE = Path("/")  # invariant: `cache_root()` is absolute and unpadded, so any such path checks the same


def resolve_root(root: str, cache: Path | None = None) -> Path:
    """Return the directory `root` names: `cache` for a leading cache-root token segment, then `~` expanded.

    Every consumer of a root and the profile check use this value. With `cache` None the token is not accepted.

    Raises:
        ValueError: the result is not absolute: a bare `$VAR`, surrounding whitespace, a relative path, an
            unresolvable `~user` or a token that is not a whole segment.
    """
    text = root
    if cache is not None and (root == CACHE_ROOT_TOKEN or root.startswith(f"{CACHE_ROOT_TOKEN}/")):
        text = str(cache) + root[len(CACHE_ROOT_TOKEN) :]
    path = Path(os.path.expanduser(text))
    if text != text.strip() or not path.is_absolute():
        raise ValueError(f"{root!r} is not an absolute path")
    return path


def check_roots(key: str, roots: Iterable[str], *, cache_token: bool = False) -> None:
    """Raise `ValueError` naming `key` for a root that `resolve_root` refuses."""
    for root in roots:
        try:
            resolve_root(root, _PLACEHOLDER_CACHE if cache_token else None)
        except ValueError as err:
            raise ValueError(f"{key} holds {root!r}, which is not an absolute path") from err


SERVICE_CLASS = "svc"
"""The kind of a resource class whose workers hold services: `svc:<id>`."""


def is_service_class(name: str) -> bool:
    """Whether the resource class or queue `name` is a service class, `svc:<id>[#<model identity>]`."""
    return name.partition(":")[0] == SERVICE_CLASS


class ResourceClass(Frozen):
    """A class of worker grants: the device and, for a GPU, its type; what each worker is granted; the caps.

    Attributes:
        device: `cpu`, `cuda` or `mps`.
        gpu_type: The GPU type a `cuda` class is granted, such as `h100`; None for any GPU and for other devices.
        cpus: CPUs per worker; None for the host's.
        mem_bytes: Memory per worker; None for the host's.
        time_s: Wall-time limit per worker; None for none.
        partition: The scheduler partition, its variables expanded at load; None off a scheduler.
        gres: The scheduler's generic-resource request, such as `gpu:h100:1`; None for none.
        max_workers: Workers of the class alive at once.
        workers_per_device: Workers that share one device of the class; 1 where each holds its own.
        memory_cap_bytes: The static memory the models resident at once on one worker may hold; None for no cap.
    """

    device: Literal["cpu", "cuda", "mps"]
    gpu_type: NonEmptyStr | None = None
    cpus: PositiveInt | None = None
    mem_bytes: PositiveInt | None = None
    time_s: PositiveSeconds | None = None
    partition: NonEmptyStr | None = None
    gres: NonEmptyStr | None = None
    max_workers: PositiveInt
    workers_per_device: PositiveInt = 1
    memory_cap_bytes: PositiveInt | None = None

    @model_validator(mode="after")
    def _check_gpu(self) -> "ResourceClass":
        if self.gpu_type is not None and self.device != "cuda":
            raise ValueError(f"a {self.device} class has no gpu_type")
        return self

    def matches(self, name: str) -> bool:
        """Whether `name` fits this device: `cpu[:v]`, `mps[:v]`, `gpu` or `gpu:<gpu_type>[:v]`, or `svc:<id>`."""
        kind, _, rest = name.partition(":")
        if kind == SERVICE_CLASS:
            return True
        if kind == "gpu":
            if self.device != "cuda":
                return False
            return rest == "" if self.gpu_type is None else rest.split(":")[0] == self.gpu_type
        return {"cpu": "cpu", "mps": "mps"}.get(kind) == self.device


class SlurmCommands(Frozen):
    """How each Slurm command is run: its timeout, its tries, and the first wait between tries, which doubles."""

    timeout_s: PositiveSeconds
    attempts: PositiveInt
    retry_first_s: PositiveSeconds


class SubstrateSpec(Frozen):
    """What starts pool workers: `local` processes, or `slurm` jobs within a QOS CPU cap, never on excluded nodes.

    Attributes:
        placement_hook: The `module:callable` of the site's placement hook; None for none.
        placement_hook_s: Seconds the hook may take per call, past which it has failed.
        commands: How each Slurm command is run; required for `slurm`.
    """

    kind: Literal["local", "slurm"]
    qos_cpu_cap: PositiveInt | None = None
    exclude_nodes: tuple[NonEmptyStr, ...] = ()
    placement_hook: Annotated[str, StringConstraints(pattern=r"^[\w.]+:[\w.]+$")] | None = None
    placement_hook_s: PositiveSeconds
    commands: SlurmCommands | None = None

    @model_validator(mode="after")
    def _check_kind(self) -> "SubstrateSpec":
        if self.kind == "local" and (self.qos_cpu_cap is not None or self.exclude_nodes):
            raise ValueError("a local substrate has no QOS cap and no excluded nodes")
        if self.kind == "slurm" and self.commands is None:
            raise ValueError("a slurm substrate needs its commands settings")
        return self


class PoolSettings(Frozen):
    """How pool workers claim and yield, and how a coordinator polls: the quantum ceilings and the polls.

    `quantum_items` and `quantum_s` bound the quantum `size` derives; a worker stays on a class for at most that many
    jobs or seconds. `poll_s` is the longest wait between two polls, a worker's for a claim and the coordinator's for
    outcomes. After progress the waits start at `first_poll_s` and double up to `poll_s`; a wait is at least
    `poll_cost_factor` times the seconds the last poll spent listing, up to `poll_s`. `admit_threads` bounds the
    threads that ask the result store which jobs it would serve, for a plan's counts, and those that read the header of
    each input file for one that was cut. A worker exits once its queues
    stayed empty for `idle_polls` polls of `poll_s`; a following coordinator checks its cancel event every
    `cancel_check_s`; `Run.wait` reads the event log of a run another process drives every `event_poll_s`. A run with
    jobs in the pool fails with `NoProgress` once no outcome has come back, no job was sent and no worker of theirs was
    ready, starting or beating its claim for `no_progress_s`. A worker class whose starts have failed in a row
    `start_deadline_failures` times, with `start_deadline_s` passed since the first and no worker of it live, is
    broken by the pool and its jobs are held with the latest start error. A call past `timeouts.request_s` has
    `timeout_grace_s` more to end before the pool expires it, and its worker as long again before it is killed; None is
    the pool's own.
    """

    quantum_items: PositiveInt
    quantum_s: PositiveSeconds
    poll_s: PositiveSeconds
    first_poll_s: PositiveSeconds
    poll_cost_factor: Annotated[float, Field(gt=0)]
    admit_threads: PositiveInt
    idle_polls: PositiveInt
    cancel_check_s: PositiveSeconds
    event_poll_s: PositiveSeconds
    no_progress_s: PositiveSeconds
    start_deadline_s: PositiveSeconds
    start_deadline_failures: PositiveInt
    timeout_grace_s: PositiveSeconds | None = None

    @model_validator(mode="after")
    def _check_first_poll(self) -> "PoolSettings":
        if self.first_poll_s > self.poll_s:
            raise ValueError(f"first_poll_s {self.first_poll_s:g} exceeds poll_s {self.poll_s:g}; lower it with poll_s")
        return self


class SizingSettings(Frozen):
    """The fractions and targets `size` derives a unit's batch, quantum and worker count from.

    Attributes:
        load_share: The largest share of a quantum's time its model load may take.
        memory_headroom: The share of a worker's memory a batch may fill.
        target_wall_s: The wall time the workers of one queue aim to finish its waiting work in.
        calibration_items: The one-job items a unit without a measure runs first; the first carries the model load
            and the rest give the median per item.
        calibration_workers: The workers a queue whose units are all unmeasured is given for their rounds.
        device_query_s: Seconds a pool worker's per-claim read of its processes' device memory may take.
    """

    load_share: Annotated[float, Field(gt=0, lt=1)]
    memory_headroom: Annotated[float, Field(gt=0, le=1)]
    target_wall_s: PositiveSeconds
    calibration_items: Annotated[int, Field(ge=2)]
    calibration_workers: PositiveInt
    device_query_s: PositiveSeconds


Trust = Literal["group", "own"]
"""Whose measures a reader trusts: every file of every root (`group`), or only its own (`own`)."""


class CalibrationSettings(Frozen):
    """How a unit without a measure is probed, where measures are kept, and how a measure is judged stale.

    Attributes:
        measures_roots: Roots read in order and pooled; writes go to the first writable one.
        trust: `group` reads every root's files, `own` only the reader's own.
        warmup_requests: Requests a model state answers before one counts as warm (the floor is 1: the first
            request after a load is cold).
        length_strata: Strata of equal count a probe cuts its candidate jobs into.
        min_requests: Warm requests a stratum needs for a quantity to be measured.
        single_item_jobs: Jobs of the one item per probe that separates the per-item cost from the per-job cost.
        batched_sizes: Batch sizes the batched phase measures.
        confidence: The one-sided z of the batch choice and of the item cut.
        drift_confidence: The two-sided z of the drift test.
        observations_kept: Superseded probes' observation files kept for audit.
        unmeasured_workers: Workers a unit without a measure runs on.
    """

    measures_roots: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    trust: Trust
    warmup_requests: Annotated[int, Field(ge=0)]
    length_strata: PositiveInt
    min_requests: PositiveInt
    single_item_jobs: Annotated[int, Field(ge=2)]
    batched_sizes: Annotated[int, Field(ge=1, le=2)]
    confidence: PositiveFloat
    drift_confidence: PositiveFloat
    observations_kept: PositiveInt
    unmeasured_workers: PositiveInt

    @model_validator(mode="after")
    def _check_roots(self) -> "CalibrationSettings":
        check_roots("measures_roots", self.measures_roots, cache_token=True)
        if repeated := sorted({r for r in self.measures_roots if self.measures_roots.count(r) > 1}):
            raise ValueError(f"measures_roots holds {repeated[0]!r} twice")
        return self

    @property
    def drift_window(self) -> int:
        """Production requests of a regime judged for drift together: `length_strata × min_requests`."""
        return self.length_strata * self.min_requests


class LeaseBoundError(ValueError, Refused):
    """pydra's lease settings refuse a lease section at its storage's attribute delay; the message names its keys."""


class JobLease(Frozen):
    """How every lease is kept and taken: pydra's `LeaseSettings` (`locks.settings`), its mode and its retakes.

    Attributes:
        stale_after_s: Seconds on the storage clock after which another process breaks the lease. A pool job's claim is
            broken sooner when the coordinator started its worker on this host and knows that it has ended; that of a
            Slurm worker, or of one killed by closing the pool, is not.
        renew_fraction: The share of `stale_after_s` between two beats, and between two looks of a pool worker at the
            age of a claim another holds; whether its worker is known to have ended is read at every poll.
        attribute_delay_s: The floor of the seconds a client of the storage may show a directory's stale mtime; a run's
            leases take the larger of it and the delay measured on its storage (`locks.measured_delay`). A claim is kept
            this long after its worker is known to have ended.
        missed_beats: Beats a live holder may miss without its lease being broken, at least 1; pydra's lease bound
            (`LeaseSettings`) allows `1 + missed_beats` renewal intervals between two beats.
        wait_s: Seconds a wait for a lease lasts with no renewal seen and no takeover possible (pydra's `timeout`);
            at least `stale_after_s + attribute_delay_s`, the time a taker needs to take over a dead holder's lease,
            and raised to `stale_after_s` plus a larger measured delay; a waiter on an env build gives up after
            `stale_after_s + wait_s` and the longest waits of uv in that build, whatever its holder does.
        poll_s: Seconds before the second attempt to take a held lease; later attempts back off to pydra's `POLL_MAX`.
        record_attempts: Times a holder displaced before its write takes the lease again and merges, for a run's
            `inputs.json` and a run manifest.
        dir_mode: The octal mode of a lease directory and its token directory, such as `2770`.
    """

    stale_after_s: PositiveSeconds
    renew_fraction: Annotated[float, Field(gt=0, lt=1)]
    attribute_delay_s: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    missed_beats: PositiveInt
    wait_s: PositiveSeconds
    poll_s: PositiveSeconds
    record_attempts: PositiveInt
    dir_mode: Annotated[str, StringConstraints(pattern=r"^[0-7]{3,4}$")]

    @model_validator(mode="after")
    def _check_wait(self) -> "JobLease":
        if self.wait_s < self.stale_after_s + self.attribute_delay_s:
            raise ValueError(
                f"lease.wait_s {self.wait_s} is below lease.stale_after_s {self.stale_after_s} + "
                f"lease.attribute_delay_s {self.attribute_delay_s}: a taker would give up before it could break a "
                "dead holder's lease"
            )
        return self

    @property
    def mode(self) -> int:
        """`dir_mode` as the integer mode bits."""
        return int(self.dir_mode, 8)


class FaultBudgets(Frozen):
    """How many times an item is retried per fault class before it fails, or its env is reported broken.

    `crashes_charged` is the number of fresh workers in a row a job alone must be lost on to be charged to the item.
    """

    content_attempts: PositiveInt
    infrastructure_replacements: Annotated[int, Field(ge=0)]
    resource_replacements: Annotated[int, Field(ge=0)]
    crashes_charged: PositiveInt


class Timeouts(Frozen):
    """Seconds a worker may take to load its model and to answer one request (None for no bound), and to fetch.

    Attributes:
        load_s: A worker's model-load bound; None for none.
        request_s: A worker's per-request bound; None for none.
        fetch_s: Seconds one network request to fetch a file or read an index may take before it fails.
    """

    load_s: PositiveSeconds | None = None
    request_s: PositiveSeconds | None = None
    fetch_s: PositiveSeconds


class SupervisorSettings(Frozen):
    """How a supervisor reads a launched process's start time.

    Attributes:
        start_time_probe_s: Seconds `ps -o lstart=` may take off Linux; past it the start time is unknown.
        reap_poll_s: Seconds between polls while a stopped keeper is reaped.
        exit_bound_s: Seconds leaving a supervisor waits for its killed leaders and its keeper to be reaped.
    """

    start_time_probe_s: PositiveSeconds
    reap_poll_s: PositiveSeconds
    exit_bound_s: PositiveSeconds


class ServiceSettings(Frozen):
    """How long a service stays up after its last consumer lease lapsed."""

    idle_exit_s: PositiveSeconds


class StoreSettings(Frozen):
    """How a result store commits.

    Attributes:
        commit_attempts: Times `put` stages and renames before giving up on a target that keeps turning out corrupt.
    """

    commit_attempts: PositiveInt


class VllmSettings(Frozen):
    """How a `vllm serve` process is started, polled, asked and stopped.

    Attributes:
        startup_s: Seconds the engine has to become healthy once the start lease is held.
        poll_s: Seconds between reads of the server's health while it starts.
        request_s: Seconds one request to the server may take.
        stop_s: Seconds the server is given to exit after SIGTERM before it is killed.
        health_s: Seconds one read of the server's `/health` may take.
    """

    startup_s: PositiveSeconds
    poll_s: PositiveSeconds
    request_s: PositiveSeconds
    stop_s: PositiveSeconds
    health_s: PositiveSeconds


class WorkerSettings(Frozen):
    """How a worker client starts its worker.

    Attributes:
        hello_s: Seconds a started worker has to send its hello line, and an env's interpreter to run when tried.
        exit_poll_s: Seconds between two looks at whether the worker process has exited, and a look's bound.
        stop_s: Seconds a stopped worker has, from its stop line (or SIGTERM) to SIGKILL.
        kill_s: Seconds its process group has to be gone after SIGKILL.
        join_s: Seconds the exit watcher and the pipe readers have to stop.
        settle_s: Seconds a provider close waits for a stopped worker's device memory to be free.
    """

    hello_s: PositiveSeconds
    exit_poll_s: PositiveSeconds
    stop_s: PositiveSeconds
    kill_s: PositiveSeconds
    join_s: PositiveSeconds
    settle_s: PositiveSeconds
