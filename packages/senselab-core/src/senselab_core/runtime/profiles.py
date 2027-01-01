"""The execution profile (`execution-profile@9`) and `resolve_execution`, which places a task call under it.

A profile holds stack preferences per task, device preference, env roots, the torch index override, the model-source
allowlist, the model-cache budget, the retry policy, the network policy, the resource classes, the substrate, the
pool, calibration, job leases, fault budgets, worker timeouts and service settings. `ExecutionProfile.load` reads a
packaged profile (`laptop`, `slurm`) or a user's file through `layers.load_profile`, with a mapping or YAML file merged
over it. A profile is recorded with each result through `canonical_digest` and never reaches a key.
"""

import functools
import json
import os
import platform
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Annotated, Any, Final, Literal

from pydantic import AfterValidator, Field, PlainSerializer, ValidationError, model_validator

from senselab_core.kernel._base import Frozen, FrozenMapping, NonEmptyStr, refuse_unknown, thawed, value_digest
from senselab_core.kernel.declare import BackendParams, BackendSpec, Registry, TaskSpec
from senselab_core.kernel.formats import (
    EXECUTION_PROFILE_FORMAT,
    RETIRED_EXECUTION_PROFILE_FORMATS,
    FormatTag,
    Formatted,
    FormatVerdict,
    check,
)
from senselab_core.kernel.identity import ModelRef
from senselab_core.kernel.refused import Refused
from senselab_core.runtime.catalogue import Catalogue, CatalogueEntry
from senselab_core.runtime.config import ConfigError, invalid, load_yaml
from senselab_core.runtime.execution_settings import (
    CACHE_ROOT_VARIABLE,
    CalibrationSettings,
    FaultBudgets,
    JobLease,
    PoolSettings,
    ResourceClass,
    ServiceSettings,
    SizingSettings,
    StoreSettings,
    SubstrateSpec,
    SupervisorSettings,
    Timeouts,
    VllmSettings,
    WorkerSettings,
    check_roots,
    is_service_class,
    resolve_root,
)
from senselab_core.runtime.hardware import GpuInfo, HardwareInfo
from senselab_core.runtime.keys import Placement
from senselab_core.runtime.layers import expand_document, load_profile, packaged_refs
from senselab_core.runtime.network import Network
from senselab_core.runtime.retry import RetryPolicy

DEFAULT_PROFILE = "laptop"
ENV_BUILDS_BEFORE_READY: Final = 2  # invariant: the env builds a worker waits on before its ready mark
_UNFILLED = re.compile(r"^<fill: (.+)>$")


class UnknownProfileKey(ValueError, Refused):
    """A profile key that the format does not define."""


class UnlistedSource(ValueError):
    """A model whose hub organisation is not in the profile's allowlist."""


class NoBackend(LookupError):
    """No declared backend serves the task and model under the profile's stack preferences."""


class NoDevice(RuntimeError):
    """The chosen backend runs on no device that the profile lists and the node has."""


class DeviceTooSmall(NoDevice):
    """The chosen backend declares more device memory than any card of the node has."""


_CHANGED_KEYS: Final = {
    "execution-profile@3": "; drop calibration.probe_items and calibration.resolve_s, which are now derived",
    "execution-profile@4": (
        "; add the keys it lacks: lease.{missed_beats,wait_s,poll_s,record_attempts,dir_mode},"
        " pool.{idle_polls,cancel_check_s,event_poll_s}, supervisor.{reap_poll_s,exit_bound_s},"
        " timeouts.fetch_s and the store, vllm and worker sections"
    ),
    "execution-profile@5": (
        "; drop substrate.{start_backoff_first_s,start_backoff_max_s,stop_grace_s} and"
        " pool.{presence_refresh_s,segment_items}, which nothing reads since the pool is pydra's"
    ),
    "execution-profile@6": (
        "; it adds `extends`, `resource_classes.<name>.workers_per_device` and exclusion lists that add across layers,"
        " and a bare `$VAR` is no longer expanded: write `${VAR}`"
    ),
    "execution-profile@7": (
        "; drop model_cache_budget_bytes: a host backend's state is budgeted by its worker class's memory"
        " (`resource_classes.<name>.mem_bytes`) and the device memory its worker sees"
    ),
    "execution-profile@8": (
        "; add pool.first_poll_s: 0.25 and pool.poll_cost_factor: 20, the packaged values, or start the file with"
        " `extends: slurm:1` (or `laptop:1`), which supplies them"
    ),
}


class ProfileFormatRetired(ValueError, Refused):
    """A profile in a retired format; it is rewritten as `execution-profile@9.1`."""

    def __init__(self, found: str) -> None:
        """Name the declared format, and what to change for a newer major."""
        change = _CHANGED_KEYS.get(found.split(".", maxsplit=1)[0], "")
        super().__init__(
            f"the profile declares the retired format {found}; it is not read. Rewrite it as"
            f" {EXECUTION_PROFILE_FORMAT}, whose keys `ExecutionProfile` documents{change}"
        )
        self.found = found


class UnfilledProfile(ValueError, Refused):
    """A profile that still holds `<fill: ...>` placeholders, which a user's own values replace."""

    def __init__(self, name: str, unfilled: Mapping[str, str]) -> None:
        """Name the profile and each unfilled key with what goes there."""
        listed = "; ".join(f"{key} ({what})" for key, what in unfilled.items())
        super().__init__(
            f"profile {name!r} has values to fill before it loads: {listed}. Copy the packaged profile to a file of"
            " your own, replace each `<fill: ...>`, and pass that file, or give the values as an override"
        )
        self.name, self.unfilled = name, dict(unfilled)


class IncompleteProfile(ValueError, Refused):
    """A profile file that omits keys: a file passed as a profile is a whole one."""

    def __init__(self, source: str, missing: list[str]) -> None:
        """Name the file and the keys it lacks."""
        super().__init__(
            f"{source}: the profile lacks {', '.join(missing)}. To change a few values of a packaged profile,"
            " start the file with `extends: laptop:1` (or `slurm:1`) and `name:`, or pass them as an override:"
            " `ExecutionProfile.load(name, file)`, or `--override FILE` where a command takes one"
        )
        self.source, self.missing = source, missing


class WrittenFormsGiven(ValueError, Refused):
    """A profile file or override that holds a `written` block, which only `ExecutionProfile.load` records."""

    def __init__(self, source: str) -> None:
        """Name the profile."""
        super().__init__(
            f"{source}: `written` is recorded by the loader and is not read from a profile; drop it, or dump a"
            " loaded profile with `model_dump_json(exclude={'written'})`"
        )
        self.source = source


class QosCapTooSmall(ValueError):
    """A resource class whose workers need more CPUs than the substrate's QOS CPU cap allows at all."""

    def __init__(self, resource_class: str, cpus: int, cap: int, node: str | None = None) -> None:
        """Name the class, its CPUs per worker, the cap and the node placed there."""
        where = "" if node is None else f" (node {node!r})"
        super().__init__(
            f"resource class {resource_class!r}{where} needs {cpus} CPUs per worker; the QOS CPU cap is {cap}"
        )
        self.resource_class, self.cpus, self.cap, self.node = resource_class, cpus, cap, node


class Envs(Frozen):
    """Env settings.

    Attributes:
        server_start_margin_s: Seconds a waiter on a server start lease waits beyond the start-up timeout.
        torch_index: Replaces the probed CUDA wheel index when set.
    """

    server_start_margin_s: Annotated[float, Field(gt=0)]
    torch_index: NonEmptyStr | None = None


class ExecutionProfile(Formatted):
    """Where and how calls run on one site.

    Attributes:
        name: The packaged profile this was loaded from, or the file stem of a user profile.
        stack_preferences: Per task, its stacks best first; the name of a backend picks one of several on a stack.
        devices: Device kinds best first (`cuda`, `mps`, `cpu`).
        env_roots: Per env kind (`isolated`, `server`), the directory env trees are built under; `~` is expanded
            where the root is used.
        envs: Env settings.
        model_sources: Allowed hub organisations and hosts of URLs, of a call's model and of its backend's companions;
            None allows those of the catalogue entries.
        retry: How a transient fault is retried.
        network: `online`, or `offline` to forbid any fetch.
        resource_classes: The worker classes a node is placed on, by name (`cpu`, `gpu:<type>`, `mps`, `svc:<id>`).
        substrate: What starts workers: `local` processes or `slurm` jobs.
        pool: How pool workers claim and yield, and the quantum ceilings.
        sizing: The fractions and targets a unit's batch, quantum and worker count are derived from (`size`).
        calibration: How a unit without a measure is probed, where measures are kept and whose are trusted.
        lease: How a lease is kept alive: its stale bound and renewal share, for job and pool leases alike.
        faults: The retry budget of each fault class.
        timeouts: A worker's load and request timeouts.
        services: When an idle service exits.
        supervisor: How a supervisor reads a launched process's start time, and reaps.
        store: How a result store commits and how a storage root's clock is probed.
        vllm: How a `vllm serve` process is started, polled, asked and stopped.
        worker: How a worker client starts and watches its worker subprocess.
        written: Each value `load` expanded, by its key path (a JSON list of keys), as `(written, expanded)` JSON:
            what `identity_digest` takes in its place, the expanded form as validated. Only `load` records it.
    """

    format: FormatTag = EXECUTION_PROFILE_FORMAT
    name: NonEmptyStr
    stack_preferences: Mapping[str, tuple[NonEmptyStr, ...]]
    devices: tuple[Literal["cuda", "mps", "cpu"], ...]
    env_roots: Mapping[str, NonEmptyStr]
    envs: Envs
    model_sources: tuple[NonEmptyStr, ...] | None
    retry: RetryPolicy
    network: Network
    resource_classes: Mapping[NonEmptyStr, ResourceClass]
    substrate: SubstrateSpec
    pool: PoolSettings
    sizing: SizingSettings
    calibration: CalibrationSettings
    lease: JobLease
    faults: FaultBudgets
    timeouts: Timeouts
    services: ServiceSettings
    supervisor: SupervisorSettings
    store: StoreSettings
    vllm: VllmSettings
    worker: WorkerSettings
    written: Annotated[Mapping[str, tuple[str, str]], AfterValidator(FrozenMapping), PlainSerializer(dict)] = (
        FrozenMapping({})
    )

    @model_validator(mode="after")
    def _check_classes(self) -> "ExecutionProfile":
        wrong = sorted(name for name, c in self.resource_classes.items() if not c.matches(name))
        if wrong:
            raise ValueError(f"resource classes {wrong} are not named for their device and GPU type")
        check_roots("env_roots", self.env_roots.values())
        return self

    def check_qos_cap(self, placed: Mapping[str, str]) -> None:
        """Raise `QosCapTooSmall` for a placed class whose `cpus` exceed the substrate's `qos_cpu_cap`.

        `placed` maps each node to the resource class it is placed on; the error names the first such node.
        """
        cap = self.substrate.qos_cpu_cap
        for node, name in placed.items():
            grant = self.resource_classes.get(name)
            if cap is not None and grant is not None and grant.cpus is not None and grant.cpus > cap:
                raise QosCapTooSmall(name, grant.cpus, cap, node)

    @classmethod
    @functools.cache
    def packaged(cls) -> "ExecutionProfile":
        """Return the packaged `laptop` profile, read once: what a component that was given no profile section uses."""
        return cls.load()

    @classmethod
    def load(
        cls, source: str | Path = DEFAULT_PROFILE, override: Mapping[str, Any] | Path | None = None
    ) -> "ExecutionProfile":
        """Return the profile `source` names with `override` (a mapping or a YAML file) merged over it.

        `source` is a packaged profile (`laptop`, `slurm`, or `name:version`) or a path to a profile file, which may
        `extends:` another and then states its own `name:`; the merged mapping must hold a whole profile. Every string
        value of it has its variables expanded (`layers.expand_document`). A packaged profile's `name` is its own.

        Raises:
            FileNotFoundError: `source` is neither a packaged profile nor a file.
            ExtendsCycle: the file's `extends:` chain comes back to a file it already reads.
            IncompleteProfile: the merged mapping lacks keys, as a partial file passed as a profile does.
            ProfileFormatRetired: the merged mapping declares a retired format.
            UnfilledProfile: a value is still a `<fill: ...>` placeholder.
            UnknownProfileKey: a key of `override` that the format does not define, naming the closest one.
            layers.UnsetProfileVariable: a value names a variable that is unset or empty, with no fallback.
            WrittenFormsGiven: the profile or `override` holds a `written` block, which only the loader records.
            ConfigError: the merged mapping is invalid.
        """
        extra = override if isinstance(override, Mapping) or override is None else load_yaml(override, "profile")
        loaded = load_profile("execution", source, overrides=extra, require=("name",))
        merged = thawed(loaded.document)
        if check(EXECUTION_PROFILE_FORMAT, merged.get("format"), RETIRED_EXECUTION_PROFILE_FORMATS) is (
            FormatVerdict.RETIRED
        ):
            raise ProfileFormatRetired(str(merged.get("format")))
        missing = [k for k, f in cls.model_fields.items() if f.is_required() and k not in merged]
        if missing:
            raise IncompleteProfile(os.fspath(source), missing)
        unfilled = _unfilled(merged)
        if unfilled:
            raise UnfilledProfile(str(merged.get("name", source)), unfilled)
        _check_keys(merged, cls.model_fields)
        if "written" in merged:
            raise WrittenFormsGiven(os.fspath(source))
        expanded = expand_document(merged, keep=(CACHE_ROOT_VARIABLE,))
        try:
            read = cls.model_validate(expanded).model_dump(mode="json")
        except ValidationError as err:
            problems = err.errors(include_url=False)
            lacks = [".".join(map(str, p["loc"])) for p in problems if p["type"] == "missing"]
            if len(lacks) == len(problems):
                raise IncompleteProfile(os.fspath(source), lacks) from err
            raise ConfigError("execution profile", os.fspath(source), invalid(err)) from err
        written = {
            json.dumps(p): (json.dumps(old), json.dumps(_at(read, p))) for p, old, _ in _changed(merged, expanded)
        }
        profile = cls.model_validate({**expanded, "written": written})
        return profile

    def identity_digest(self) -> str:
        """Return the digest of the profile as written: each value `load` expanded counts as its written form.

        It is the profile's identity in a plan (`PlanPlacement.profile_digest`) and the check a resume makes, so two
        hosts whose environments expand a profile's variables differently place and resume under one profile. A
        value changed since `load` (it no longer equals its expansion as read) counts as it is. The digest is the
        `value@2` digest of the dumped document with the written forms in place, which is not validated again: a
        written form such as `${HOOK}` need not satisfy its field.
        """
        document = self.model_dump(mode="json", exclude={"written"})
        for path, (written, expanded) in self.written.items():
            *above, last = json.loads(path)
            holder: Any = document
            for key in above:
                holder = holder.get(key) if isinstance(holder, dict) else None
            if isinstance(holder, dict) and holder.get(last) == json.loads(expanded):
                holder[last] = json.loads(written)
        return value_digest(f"{type(self).__module__}.{type(self).__qualname__}", document)

    @property
    def probe_s(self) -> float:
        """Seconds of warm probe requests a probe may take: `sizing.load_share × sizing.target_wall_s`."""
        return self.sizing.load_share * self.sizing.target_wall_s

    @property
    def peer_wait_s(self) -> float:
        """Seconds a coordinator waits for a peer's probe of the same unit: `probe_s + lease.stale_after_s`."""
        return self.probe_s + self.lease.stale_after_s

    @property
    def resolve_s(self) -> float:
        """Seconds a unit waits for a worker's ready mark: `ENV_BUILDS_BEFORE_READY × (stale_after_s + wait_s)`."""
        return ENV_BUILDS_BEFORE_READY * (self.lease.stale_after_s + self.lease.wait_s)

    def env_root(self, kind: str) -> Path:
        """Return the root for env `kind` (`resolve_root`); its variables were expanded at load.

        Raises:
            KeyError: the profile has no root for `kind`.
        """
        return resolve_root(self.env_roots[kind])

    def check_source(self, ref: ModelRef, catalogue: Catalogue, says: str = "model") -> None:
        """Raise `UnlistedSource` unless `ref`'s `origin` is allowed, if it has one; `says` starts the error.

        The allowlist is `model_sources`, or the `sources` of `catalogue` when that is None.
        """
        if ref.origin is None:
            return
        allowed = self.model_sources if self.model_sources is not None else catalogue.sources()
        if ref.origin not in allowed:
            raise UnlistedSource(
                f"{says} {ref.id!r} is from {ref.origin!r}, not in the allowed sources {list(allowed)}"
            )


def packaged_profiles() -> tuple[str, ...]:
    """Return the names of the packaged profiles, sorted."""
    return tuple(sorted({ref.name for ref in packaged_refs("execution")}))


def _unfilled(node: Any, path: str = "") -> dict[str, str]:  # noqa: ANN401 - any YAML node
    """Return each `<fill: what>` string under `node` by its key path, with `what`."""
    if isinstance(node, str):
        found = _UNFILLED.match(node)
        return {path: found[1]} if found else {}
    if isinstance(node, Mapping):
        return {
            k: v
            for key, item in node.items()
            for k, v in _unfilled(item, f"{path}.{key}" if path else str(key)).items()
        }
    if isinstance(node, list):
        return {k: v for i, item in enumerate(node) for k, v in _unfilled(item, f"{path}[{i}]").items()}
    return {}


def _at(document: Any, path: list[str]) -> Any:  # noqa: ANN401 - any JSON node
    """Return the value at the key path `path` of `document`, None where it has none."""
    for key in path:
        document = document.get(key) if isinstance(document, dict) else None
    return document


def _changed(old: Any, new: Any, path: tuple[str, ...] = ()) -> list[tuple[list[str], Any, Any]]:  # noqa: ANN401
    """Return the key path, old value and new value of each leaf (a value that is not a mapping) that differs."""
    if isinstance(old, Mapping) and isinstance(new, Mapping):
        return [c for k in old if k in new for c in _changed(old[k], new[k], (*path, str(k)))]
    return [] if old == new else [(list(path), old, new)]


_SECTIONS: Mapping[str, type[Frozen]] = {
    name: field.annotation
    for name, field in ExecutionProfile.model_fields.items()
    if isinstance(field.annotation, type) and issubclass(field.annotation, Frozen)
}
"""Every section of the profile typed as a settings model, whose keys `_check_keys` checks."""


def _check_keys(mapping: Mapping[str, Any], fields: Mapping[str, object], path: str = "") -> None:
    try:
        refuse_unknown("profile key", mapping, fields, path)
    except ValueError as err:
        raise UnknownProfileKey(str(err)) from err
    for key, value in mapping.items():
        if path or not isinstance(value, Mapping):
            continue
        if key in _SECTIONS:
            _check_keys(value, _SECTIONS[key].model_fields, f"{key}.")
        elif key == "resource_classes":
            for name, given in value.items():
                if isinstance(given, Mapping):
                    _check_keys(given, ResourceClass.model_fields, f"resource_classes.{name}.")


def _cards(hardware: HardwareInfo) -> tuple[GpuInfo, ...]:
    """Return the GPUs a worker on `hardware` sees, in order: its `visible` list, else all of its `gpus`."""
    return hardware.gpus if hardware.visible is None else hardware.visible


def _has(resource: ResourceClass, hardware: HardwareInfo, need_bytes: int | None) -> bool:
    if resource.device == "cpu":
        return True
    if resource.device == "mps":
        return hardware.apple_silicon
    cards = _cards(hardware)
    if not cards:
        return False
    first, wanted = cards[0], resource.gpu_type
    return (wanted is None or wanted.lower() in first.name.lower()) and (
        need_bytes is None or first.memory_bytes >= need_bytes
    )


def resource_class(
    backend: BackendSpec, profile: ExecutionProfile, hardware: HardwareInfo | None, *, need_bytes: int | None
) -> tuple[str, ResourceClass] | None:
    """Return the first resource class of `profile` that runs `backend`, by name, or None.

    Devices are taken in `profile.devices` order, then `cpu` if it is not listed (every host has one), and classes
    in profile order; a class runs the backend when the backend declares its device and, with `hardware` given, this
    host has that device and the first card `CUDA_VISIBLE_DEVICES` leaves visible, the one the worker runs on, is of
    that GPU type and has at least `need_bytes` of memory; None for a need that is not known.
    With `hardware` None the class is not judged against this host, as when a scheduler places the worker. A server
    backend takes a service class (`svc:<id>`) that runs it before any other class, so its consumers share one
    registered server; no other backend is placed on a service class.
    """
    server = backend.env.kind == "server"
    for services in (True, False) if server else (False,):
        for device in (*profile.devices, *(() if "cpu" in profile.devices else ("cpu",))):
            if device not in backend.devices:
                continue
            for name, resource in profile.resource_classes.items():
                runs = resource.device == device and (hardware is None or _has(resource, hardware, need_bytes))
                if runs and is_service_class(name) == services:
                    return name, resource
    return None


def cpu_fallback(
    backend: BackendSpec,
    profile: ExecutionProfile,
    hardware: HardwareInfo | None,
    *,
    need_bytes: int | None,
    device: str,
) -> int | None:
    """Return the memory of the card passed over when `device` is `cpu` for want of device memory, else None.

    The card is the one placement judges, the first visible one. It was passed over for its memory when it holds less
    than `need_bytes` and `resource_class` without the need would place `backend` on an accelerator class.
    """
    if device != "cpu" or need_bytes is None or hardware is None:
        return None
    cards = _cards(hardware)
    if not cards:
        return None
    memory = cards[0].memory_bytes
    if memory >= need_bytes:
        return None
    without = resource_class(backend, profile, hardware, need_bytes=None)
    return memory if without is not None and without[1].device != "cpu" else None


def _host_devices(hardware: HardwareInfo) -> str:
    return f"{'cuda ' if _cards(hardware) else ''}{'mps ' if hardware.apple_silicon else ''}cpu"


def _chosen(
    task: TaskSpec,
    model_entry: CatalogueEntry | None,
    profile: ExecutionProfile,
    registry: Registry,
    given: Mapping[str, str],
) -> tuple[BackendSpec, str]:
    """Return the backend that runs, and why its stack does: preferred, for what it reads, or first declared."""
    served = [
        b
        for b in registry.backends(task.name)
        if model_entry is None
        or (
            b.name in model_entry.backends
            and b.stack in model_entry.stacks
            and model_entry.id in (b.models or (model_entry.id,))
        )
    ]
    wanted = profile.stack_preferences.get(task.name, ())
    candidates = [b for s in wanted for b in served if s in (b.stack, b.name)] if wanted else served
    if not candidates:
        raise NoBackend(
            f"no backend of task {task.name!r} serves model {model_entry.id if model_entry else None!r} on stacks "
            f"{list(wanted) or 'any'}; available: {sorted({b.stack for b in served})}"
        )
    if wanted:
        return candidates[0], f"preferred by profile {profile.name!r}"
    for backend in candidates:
        if backend.input_types and all(given.get(port) == kind for port, kind in backend.input_types.items()):
            return backend, f"reads {', '.join(sorted(set(backend.input_types.values())))}, which it is given"
    return candidates[0], "first declared"


def resolve_execution(  # noqa: PLR0913 - the brief fixes the signature and the allowlist needs the catalogue
    task: TaskSpec,
    model_entry: CatalogueEntry | None,
    profile: ExecutionProfile,
    hardware: HardwareInfo | None,
    registry: Registry,
    catalogue: Catalogue,
    params_of: Callable[[BackendSpec], BackendParams] | None = None,
    given: Mapping[str, str] | None = None,
) -> Placement:
    """Return where `task` runs under `profile`: backend (hence stack and env), resource class, device and partition.

    The first stack of `profile.stack_preferences[task.name]` with a backend serving `model_entry` wins, or the
    first declared backend when the profile lists none; of those, one that reads a type its declared `input_types` name
    goes first when `given`, the types wired into the task's ports, has it: a video goes to the backend that reads
    videos. The resource class is `resource_class`'s, judged against
    `hardware` (None when a scheduler places the worker); the device is the class's. The batch size is 1: `size`
    sizes it from an estimate where the work runs. `params_of` gives the chosen backend's params (its
    defaults when None); a card must have the memory they need (`BackendParams.needed_device_memory`).

    Raises:
        UnlistedSource: the model's organisation is neither in `model_sources` nor, when that is None, in `catalogue`.
        NoBackend: no backend serves the task and model under the preferences.
        NoDevice: no resource class runs the chosen backend here; names the host, never falls back to another device.
        DeviceTooSmall: the host has the device, but no card with the device memory the backend's params need.
    """
    if model_entry is not None:
        profile.check_source(model_entry.ref, catalogue)
    backend, chosen_for = _chosen(task, model_entry, profile, registry, given or {})
    params = backend.params() if params_of is None else params_of(backend)
    need = params.needed_device_memory(backend.device_memory_bytes)
    chosen = resource_class(backend, profile, hardware, need_bytes=need)
    if (
        chosen is None
        and hardware is not None
        and resource_class(backend, profile, hardware, need_bytes=None) is not None
    ):
        seen = _cards(hardware)
        first = seen[0].memory_bytes if seen else 0
        raise DeviceTooSmall(
            f"backend {backend.name!r} of {task.name!r} needs {(need or 0) / 1e9:.1f} GB of device memory "
            f"and the first visible card of node {platform.node()!r}, which the worker runs on, has "
            f"{first / 1e9:.1f} GB"
        )
    if chosen is None:
        here = "" if hardware is None else f" and node {platform.node()!r} has {_host_devices(hardware)}"
        if hardware is not None and hardware.visible_error:
            here += f" ({hardware.visible_error})"
        raise NoDevice(
            f"backend {backend.name!r} of {task.name!r} runs on {list(backend.devices)}; profile {profile.name!r} "
            f"lists devices {list(profile.devices)} and resource classes {sorted(profile.resource_classes)}{here}"
        )
    name, resource = chosen
    why = f"stack {backend.stack!r} {chosen_for}"
    return Placement(
        backend=backend,
        backend_params=params,
        device=resource.device,
        why=f"{why}; resource class {name!r} is the first that runs it",
        resource_class=name,
        partition=resource.partition,
    )
