"""A call and its placement to the call's identity, and the env lock a policy keys (ADR-002, ADR-004)."""

import importlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, TypedDict

from senselab_core.kernel.absent import Absent
from senselab_core.kernel.content import content_identity, input_identity
from senselab_core.kernel.dataset_profile import DatasetProfile, keyed_value
from senselab_core.kernel.declare import BackendParams, BackendSpec, TaskParams, TaskSpec, call_identity, kernel_types
from senselab_core.kernel.identity import (
    EXACT_SLICE,
    Attestation,
    CallIdentity,
    EnvLock,
    IdentityPolicy,
    InputIdentity,
    ProfileSliceIdentity,
    ResolvedModel,
    is_gather,
)
from senselab_core.kernel.media import Video
from senselab_core.kernel.placement import NodePlacement
from senselab_core.kernel.plan import slice_identity
from senselab_core.kernel.refused import Refused
from senselab_core.kernel.signals import Recording
from senselab_core.runtime.execution.absence import to_pydra
from senselab_core.runtime.execution.executor import InputRef
from senselab_core.vendor.pydra.engine.absent import Absent as PydraAbsent


@dataclass(frozen=True)
class Call:
    """A task call: the task, its params, input identities, resolved model and profile slices.

    `service` is the attestation of the service answering a server backend's call, None for any other backend.
    `slice_values` are the values of the declared profile slices by resolved name, which the body reads; they are not
    part of the key, their identities (`profile_slices`) are.
    """

    task: TaskSpec
    params: TaskParams
    inputs: Mapping[str, InputIdentity]
    model: ResolvedModel | None = None
    profile_slices: Mapping[str, ProfileSliceIdentity] = field(default_factory=dict)
    service: Attestation | None = None
    slice_values: Mapping[str, Any] = field(default_factory=dict, compare=False)


class MissingProfileSlice(LookupError):
    """A task declares a profile slice that neither the run config's settings nor the dataset profile holds."""


class InvalidProfileSlice(ValueError):
    """A declared profile slice holds an entry its task's check refuses."""


class UndeclaredSlice(LookupError, Refused):
    """A read of a profile slice the reading task does not declare."""


class DeclaredSlices(Mapping[str, Any]):
    """The values of the profile slices a task declares, by name; reading any other raises `UndeclaredSlice`."""

    def __init__(self, task: str, values: Mapping[str, Any]) -> None:
        """Hold `task`'s name and the value of each slice it declares."""
        self._task, self._values = task, dict(values)

    def __getitem__(self, name: str) -> Any:  # noqa: ANN401 - a slice's JSON value
        """Return the value of the declared slice `name`.

        Raises:
            UndeclaredSlice: `name` is not one the task declares.
        """
        if name not in self._values:
            raise UndeclaredSlice(
                f"{self._task!r} reads profile slice {name!r}, which it does not declare: add it to its profile_slices"
            )
        return self._values[name]

    def __iter__(self) -> Iterator[str]:
        """Iterate the declared slice names."""
        return iter(self._values)

    def __len__(self) -> int:
        """Return the number of declared slices."""
        return len(self._values)


def declared_slices(
    task: TaskSpec,
    settings: Mapping[str, Any],
    dataset_profile: DatasetProfile | None = None,
    params: Mapping[str, Any] | None = None,
) -> DeclaredSlices:
    """Return the value of each profile slice `task` declares, by its name with `params` filled in (`resolved_slices`).

    A `run.<path>` slice is cut from `settings`, a `dataset.<path>` one from `dataset_profile`'s sections, following
    the dotted path one mapping key per part. Nothing else of either is read. `params` are the node's completed params.

    Raises:
        MissingProfileSlice: a declared slice's path is absent.
        ValueError: as `TaskSpec.resolved_slices`.
    """
    sources = {"run": settings, "dataset": None if dataset_profile is None else dataset_profile.sections()}
    cut: dict[str, Any] = {}
    for name in task.resolved_slices(params or {}):
        source, *path = name.split(".")
        value: Any = sources[source]
        for part in path:
            if not isinstance(value, Mapping) or part not in value:
                given = "no dataset profile" if sources[source] is None else f"no {part!r} under {source}"
                raise MissingProfileSlice(f"{task.name!r} reads profile slice {name!r}; there is {given}")
            value = value[part]
        cut[name] = value
    for declared, name in zip(task.profile_slices, task.resolved_slices(params or {}), strict=True):
        if declared in task.slice_checks:
            _checked(task, name, task.slice_checks[declared], cut[name], params or {})
    return DeclaredSlices(task.name, cut)


def _checked(task: TaskSpec, name: str, check: str, value: Any, params: Mapping[str, Any]) -> None:  # noqa: ANN401
    """Run the `module:function` `check` of slice `name` on `value`.

    Raises:
        MissingProfileSlice: the check says the slice lacks a value.
        InvalidProfileSlice: the check says the slice gives an entry it should not.
    """
    module, _, function = check.partition(":")
    try:
        getattr(importlib.import_module(module), function)(value, params)
    except LookupError as err:
        raise MissingProfileSlice(f"{task.name!r} reads profile slice {name!r}, which {err}") from err
    except ValueError as err:
        raise InvalidProfileSlice(f"{task.name!r} reads profile slice {name!r}, which {err}") from err


def slice_identities(cut: Mapping[str, Any]) -> dict[str, ProfileSliceIdentity]:
    """Return each slice of `cut` (`declared_slices`), by name, as the `slice_identity` of its `keyed_value`."""
    return {name: slice_identity(keyed_value(name, value)) for name, value in cut.items()}


def profile_slices(
    task: TaskSpec,
    settings: Mapping[str, Any],
    dataset_profile: DatasetProfile | None = None,
    params: Mapping[str, Any] | None = None,
) -> dict[str, ProfileSliceIdentity]:
    """Return the identities of the slices `task` declares (`declared_slices`, `slice_identities`).

    Raises:
        MissingProfileSlice, ValueError: as `declared_slices`.
    """
    return slice_identities(declared_slices(task, settings, dataset_profile, params))


SINGLE = "single"
"""The batch formation of a request to a backend that is not batch-invariant and keys no bucket: one item."""

MIXED = "mixed"
"""The batch formation of a request to a batch-invariant backend: any items, never keyed."""

BUCKET = "bucket"
"""The prefix of a bucketed batch formation, `bucket:<grid id>:<index>`."""


class FormationUnknown(ValueError):
    """A job's key was asked for without its batch formation, which its inputs' length picks."""


class RequestComponents(TypedDict):
    """The batch formation and chunk grid of a request sent to a backend."""

    batch_formation: str | None
    chunk_grid: str | None


def keys_bucket(backend: BackendSpec) -> bool:
    """Whether `backend` is not batch-invariant and declares its batch formation output-affecting."""
    return not backend.batch_invariant and "batch_formation" in backend.output_affecting


def recording_type(declared: str) -> bool:
    """Whether the port type `declared` is a `Recording` kernel type; a list or a protocol is not."""
    found = kernel_types().get(declared)
    return isinstance(found, type) and issubclass(found, Recording)


def fixed_formation(backend: BackendSpec, task: TaskSpec) -> str | None:
    """Return the formation of every request of `task` to `backend`: `mixed`, `single`, or None when a length picks.

    A length picks only when `backend` keys a bucket and one of `task`'s input ports, as `backend` reads it
    (`inputs_for`), is a `recording_type`.
    """
    if backend.batch_invariant:
        return MIXED
    reads = backend.inputs_for(task).values()
    return None if keys_bucket(backend) and any(recording_type(t) for t in reads) else SINGLE


def request_components(backend: BackendSpec, task: TaskSpec, formation: str | None) -> RequestComponents:
    """Return the batch formation and chunk grid of a request of `task` to `backend` of a batch of `formation`.

    `formation` is None while each job's length picks it. The chunk grid is the backend's.

    Raises:
        ValueError: `formation` disagrees with `fixed_formation(backend, task)`: not that formation when it is fixed,
            not a bucket or None when a length picks.
    """
    fixed = fixed_formation(backend, task)
    agrees = formation == fixed if fixed is not None else formation is None or formation.startswith(f"{BUCKET}:")
    if not agrees:
        raise ValueError(f"backend {backend.name!r} is not sent calls of {task.name!r} in formation {formation!r}")
    return {"batch_formation": formation, "chunk_grid": backend.chunk_grid}


@dataclass(frozen=True)
class Placement:
    """Where a call runs: the backend and its params, the device, the resource class, and how batches are formed.

    `batch_formation` and `chunk_grid` describe the placement whether or not the backend declares them
    output-affecting; `batch_formation` is None while each job's length picks it. `resource_class` is the class of
    worker it runs on, `batch_size` the most items per request, `partition` the scheduler partition as the profile
    names it, and `why` the reason `explain` gives; none of these reaches a key.
    """

    backend: BackendSpec
    backend_params: BackendParams
    device: str
    batch_formation: str | None = None
    chunk_grid: str | None = None
    why: str = ""
    resource_class: str = "cpu"
    batch_size: int = 1
    partition: str | None = None

    def env(self) -> str:
        """Return the backend's env as `host` or `<kind>:<name>`."""
        env = self.backend.env
        return env.kind if env.name is None else f"{env.kind}:{env.name}"

    def record(self) -> NodePlacement:
        """Return this placement as the `NodePlacement` a plan's placement document holds."""
        return NodePlacement(
            backend=self.backend.name,
            backend_version=self.backend.version,
            backend_params=self.backend_params.model_dump(mode="json"),
            stack=self.backend.stack,
            env=self.env(),
            device=self.device,
            batch_size=self.batch_size,
            resource_class=self.resource_class,
            partition=self.partition,
            why=self.why,
        )

    def explain(self) -> str:
        """Return the backend, stack, env, device, batch, resource class, partition and the reason, as one line."""
        return (
            f"{self.backend.task}: backend {self.backend.name!r} (stack {self.backend.stack!r}, env {self.env()}, "
            f"device {self.device}, batch {self.batch_size}, resource class {self.resource_class}, "
            f"partition {self.partition or 'none'}); {self.why}"
        )


def formation_class(formation: str | None) -> str | None:
    """Return the class of a batch formation: `bucket:<grid id>` for a bucket, the formation itself otherwise."""
    if formation is None or not formation.startswith(f"{BUCKET}:"):
        return formation
    return ":".join(formation.split(":")[:2])


def call_identity_of(call: Call, placement: Placement) -> CallIdentity:
    """Return the identity of running `call` under `placement`, apart from its inputs.

    It holds the backend's name and version, its params, and the batch formation's class and the chunk grid when the
    backend declares them output-affecting; no other placement field: never the device, env root, reason, resource
    class, batch size or partition.

    Raises:
        ValueError, UnpinnedModel, pydantic.ValidationError: as `call_identity`.
    """
    declared = placement.backend.output_affecting
    return call_identity(
        call.task,
        placement.backend,
        params=call.params,
        backend_params=placement.backend_params,
        model=call.model,
        profile_slices=call.profile_slices,
        batch_formation=formation_class(placement.batch_formation) if "batch_formation" in declared else None,
        chunk_grid=placement.chunk_grid if "chunk_grid" in declared else None,
        service=call.service,
    )


def environment_input(policy: IdentityPolicy, placement: Placement, env_lock: str) -> EnvLock | None:
    """Return the env lock `env_lock` of the env `placement` runs in as a keyed input, or None.

    It is an input exactly when `policy`'s environment mode for the placement's backend is `keyed`.
    """
    return EnvLock(digest=env_lock) if policy.environment_mode(placement.backend.name) == "keyed" else None


def graph_input_key(
    manifest_identity: InputIdentity, value: object, policy: IdentityPolicy
) -> InputRef | list[InputRef | PydraAbsent]:
    """Return `graph_input_identity` of a graph input, or a list of them for a list bound as a `gather:`.

    A list has one reference per member, an `Absent` member pydra's own, as a gather of upstream results has.

    Raises:
        ValueError: as `content_identity`.
    """
    if not is_gather(manifest_identity):
        return graph_input_identity(manifest_identity, value, policy)
    assert isinstance(value, list)
    return [to_pydra(v) if isinstance(v, Absent) else graph_input_identity(input_identity(v), v, policy) for v in value]


def graph_input_identity(manifest_identity: InputIdentity, value: object, policy: IdentityPolicy) -> InputRef:
    """Return the reference a graph input of `value`, bound as `manifest_identity`, is keyed by under `policy`.

    It is `manifest_identity`, hashed exact, when the hasher `policy` applies to `value` is exact (a file, a text, and
    every value under a policy that quantises no type), else `value`'s `content_identity` under `policy`. The
    reference records the value's span: a clip's, None for any other value (`InputRef.input_span_ns`).

    Raises:
        ValueError: as `content_identity`.
    """
    quantises = any(h.canonical != "exact" for h in policy.types.values())
    keyed = content_identity(value, policy) if quantises else None
    span = (value.span.start_ns, value.span.end_ns) if isinstance(value, Video) and value.span is not None else None
    if keyed is None or keyed.hasher == EXACT_SLICE:
        return InputRef(
            input_identity=manifest_identity, input_hasher=EXACT_SLICE, input_span_ns=span, span_recorded=True
        )
    return InputRef(input_identity=keyed.identity, input_hasher=keyed.hasher, input_span_ns=span, span_recorded=True)
