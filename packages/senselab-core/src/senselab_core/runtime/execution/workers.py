"""What starts a backend's worker: its init, a server and the worker over it."""

import importlib
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Protocol, TypeVar

from senselab_worker.faults import FaultClass, at_load, classification
from senselab_worker.model_key import ModelKey
from senselab_worker.raised import raised

from senselab_core.kernel._base import value_digest
from senselab_core.kernel.declare import BackendSpec
from senselab_core.kernel.identity import Attestation, ResolvedModel
from senselab_core.runtime.call import packaged
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.executor import stored_message
from senselab_core.runtime.host_worker import HostWorker, Tally
from senselab_core.runtime.locks import LeaseLost, LeaseTimeout
from senselab_core.runtime.precision import NO_MODEL, declared_precision
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.vllm_server import (
    VllmServer,
    expected_attestation,
)
from senselab_core.runtime.worker_client import WorkerClient

Worker = HostWorker | WorkerClient
"""A worker a job is sent to: in this process, or a worker process."""


class Server(Protocol):
    """A running model server: what it attests, how a message names it, its endpoint, live context fields, `stop`."""

    label: str

    @property
    def url(self) -> str | None:
        """Where the running server answers; None once stopped."""

    @property
    def attestation(self) -> Attestation | None:
        """What the running server attests; None once stopped."""

    def context_fields(self) -> dict[str, Any]:
        """Return the context fields of the running server; raises `StaleAttestation` once it changed."""

    def stop(self) -> None:
        """Stop the server."""


class WorkerLoadFailed(Exception):  # noqa: N818 - a fault named for what failed, as its callers know it
    """A worker did not start or load its backend; `__cause__` is what it raised.

    Its fault class and gap are its cause's (`carried_class`), so a load that ran out of memory is a resource fault,
    re-placed on a larger class; a content fault stated at load is the environment's (`faults.at_load`), and with no
    cause it is an infrastructure fault of its env. It is raised by a checkout, never by a request to a loaded worker,
    so it is never split.
    """

    @property
    def carried_class(self) -> tuple[FaultClass, bool]:
        """The fault class of the cause and whether the table decided it."""
        cause = self.__cause__
        return at_load(*classification(cause)) if cause is not None else (FaultClass.INFRASTRUCTURE, False)

    @property
    def carried_raised(self) -> dict[str, Any] | None:
        """The class and the place of the cause."""
        return None if self.__cause__ is None else raised(self.__cause__)

    from_load: ClassVar[bool] = True


Started = TypeVar("Started")

ServerStart = Callable[[BackendSpec, EnvHandle, ResolvedModel, ExecutionProfile], Server]
"""Start the server of a backend, env and model under a profile and return it running."""


def start_vllm(backend: BackendSpec, env: EnvHandle, model: ResolvedModel, profile: ExecutionProfile) -> Server:
    """Start the `VllmServer` of `backend`'s server settings over `env` and `model`, under `profile`'s env roots.

    Raises:
        VllmStartError, LeaseTimeout, LeaseLost: the server did not start.
    """
    assert backend.server is not None
    root = profile.env_root("server")
    server = VllmServer(
        env,
        model,
        backend.server.settings,
        start_lock_dir=root / "locks",
        start_margin_s=profile.envs.server_start_margin_s,
        lease=profile.lease,
        vllm=profile.vllm,
        log_dir=root / "logs",
        network=profile.network,
    )
    return server.__enter__()


def expected_of(backend: BackendSpec, lock: Path | None, model: ResolvedModel | None) -> Attestation:
    """Return the attestation a server of this backend in an env built from `lock` must give, without starting it.

    Raises:
        ValueError: there is no model.
        VllmStartError: the lock pins no vllm.
    """
    if model is None or backend.server is None:
        raise ValueError(f"backend {backend.name!r} serves a model through a server, and the call resolved none")
    return expected_attestation(lock, model, backend.server.settings)


def service_of(backend: BackendSpec, model: ResolvedModel | None) -> Attestation | None:
    """Return what the service answering a call of `backend` on `model` attests, from its packaged env lock.

    None for a backend that is not a server backend. A call's key takes it (`Call.service`); the registry entry a
    call consumes, or the server it starts, attests it.

    Raises:
        LookupError: no declaring package names the backend's env lock.
        ValueError, VllmStartError: as `expected_of`.
    """
    if backend.server is None:
        return None
    return expected_of(backend, packaged().env_lock(backend), model)


def worker_init(backend: BackendSpec, model: ResolvedModel | None, device: str) -> dict[str, Any]:
    """Return a worker's init: the device and, with a model, that model and as `dtype` its `declared_precision`.

    The model is its source, id and identity, and its `precision` when the catalogue records one. The companions the
    backend declares are beside them (`companions_init`).

    Raises:
        PrecisionUnknown: as `declared_precision`.
    """
    companions = companions_init(backend)
    if model is None:
        return {"device": device, **companions}
    named = {"source": model.ref.source, "id": model.ref.id, "identity": model.identity}
    recorded = packaged().catalogue.recorded_precision(model.ref.id, model.identity)
    if recorded is not None:
        named["precision"] = recorded
    return {"device": device, "dtype": declared_precision(backend, device), "model": named, **companions}


def companions_init(backend: BackendSpec) -> dict[str, dict[str, dict[str, str]]]:
    """Return what `backend`'s companions add to a worker's init: nothing, or under `companions` each by its role."""
    named = {c.role: {"source": c.model.source, "id": c.model.id, "identity": c.model.ref} for c in backend.companions}
    return {"companions": named} if named else {}


_SERVERS: dict[str, Tally] = {}
"""The request count of each server instance this process consumes, by instance digest."""
_SERVERS_LOCK = threading.Lock()


def _attested(server: Server) -> dict[str, Any]:
    attestation = server.attestation
    return {} if attestation is None else attestation.model_dump(mode="json")


def server_worker(backend: BackendSpec, init: dict[str, Any], server: Server) -> HostWorker:
    """Return the in-process worker of a server backend, given `server` as `init["server"]`.

    Its requests are counted per attested server instance (`_SERVERS`): a second consumer of a server another has
    used reports no load.
    """
    instance = value_digest("server", {"url": server.url, "attestation": _attested(server)})
    with _SERVERS_LOCK:
        tally = _SERVERS.setdefault(instance, Tally())
    return HostWorker(backend.worker, init={**init, "server": server}, size_of=lambda _: 0, tally=tally)


def host_model_key(backend: BackendSpec, env: EnvHandle, model: ResolvedModel | None, device: str) -> ModelKey:
    """Return the key naming a host backend's state, as (backend code, identity, device, dtype).

    The backend code is `<name>:<worker module>@<version>`. The identity is the model's; without a model it is the
    digest of the backend's task, name, version and env, and the dtype is `NO_MODEL`. The dtype is the whole
    `declared_precision`.
    """
    identity = (
        model.identity
        if model is not None
        else value_digest(
            "backend", {"task": backend.task, "name": backend.name, "version": backend.version, "env": env.python}
        )
    )
    dtype = NO_MODEL if model is None else declared_precision(backend, device)
    return (f"{backend.name}:{backend.worker}@{backend.version}", identity, device, dtype)


START_CHARS = 2000
"""The most characters of a `WorkerLoadFailed`'s message, all of which the pool's record of a fault keeps."""
_LEFT_OUT = "\n[...]\n"


def _start_error(exc: BaseException, backend: BackendSpec | None) -> str:
    """Return why `backend`'s worker did not start: `exc`, then the output its notes, or those of its cause, hold.

    It is rendered (`stored_message`) before its middle is left out, as half a path is not known for one.
    """
    named = f"backend {backend.name!r} of {backend.task!r} in env {backend.env.name!r}: " if backend else ""
    link: BaseException | None = exc
    while link is not None and not getattr(link, "__notes__", ()):
        link = link.__cause__
    text = stored_message("\n".join([f"{named}{type(exc).__name__}: {exc}", *getattr(link, "__notes__", ())]))
    if len(text) <= START_CHARS:
        return text
    half = (START_CHARS - len(_LEFT_OUT)) // 2
    return text[:half] + _LEFT_OUT + text[-half:]


def loaded(start: Callable[[], Started], backend: BackendSpec | None = None) -> Started:
    """Return the worker `start` starts and loads; an error names `backend` and its env.

    Raises:
        LeaseTimeout, LeaseLost: a start lease is busy, cannot be taken over, or was taken over, as raised.
        WorkerLoadFailed: whatever else the start or load raised, as its cause; it has the cause's fault class.
    """
    try:
        return start()
    except (LeaseTimeout, LeaseLost):
        raise
    except Exception as exc:
        raise WorkerLoadFailed(_start_error(exc, backend)) from exc


def size_of_state(module: str, holds_model: bool) -> Callable[[object], int]:
    """Return the floor of a host state's charge: its module's `state_bytes`; 0 for a state that holds no model.

    Raises:
        ValueError: the state holds a model and its module defines no `state_bytes`.
    """
    size_of: Callable[[object], int] | None = getattr(importlib.import_module(module), "state_bytes", None)
    if size_of is not None:
        return size_of
    if holds_model:
        raise ValueError(f"module {module!r} loads a model and defines no state_bytes, the floor of its charge")
    return lambda _: 0
