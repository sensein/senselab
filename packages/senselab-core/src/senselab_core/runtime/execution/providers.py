"""senselab's pydra providers: a backend's model worker, loaded once and resident in a warm pydra worker.

`senselab-worker@3` is pydra's `ProcessProvider`: a `WorkerClient` speaking wire protocol v3 to a worker in the
backend's locked env, in a pydra process group, or, for a server backend, a server private to the pydra worker (a live
registered service attesting the same is consumed instead). `senselab-host@3` loads a host backend in the pydra
worker's own process, its state held by the pydra worker's `ResidentSet` alone. A provided field's spec
(`Loader.spec`) is, for a host backend, its state's identity (`HostState`), so one state serves every job of one
backend code, model and device; for any other, the job's own loader as JSON: its backend, env, model, device, profile
and attestation. A provider holds no loader; it rebuilds the one a spec carries (`Loader.of`, `HostState.of`).
"""

import functools
import importlib
import logging
import os
import subprocess
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import senselab_worker
from senselab_worker import WIRE_VERSION
from senselab_worker.digest import file_digest, identity_digest
from senselab_worker.model_key import ModelKey, check_model_key

from senselab_core.kernel._base import value_digest
from senselab_core.kernel.declare import BackendSpec
from senselab_core.kernel.identity import Attestation, ResolvedModel
from senselab_core.runtime.clock import Clock, SystemClock
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.hashing import register_identity_digests
from senselab_core.runtime.execution.services import ConsumerLease, ServiceLease, ServiceRegistry, service_registry
from senselab_core.runtime.execution.workers import (
    Server,
    ServerStart,
    WorkerLoadFailed,
    host_model_key,
    loaded,
    server_worker,
    size_of_state,
    start_vllm,
    worker_init,
)
from senselab_core.runtime.host_worker import HostWorker
from senselab_core.runtime.launch import launch, worker_variables
from senselab_core.runtime.locks import LeaseTimeout, LeaseUnavailable
from senselab_core.runtime.network import network_variables
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.teardown import run_all
from senselab_core.runtime.vllm_server import AttestationMismatch, start_wait_s
from senselab_core.runtime.worker_client import LAUNCHER, ShutdownGraces, WorkerClient, WorkerLost, WorkerOOMKilled
from senselab_core.vendor.pydra.engine import procgroup
from senselab_core.vendor.pydra.engine.procgroup import (
    ProcessGroup,
    ProcessHandle,
    ProcessProvider,
    wait_device_memory_free,
)
from senselab_core.vendor.pydra.engine.resident import Footprint
from senselab_core.vendor.pydra.workers.pool.samples import process_rss

logger = logging.getLogger(__name__)

WORKER = "senselab-worker@3"
"""The process-owning provider: an isolated backend's worker process, or a server backend's server."""
HOST = "senselab-host@3"
"""The in-process provider: a host backend in the pydra worker's own process."""


@dataclass(frozen=True)
class Loader:
    """What loads one backend's worker: the backend, its env, the model, the device, the profile and the attestation.

    `expected` is what a server backend's server must attest; None for any other backend.
    """

    backend: BackendSpec
    env: EnvHandle
    model: ResolvedModel | None
    device: str
    profile: ExecutionProfile
    expected: Attestation | None = None

    @property
    def provider(self) -> str:
        """The name of the provider that loads it: `HOST` for a host backend, else `WORKER`."""
        return HOST if self.backend.env.kind == "host" else WORKER

    @property
    def spec(self) -> dict[str, Any]:
        """The provided field's JSON spec: a host backend's `HostState`, else the loader as JSON (`of` rebuilds it)."""
        if self.provider == HOST:
            return HostState.of_loader(self).spec
        env = self.env
        loader = {
            "backend": {
                **self.backend.model_dump(mode="json", exclude={"params"}),
                "params": f"{self.backend.params.__module__}:{self.backend.params.__qualname__}",
            },
            "env": {
                "python": env.python,
                "python_version": env.python_version,
                "lock_sha": env.lock_sha,
                "wheel_set": env.wheel_set,
                "torch_index": env.torch_index,
                "lock": None if env.lock is None else str(env.lock),
            },
            "model": None if self.model is None else self.model.model_dump(mode="json"),
            "device": self.device,
            "profile": self.profile.model_dump(mode="json"),
            "expected": None if self.expected is None else self.expected.model_dump(mode="json"),
        }
        return {"loader": loader, "id": value_digest("loader", loader)}

    @classmethod
    def of(cls, spec: Mapping[str, Any]) -> "Loader":
        """Return the loader a provided field's spec carries; the backend's params class is imported by name.

        Raises:
            ValueError: the spec carries no loader, or one that does not validate.
        """
        try:
            given = spec["loader"]
            env = dict(given["env"])
            module, _, qualname = given["backend"]["params"].partition(":")
            params = functools.reduce(getattr, qualname.split("."), importlib.import_module(module))
            return cls(
                backend=BackendSpec.model_validate({**given["backend"], "params": params}),
                env=EnvHandle(**{**env, "lock": None if env["lock"] is None else Path(env["lock"])}),
                model=None if given["model"] is None else ResolvedModel.model_validate(given["model"]),
                device=given["device"],
                profile=ExecutionProfile.model_validate(given["profile"]),
                expected=None if given["expected"] is None else Attestation.model_validate(given["expected"]),
            )
        except (KeyError, TypeError, ImportError, AttributeError) as err:
            raise ValueError(f"a provided field's spec carries no loader: {err}") from None


@dataclass(frozen=True)
class HostState:
    """What a host backend's loaded state is: its backend module, key (`host_model_key`), model and companions."""

    module: str
    key: ModelKey
    model: dict[str, str] | None
    companions: dict[str, dict[str, str]] | None = None

    @classmethod
    def of_loader(cls, loader: Loader) -> "HostState":
        """Return the state `loader` loads."""
        init = worker_init(loader.backend, loader.model, loader.device)
        key = host_model_key(loader.backend, loader.env, loader.model, loader.device)
        return cls(module=loader.backend.worker, key=key, model=init.get("model"), companions=init.get("companions"))

    @property
    def spec(self) -> dict[str, Any]:
        """The provided field's JSON spec (`of` rebuilds it)."""
        held = {"module": self.module, "key": list(self.key), "model": self.model}
        return {"host": held | ({} if self.companions is None else {"companions": self.companions})}

    @classmethod
    def of(cls, spec: Mapping[str, Any]) -> "HostState":
        """Return the state a provided field's spec names.

        Raises:
            ValueError: the spec names no host state, or its key is not a `ModelKey`.
        """
        try:
            given = spec["host"]
            key, model = tuple(given["key"]), given["model"]
            companions = given.get("companions")
            found = cls(
                module=str(given["module"]),
                key=key,
                model=None if model is None else dict(model),
                companions=None if companions is None else dict(companions),
            )
        except (KeyError, TypeError) as err:
            raise ValueError(f"a provided field's spec names no host state: {err}") from None
        check_model_key(found.key)
        return found

    @property
    def init(self) -> dict[str, Any]:
        """The backend's init: the key's device, the model and dtype when there is a model, and any companions."""
        _, _, device, dtype = self.key
        named = {} if self.model is None else {"dtype": dtype, "model": self.model}
        return {"device": device, **named, **({} if self.companions is None else {"companions": self.companions})}


@functools.cache
def source_digest() -> str:
    """Return the digest of the senselab-core and senselab-worker source files: the code a load runs under."""
    listed = []
    for package in (Path(__file__).parents[2], Path(senselab_worker.__file__).parent):
        for path in sorted(package.rglob("*.py")):
            listed.append([f"{package.name}/{path.relative_to(package).as_posix()}", file_digest("file@1", path)])
    return identity_digest("core-runtime@1", listed)


def provider_version(name: str) -> str:
    """The code of provider `name`'s loader: the provider, the wire protocol and the senselab-core build."""
    return f"{name} wire@{WIRE_VERSION} {source_digest()}"


class Model:
    """A loaded backend worker: `run` sends one request; `close` stops what the load started, and waits."""

    def __init__(
        self,
        worker: HostWorker | WorkerClient,
        stops: tuple[Callable[[], None], ...] = (),
        oom: Callable[[], int | None] | None = None,
    ) -> None:
        """Hold `worker`; `stops` are run after it closes (a private server's stop).

        `oom` returns the out-of-memory kills charged since it was last asked (`ProcessHandle.take_oom`).
        """
        self.worker = worker
        self._stops = stops
        self._oom = oom

    def run(self, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
        """Send `items` with `params` as one request and return one result per item.

        Raises:
            WorkerOOMKilled: the worker was lost while `oom` counts a kill; a resource fault.
        """
        try:
            return self.worker.run(items, params)
        except WorkerLost as exc:
            if self._oom is None or not self._oom():
                raise
            killed = WorkerOOMKilled(f"the worker was killed for memory: {exc}", returncode=exc.returncode)
            for note in getattr(exc, "__notes__", ()):
                killed.add_note(note)
            raise killed from exc

    def close(self) -> None:
        """Stop the worker process, or release the in-process state, then stop any server it started; wait for each."""
        run_all(self.worker.close, *self._stops)


def model_of(obj: object) -> Model:
    """Return the `Model` a provider loaded: `obj` itself, or the client of the `ProcessHandle` it is."""
    loaded_model = obj.client if isinstance(obj, ProcessHandle) else obj
    assert isinstance(loaded_model, Model)
    return loaded_model


class SerialGroup(ProcessGroup):  # type: ignore[misc]  # pydra is untyped
    """A pydra `ProcessGroup` whose `stop` and `members` run one at a time.

    A stop concurrent with or after another waits for it, then returns, as pydra's stop of a stopped group does.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401 - as `ProcessGroup`
        """Make the group, with its lock."""
        super().__init__(*args, **kwargs)
        self._serial = threading.RLock()

    def stop(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401 - as `ProcessGroup.stop`
        """Stop the group as `ProcessGroup.stop` does, after any stop already running."""
        with self._serial:
            super().stop(*args, **kwargs)

    def members(self) -> list[int]:
        """The group's live members, as `ProcessGroup.members`, read while no stop runs."""
        with self._serial:
            return list(super().members())


def worker_group(python: str | Path, module: str, variables: Mapping[str, str] | None = None) -> SerialGroup:
    """Start `module`'s worker under `python` (`launch`) as a `SerialGroup`, its stdio piped."""
    started = launch(python, variables)
    pipe = subprocess.PIPE
    group: SerialGroup = SerialGroup.start(
        started.module(LAUNCHER, module),
        env=started.variables,
        cwd=started.cwd,
        stdin=pipe,
        stdout=pipe,
        stderr=pipe,
    )
    return group


def _client(group: ProcessGroup, init: dict[str, Any], **options: Any) -> WorkerClient:  # noqa: ANN401 - as the client
    """Return the client of the worker in `group`; the group is stopped if the client fails to start."""
    try:
        return WorkerClient(group, init=init, **options)
    except BaseException:
        graces = options.get("graces") or ShutdownGraces.of(
            options.get("settings") or ExecutionProfile.packaged().worker
        )
        group.stop(graces.stop, graces.kill)
        raise


def backend_group(python: str | Path, backend: BackendSpec, declared: Mapping[str, str]) -> SerialGroup:
    """Start `backend`'s worker under `python` with the profile's `declared` variables and its own."""
    return worker_group(python, backend.worker, worker_variables(backend, declared))


def open_backend_worker(
    python: str | Path,
    backend: BackendSpec,
    declared: Mapping[str, str],
    *,
    init: dict[str, Any],
    **options: Any,  # noqa: ANN401 - the client's options
) -> WorkerClient:
    """Start `backend`'s worker (`backend_group`) and return its `WorkerClient`, built with `init` and `options`.

    Raises:
        As `WorkerClient`; the group is stopped first.
    """
    return _client(backend_group(python, backend, declared), init, **options)


def open_worker(
    python: str | Path,
    module: str,
    *,
    init: dict[str, Any],
    variables: Mapping[str, str] | None = None,
    **options: Any,  # noqa: ANN401 - the client's options
) -> WorkerClient:
    """Start `module`'s worker (`worker_group`) and return its `WorkerClient`, built with `init` and `options`.

    Raises:
        As `WorkerClient`; the group is stopped first.
    """
    return _client(worker_group(python, module, variables), init, **options)


class _Provider:
    """The provider protocol over the `Loader` each spec carries."""

    name: ClassVar[str]

    def load(self, spec: Mapping[str, Any], device: object) -> Model:  # noqa: ARG002 - the spec names the device
        """Load the worker `spec` names and return it.

        Raises:
            WorkerLoadFailed: the worker or server failed to start or load, as its cause.
            ValueError: the spec carries no loader.
        """
        raise NotImplementedError

    def close(self, obj: object) -> None:
        """Stop what `load` started, and wait."""
        if isinstance(obj, Model):
            obj.close()

    def footprint(self, spec: Mapping[str, Any]) -> None:  # noqa: ARG002 - no declared figure
        """Return no declared footprint: placement reads the calibration."""
        return

    def measure(self, obj: object) -> None:  # noqa: ARG002 - the pool measures its own processes
        """Return no figure of its own: the pool attributes memory to its processes."""
        return

    def version(self) -> str:
        """The loader's code (`provider_version`)."""
        return provider_version(self.name)


class SenselabWorker(ProcessProvider):  # type: ignore[misc]  # pydra is untyped
    """`senselab-worker@3`: an isolated backend's worker in a pydra process group, or a server backend over a server.

    An isolated backend loads as the `ProcessHandle` of its worker's group, its client the `Model`: pydra's pool stops
    the group on a lost claim, an expired call or a drain, and `close` and `measure` are pydra's. A server backend
    loads as its `Model`. `start` starts a server backend's server (a module-level function, so the provider pickles
    with a job).
    """

    name: ClassVar[str] = WORKER

    def __init__(self, start: ServerStart = start_vllm) -> None:
        """Start servers with `start`."""
        super().__init__()
        self.start = start

    def load(self, spec: Mapping[str, Any], device: object) -> ProcessHandle | Model:  # noqa: ARG002 - the spec names the device
        """Start the worker process (or the server and its in-process worker) `spec` names and load its model.

        A worker lost during its load while the process's OOM baseline counts a kill fails as `WorkerOOMKilled`; the
        baseline is taken again once the worker has loaded, so that kill is not charged to a call.

        Raises:
            WorkerLoadFailed: the worker or server failed to start or load, as its cause.
            ValueError: the spec carries no loader.
        """
        register_identity_digests()
        found = Loader.of(spec)
        init = worker_init(found.backend, found.model, found.device)
        if found.backend.env.kind == "server":
            server, stops = server_of(found, self.start)
            return Model(server_worker(found.backend, init, server), stops)
        profile = found.profile
        procgroup.process_baseline().take()

        def start() -> WorkerClient:
            group = backend_group(found.env.python, found.backend, network_variables(profile.network))
            try:
                return _client(group, init, load_timeout=profile.timeouts.load_s, settings=profile.worker)
            except WorkerLost as exc:
                if not procgroup.process_baseline().take():
                    raise
                raise WorkerOOMKilled(
                    f"the worker was killed for memory while it loaded: {exc}", returncode=exc.returncode
                ) from exc

        client = loaded(start, found.backend)
        group = client.group
        assert isinstance(group, ProcessGroup)
        procgroup.process_baseline().reset()
        handle = ProcessHandle(group, None)
        handle.client = Model(client, oom=handle.take_oom)
        return handle

    def close(self, obj: object) -> None:
        """Stop what `load` started and wait: a worker's client, then its device memory; a server's `Model`.

        The client sends the stop line, then stops its group within the profile's graces; the device memory of the
        group's processes is waited for `settle_s`.
        """
        if isinstance(obj, ProcessHandle):
            model = model_of(obj)
            obj.group.members()  # the group's descendants, known before it stops
            pids = obj.group.known_pids()
            run_all(model.close, lambda: _settle(pids, model))
        elif isinstance(obj, Model):
            obj.close()

    def measure(self, obj: object) -> Footprint | None:
        """Return the device bytes a worker's group holds, by pid; nothing for a server backend."""
        return super().measure(obj) if isinstance(obj, ProcessHandle) else None

    def version(self) -> str:
        """The loader's code (`provider_version`)."""
        return provider_version(self.name)


def _settle(pids: list[int], model: Model) -> None:
    """Wait until no pid of `pids` holds device memory, for the worker's `settle_s`; log one still held."""
    worker = model.worker
    assert isinstance(worker, WorkerClient)
    if not wait_device_memory_free(pids, worker.settings.settle_s):
        logger.error("device memory of worker processes %s still held after %s s", pids, worker.settings.settle_s)


def server_of(
    found: Loader,
    start: ServerStart,
    clock: Clock = SystemClock(),  # noqa: B008 - stateless
) -> tuple[Server, tuple[Callable[[], None], ...]]:
    """Return the server of `found`: a live registered service attesting its expectation, else one started here.

    A server started here is registered on the host's registry for other pool workers to consume, and withdrawn once
    stopped. While another worker starts this server, it is waited for (`start_wait_s`) on `clock`.

    Raises:
        WorkerLoadFailed: the server did not start, or attests other than expected.
        LeaseTimeout: another worker was still starting this server after that wait.
        LeaseUnavailable: the registration's lease cannot be taken over.
    """
    if found.model is None or found.expected is None:
        raise WorkerLoadFailed(
            f"backend {found.backend.name!r} is a server backend; its model and attestation are needed"
        )
    model, expected = found.model, found.expected
    registry = service_registry(found.profile, clock=clock)
    service = _consumed_or_reserved(registry, expected, found.profile)
    if isinstance(service, ConsumerLease):
        return service, (service.stop,)
    try:
        server = loaded(lambda: start(found.backend, found.env, model, found.profile), found.backend)
        if server.attestation != expected:
            attested = server.attestation
            server.stop()
            raise WorkerLoadFailed(f"server of {server.label}") from AttestationMismatch(
                f"the server of {server.label} attests {attested}, the lock declares {expected}"
            )
        try:
            assert server.url is not None
            service.publish(server.url)
        except BaseException:
            server.stop()
            raise
    except BaseException:
        service.close()
        raise
    return server, (server.stop, service.close)


def _consumed_or_reserved(
    registry: ServiceRegistry, expected: Attestation, profile: ExecutionProfile
) -> ConsumerLease | ServiceLease:
    """Return a consumer of the live service of `expected`, else its registration, looking every `vllm.poll_s`."""
    clock = registry.clock
    deadline = clock.now() + start_wait_s(profile.vllm, profile.envs.server_start_margin_s, profile.lease)
    while True:
        consumer = registry.consume(expected)
        if registry.lookup(expected) is not None:
            return consumer
        consumer.stop()
        try:
            return registry.reserve(expected)
        except LeaseUnavailable:
            raise
        except LeaseTimeout:
            if clock.now() >= deadline:
                raise
        clock.sleep(profile.vllm.poll_s)


def own_resident_bytes() -> int | None:
    """Return this process's resident bytes (pydra's `process_rss`); None where unread."""
    rss: int | None = process_rss(os.getpid())
    return rss


class SenselabHost(_Provider):
    """`senselab-host@3`: a host backend in this process; `close` releases its state, `measure` counts its bytes."""

    name: ClassVar[str] = HOST

    def __init__(self, resident_bytes: Callable[[], int | None] = own_resident_bytes) -> None:
        """Read this process's resident bytes around each load with `resident_bytes` (a module-level function)."""
        self.resident_bytes = resident_bytes

    def load(self, spec: Mapping[str, Any], device: object) -> Model:  # noqa: ARG002 - the spec names the device
        """Load the host state `spec` names in this process.

        Raises:
            WorkerLoadFailed: the backend failed to load, as its cause.
            ValueError: the spec names no host state.
        """
        register_identity_digests()
        found = HostState.of(spec)
        return Model(
            loaded(
                lambda: HostWorker(
                    found.module,
                    init=found.init,
                    size_of=size_of_state(found.module, holds_model=found.model is not None),
                    resident_bytes=self.resident_bytes,
                )
            )
        )

    def measure(self, obj: object) -> Footprint:
        """Return the state's bytes: what its load added to this process's resident bytes, as host bytes.

        On a `cuda` device the device bytes are what the load added to torch's reserved bytes; there, and on the host
        of any other device, never under the module's `state_bytes`.
        """
        worker = model_of(obj).worker
        assert isinstance(worker, HostWorker)
        held = worker.state_bytes()
        if worker.device.partition(":")[0] == "cuda":
            return Footprint(host=worker.load_host_bytes or 0, device=max(held, worker.load_device_bytes))
        return Footprint(host=max(held, worker.load_host_bytes or 0))
