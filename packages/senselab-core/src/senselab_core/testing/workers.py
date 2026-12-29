"""Backend workers on their catalogue models, started as the job engine starts them: in their env, or over a server."""

from collections.abc import Iterator, Mapping
from types import SimpleNamespace
from typing import Any

from senselab_worker.faults import FaultClass

from senselab_core.kernel.declare import BackendSpec
from senselab_core.kernel.identity import ModelRef, ResolvedModel
from senselab_core.kernel.license import License
from senselab_core.runtime.call import packaged
from senselab_core.runtime.execution.workers import Server, expected_of, server_worker, start_vllm, worker_init
from senselab_core.runtime.hardware import probe_hardware, visible_gpus
from senselab_core.runtime.host_worker import HostWorker
from senselab_core.runtime.licenses import license_record
from senselab_core.runtime.network import network_variables
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.worker_client import WorkerClient

TYPED = (FaultClass.CONTENT, FaultClass.RESOURCE)
"""The fault classes an edge input may fail with: never an infrastructure fault."""

_MIT = license_record("MIT", source="test lock", verified={"date": "2026-11-04", "how": "manual"}, gated=False)


def mit_lock_records(backend: BackendSpec) -> Mapping[str, License | None]:  # noqa: ARG001 - a LockRecords
    """Return lock records giving every env one MIT-licensed package, for a test `Packaged` whose hits are served."""
    return {"pkg": _MIT}


def on_devices(backend: BackendSpec, devices: tuple[str, ...], **changed: Any) -> BackendSpec:  # noqa: ANN401 - fields
    """Return `backend` declared for `devices` alone: what it declares of its other devices is gone.

    `changed` replaces further fields, such as the `precision` of a device `backend` does not declare.
    """
    held = {name: getattr(backend, name) for name in BackendSpec.model_fields}
    held["precision"] = {d: p for d, p in backend.precision.items() if d in devices}
    held["varies"] = tuple(v for v in backend.varies if v.on in devices)
    return BackendSpec(**{**held, "devices": devices, **changed})


def run_alone(
    worker: WorkerClient | HostWorker, items: Mapping[str, dict[str, Any]], params: dict[str, Any]
) -> dict[str, Any]:
    """Run each item of `items` alone and return the outputs of those that succeed, by name.

    Raises:
        AssertionError: an item fails with other than a content or resource fault.
    """
    outputs = {}
    for name, item in items.items():
        [result] = worker.run([item], params)
        if "error" in result:
            assert result["error"]["fault"] in TYPED, (name, result["error"])
        else:
            outputs[name] = result["outputs"]
    return outputs


class RealWorkers:
    """Start workers through the packaged env opener under `profile`; `close` stops every one started.

    One worker is live at a time: starting a worker first stops those started before it. Each worker loads its
    backend's first model (else its task's catalogue default, when there is one) at the packaged catalogue's pin,
    on the backend's device (`device_of`); each request is bounded by the profile's `timeouts.request_s`.
    """

    def __init__(self, profile: ExecutionProfile, device: str | None = None) -> None:
        """Start nothing yet; `device` defaults to `cuda` when this process sees a GPU (`visible_gpus`), else `cpu`."""
        self.profile = profile
        self._asked = device
        self.device = device or ("cuda" if visible_gpus(probe_hardware()) else "cpu")
        self.started: list[WorkerClient] = []
        self.servers: list[Server] = []

    def device_of(self, backend: BackendSpec) -> str:
        """Return `device`, or the first one `backend` declares when it does not declare that and none was asked for."""
        return self.device if self._asked or self.device in backend.devices else backend.devices[0]

    def __call__(self, task: str, name: str, model_id: str | None = None) -> WorkerClient | HostWorker:
        """Stop the workers started before, then return a started worker of backend `name` of `task`.

        The worker loads `model_id`, one of the backend's declared models or its task's default when it declares none.
        Faults are injected per request, by `params["_fault"]`.

        Raises:
            ValueError: `task` has no backend `name`, or `model_id` is none of these.
            As `ensure_env` and `WorkerClient`.
        """
        found = [b for b in packaged().registry.backends(task) if b.name == name]
        if not found:
            raise ValueError(f"{task!r} has no backend {name!r}")
        backend = found[0]
        self.close()
        catalogue = packaged().catalogue
        runs = catalogue.backend_entry(backend)
        if model_id not in (None, *backend.models, None if runs is None else runs.id):
            raise ValueError(
                f"backend {name!r} of {task!r} does not declare model {model_id!r}; it declares {backend.models}"
            )
        entry = catalogue.entry(model_id) if model_id else runs
        model = (
            None
            if entry is None
            else ResolvedModel(
                ref=ModelRef.parse(f"{entry.id}@{entry.revision}"), identity=entry.revision, license=entry.license
            )
        )
        device = self.device_of(backend)
        init = worker_init(backend, model, device)
        env = packaged().open_env(backend, self.profile, device)
        if backend.env.kind == "server":
            if model is None:
                raise ValueError(f"backend {name!r} serves a model through a server, and none is catalogued for it")
            expected = expected_of(backend, env.lock, model)
            server = start_vllm(backend, env, model, self.profile)
            self.servers.append(server)
            if server.attestation != expected:
                raise ValueError(f"the server of {server.label} attests other than its lock declares")
            return server_worker(backend, init, server)
        from senselab_core.runtime.execution.providers import open_backend_worker  # noqa: PLC0415 - pydra, on use

        declared = network_variables(self.profile.network)
        worker = open_backend_worker(
            env.python, backend, declared, init=init, request_timeout=self.profile.timeouts.request_s
        )
        self.started.append(worker)
        return worker

    def close(self) -> None:
        """Stop every worker started, and the server a server backend's worker runs over."""
        for worker in self.started:
            worker.close()
        self.started.clear()
        servers, self.servers = self.servers, []
        for server in servers:
            server.stop()


def fake_parameters(dtype: str = "float32") -> Iterator[Any]:
    """Return what a fake torch module answers for `parameters()`: one floating-point tensor of `dtype`."""
    return iter([SimpleNamespace(dtype=f"torch.{dtype}", is_floating_point=lambda: True)])
