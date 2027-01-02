"""`RealWorkers`: a backend's worker starts under the python of the env the packaged opener returns."""

import dataclasses
import json
import platform
import stat
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
import senselab_core.runtime.fake_backend as fake
from senselab_core.kernel.declare import BackendSpec, Env, Registry, ServerConfig
from senselab_core.kernel.variations import Variation
from senselab_core.runtime.call import Packaged, packaged, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.vllm_server import VllmStartError
from senselab_core.runtime.worker_client import WorkerClient
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.workers import RealWorkers, mit_lock_records, on_devices, run_alone
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import FaultClass

pytestmark = pytest.mark.logic

TOY = "toyorg/toy"
REVISION = "a" * 40
BACKEND = BackendSpec(
    task=fake.ECHO.name,
    name="fake-isolated",
    version="1",
    stack="isolated",
    models=(TOY,),
    precision={"cpu": "float32"},
    env=Env.isolated("fake"),
    devices=("cpu",),
    batch_invariant=True,
    worker=fake.WORKER_MODULE,
    load_stub={},
)
CATALOGUE = Catalogue.load(
    f"""
format: catalogue@3.0
entries:
- id: {TOY}
  revision: {REVISION}
  tasks: [{fake.ECHO.name}]
  backends: [fake-isolated]
  stacks: [isolated]
  default_for: [{fake.ECHO.name}]
  license:
    expression: MIT
    source: toy card
    verified: {{date: 2026-11-01, how: hf-card}}
    gated: false
"""
)


@pytest.fixture
def env_python(tmp_path: Path) -> Iterator[Path]:
    """The packaged opener returns an env whose python records its arguments to `<tmp>/argv.json`, then runs."""
    python = tmp_path / "env" / "bin" / "python"
    python.parent.mkdir(parents=True)
    record = f"import json, sys; json.dump(sys.argv[1:], open({str(tmp_path / 'argv.json')!r}, 'w'))"
    python.write_text(f'#!/bin/sh\n"{sys.executable}" -c "{record}" "$@"\nexec "{source_tree_python()}" "$@"\n')
    python.chmod(python.stat().st_mode | stat.S_IXUSR)
    registry = Registry()
    registry.add_task(fake.ECHO)
    registry.add_backend(BACKEND)

    def opener(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
        return EnvHandle(
            python=str(python),
            python_version=platform.python_version(),
            lock_sha="1" * 64,
            wheel_set="2" * 64,
            torch_index=None,
        )

    previous = use_packaged(Packaged(CATALOGUE, opener, registry, mit_lock_records))
    yield python
    use_packaged(previous)


def test_worker_runs_in_the_opened_env_on_the_catalogue_pin(env_python: Path, tmp_path: Path) -> None:
    """The worker is launched by the env's python, not this process; faults reach it per request; `close` stops it.

    `run_alone` keeps the outputs of the items that succeed and lets a content fault pass.
    """
    workers = RealWorkers(ExecutionProfile.load())
    worker = workers(fake.ECHO.name, "fake-isolated")
    assert isinstance(worker, WorkerClient)
    faulted = {FAULT_KEY: {"fail_items": ["b"]}}
    results = worker.run([{"id": i, "inputs": {"payload": i}} for i in "ab"], faulted)
    alone = run_alone(worker, {i: {"id": i, "inputs": {"payload": i}} for i in "ab"}, faulted)
    workers.close()
    assert "outputs" in results[0] and results[1]["error"]["fault"] is FaultClass.CONTENT and list(alone) == ["a"]
    assert fake.WORKER_MODULE in json.loads((tmp_path / "argv.json").read_text()) and not worker.alive
    with pytest.raises(ValueError, match="no backend"):
        workers(fake.ECHO.name, "absent")


def test_a_backend_runs_on_a_device_it_declares(env_python: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ARG001 - the fixture's effect
    """Where this process sees a GPU, a backend declared for the cpu alone runs there; a device asked for is kept."""
    both = BACKEND.model_copy(update={"devices": ("cuda", "cpu"), "precision": {"cuda": "float32", "cpu": "float32"}})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert RealWorkers(ExecutionProfile.load()).device_of(both) == "cpu"
    seen = RealWorkers(ExecutionProfile.load())
    seen.device = "cuda"
    assert (seen.device_of(BACKEND), seen.device_of(both)) == ("cpu", "cuda")
    worker = seen(fake.ECHO.name, "fake-isolated")
    assert "outputs" in worker.run([{"id": "a", "inputs": {"payload": "a"}}], {})[0]
    seen.close()
    assert RealWorkers(ExecutionProfile.load(), "cuda").device_of(BACKEND) == "cuda"


def test_a_backend_narrowed_to_a_device_keeps_nothing_of_the_others() -> None:
    """Its precision and its variations are those of the devices left; a further field takes the value given."""
    varied = {"varies": (Variation(on="cuda"),), "precision": {"cuda": "float16", "cpu": "float32"}}
    both = on_devices(BACKEND, ("cuda", "cpu"), **varied)
    assert both.varies and on_devices(both, ("cuda",)).varies == both.varies
    alone = on_devices(both, ("cpu",), stack="other")
    assert (alone.devices, alone.varies, dict(alone.precision), alone.stack) == (
        ("cpu",),
        (),
        {"cpu": "float32"},
        "other",
    )
    assert on_devices(both, ("cpu",)) == BACKEND


def test_a_worker_may_be_started_on_a_declared_model_and_not_on_another(env_python: Path) -> None:  # noqa: ARG001 - the fixture's effect
    """`model` names one of the backend's declared models, which loads in place of the first; another is refused."""
    workers = RealWorkers(ExecutionProfile.load())
    worker = workers(fake.ECHO.name, "fake-isolated", TOY)
    assert (
        isinstance(worker, WorkerClient) and "outputs" in worker.run([{"id": "a", "inputs": {"payload": "a"}}], {})[0]
    )
    with pytest.raises(ValueError, match="does not declare model 'other/model'"):
        workers(fake.ECHO.name, "fake-isolated", "other/model")
    workers.close()


def test_a_backend_that_declares_no_model_is_started_on_its_tasks_default_by_name(env_python: Path) -> None:
    """It takes any model its task's calls may name; the one it runs when none is named may be asked for."""
    registry = Registry()
    registry.add_task(fake.ECHO)
    registry.add_backend(BACKEND.model_copy(update={"models": ()}))
    use_packaged(dataclasses.replace(packaged(), registry=registry))
    workers = RealWorkers(ExecutionProfile.load())
    worker = workers(fake.ECHO.name, "fake-isolated", TOY)
    assert "outputs" in worker.run([{"id": "a", "inputs": {"payload": "a"}}], {})[0]
    with pytest.raises(ValueError, match="does not declare model 'other/model'"):
        workers(fake.ECHO.name, "fake-isolated", "other/model")
    workers.close()


def test_starting_a_worker_stops_the_one_before(env_python: Path) -> None:  # noqa: ARG001 - the fixture's effect
    """Two models never share the device: the second start stops the first worker."""
    workers = RealWorkers(ExecutionProfile.load())
    first = workers(fake.ECHO.name, "fake-isolated")
    second = workers(fake.ECHO.name, "fake-isolated")
    assert isinstance(first, WorkerClient) and isinstance(second, WorkerClient)
    assert not first.alive and second.alive and workers.started == [second]
    workers.close()


def _opened_by(seen: list[BackendSpec], python: Path, backend: BackendSpec) -> None:
    registry = Registry()
    registry.add_task(fake.ECHO)
    registry.add_backend(backend)

    def opener(b: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
        seen.append(b)
        return EnvHandle(str(python), platform.python_version(), "1" * 64, "2" * 64, None)

    use_packaged(Packaged(CATALOGUE, opener, registry, mit_lock_records))


def test_worker_sources_reach_the_opener_that_places_them(env_python: Path) -> None:
    """RealWorkers asks the packaged opener, which places `worker_sources`, for the backend as declared."""
    placed = BACKEND.model_copy(update={"worker_sources": {fake.WORKER_MODULE: "worker.py"}})
    seen: list[BackendSpec] = []
    previous = packaged()
    _opened_by(seen, env_python, placed)
    workers = RealWorkers(ExecutionProfile.load())
    workers(fake.ECHO.name, "fake-isolated")
    workers.close()
    use_packaged(previous)
    assert [b.worker_sources for b in seen] == [placed.worker_sources]


def test_server_backend_starts_over_its_server_not_in_the_env_python(env_python: Path, tmp_path: Path) -> None:
    """A server backend's worker runs in this process over its attested server: the env's python is never launched."""
    server = BackendSpec(
        task=fake.ECHO.name,
        name="fake-server",
        version="1",
        stack="server",
        models=(TOY,),
        precision={"cpu": "float32"},
        env=Env.server("fake"),
        devices=("cpu",),
        batch_invariant=True,
        worker=fake.WORKER_MODULE,
        load_stub={},
        server=ServerConfig(settings={}),
    )
    previous = packaged()
    _opened_by([], env_python, server)
    workers = RealWorkers(ExecutionProfile.load())
    try:
        with pytest.raises(VllmStartError, match="pins no vllm"):
            workers(fake.ECHO.name, "fake-server")
    finally:
        use_packaged(previous)
    assert not (tmp_path / "argv.json").exists()


def test_a_worker_is_bounded_by_the_profiles_request_time(env_python: Path) -> None:  # noqa: ARG001 - the fixture
    """Each request to a started worker is bounded by the profile's `timeouts.request_s`, as a pool call is."""
    workers = RealWorkers(ExecutionProfile.load("laptop", {"timeouts": {"request_s": 7}}))
    worker = workers(fake.ECHO.name, "fake-isolated")
    assert isinstance(worker, WorkerClient) and worker.request_timeout == 7
    workers.close()
