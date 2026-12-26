"""A backend's worker starts with its declared variables, and a fault it reports carries the worker's last output."""

from pathlib import Path

import pytest
from senselab_core.kernel.declare import BackendParams, BackendSpec, Env
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.job import env_fields
from senselab_core.runtime.execution.providers import open_backend_worker
from senselab_core.runtime.fake_backend import FAKE as FAKE_SPEC
from senselab_core.runtime.keys import Placement
from senselab_core.runtime.launch import launch
from senselab_core.runtime.worker_client import WorkerLost
from senselab_core.testing.interpreter import source_tree_python
from senselab_worker.fake import FAULT_KEY

PYTHON = source_tree_python()
PROBE = "SENSELAB_LAUNCH_PROBE"
pytestmark = [pytest.mark.logic, pytest.mark.usefixtures("no_leaked_processes")]


def _declaring(value: str | None) -> BackendSpec:
    variables = {} if value is None else {PROBE: value}
    return FAKE_SPEC.model_copy(update={"launch_variables": variables, "env": Env.isolated("fake")})


def test_a_backends_worker_starts_with_its_declared_variables(array_parent: Path) -> None:
    """The worker process of a backend sees the variables the backend declares."""
    with open_backend_worker(PYTHON, _declaring("declared"), {}, init={}, array_parent=array_parent) as client:
        [result] = client.run([{"id": "a", "inputs": {}}], {"environ": PROBE})
    assert result["outputs"] == {"value": "declared"}


def test_the_launch_digest_of_a_job_names_the_backends_variables() -> None:
    """A job's recorded launch digest is the launch of its worker: the profile's variables and the backend's."""
    env = EnvHandle(
        python="/env/bin/python", python_version="3.12", lock_sha="a" * 64, wheel_set="b" * 64, torch_index=None
    )
    declared = {"HTTPS_PROXY": "http://proxy"}

    def digest(backend: BackendSpec) -> str:
        placement = Placement(backend=backend, backend_params=BackendParams(), device="cpu")
        return str(env_fields(placement, env, None, declared)["driver"]["launch_env"])

    spawn = _declaring("spawn")
    assert digest(spawn) == launch(env.python, {**declared, PROBE: "spawn"}).digest != digest(_declaring(None))


def test_an_infrastructure_fault_of_an_item_carries_the_workers_last_output(array_parent: Path) -> None:
    """An item the worker fails as infrastructure (an engine that did not start) names its and its child's output."""
    with open_backend_worker(PYTHON, FAKE_SPEC, {}, init={}, array_parent=array_parent) as client:
        faults = {"infrastructure_items": ["a"], "engine_log_lines": 200_000}
        [result] = client.run([{"id": "a", "inputs": {}}], {FAULT_KEY: faults})
    message = result["error"]["message"]
    assert "fake engine log on stdout" in message and "fake engine error on stderr" in message


def test_a_crash_after_much_output_still_reports_its_last_lines(array_parent: Path) -> None:
    """A worker that writes far more than a pipe buffer, then dies, reports the line it wrote last."""
    client = open_backend_worker(PYTHON, FAKE_SPEC, {}, init={}, array_parent=array_parent)
    with pytest.raises(WorkerLost) as lost:
        client.run([{"id": "a", "inputs": {}}], {FAULT_KEY: {"crash_after": 0, "crash_noise_bytes": 200_000}})
    client.close()
    assert "fake crash after 0 items" in "\n".join(lost.value.__notes__)
