"""`launch`: a launched process inherits the declared families of ambient variables, never the Python-path ones."""

import subprocess
import sys
from pathlib import Path

import pytest
from senselab_core.kernel.declare import BackendSpec, Env, reserved_variable
from senselab_core.runtime.launch import ISOLATED, OPT_OUTS, launch, launch_environment, worker_variables

pytestmark = pytest.mark.logic

FAMILIES, NEVER = launch_environment()


def _member(family: str) -> str:
    found = FAMILIES[family]
    return min(found.names) if found.names else found.prefixes[0] + "SENSELAB_PROBE"


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_each_family_passes_and_only_recorded_ones_reach_the_digest(
    family: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A variable of each family reaches the process; it changes the digest exactly when its family is recorded."""
    name = _member(family)
    monkeypatch.delenv(name, raising=False)
    before = launch("/env/bin/python")
    monkeypatch.setenv(name, "senselab-probe")
    after = launch("/env/bin/python")
    assert after.variables[name] == "senselab-probe"
    assert (after.digest != before.digest) is FAMILIES[family].recorded
    assert name not in after.measured


def test_only_thread_counts_are_measured() -> None:
    """A measure holds the thread counts a launch sets; device selection is never measured."""
    assert FAMILIES["threads"].measured == {"OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"}
    assert not FAMILIES["gpu"].measured
    started = launch("/env/bin/python", {"CUDA_VISIBLE_DEVICES": "1", "OMP_NUM_THREADS": "4"})
    assert started.measured["OMP_NUM_THREADS"] == "4" and "CUDA_VISIBLE_DEVICES" not in started.measured


@pytest.mark.parametrize(
    "name", ["PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME", "PYTHONUSERBASE", "VIRTUAL_ENV", "CONDA_PREFIX", "OTHER_X"]
)
def test_python_path_and_unlisted_variables_never_pass(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The Python-path variables, and any variable no family names, never reach a launched process."""
    monkeypatch.setenv(name, "/caller")
    started = launch("/env/bin/python")
    assert started.variables.get(name) == ISOLATED.get(name)


def test_declared_variables_pass_and_are_recorded() -> None:
    """A backend's declared engine variables are set over the ambient ones and enter the digest."""
    plain, declared = launch("/env/bin/python"), launch("/env/bin/python", {"VLLM_USE_X": "1"})
    assert declared.variables["VLLM_USE_X"] == "1" and declared.digest != plain.digest


def test_a_worker_runs_isolated_with_no_import_path_of_the_caller() -> None:
    """Every worker runs `-I -m`; no launch carries the caller's import path."""
    assert launch("/env/bin/python").module("m", "a") == ["/env/bin/python", "-I", "-m", "m", "a"]


def _isolated(variables: dict[str, str]) -> BackendSpec:
    return BackendSpec(
        task="t.measure",
        name="b",
        version="1",
        stack="fake",
        env=Env.isolated("e"),
        devices=("cuda",),
        batch_invariant=True,
        worker="senselab_worker.fake",
        load_stub={},
        launch_variables=variables,
    )


def test_a_backends_declared_variables_reach_its_worker_and_its_launch_digest() -> None:
    """The worker of a backend runs with the profile's variables and its own; its own enter the launch digest."""
    spawn = _isolated({"VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
    given = worker_variables(spawn, {"HTTPS_PROXY": "http://proxy"})
    assert given == {"HTTPS_PROXY": "http://proxy", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
    started, plain = launch("/env/bin/python", given), launch("/env/bin/python", worker_variables(_isolated({}), {}))
    assert started.variables["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn" and started.digest != plain.digest


@pytest.mark.parametrize(
    "name",
    [
        "PATH",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "DYLD_INSERT_LIBRARIES",
        "PYTHONPATH",
        "PYTHONSAFEPATH",
        "PYTHONNOUSERSITE",
        "CONDA_PREFIX",
        "VIRTUAL_ENV",
    ],
)
def test_a_launch_refuses_a_declared_variable_that_undoes_its_isolation(name: str) -> None:
    """`launch` refuses, for any caller, a declared variable on the path, of the loader or of the isolation."""
    with pytest.raises(ValueError, match=name):
        launch("/env/bin/python", {name: "x"})


def test_the_reserved_names_cover_the_never_family_and_the_isolation_flags() -> None:
    """Every name the launch never passes, and every flag it sets, is reserved for a declaration too."""
    assert all(reserved_variable(name) for name in ISOLATED)
    assert all(reserved_variable(name) for name in NEVER.names)
    assert all(reserved_variable(prefix + "X") for prefix in NEVER.prefixes)


def test_a_launch_numbers_the_cards_by_pci_bus_whatever_the_ambient_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """`cuda:0` of a launched engine is the first card `nvidia-smi` lists; the order is in the digest."""
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    plain = launch(sys.executable)
    assert plain.variables["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    other = launch(sys.executable)
    assert other.variables["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID" and other.digest == plain.digest


def test_the_reports_turned_off_are_these() -> None:
    """Each value is the one its library reads as off."""
    assert OPT_OUTS == {
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "DO_NOT_TRACK": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "PYANNOTE_METRICS_ENABLED": "false",
        "OTEL_SDK_DISABLED": "true",
        "WANDB_ERROR_REPORTING": "false",
        "NO_ET": "1",
        "DISABLE_SAFETENSORS_CONVERSION": "true",
    }


@pytest.mark.parametrize("name", sorted(OPT_OUTS))
def test_every_launch_turns_usage_reports_off_whatever_the_user_set(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """An ambient value does not reach the process, a declared one is refused, and the digest is as without them."""
    plain = launch("/env/bin/python")
    monkeypatch.setenv(name, "0")
    started = launch("/env/bin/python")
    assert started.variables[name] == OPT_OUTS[name] and started.digest == plain.digest
    assert name not in started.measured
    with pytest.raises(ValueError, match=name):
        launch("/env/bin/python", {name: "0"})


HEADERS = """
import huggingface_hub
from huggingface_hub.utils import build_hf_headers

asked = []


def client():
    asked.append(1)
    raise OSError("no network in this test")


huggingface_hub.set_client_factory(client)
build_hf_headers(token=False)
print(len(asked))
"""
"""Prints how many times the hub client wanted a connection to build the headers of a request."""


@pytest.mark.parametrize(("removed", "wanted"), [((), "0"), (("HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK"), "1")])
def test_the_hub_client_of_a_worker_asks_for_no_list_of_agents(
    removed: tuple[str, ...], wanted: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It asks the Hub for one without the opt-outs."""
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    started = launch(sys.executable)
    env = {k: v for k, v in started.variables.items() if k not in removed}
    done = subprocess.run([sys.executable, "-I", "-c", HEADERS], env=env, capture_output=True, text=True, check=True)
    assert done.stdout.strip() == wanted
