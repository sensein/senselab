"""The packaged env license records: every locked package has one, and the provider refuses what it cannot cover."""

import importlib.util
import re
import sys
from pathlib import Path

import pytest
import senselab._api.declarations  # noqa: F401 - declares the backends
from senselab_core.kernel.declare import REGISTRY, Env
from senselab_core.runtime.licenses import HOST_ENV, lock_records_from, packaged_lock_records

ROOT = Path(__file__).resolve().parents[3]
LOCKS = ROOT / "packages/senselab/src/senselab/data/env_locks"
_spec = importlib.util.spec_from_file_location("check_licenses", ROOT / "scripts" / "check_licenses.py")
assert _spec and _spec.loader
lic = importlib.util.module_from_spec(_spec)
sys.modules["check_licenses"] = lic
_spec.loader.exec_module(lic)
LOCK_RECORDS = packaged_lock_records("senselab")
RECORDS = {"envs": lic.env_licenses(lic.ENV_LICENSES)}


@pytest.mark.contract
@pytest.mark.parametrize("env", sorted(p.stem for p in LOCKS.glob("*.txt")))
def test_every_locked_package_has_a_record_at_its_pinned_version(env: str) -> None:
    """A lock and its records cover the same packages at the same versions, so a bump without a re-read fails."""
    text = (LOCKS / f"{env}.txt").read_text()
    pins = lic.lock_pins(text)
    installed = _index_installed(text, pins, env)
    have = {n: e["version"] for n, e in RECORDS["envs"][env].items() if " bundles " not in n and n not in installed}
    assert have == pins


def _index_installed(text: str, pins: dict[str, str], env: str) -> set[str]:
    """The records of an env that its lock body does not pin: the header's torch pins and their CUDA wheels."""
    header = re.search(r"^# torch: (.*)$", text, re.MULTILINE)
    named = {p.partition("==")[0] for p in header[1].split()} if header and header[1] != "none" else set()
    return named | {n for n in RECORDS["envs"][env] if n not in pins and n.startswith(("nvidia-", "cuda-", "triton"))}


@pytest.mark.contract
def test_the_video_transformers_env_records_its_header_pins_and_the_cuda_wheels_they_pull_in() -> None:
    """Torch and torchvision are recorded at the header's versions, with the NVIDIA wheels of the cu128 install.

    The lock cannot pin those wheels: the builder installs them with torch from the PyTorch index, whose torch wheel
    names them, so their versions are those of the env the records were read from and only their presence is checked.
    """
    text = (LOCKS / "video-transformers.txt").read_text()
    found = re.search(r"^# torch: (.*)$", text, re.MULTILINE)
    assert found
    header = dict(pin.split("==") for pin in found[1].split())
    records = RECORDS["envs"]["video-transformers"]
    assert {n: records[n]["version"] for n in header} == header
    assert (
        "nvidia-cudnn-cu12" in records and records["nvidia-cudnn-cu12"]["expression"] == "LicenseRef-NVIDIA-Proprietary"
    )


@pytest.mark.contract
@pytest.mark.parametrize("env", sorted(p.name.removesuffix(".pixi.lock") for p in LOCKS.glob("*.pixi.lock")))
def test_every_conda_package_of_a_pixi_lock_has_a_record_at_its_locked_version(env: str) -> None:
    """A pixi lock and its records cover the same packages at the same versions and the licenses the lock declares."""
    pins = lic.conda_pins(LOCKS / f"{env}.pixi.lock")
    assert {n: (e["version"], e["expression"]) for n, e in RECORDS["envs"][env].items()} == pins


@pytest.mark.contract
def test_every_pixi_lock_has_its_manifest_beside_it() -> None:
    """A pixi env is installed against its manifest, so each lock has one."""
    assert all(p.with_name(p.name.removesuffix(".lock") + ".toml").is_file() for p in LOCKS.glob("*.pixi.lock"))


@pytest.mark.contract
@pytest.mark.parametrize(
    ("env", "packages"),
    [
        ("av", ["av"]),
        ("vllm-glimmer", ["av"]),
        ("opencv", ["av", "opencv-python-headless"]),
        ("body-pose", ["ai-edge-litert", "av", "onnxruntime", "opencv-python-headless"]),
        ("opencv-face", ["av", "opencv-python-headless"]),
        ("torch-face", ["av", "pillow"]),
        ("mediapipe-face", ["av", "mediapipe", "opencv-contrib-python"]),
        ("pyfeat", ["av", "h5py", "nvidia-nccl-cu13", "pillow", "scikit-learn", "xgboost"]),
    ],
)
def test_an_env_records_each_library_its_wheels_bundle(env: str, packages: list[str]) -> None:
    """The run-time records of an env hold every library those wheels bundle, so a run sees their licenses."""
    declared = {f"{p} bundles {lib}": r.expression for p in packages for lib, r in lic.load_policy().bundled[p].items()}
    bundled = {n: e["expression"] for n, e in RECORDS["envs"][env].items() if " bundles " in n}
    assert declared == {n: e for n, e in bundled.items() if n.partition(" bundles ")[0] in packages}


REFUSED = {("vllm-video", "torch"), ("vllm-glimmer", "torch")}
"""The records that the policy of their env does not allow yet."""


# Reads the `*.txt` locks only: the conda env `ffmpeg` (`*.pixi.lock`) has no entry in the policy and is left out.
@pytest.mark.contract
@pytest.mark.parametrize("env", sorted(p.stem for p in LOCKS.glob("*.txt")))
def test_the_policy_allows_each_record_of_an_env_and_says_the_same(env: str) -> None:
    """Each license is one that the env's entry of the policy allows, and the one the policy records by hand."""
    policy = lic.load_policy()
    refused, differ = set(), set()
    for name, held in RECORDS["envs"][env].items():
        package, _, library = name.partition(" bundles ")
        record = lic.Record(held["expression"], held["verified"]["how"], held["source"])
        if lic._judge(name, record, {lic.installer_of(env, policy)}, policy, bundled=bool(library)).problem:
            refused.add((env, name))
        by_hand = policy.bundled.get(package, {}).get(library) if library else policy.overrides.get(name)
        by_hand = by_hand or policy.manual.get(name)
        if by_hand and by_hand.expression.lower() != record.expression.lower():
            differ.add(name)
    assert refused == {r for r in REFUSED if r[0] == env}
    assert not differ


@pytest.mark.contract
def test_the_host_records_cover_the_root_lock_closure() -> None:
    """The host env records are the pins of the senselab closure in `uv.lock`, own packages apart, and vendored code."""
    have = {name: entry["version"] for name, entry in RECORDS["envs"][HOST_ENV].items()}
    vendored = {name: r["version"] for name, r in lic.vendored_records(lic.load_policy(), "").items()}
    assert have == lic.host_pins(ROOT / "uv.lock") | vendored


@pytest.mark.contract
def test_every_registered_backend_has_records_for_its_env() -> None:
    """Each backend in the registry resolves to an env with records, and the provider derives from them."""
    for task in REGISTRY.tasks():
        for backend in REGISTRY.backends(task.name):
            assert LOCK_RECORDS(backend), (task.name, backend.name)


@pytest.mark.logic
def test_the_provider_refuses_a_wrong_format_and_an_env_with_no_records() -> None:
    """A document of another format, or a backend whose env has no records, raises rather than passing empty."""
    with pytest.raises(ValueError, match="format"):
        lock_records_from("format: env-licenses@0\nenvs: {}\n")
    provider = lock_records_from("format: env-licenses@1.0\nenvs: {}\n")
    backend = next(b for t in REGISTRY.tasks() for b in REGISTRY.backends(t.name) if b.env == Env.host())
    with pytest.raises(ValueError, match="no license records for env 'host'"):
        provider(backend)
