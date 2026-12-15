"""The packaged env grouping: backends resolve to their group's lock, and every lock is of the group it is named for."""

import os
import sys
from pathlib import Path

import pytest
from senselab._api import packaged
from senselab_core.kernel.declare import BackendSpec
from senselab_core.runtime.envs import (
    LOCK_DIGEST_TAG,
    EnvGrouping,
    EnvLockError,
    grouped_inputs,
    lock_digest,
    lock_identity_digest,
    read_lock_inputs,
)
from senselab_core.runtime.licenses import lock_records_from
from senselab_core.runtime.profiles import ExecutionProfile

DATA = Path(packaged.__file__).resolve().parents[1] / "data"
INPUTS = read_lock_inputs(DATA / "env_locks" / "inputs.yaml")
SHARED = EnvGrouping.parse("format: env-grouping@1\ngroups:\n- {name: speech, envs: [pyannote, speechbrain]}\n")


def _isolated_backends() -> list[BackendSpec]:
    registry = packaged.PACKAGED.registry
    return [b for t in registry.tasks() for b in registry.backends(t.name) if b.env.kind != "host"]


@pytest.mark.contract
def test_backend_env_resolves_to_group() -> None:
    """A backend of a grouped env is built from the group's lock; the others keep their own."""
    backends = _isolated_backends()
    for backend in backends:
        expected = "speech.txt" if backend.env.name in ("pyannote", "speechbrain") else f"{backend.env.name}.txt"
        assert packaged.env_lock(backend, grouping=SHARED).name == expected
    assert any(b.env.name == "speechbrain" for b in backends)


def _fake_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Put a `uv` on PATH that builds no env and downloads nothing."""
    fixture = Path(__file__).resolve().parents[2] / "senselab-core/tests/runtime/fake_uv_fixture.py"
    shim = tmp_path / "bin" / "uv"
    shim.parent.mkdir()
    shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fixture}" "$@"\n')
    shim.chmod(0o755)
    monkeypatch.setenv("PATH", f"{shim.parent}{os.pathsep}{os.environ['PATH']}")


def _profile(tmp_path: Path) -> ExecutionProfile:
    roots = {"isolated": str(tmp_path / "isolated"), "server": str(tmp_path / "server")}
    return ExecutionProfile.load("laptop", {"env_roots": roots})


@pytest.mark.contract
def test_two_members_of_one_group_open_one_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Members of a group are built once, from one overlay of their worker modules, so one interpreter serves both."""
    _fake_uv(tmp_path, monkeypatch)
    grouping = EnvGrouping.parse("format: env-grouping@1\ngroups:\n- {name: pyannote, envs: [pyannote, speechbrain]}\n")
    one, two = (next(b for b in _isolated_backends() if b.env.name == n) for n in ("pyannote", "speechbrain"))
    assert one.worker_sources and two.worker_sources and one.worker_sources != two.worker_sources
    profile = _profile(tmp_path)
    first = packaged.open_env(one, profile, "cpu", grouping=grouping)
    second = packaged.open_env(two, profile, "cpu", grouping=grouping)
    assert first.python == second.python and first.lock_sha == second.lock_sha and first.group == "pyannote"
    assert packaged.is_built(two, profile, "cpu", grouping=grouping)
    read = packaged.read_env(two, profile, "cpu", grouping=grouping)
    assert read is not None and read.python == first.python
    assert len([d for d in (tmp_path / "isolated").glob("pyannote-*-*") if d.is_dir()]) == 1
    for module in (one.worker_sources, two.worker_sources):
        assert all(
            (Path(first.python).parents[1] / "lib").glob(f"python*/site-packages/{m.replace('.', '/')}.py")
            for m in module
        )


@pytest.mark.contract
def test_a_group_mixing_isolated_and_server_envs_is_refused() -> None:
    """One lock builds one kind of env, so a group of an isolated env and an engine's is refused."""
    mixed = EnvGrouping.parse("format: env-grouping@1\ngroups:\n- {name: pyannote, envs: [pyannote, vllm-server]}\n")
    backend = next(b for b in _isolated_backends() if b.env.name == "pyannote")
    with pytest.raises(EnvLockError, match="more than one env kind"):
        packaged.env_lock(backend, grouping=mixed)


@pytest.mark.contract
def test_group_lock_covers_every_member_requirement() -> None:
    """Each env's group lock is compiled from inputs holding every requirement of the env, and none is stale."""
    grouping = packaged.GROUPING
    locks = grouped_inputs(INPUTS, grouping)
    for name, inputs in INPUTS.items():
        assert set(inputs.requirements) <= set(locks[grouping.group_of(name)].requirements), name
    for group, wanted in locks.items():
        found = lock_identity_digest(DATA / "env_locks" / f"{group}.txt")
        assert found == (LOCK_DIGEST_TAG, lock_digest(wanted)), group
    assert {p.stem for p in (DATA / "env_locks").glob("*.txt")} == set(locks)
    merged = grouped_inputs(INPUTS, SHARED)["speech"]
    assert set(merged.requirements) >= {*INPUTS["pyannote"].requirements, *INPUTS["speechbrain"].requirements}


@pytest.mark.contract
def test_every_group_member_has_lock_inputs() -> None:
    """The adopted grouping names only envs `inputs.yaml` locks."""
    assert {m for members in packaged.GROUPING.groups.values() for m in members} <= set(INPUTS)


@pytest.mark.contract
def test_license_records_are_read_under_the_group_name() -> None:
    """A grouped backend's license records are the group's, as its lock is."""
    backend = next(b for b in _isolated_backends() if b.env.name == "speechbrain")
    provider = lock_records_from("format: env-licenses@1.0\nenvs:\n  speech: {}\n", SHARED.group_of)
    assert provider(backend) == {}
