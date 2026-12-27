"""The packaged env grouping: backends resolve to their group's lock, and every lock is of the group it is named for."""

import os
import re
import sys
from pathlib import Path
from typing import Any

import pytest
from senselab._api import packaged
from senselab_core.kernel.declare import BackendSpec, Registry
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
PIXI_ENVS = frozenset(p.name.removesuffix(".pixi.lock") for p in (DATA / "env_locks").glob("*.pixi.lock"))
SHARED = EnvGrouping.parse("format: env-grouping@1\ngroups:\n- {name: speech, envs: [pyannote, speechbrain]}\n")


def _isolated_backends() -> list[BackendSpec]:
    registry = packaged.PACKAGED.registry
    return [b for t in registry.tasks() for b in registry.backends(t.name) if b.env.kind != "host"]


@pytest.mark.contract
def test_backend_env_resolves_to_group() -> None:
    """A backend of a grouped env is built from the group's lock; the others keep their own."""
    backends = _isolated_backends()
    for backend in backends:
        suffix = ".pixi.lock" if backend.env.name in PIXI_ENVS else ".txt"
        name = "speech" if backend.env.name in ("pyannote", "speechbrain") else backend.env.name
        assert packaged.env_lock(backend, grouping=SHARED).name == f"{name}{suffix}"
    assert any(b.env.name == "speechbrain" for b in backends)


def _fake_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Put a `uv` on PATH that builds no env and downloads nothing."""
    fixture = Path(__file__).resolve().parents[2] / "senselab-core/tests/runtime/fake_uv_fixture.py"
    shim = tmp_path / "bin" / "uv"
    shim.parent.mkdir()
    shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fixture}" "$@"\n')
    shim.chmod(0o755)
    monkeypatch.setenv("PATH", f"{shim.parent}{os.pathsep}{os.environ['PATH']}")


def _profile(tmp_path: Path, **substrate: object) -> ExecutionProfile:
    roots = {"isolated": str(tmp_path / "isolated"), "server": str(tmp_path / "server")}
    return ExecutionProfile.load("laptop", {"env_roots": roots, "substrate": substrate})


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
        site = Path(first.python).parents[1] / "lib"
        assert all(list(site.glob(f"python*/site-packages/{m.replace('.', '/')}.py")) for m in module)


@pytest.mark.contract
@pytest.mark.parametrize(
    "substrate",
    [{"kind": "local"}, {"kind": "slurm", "commands": {"timeout_s": 60, "attempts": 3, "retry_first_s": 0.5}}],
    ids=lambda s: s["kind"],
)
def test_planning_and_running_try_the_interpreter_only_where_the_workers_run(
    substrate: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Workers on this host need a build that runs here; for those of a cluster the build that is there is used."""
    _fake_uv(tmp_path, monkeypatch)
    profile = _profile(tmp_path, **substrate)
    backend = next(b for b in _isolated_backends() if b.env.name == "pyannote")
    first = Path(packaged.open_env(backend, profile, "cpu").python)
    assert packaged.is_built(backend, profile, "cpu")
    first.unlink()
    first.symlink_to(tmp_path / "gone")
    used = substrate["kind"] == "slurm"
    read = packaged.read_env(backend, profile, "cpu")
    assert packaged.is_built(backend, profile, "cpu") == (read is not None) == used
    assert (packaged.open_env(backend, profile, "cpu").python == str(first)) == used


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


@pytest.mark.contract
def test_every_backend_resolves_a_lock_under_the_packaged_grouping() -> None:
    """Every backend has a lock under the adopted grouping, so no group mixes env kinds or declares a module twice."""
    for backend in _isolated_backends():
        assert packaged.env_lock(backend).is_file(), backend.name


@pytest.mark.contract
def test_backends_of_one_name_in_two_tasks_share_one_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Backend names recur across tasks, so two `transformers` backends of one env get one overlay and one build."""
    _fake_uv(tmp_path, monkeypatch)
    source = packaged.PACKAGED.registry
    first = next(b for b in source.backends("text.pii_spans") if b.name == "transformers")
    other_task = source.spec("audio.embeddings")
    extra = tmp_path / "extra_worker.py"
    extra.write_text("")
    second = first.model_copy(
        update={"task": other_task.name, "worker_sources": {**first.worker_sources, "extra_worker": str(extra)}}
    )
    registry = Registry()
    registry.add_task(source.spec("text.pii_spans"))
    registry.add_task(other_task)
    registry.add_backend(first)
    registry.add_backend(second)
    profile = _profile(tmp_path)
    one = packaged.open_env(first, profile, "cpu", registry=registry)
    two = packaged.open_env(second, profile, "cpu", registry=registry)
    assert one.python == two.python
    assert len([d for d in (tmp_path / "isolated").glob("pii-spans-*-*") if d.is_dir()]) == 1


QUARANTINED = ("2.6.2", "2.6.3")
"""The releases of the two Lightning packages that PyPI pulled as malware."""


@pytest.mark.contract
def test_no_lock_pins_a_quarantined_lightning_release() -> None:
    """No env lock holds a Lightning package at a quarantined release; the nemo lock holds both packages."""
    pinned: dict[str, dict[str, str]] = {}
    for lock in sorted((DATA / "env_locks").glob("*.txt")):
        found = re.findall(r"^(lightning|pytorch-lightning)==(\S+) ", lock.read_text("utf-8"), re.MULTILINE)
        for name, version in found:
            pinned.setdefault(lock.stem, {})[name] = version
    assert set(pinned["nemo"]) == {"lightning", "pytorch-lightning"}
    assert [(env, n, v) for env, held in pinned.items() for n, v in held.items() if v in QUARANTINED] == []
    assert set(INPUTS["nemo"].quarantined) == {f"{p}!={QUARANTINED[0]},!={QUARANTINED[1]}" for p in pinned["nemo"]}


@pytest.mark.contract
def test_no_lock_names_a_machine_path() -> None:
    """A lock names no directory of the machine that compiled it."""
    for lock in sorted((DATA / "env_locks").glob("*.txt")):
        text = lock.read_text("utf-8")
        assert [p for p in ("/var/folders", "/Users/", "/home/", "/tmp/") if p in text] == [], lock.name
