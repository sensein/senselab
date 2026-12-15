"""The packaged env grouping: backends resolve to their group's lock, and every lock is of the group it is named for."""

from pathlib import Path

import pytest
from senselab._api import packaged
from senselab_core.kernel.declare import BackendSpec
from senselab_core.runtime.envs import (
    LOCK_DIGEST_TAG,
    EnvGrouping,
    grouped_inputs,
    lock_digest,
    lock_identity_digest,
    read_lock_inputs,
)
from senselab_core.runtime.licenses import lock_records_from

DATA = Path(packaged.__file__).resolve().parents[1] / "data"
INPUTS = read_lock_inputs(DATA / "env_locks" / "inputs.yaml")
SHARED = EnvGrouping.parse("format: env-grouping@1\ngroups:\n- {name: speech, envs: [pyannote, speechbrain]}\n")


def _isolated_backends() -> list[BackendSpec]:
    registry = packaged.PACKAGED.registry
    return [b for t in registry.tasks() for b in registry.backends(t.name) if b.env.kind != "host"]


@pytest.mark.contract
def test_backend_env_resolves_to_group(monkeypatch: pytest.MonkeyPatch) -> None:
    """A backend of a grouped env opens, checks and reads the group's lock; the others keep their own."""
    backends = _isolated_backends()
    own = {b.name: packaged.env_lock(b).name for b in backends}
    assert own == {b.name: f"{b.env.name}.txt" for b in backends}
    monkeypatch.setattr(packaged, "GROUPING", SHARED)
    for backend in backends:
        expected = "speech.txt" if backend.env.name in ("pyannote", "speechbrain") else f"{backend.env.name}.txt"
        assert packaged.env_lock(backend).name == expected
    assert any(b.env.name in ("pyannote", "speechbrain") for b in backends)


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
