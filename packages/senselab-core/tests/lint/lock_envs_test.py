"""`scripts/lock_envs.py --check`: a lock is of its group's inputs, and a lock of no group is refused."""

import importlib.util
import sys
from pathlib import Path

import pytest
from senselab_core.runtime.envs import LOCK_DIGEST_TAG, EnvGrouping, grouped_inputs, lock_digest, read_lock_inputs

pytestmark = pytest.mark.logic

_SCRIPT = Path(__file__).resolve().parents[4] / "scripts" / "lock_envs.py"
_spec = importlib.util.spec_from_file_location("lock_envs", _SCRIPT)
assert _spec and _spec.loader
le = importlib.util.module_from_spec(_spec)
sys.modules["lock_envs"] = le
_spec.loader.exec_module(le)

INPUTS = """format: env-lock-inputs@2.0
quarantine: []
base_requirements: [numpy]
envs:
  a: {python: '3.12', exclude_newer: '2026-10-02T00:00:00Z', requirements: [x]}
  b: {python: '3.12', exclude_newer: '2026-10-02T00:00:00Z', requirements: [y]}
  c: {python: '3.12', exclude_newer: '2026-10-02T00:00:00Z', requirements: [z]}
"""
GROUPS = "format: env-grouping@1\ngroups:\n- {name: ab, envs: [a, b]}\n"


def _tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, grouping: str) -> Path:
    locks = tmp_path / "env_locks"
    locks.mkdir()
    (locks / "inputs.yaml").write_text(INPUTS)
    (tmp_path / "env_grouping.yaml").write_text(grouping)
    monkeypatch.setattr(le, "LOCK_DIR", locks)
    monkeypatch.setattr(le, "GROUPING", tmp_path / "env_grouping.yaml")
    wanted = grouped_inputs(read_lock_inputs(locks / "inputs.yaml"), EnvGrouping.parse(grouping))
    for name, inputs in wanted.items():
        (locks / f"{name}.txt").write_text(f"# identity-digest: {LOCK_DIGEST_TAG} {lock_digest(inputs)}\n")
    return locks


def test_check_passes_when_each_lock_is_of_its_group(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One lock per group and per ungrouped env, each of its own inputs' digest, passes."""
    _tree(tmp_path, monkeypatch, GROUPS)
    assert le.main(["--check"]) == 0


def test_check_refuses_a_lock_of_no_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A member's own lock left beside its group's is an orphan, and a group lock of other inputs is stale."""
    locks = _tree(tmp_path, monkeypatch, GROUPS)
    (locks / "a.txt").write_text((locks / "ab.txt").read_text())
    assert le.main(["--check"]) == 1
    assert "ORPHAN  a" in capsys.readouterr().out
    (locks / "ab.txt").write_text(f"# identity-digest: {LOCK_DIGEST_TAG} {'0' * 64}\n")
    assert le.main(["--check", "ab"]) == 1


def test_a_group_that_cannot_share_an_env_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Members on another Python fail before any lock is read."""
    locks = _tree(tmp_path, monkeypatch, GROUPS)
    (locks / "inputs.yaml").write_text(INPUTS.replace("b: {python: '3.12'", "b: {python: '3.13'"))
    assert le.main(["--check"]) == 2


@pytest.mark.parametrize(
    "path", ["/var/folders/ab/cd/T/env-lock-x-1/", "/tmp/env-lock-x-1/", "/" + "home/u/t/", "/" + "Users/u/t/"]
)
def test_a_compile_directory_is_not_written_into_a_lock(path: str) -> None:
    """The `-r` and `-c` annotations of a compiled body name their files, not the directory they were compiled in."""
    body = f"a==1\n    # via -r {path}requirements.in\nb==2\n    #   -c {path}constraints.txt\n"
    assert le.without_compile_paths(body) == "a==1\n    # via -r requirements.in\nb==2\n    #   -c constraints.txt\n"
    assert le.without_compile_paths("c==3\n") == "c==3\n"
