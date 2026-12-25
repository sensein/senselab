"""The core-scope selector: a change confined to the senselab package skips the core tests beyond the lint shard."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.logic

REPO = Path(__file__).resolve().parents[4]
SCRIPTS = REPO / "scripts"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_load("limits_scope")
cs = _load("ci_scope")
ENV_LOCK = "packages/senselab/src/senselab/data/env_locks/inputs.yaml"
PHASE = "2x/phase-9"


def _git(repo: Path, *args: str) -> str:
    cmd = ["git", "-C", str(repo), "-c", "user.name=user", "-c", "user.email=user@example.invalid", *args]
    return subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60).stdout.strip()


def _commit(repo: Path, rel: str, text: str | None = None) -> str:
    (repo / rel).parent.mkdir(parents=True, exist_ok=True)
    (repo / rel).write_text(rel if text is None else text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", rel)
    return _git(repo, "rev-parse", "HEAD")


def _repo(tmp_path: Path) -> Path:
    """A tree whose one core test names a senselab data file, with an `origin` holding the phase branch and 2.x."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "2x/phase-9")
    _commit(repo, "packages/senselab-core/tests/runtime/envs_test.py", f"LOCK = 'x/{ENV_LOCK}'\n")
    remote = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True, timeout=60)
    _git(repo, "remote", "add", "origin", str(remote))
    for name in ("2x/phase-9", "2.x"):
        _git(repo, "push", "-q", "origin", f"HEAD:refs/heads/{name}")
    _git(repo, "fetch", "-q", "origin")
    _git(repo, "checkout", "-q", "-b", "2x/task")
    return repo


@pytest.mark.parametrize(
    ("changed", "runs"),
    [
        (["packages/senselab/src/senselab/audio/x.py", "packages/senselab/tests/x_test.py"], False),
        (["packages/senselab/src/senselab/x.py", "packages/senselab-core/src/senselab_core/x.py"], True),
        (["packages/senselab/src/senselab/x.py", "uv.lock"], True),
        (["packages/senselabx/y.py"], True),
        ([ENV_LOCK], True),
        (["packages/senselab/src/senselab/data/env_locks/other.txt"], False),
        ([], False),
    ],
    ids=["senselab-only", "with-core", "with-lock", "prefix-lookalike", "named-by-a-core-test", "unnamed-data", "none"],
)
def test_core_runs_unless_every_change_is_in_senselab_and_unnamed_by_a_core_test(
    changed: list[str], runs: bool
) -> None:
    """A path outside ``packages/senselab/``, or one a core or worker test names, runs the core tests."""
    assert cs.needs_core(changed, frozenset({ENV_LOCK})) is runs


def test_the_named_paths_are_the_senselab_path_literals_of_the_core_and_worker_tests() -> None:
    """The real tree's core tests name the env-lock inputs; the senselab package's own tests are not read."""
    named = cs.named_paths(REPO)
    assert ENV_LOCK in named
    assert all(path.startswith("packages/senselab/") for path in named)


def test_lint_tests_prose_and_the_bare_prefix_name_nothing(tmp_path: Path) -> None:
    """The lint shard runs on every change, so its literals are not read; neither is prose or the package root."""
    repo = _repo(tmp_path)
    _commit(repo, "packages/senselab-core/tests/lint/x_test.py", "A = 'packages/senselab/src/senselab/x.py'\n")
    _commit(
        repo,
        "packages/senselab-worker/tests/y_test.py",
        "'''Not packages/senselab/ here.'''\nB = 'packages/senselab/'\n",
    )
    assert cs.named_paths(repo) == {ENV_LOCK}


def test_a_pull_request_compares_with_its_merge_base_on_the_base_branch(tmp_path: Path) -> None:
    """A senselab-only PR skips; a later core change on the same branch runs."""
    repo = _repo(tmp_path)
    _commit(repo, "packages/senselab/src/senselab/x.py")
    assert not cs.core_runs(cs.Event("pull_request", "1/merge", "2x/phase-9"), repo, PHASE)
    _commit(repo, "packages/senselab-core/src/senselab_core/x.py")
    assert cs.core_runs(cs.Event("pull_request", "1/merge", "2x/phase-9"), repo, PHASE)


def test_a_push_compares_with_its_previous_head_or_else_with_the_phase_branch(tmp_path: Path) -> None:
    """A task-branch push diffs against `before`; a new branch against its merge base with the phase branch."""
    repo = _repo(tmp_path)
    first = _commit(repo, "packages/senselab-worker/src/senselab_worker/x.py")
    _commit(repo, "packages/senselab/src/senselab/x.py")
    assert not cs.core_runs(cs.Event("push", "2x/task", before=first), repo, PHASE)
    assert cs.core_runs(cs.Event("push", "2x/task", before="0" * 40), repo, PHASE)
    _git(repo, "checkout", "-q", "-b", "2x/other", "origin/2x/phase-9")
    _commit(repo, "packages/senselab/tests/y_test.py")
    assert not cs.core_runs(cs.Event("push", "2x/other", before="0" * 40), repo, PHASE)


@pytest.mark.parametrize(
    ("event", "ref_name", "called"),
    [("push", "2x/phase-9", ""), ("push", "2.x", ""), ("workflow_dispatch", "2x/task", ""), ("push", "2x/task", "abc")],
    ids=["phase-push", "integration-push", "dispatch", "called-with-ref"],
)
def test_the_phase_and_integration_pushes_a_call_and_a_dispatch_always_run(
    tmp_path: Path, event: str, ref_name: str, called: str
) -> None:
    """The safety net: these run core whatever changed."""
    repo = _repo(tmp_path)
    before = _git(repo, "rev-parse", "HEAD")
    _commit(repo, "packages/senselab/src/senselab/x.py")
    assert cs.core_runs(cs.Event(event, ref_name, before=before, called_ref=called), repo, PHASE)


def test_the_command_line_prints_the_output_line(tmp_path: Path) -> None:
    """The script reads the event from the environment and the phase branch from `origin`."""
    repo = _repo(tmp_path)
    _commit(repo, "packages/senselab/src/senselab/x.py")
    env = {
        **os.environ,
        "GITHUB_EVENT_NAME": "pull_request",
        "GITHUB_REF_NAME": "1/merge",
        "BASE_REF": "2x/phase-9",
        "BEFORE": "",
        "CALLED_REF": "",
    }
    done = subprocess.run(
        [sys.executable, str(SCRIPTS / "ci_scope.py"), "--root", str(repo)],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.stdout.strip() == "core=false"
