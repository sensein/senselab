"""The core-scope selector: a senselab-only change skips the execution shards only while nothing they run reads it."""

import importlib.util
import os
import shlex
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

pytestmark = pytest.mark.logic

REPO = Path(__file__).resolve().parents[4]
SCRIPTS = REPO / "scripts"
WORKFLOW = REPO / ".github" / "workflows" / "2x-tests.yaml"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_load("limits_scope")
cs = _load("ci_scope")
PHASE = "2x/phase-9"
EXECUTION = "packages/senselab-core/tests/runtime/execution"
HERE = f"{EXECUTION}/x_test.py"
ROOT_FINDER = 'next(p for p in Path(__file__).resolve().parents if p.name == "packages")'


@pytest.mark.parametrize(
    ("changed", "runs"),
    [
        (["packages/senselab/src/senselab/audio/x.py", "packages/senselab/tests/x_test.py"], False),
        (["packages/senselab/src/senselab/x.py", "packages/senselab-core/src/senselab_core/x.py"], True),
        (["packages/senselab/src/senselab/x.py", "uv.lock"], True),
        (["packages/senselabx/y.py"], True),
        ([], False),
    ],
    ids=["senselab-only", "with-core", "with-lock", "prefix-lookalike", "none"],
)
def test_core_runs_on_any_change_outside_the_senselab_package(changed: list[str], runs: bool) -> None:
    """Only a change confined to ``packages/senselab/`` may skip the execution shards."""
    assert cs.needs_core(changed) is runs


@pytest.mark.parametrize(
    "source",
    [
        'X = "packages/senselab/src/senselab/data/x.yaml"\n',
        'X = "packages/senselab"\n',
        'def f(name):\n    return f"packages/{name}/src"\n',
        'from pathlib import Path\nX = Path(__file__).resolve().parents[5] / "packages" / "senselab" / "src"\n',
        f'from pathlib import Path\nP = {ROOT_FINDER}\nFILES = sorted(P.glob("*/src/**/*.py"))\n',
        'from pathlib import Path\nROOT = Path(__file__).parents[5]\nFILES = list(ROOT.rglob("*.py"))\n',
        'from pathlib import Path\nROOT = Path(__file__).parents[5]\nX = (ROOT / "packages").glob("*")\n',
        'from pathlib import Path\nROOT = Path(__file__).parents[5]\nX = ROOT.joinpath("packages", "senselab")\n',
        'import importlib.resources\nX = importlib.resources.files("senselab.data")\n',
        "import senselab\n",
        "from senselab.audio import x\n",
    ],
    ids=[
        "literal",
        "package-root-literal",
        "f-string-head",
        "joined-parts",
        "root-finder-walk",
        "repo-root-walk",
        "packages-glob",
        "joinpath",
        "resources",
        "import",
        "from-import",
    ],
)
def test_every_way_a_file_reaches_the_senselab_tree_is_found(source: str) -> None:
    """Literals, joined parts, walks from the repository or ``packages/``, resources and imports are reads."""
    assert cs.senselab_reads(source, HERE)


@pytest.mark.parametrize(
    "source",
    [
        f'from pathlib import Path\nX = {ROOT_FINDER} / "senselab-core/tests/data/x.yaml"\n',
        f'from pathlib import Path\nX = (\n    {ROOT_FINDER}\n    / "senselab-core/tests/data/x.yaml"\n)\n',
        'from pathlib import Path\nROOT = Path(__file__).parents[5]\nX = ROOT / "benchmarks" / "x.yaml"\n',
        'from pathlib import Path\nROOT = Path(__file__).parents[5]\nX = ROOT / "packages" / "senselab-core" / "x"\n',
        'X = "packages/senselab-core/tests/data"\n',
        '"""Reads nothing under packages/senselab/."""\n',
        'from pathlib import Path\nX = Path(__file__).parents[1] / "data"\n',
        'import logging\nLOG = logging.getLogger("senselab")\n',
        'def f(tmp_path):\n    return tmp_path / "senselab"\n',
    ],
    ids=[
        "core-data",
        "core-data-wrapped",
        "repo-benchmarks",
        "repo-core",
        "core-literal",
        "docstring",
        "own-directory",
        "logger-name",
        "tmp-dir-name",
    ],
)
def test_a_path_that_resolves_outside_the_senselab_tree_is_not_a_read(source: str) -> None:
    """A walk that names another package or top-level directory, or prose, reads nothing of senselab."""
    assert cs.senselab_reads(source, HERE) == []


def _write(root: Path, rel: str, text: str = "") -> None:
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_text(text)


def _tree(root: Path) -> None:
    """Execution tests importing a src module, a backend loaded by name, conftests, and a test outside execution."""
    _write(root, "packages/conftest.py")
    _write(root, "packages/senselab-core/src/senselab_core/__init__.py")
    _write(root, "packages/senselab-core/src/senselab_core/used.py")
    _write(root, "packages/senselab-core/src/senselab_core/unused.py")
    _write(root, "packages/senselab-core/tests/runtime/conftest.py")
    _write(root, "packages/senselab-core/tests/runtime/backends/named_backend_fixture.py")
    _write(root, "packages/senselab-core/tests/runtime/other_test.py")
    _write(root, "packages/senselab-core/tests/lint/x_test.py")
    _write(root, f"{EXECUTION}/a_test.py", "from senselab_core import used\nimport helper_fixture\n")
    _write(root, f"{EXECUTION}/helper_fixture.py")


def test_the_execution_reach_is_its_tests_their_imports_conftests_backends_and_all_core_and_worker_source(
    tmp_path: Path,
) -> None:
    """What the execution shards run; the other and lint shards run on every change, so their tests are not in it."""
    _tree(tmp_path)
    assert cs.execution_reach(tmp_path) == {
        "packages/conftest.py",
        "packages/senselab-core/src/senselab_core/__init__.py",
        "packages/senselab-core/src/senselab_core/used.py",
        "packages/senselab-core/src/senselab_core/unused.py",
        "packages/senselab-core/tests/runtime/conftest.py",
        "packages/senselab-core/tests/runtime/backends/named_backend_fixture.py",
        f"{EXECUTION}/a_test.py",
        f"{EXECUTION}/helper_fixture.py",
    }


def test_an_unlisted_reader_in_the_reach_is_found_and_a_listed_one_is_not(tmp_path: Path) -> None:
    """A reader outside `READERS` is reported; a reader outside the reach is not."""
    _tree(tmp_path)
    _write(tmp_path, f"{EXECUTION}/helper_fixture.py", 'X = "packages/senselab/src/x.yaml"\n')
    _write(tmp_path, "packages/senselab-core/tests/runtime/other_test.py", 'X = "packages/senselab/src/x.yaml"\n')
    assert [path for path, _line in cs.unlisted_readers(tmp_path)] == [f"{EXECUTION}/helper_fixture.py"]
    assert cs.unlisted_readers(tmp_path, readers=frozenset({f"{EXECUTION}/helper_fixture.py"})) == []


def test_no_file_the_execution_shards_run_reads_the_senselab_tree_unless_listed() -> None:
    """The guard that lets a senselab-only change skip the execution shards: it runs in the lint shard, every time."""
    assert cs.unlisted_readers(REPO) == []


def _core_marker() -> str:
    """The ``-m`` expression of the core shards (one for all, which ci_tiers_test checks)."""
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["core"]["steps"]
    argv = shlex.split(next(str(s["run"]) for s in steps if s.get("if") == "matrix.shard == 'lint'"))
    return argv[argv.index("-m") + 1]


@pytest.mark.parametrize("reader", sorted(cs.READERS))
def test_every_listed_reader_is_a_reader_in_the_reach_that_no_core_shard_selects(reader: str) -> None:
    """A listed file still reads senselab and is reached; its tests carry no tier the core shards select."""
    assert reader in cs.execution_reach(REPO)
    assert cs.senselab_reads((REPO / reader).read_text(), reader)
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            "-m",
            _core_marker(),
            reader,
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 5, done.stdout[-2000:]


def _git(repo: Path, *args: str) -> str:
    cmd = ["git", "-C", str(repo), "-c", "user.name=user", "-c", "user.email=user@example.invalid", *args]
    return subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60).stdout.strip()


def _commit(repo: Path, rel: str, text: str | None = None) -> str:
    _write(repo, rel, rel if text is None else text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", rel)
    return _git(repo, "rev-parse", "HEAD")


def _repo(tmp_path: Path) -> Path:
    """The planted tree, with an `origin` holding the phase branch and 2.x, checked out on a task branch."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _tree(repo)
    _git(repo, "init", "-q", "-b", PHASE)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "tree")
    remote = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True, timeout=60)
    _git(repo, "remote", "add", "origin", str(remote))
    for name in (PHASE, "2.x"):
        _git(repo, "push", "-q", "origin", f"HEAD:refs/heads/{name}")
    _git(repo, "fetch", "-q", "origin")
    _git(repo, "checkout", "-q", "-b", "2x/task")
    return repo


def test_a_pull_request_and_a_push_of_the_same_commit_compute_one_scope(tmp_path: Path) -> None:
    """Both compare with the merge base on the phase branch: a core change earlier on the branch still runs core."""
    repo = _repo(tmp_path)
    _commit(repo, "packages/senselab/src/senselab/x.py")
    assert not cs.core_runs(cs.Event("pull_request", "1/merge", PHASE), repo, PHASE)
    assert not cs.core_runs(cs.Event("push", "2x/task"), repo, PHASE)
    _commit(repo, "packages/senselab-core/src/senselab_core/x.py")
    _commit(repo, "packages/senselab/src/senselab/y.py")
    assert cs.core_runs(cs.Event("pull_request", "1/merge", PHASE), repo, PHASE)
    assert cs.core_runs(cs.Event("push", "2x/task"), repo, PHASE)


def test_an_unlisted_reader_runs_core_on_a_senselab_only_change(tmp_path: Path) -> None:
    """The scope fails closed: a reader the lint guard has not yet refused still runs every shard."""
    repo = _repo(tmp_path)
    _commit(repo, f"{EXECUTION}/helper_fixture.py", 'X = "packages/senselab/src/x.yaml"\n')
    _git(repo, "push", "-q", "origin", f"HEAD:refs/heads/{PHASE}")
    _git(repo, "fetch", "-q", "origin")
    _commit(repo, "packages/senselab/src/x.yaml")
    assert cs.core_runs(cs.Event("pull_request", "1/merge", PHASE), repo, PHASE)


@pytest.mark.parametrize(
    ("event", "ref_name", "called"),
    [
        ("push", PHASE, ""),
        ("push", "2x/phase-10", ""),
        ("push", "2.x", ""),
        ("workflow_dispatch", "2x/task", ""),
        ("push", "2x/task", "abc"),
    ],
    ids=["phase-push", "any-phase-push", "integration-push", "dispatch", "called-with-ref"],
)
def test_phase_and_integration_pushes_a_call_and_a_dispatch_always_run(
    tmp_path: Path, event: str, ref_name: str, called: str
) -> None:
    """The safety net: these run core whatever changed, and every `2x/phase-<N>` counts, not only the highest."""
    repo = _repo(tmp_path)
    _commit(repo, "packages/senselab/src/senselab/x.py")
    assert cs.core_runs(cs.Event(event, ref_name, called_ref=called), repo, PHASE)


def test_the_command_line_prints_the_output_line(tmp_path: Path) -> None:
    """The script reads the event from the environment and the phase branch from `origin`."""
    repo = _repo(tmp_path)
    _commit(repo, "packages/senselab/src/senselab/x.py")
    env = {**os.environ, "GITHUB_EVENT_NAME": "pull_request", "GITHUB_REF_NAME": "1/merge", "BASE_REF": PHASE}
    env["CALLED_REF"] = ""
    done = subprocess.run(
        [sys.executable, str(SCRIPTS / "ci_scope.py"), "--root", str(repo)],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.stdout.strip() == "core=false"
