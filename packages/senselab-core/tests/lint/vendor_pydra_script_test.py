"""The refresh script and the three checks of the vendored pydra, against a fixture remote (no network)."""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.contract

REPO = Path(__file__).resolve().parents[4]


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


pr = _load("pydra_rewrite")
check = _load("check_vendored_pydra")
vp = _load("vendor_pydra")

UPSTREAM = {
    "pydra/engine/__init__.py": "",
    "pydra/engine/run.py": '"""Run."""\nfrom pydra.utils import helper\n\nARGV = ["-m", "pydra.engine.run"]\n',
    "pydra/engine/tests/test_run.py": "import pydra\n",
    "pydra/utils/__init__.py": "",
    "pydra/utils/helper.py": "X = 1\n",
    "pydra/schema/context.jsonld": '{"pydra": 1}\n',
    "LICENSE": "Apache License 2.0\n",
    "pyproject.toml": '[project]\nname = "pydra"\nrequires-python = ">=3.11"\ndependencies = ["attrs >=24.2.0"]\n',
}
CORE = '[project]\nname = "senselab-core"\n\n[project.optional-dependencies]\npydra = ["pydra"]\n'


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, check=True, text=True).stdout.strip()


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def remote(tmp_path: Path) -> dict[str, str]:
    """A pydra remote: ``base`` tagged, ``cut`` on ``integration/senselab-r1``, ``off`` on a feature branch only."""
    repo = tmp_path / "pydra"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    for path, text in UPSTREAM.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)
    base = _commit(repo, "base")
    _git(repo, "tag", "v1.0a1")
    _git(repo, "checkout", "-q", "-b", "integration/senselab-r1")
    (repo / "pydra/utils/helper.py").write_text("X = 2\n")
    cut = _commit(repo, "cut")
    _git(repo, "checkout", "-q", "-b", "feature", "main")
    (repo / "pydra/utils/helper.py").write_text("X = 3\n")
    off = _commit(repo, "off")
    return {"url": str(repo), "base": base, "cut": cut, "off": off}


@pytest.fixture
def senselab(tmp_path: Path) -> Path:
    """A senselab checkout holding the rewrite and senselab-core's pyproject."""
    root = tmp_path / "senselab"
    (root / "scripts").mkdir(parents=True)
    shutil.copy(REPO / check.REWRITE, root / check.REWRITE)
    (root / vp.CORE_PYPROJECT).parent.mkdir(parents=True)
    (root / vp.CORE_PYPROJECT).write_text(CORE)
    _git(root, "init", "-q", "-b", "main")
    _commit(root, "start")
    return root


def test_script_refuses_commit_off_integration(remote: dict[str, str], senselab: Path) -> None:
    """A commit reachable from no integration branch is refused and nothing is written."""
    with pytest.raises(vp.NotOnIntegration):
        vp.vendor(remote["off"], root=senselab, repository=remote["url"], lock=False)
    assert not (senselab / check.VENDORED).exists()


def test_script_refuses_short_sha(remote: dict[str, str], senselab: Path) -> None:
    """A short SHA is refused."""
    with pytest.raises(vp.ShortSha):
        vp.vendor(remote["cut"][:12], root=senselab, repository=remote["url"], lock=False)


def test_script_refuses_dirty_tree(remote: dict[str, str], senselab: Path) -> None:
    """A vendored tree with uncommitted changes is refused."""
    vp.vendor(remote["cut"], root=senselab, repository=remote["url"], lock=False)
    _commit(senselab, "vendor")
    (senselab / check.VENDORED / "utils" / "helper.py").write_text("X = 9\n")
    with pytest.raises(vp.DirtyVendoredTree):
        vp.vendor(remote["cut"], root=senselab, repository=remote["url"], lock=False)


def test_script_output_passes_the_tree_check(remote: dict[str, str], senselab: Path) -> None:
    """The script's output matches its record, sets the extra, and its record names the cut's branch and version."""
    vp.vendor(remote["cut"], root=senselab, repository=remote["url"], lock=False)
    assert check.check_tree(senselab) == []
    record = check.read_record(senselab)
    assert (record["branch"], record["commit"], record["version"]) == (
        "integration/senselab-r1",
        remote["cut"],
        f"1.0a2.dev1+g{remote['cut'][:9]}",
    )
    assert record["dependencies"] == ["attrs >=24.2.0"]
    assert 'pydra = [\n  "attrs >=24.2.0"\n]' in (senselab / vp.CORE_PYPROJECT).read_text()
    run = (senselab / check.VENDORED / "engine" / "run.py").read_text()
    assert "from senselab_core.vendor.pydra.utils import helper" in run
    assert not (senselab / check.VENDORED / "engine" / "tests").exists()


def test_vendored_tree_id_mutant_fails_the_tree_check(remote: dict[str, str], senselab: Path) -> None:
    """One changed byte in the copy, the licence or the rewrite fails the tree check."""
    vp.vendor(remote["cut"], root=senselab, repository=remote["url"], lock=False)
    for path in (f"{check.VENDORED}/utils/helper.py", check.LICENSE, check.REWRITE):
        original = (senselab / path).read_bytes()
        (senselab / path).write_bytes(original + b" ")
        assert len(check.check_tree(senselab)) == 1
        (senselab / path).write_bytes(original)
    assert check.check_tree(senselab) == []


def test_tree_id_equals_git(remote: dict[str, str], tmp_path: Path) -> None:
    """The tree id computed from files is git's own."""
    clone = tmp_path / "clone"
    clone.mkdir()
    check.fetch(remote["url"], clone, "refs/heads/main:refs/remotes/origin/main")
    files = check.as_files(check.archive(clone, remote["base"], "pydra"))
    assert check.tree_id(files) == _git(clone, "rev-parse", f"{remote['base']}:pydra")


def test_staged_vendored_change_without_new_source_is_refused(remote: dict[str, str], senselab: Path) -> None:
    """A staged edit of the copy, or of the rewrite, with SOURCE.json unchanged is refused."""
    vp.vendor(remote["cut"], root=senselab, repository=remote["url"], lock=False)
    _commit(senselab, "vendor")
    for path in (f"{check.VENDORED}/utils/helper.py", check.REWRITE):
        (senselab / path).write_text((senselab / path).read_text() + "\n")
        _git(senselab, "add", path)
        assert check.check_staged(senselab) != []
        _git(senselab, "reset", "-q", "--hard")


def test_staged_change_with_new_source_passes(remote: dict[str, str], senselab: Path) -> None:
    """A refresh to another commit, staged whole, passes; a change outside the copy is not checked."""
    vp.vendor(remote["cut"], root=senselab, repository=remote["url"], lock=False)
    _commit(senselab, "vendor")
    record = check.read_record(senselab)
    record["commit"] = "0" * 40
    (senselab / check.SOURCE).write_text(json.dumps(record))
    (senselab / check.VENDORED / "utils" / "helper.py").write_text("X = 5\n")
    _git(senselab, "add", "-A")
    assert check.check_staged(senselab) == []
    _git(senselab, "reset", "-q", "--hard")
    (senselab / "other.txt").write_text("x\n")
    _git(senselab, "add", "other.txt")
    assert check.check_staged(senselab) == []


def test_upstream_check_reproduces_the_vendored_tree(remote: dict[str, str], senselab: Path) -> None:
    """The upstream check rebuilds the copy from the recorded commit and finds it equal."""
    vp.vendor(remote["cut"], root=senselab, repository=remote["url"], lock=False)
    assert check.check_upstream(senselab, repository=remote["url"]) == []


@pytest.mark.parametrize(
    "forge",
    [
        {"branch": "feature"},
        {"branch": "integration/senselab-r1", "commit": "off"},
        {"upstream_tree": "0" * 40},
        {"license_blob": "0" * 40},
        {"repository": "https://example.invalid/pydra"},
        {"requires_python": ">=3.9"},
        {"dependencies": []},
        {"edit": True},
        {"version": "9.9.9"},
    ],
)
def test_upstream_check_fails_on_forged_record(
    remote: dict[str, str], senselab: Path, forge: dict[str, object]
) -> None:
    """A forged record field, or a hand edit recorded as the vendored tree (the tree check passes), fails upstream."""
    vp.vendor(remote["cut"], root=senselab, repository=remote["url"], lock=False)
    record = check.read_record(senselab)
    if forge.pop("edit", False):
        (senselab / check.VENDORED / "utils" / "helper.py").write_text("X = 7\n")
        record["vendored_tree"] = check.tree_id(check.files_on_disk(senselab / check.VENDORED))
    if "version" in forge:
        version_file = senselab / check.VENDORED / pr.VERSION_FILE
        version_file.write_bytes(pr.version_file(str(forge["version"]), remote["cut"]))
        record["vendored_tree"] = check.tree_id(check.files_on_disk(senselab / check.VENDORED))
    record.update({k: remote.get(str(v), v) for k, v in forge.items()})
    (senselab / check.SOURCE).write_text(json.dumps(record))
    assert check.check_upstream(senselab, repository=remote["url"]) != []


@pytest.mark.parametrize(
    ("described", "version"),
    [
        ("v1.0a13-345-gc462d07", "1.0a14.dev345+gc462d07a9"),
        ("1.2.3-2-gabc", "1.2.4.dev2+gc462d07a9"),
        ("v1.0-0-g0abc", "1.0"),
    ],
)
def test_next_dev_version(described: str, version: str) -> None:
    """The version follows hatch-vcs's guess-next-dev scheme."""
    assert check.next_dev_version(described, "c462d07a9" + "0" * 31) == version


def test_an_unpinned_substitution_fails_every_check(
    remote: dict[str, str], senselab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `STRUCTURAL` entry that changes code is refused by the script, and its output fails all three checks."""
    vp.vendor(remote["cut"], root=senselab, repository=remote["url"], lock=False)
    _commit(senselab, "vendor")
    patch = pr.Structural("utils/helper.py", "X = 2", "X = 6")
    monkeypatch.setattr(pr, "STRUCTURAL", (*pr.STRUCTURAL, patch))
    with pytest.raises(vp.UnpinnedEdit):
        vp.vendor(remote["cut"], root=senselab, repository=remote["url"], lock=False)
    (senselab / check.VENDORED / "utils" / "helper.py").write_text("X = 6\n")
    record = check.read_record(senselab)
    record["vendored_tree"] = check.tree_id(check.files_on_disk(senselab / check.VENDORED))
    record["commit"] = remote["cut"]
    (senselab / check.SOURCE).write_text(json.dumps(record))
    _git(senselab, "add", "-A")
    assert check.check_tree(senselab) != []
    assert check.check_staged(senselab) != []
    assert check.check_upstream(senselab, repository=remote["url"]) != []
