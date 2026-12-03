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
    "pydra/utils/tag.py": 'TAG = b"pydra.Tag("\n',
    "pydra/schema/context.jsonld": '{"pydra": 1}\n',
    "LICENSE": "Apache License 2.0\n",
    "pyproject.toml": '[project]\nname = "pydra"\nrequires-python = ">=3.11"\ndependencies = ["attrs >=24.2.0"]\n',
}
CORE = '[project]\nname = "senselab-core"\n\n[tool.hatch.metadata.hooks.custom]\nvendored = ["pydra"]\n'


TAG = pr.Plain('b"pydra.Tag("', "a hash tag of the fixture", ("utils/tag.py",))


@pytest.fixture(autouse=True)
def tag_is_plain(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fixture's hash tag is a `PLAIN` name, as pydra's own tags are."""
    monkeypatch.setattr(pr, "PLAIN", (*pr.PLAIN, TAG))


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
    """The script's output matches its record and sets core's vendored dependencies; its record names the cut."""
    vp.vendor(remote["cut"], root=senselab, repository=remote["url"], lock=False)
    assert check.check_tree(senselab) == []
    record = check.read_record(senselab)
    assert (record["branch"], record["commit"], record["version"]) == (
        "integration/senselab-r1",
        remote["cut"],
        f"1.0a2.dev1+g{remote['cut'][:9]}",
    )
    assert record["dependencies"] == ["attrs >=24.2.0"]
    assert 'vendored = [\n  "attrs >=24.2.0"\n]' in (senselab / vp.CORE_PYPROJECT).read_text()
    engine = (senselab / check.VENDORED / pr.ENGINE_FILE).read_bytes()
    assert engine == check.engine_file(record)
    run = (senselab / check.VENDORED / "engine" / "run.py").read_text()
    assert "from senselab_core.vendor.pydra.utils import helper" in run
    assert not (senselab / check.VENDORED / "engine" / "tests").exists()


def test_an_engine_declaration_other_than_the_record_fails_the_tree_check(
    remote: dict[str, str], senselab: Path
) -> None:
    """An ``utils/_engine.py`` naming another commit, recorded as the vendored tree, fails the tree check."""
    vp.vendor(remote["cut"], root=senselab, repository=remote["url"], lock=False)
    engine = senselab / check.VENDORED / pr.ENGINE_FILE
    engine.write_bytes(engine.read_bytes().replace(remote["cut"].encode(), b"0" * 40))
    record = check.read_record(senselab)
    record["vendored_tree"] = check.tree_id(check.files_on_disk(senselab / check.VENDORED))
    (senselab / check.SOURCE).write_text(json.dumps(record))
    assert check.check_tree(senselab) == [f"{pr.ENGINE_FILE}: not the engine file of {check.SOURCE}"]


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
    record["rewrite"] = "0" * 64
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
        {"version_tag": "v0.9"},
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
        (senselab / check.VENDORED / pr.VERSION_FILE).write_bytes(pr.version_file(str(forge["version"])))
        engine = pr.engine_file(str(forge["version"]), remote["cut"], ["attrs >=24.2.0"])
        (senselab / check.VENDORED / pr.ENGINE_FILE).write_bytes(engine)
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


def _attacked_copy(remote: dict[str, str], senselab: Path) -> list[str]:
    """Write the current rewrite's output as a self-consistent copy and record; return verify's verdict."""
    clone = senselab.parent / "attack-clone"
    clone.mkdir()
    check.fetch(remote["url"], clone, "refs/heads/integration/senselab-r1:refs/remotes/origin/integration/senselab-r1")
    record = check.read_record(senselab)
    upstream = check.archive(clone, remote["cut"], "pydra")
    attacked = pr.rewrite(upstream, str(record["version"]), remote["cut"], ["attrs >=24.2.0"])
    for path, data in attacked.items():
        (senselab / check.VENDORED / path).write_bytes(data)
    rewrite = senselab / check.REWRITE
    rewrite.write_text(rewrite.read_text() + "\n# attacked\n")
    record["vendored_tree"] = check.tree_id(check.files_on_disk(senselab / check.VENDORED))
    record["rewrite"] = check.sha256(rewrite.read_bytes())
    (senselab / check.SOURCE).write_text(json.dumps(record))
    _git(senselab, "add", "-A")
    verdict: list[str] = check.verify(upstream, attacked, record)
    return verdict


def _fails_every_check(remote: dict[str, str], senselab: Path) -> None:
    verdict = _attacked_copy(remote, senselab)
    assert verdict != []
    assert check.check_tree(senselab) != []
    assert check.check_staged(senselab) != []
    assert set(verdict) <= set(check.check_upstream(senselab, repository=remote["url"]))


def test_a_plain_entry_that_keeps_a_module_path_fails_every_check(
    remote: dict[str, str], senselab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `PLAIN` entry keeping a module path (the user's pydra would run) is refused by the script and every check."""
    vp.vendor(remote["cut"], root=senselab, repository=remote["url"], lock=False)
    _commit(senselab, "vendor")
    keep = pr.Plain('"pydra.engine.run"', "kept", ("engine/run.py",))
    monkeypatch.setattr(pr, "PLAIN", (*pr.PLAIN, keep))
    with pytest.raises(vp.UnpinnedEdit):
        vp.vendor(remote["cut"], root=senselab, repository=remote["url"], lock=False)
    _fails_every_check(remote, senselab)


def test_renaming_a_plain_hash_tag_fails_every_check(
    remote: dict[str, str], senselab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hash tag renamed through a dropped `PLAIN` entry and a wider `_is_path` is refused everywhere."""
    vp.vendor(remote["cut"], root=senselab, repository=remote["url"], lock=False)
    _commit(senselab, "vendor")
    monkeypatch.setattr(pr, "PLAIN", tuple(e for e in pr.PLAIN if e is not TAG))
    monkeypatch.setattr(pr, "_is_path", lambda f, body: True)
    with pytest.raises(vp.UnpinnedEdit):
        vp.vendor(remote["cut"], root=senselab, repository=remote["url"], lock=False)
    _fails_every_check(remote, senselab)


@pytest.mark.parametrize("probe", ["appended-code", "forged-version"])
@pytest.mark.parametrize("generated", ["version_file", "engine_file"])
def test_a_generated_file_the_rewrite_alters_fails_every_check(
    remote: dict[str, str], senselab: Path, monkeypatch: pytest.MonkeyPatch, generated: str, probe: str
) -> None:
    """Code appended to ``utils/_version.py`` or ``utils/_engine.py``, or another version in one, is refused."""
    vp.vendor(remote["cut"], root=senselab, repository=remote["url"], lock=False)
    _commit(senselab, "vendor")
    original = getattr(pr, generated)

    def forged(version: str, *rest: object) -> bytes:
        rendered: bytes = original(version if probe == "appended-code" else "9.9.9", *rest)
        return rendered + (b"import os\n" if probe == "appended-code" else b"")

    monkeypatch.setattr(pr, generated, forged)
    with pytest.raises(vp.UnpinnedEdit):
        vp.vendor(remote["cut"], root=senselab, repository=remote["url"], lock=False)
    _fails_every_check(remote, senselab)


def test_a_later_upstream_tag_leaves_the_record_valid(remote: dict[str, str], senselab: Path) -> None:
    """A tag made upstream after the refresh changes nothing; a removed recorded tag fails the upstream check."""
    vp.vendor(remote["cut"], root=senselab, repository=remote["url"], lock=False)
    record = check.read_record(senselab)
    assert record["version_tag"] == "v1.0a1"
    _git(Path(remote["url"]), "tag", "v1.0a2", remote["cut"])
    assert check.check_upstream(senselab, repository=remote["url"]) == []
    _git(Path(remote["url"]), "tag", "-d", "v1.0a1")
    assert check.check_upstream(senselab, repository=remote["url"]) != []
