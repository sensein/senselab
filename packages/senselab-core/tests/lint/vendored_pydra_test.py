"""The vendored pydra: its tree is its record's, senselab reaches it only by its vendored name, and it is licensed."""

import ast
import configparser
import importlib.util
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from types import ModuleType

import pytest
import yaml

REPO = Path(__file__).resolve().parents[4]
CORE = REPO / "packages" / "senselab-core"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


pr = _load("pydra_rewrite")
check = _load("check_vendored_pydra")
VENDORED = REPO / check.VENDORED
RECORD = check.read_record(REPO)
THIRD_PARTY = f"{check.VENDORED}/"
ARGS = (str(RECORD["version"]), str(RECORD["commit"]), [str(d) for d in RECORD["dependencies"]])


def _vendored_tree() -> dict[str, bytes]:
    return {path: data for path, (_, data) in check.files_on_disk(VENDORED).items()}


@pytest.mark.contract
def test_every_pydra_token_of_the_vendored_tree_is_classified() -> None:
    """Rewriting the vendored tree again classifies every token and changes nothing (a fixed point)."""
    tree = _vendored_tree()
    assert pr.rewrite(tree, *ARGS) == tree


@pytest.mark.contract
def test_the_offline_tree_check_passes() -> None:
    """The copy passes ``--tree``: its ids, its record and the upstream shape it implies."""
    assert check.check_tree(REPO) == []


@pytest.mark.logic
def test_each_token_is_the_source_text_at_its_span() -> None:
    """Every token of every module of the copy, f-string parts included, is the text its span covers."""
    for path, data in _vendored_tree().items():
        text = data.decode() if path.endswith(".py") else ""
        starts = [0, *(i + 1 for i, c in enumerate(text) if c == "\n"), len(text)]
        for t in pr.tokens(text):
            begin, end = (starts[row - 1] + col for row, col in (t.start, t.end))
            assert text[begin:end] == t.string, (path, t)


ATTACK = pr.Structural("engine/job.py", '_api_version: str = "0.0.1"', '_api_version: str = "6.6.6"')
"""A substitution that changes pydra's behaviour, not its name."""


@pytest.fixture(scope="module")
def upstream(tmp_path_factory: pytest.TempPathFactory) -> dict[str, bytes]:
    """The upstream ``pydra/`` tree at the recorded commit, fetched from the recorded repository."""
    clone = tmp_path_factory.mktemp("pydra")
    check.git(clone, "init", "-q")
    check.git(clone, "fetch", "-q", "--depth=1", str(RECORD["repository"]), str(RECORD["commit"]))
    tree: dict[str, bytes] = check.archive(clone, str(RECORD["commit"]), "pydra")
    return tree


@pytest.mark.contract
@pytest.mark.network
def test_every_vendored_edit_is_a_self_name_or_pinned_edit(upstream: dict[str, bytes]) -> None:
    """Token by token, the copy differs from upstream only by self-name edits and the pinned substitutions."""
    assert check.verify(upstream, _vendored_tree(), RECORD) == []
    assert check.self_check(_vendored_tree(), RECORD) == []


@pytest.mark.contract
@pytest.mark.network
def test_a_behaviour_substitution_fails_every_check(
    upstream: dict[str, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `STRUCTURAL` entry that changes code fails the tree check, the staged check and the upstream verification."""
    monkeypatch.setattr(pr, "STRUCTURAL", (*pr.STRUCTURAL, ATTACK))
    attacked = pr.rewrite(upstream, *ARGS)
    assert b'_api_version: str = "6.6.6"' in attacked["engine/job.py"]
    assert check.check_tree(REPO) != []
    assert check.check_staged(REPO) != []
    assert check.verify(upstream, attacked, RECORD) != []


@pytest.mark.contract
@pytest.mark.network
@pytest.mark.parametrize("probe", ["keep-module-path", "rename-hash-tag"])
def test_a_table_edit_that_changes_behaviour_fails_verify_and_the_offline_check(
    upstream: dict[str, bytes], monkeypatch: pytest.MonkeyPatch, probe: str
) -> None:
    """A `PLAIN` entry keeping the pool's ``-m`` path, or a hash tag renamed through `_is_path`, fails both checks."""
    if probe == "keep-module-path":
        keep = pr.Plain('"pydra.workers.pool.worker"', "kept", ("workers/pool/substrate.py",))
        monkeypatch.setattr(pr, "PLAIN", (*pr.PLAIN, keep))
        changed, text = "workers/pool/substrate.py", b'"pydra.workers.pool.worker",'
    else:
        monkeypatch.setattr(pr, "PLAIN", tuple(e for e in pr.PLAIN if e.text != 'b"pydra.Absent(cause="'))
        monkeypatch.setattr(pr, "_is_path", lambda f, body: True)
        changed, text = "engine/absent.py", b'b"senselab_core.vendor.pydra.Absent(cause="'
    attacked = pr.rewrite(upstream, *ARGS)
    assert text in attacked[changed]
    assert check.verify(upstream, attacked, RECORD) != []
    assert check.self_check(attacked, RECORD) != []


@pytest.mark.logic
def test_the_copy_comes_from_the_owners_fork_and_changes_no_engine_behaviour() -> None:
    """The record names the fork's integration branch, and no pinned substitution touches the engine context."""
    assert RECORD["repository"] == check.REPOSITORY == "https://github.com/satra/pydra"
    assert check.BRANCH.fullmatch(str(RECORD["branch"]))
    assert not [p for p, _, _ in check.PINNED if p == "engine/context.py"]
    assert (VENDORED / pr.ENGINE_FILE).read_bytes() == check.engine_file(RECORD)


@pytest.mark.logic
def test_the_generated_files_are_committed_and_built() -> None:
    """``utils/_version.py`` and ``utils/_engine.py`` are tracked and not git-ignored, so the wheel carries them."""
    for name in (pr.VERSION_FILE, pr.ENGINE_FILE):
        path = f"{check.VENDORED}/{name}"
        assert check.git(REPO, "ls-files", path).strip() == path
        assert subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", path], check=False).returncode == 1


@pytest.mark.logic
def test_the_rewrite_carries_exactly_the_pinned_substitutions() -> None:
    """`pydra_rewrite.STRUCTURAL` is the checker's `PINNED`, entry for entry."""
    assert check.pinned_problems() == []


@pytest.mark.logic
def test_vendored_tree_imports_no_top_level_pydra() -> None:
    """No module of the copy imports the top-level name ``pydra``."""
    found = [
        f"{path.relative_to(VENDORED)}: {name}"
        for path in sorted(VENDORED.rglob("*.py"))
        for name in _imports_of(ast.parse(path.read_text()))
        if name.split(".")[0] == "pydra"
    ]
    assert found == []


LISTED = [
    ("workers/pool/substrate.py", '"senselab_core.vendor.pydra.workers.pool.worker",'),
    ("workers/pool/beater.py", 'EXPIRE = "senselab_core.vendor.pydra.workers.pool.beater:pool_expire"'),
    ("scripts/cli.py", 'default="senselab_core.vendor.pydra.engine.portable.identity:PydraIdentityV2"'),
    ("scripts/cli.py", 'default="senselab_core.vendor.pydra.engine.portable.entry:PydraEntryV1"'),
    ("scripts/cli.py", 'default="senselab_core.vendor.pydra.utils.storagedir:StorePolicy"'),
    ("utils/general.py", '_NOT_PLUGINS = frozenset({"senselab_core.vendor.pydra.workers.pool"})'),
    ("workers/pool/worker.py", 'if "senselab_core.vendor.pydra.engine.procgroup" not in sys.modules:'),
    ("workers/pool/worker.py", 'and "senselab_core.vendor.pydra.engine.procgroup" in sys.modules:'),
    ("utils/general.py", 'import_module(f"senselab_core.vendor.pydra.compose.{task_type}")'),
    ("utils/messenger.py", 'importlib.resources.files("senselab_core.vendor.pydra") / "schema" / "context.jsonld"'),
    ("utils/messenger.py", 'schema = importlib.resources.files("senselab_core.vendor.pydra") / "schema"'),
    ("utils/hash.py", 'LIBRARY_PACKAGES = ("senselab_core.vendor.pydra",)'),
    ("workers/base.py", 'if parts[:-1] != ["senselab_core", "vendor", "pydra", "workers"]:'),
    ("environments/base.py", 'if parts[:-1] != ["senselab_core", "vendor", "pydra", "environments"]:'),
    ("workers/slurm.py", 'f"""\'from senselab_core.vendor.pydra.engine.job import load_and_run; """'),
    ("workers/slurm.py", '"from senselab_core.vendor.pydra.engine.job import load_and_run; "'),
    ("workers/sge.py", 'f"""import sys; from senselab_core.vendor.pydra.engine.job import load_and_run;'),
    ("engine/lease.py", '"from senselab_core.vendor.pydra.engine.lease import _beater_main; _beater_main()"'),
    ("workers/pool/worker.py", 'prog="python -m senselab_core.vendor.pydra.workers.pool.worker"'),
    (
        "environments/base.py",
        "import senselab_core.vendor.pydra.environments\nfrom senselab_core.vendor import pydra\n",
    ),
    ("utils/general.py", "import senselab_core.vendor.pydra.scripts\nfrom senselab_core.vendor import pydra\n"),
    ("workers/base.py", "import senselab_core.vendor.pydra.workers\nfrom senselab_core.vendor import pydra\n"),
    *[(s.path, s.new) for s in pr.STRUCTURAL],
]


@pytest.mark.logic
@pytest.mark.parametrize(("path", "text"), LISTED)
def test_each_listed_site_was_rewritten(path: str, text: str) -> None:
    """Each site of the rewrite's table holds its vendored form in the copy."""
    assert text in (VENDORED / path).read_text()


@pytest.mark.logic
def test_vendored_tree_id_equals_recorded(tmp_path: Path) -> None:
    """The copy's tree id is the recorded one, and one changed byte changes it."""
    assert check.tree_id(check.files_on_disk(VENDORED)) == RECORD["vendored_tree"]
    copy = tmp_path / "pydra"
    shutil.copytree(VENDORED, copy, ignore=shutil.ignore_patterns("__pycache__"))
    (copy / "utils" / "hash.py").write_bytes((copy / "utils" / "hash.py").read_bytes() + b"\n")
    assert check.tree_id(check.files_on_disk(copy)) != RECORD["vendored_tree"]


@pytest.mark.logic
def test_rewrite_module_digest_equals_recorded() -> None:
    """The recorded rewrite is the sha256 of the rewrite module in this checkout."""
    assert check.sha256((REPO / check.REWRITE).read_bytes()) == RECORD["rewrite"]


@pytest.mark.logic
def test_license_blob_equals_recorded() -> None:
    """The copy's LICENSE is the recorded blob."""
    assert check.blob_id((REPO / check.LICENSE).read_bytes()) == RECORD["license_blob"]


def _imports_of(tree: ast.AST) -> list[str]:
    out = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    out += [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level == 0 and n.module]
    for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call) and n.args):
        first = call.args[0]
        if isinstance(first, ast.Constant) and getattr(call.func, "attr", getattr(call.func, "id", "")) in IMPORTERS:
            out.append(str(first.value))
    return out


IMPORTERS = frozenset({"importorskip", "find_spec", "import_module", "setattr"})
"""Calls whose first string argument names a module or an attribute path."""


@pytest.mark.logic
def test_no_senselab_module_imports_top_level_pydra() -> None:
    """No source, test or harness module imports, finds or patches the top-level name ``pydra``."""
    roots = [*REPO.glob("packages/*/src"), *REPO.glob("packages/*/tests"), REPO / "benchmarks"]
    found = []
    for path in sorted(p for root in roots for p in root.rglob("*.py")):
        if path.is_relative_to(VENDORED):
            continue
        names = _imports_of(ast.parse(path.read_text()))
        found += [f"{path.relative_to(REPO)}: {n}" for n in names if n.split(".")[0] == "pydra"]
    assert found == []


@pytest.mark.logic
def test_a_planted_top_level_pydra_import_is_found() -> None:
    """Each form of reaching the top-level ``pydra`` is caught; the vendored name is not."""
    planted = 'import pydra\nfrom pydra.engine import job\npytest.importorskip("pydra.x")\nfind_spec("pydra")\n'
    assert [n.split(".")[0] for n in _imports_of(ast.parse(planted))] == ["pydra"] * 4
    assert _imports_of(ast.parse("from senselab_core.vendor.pydra.engine import job\n")) == [
        "senselab_core.vendor.pydra.engine"
    ]


@pytest.mark.logic
def test_no_pydra_requirement_in_lock_or_metadata() -> None:
    """No distribution named pydra is locked, required or sourced."""
    lock = tomllib.loads((REPO / "uv.lock").read_text())
    assert "pydra" not in {p["name"] for p in lock["package"]}
    root = tomllib.loads((REPO / "pyproject.toml").read_text())
    assert "pydra" not in root["tool"]["uv"]["sources"]
    assert "pydra" not in root["tool"]["hatch"]["metadata"]["hooks"]["custom"].get("dependencies", [])
    core = tomllib.loads((CORE / "pyproject.toml").read_text())
    hook = core["tool"]["hatch"]["metadata"]["hooks"]["custom"]
    specs = [*hook["dependencies"], *hook["vendored"]]
    specs += [s for extra in core["project"].get("optional-dependencies", {}).values() for s in extra]
    assert [s for s in specs if re.split(r"[\s<>=!~;\[]", s, maxsplit=1)[0] == "pydra"] == []


@pytest.mark.logic
def test_vendored_tree_excluded_from_every_hook() -> None:
    """pre-commit, ruff, mypy, pylint and each repository check leave the copy out, each by one named entry."""
    config = yaml.safe_load((REPO / ".pre-commit-config.yaml").read_text())
    assert re.match(config["exclude"], f"{THIRD_PARTY}utils/hash.py")
    pylint = next(h for r in config["repos"] for h in r["hooks"] if h.get("alias") == "duplicate-code-src")
    assert f"--ignore-paths=^{THIRD_PARTY}.*$" in pylint["args"]
    root = tomllib.loads((REPO / "pyproject.toml").read_text())
    assert check.VENDORED in root["tool"]["ruff"]["exclude"]
    assert f"^{THIRD_PARTY}" in root["tool"]["mypy"]["exclude"]
    for name in ("check_local_paths", "check_host_identity", "check_size_budgets", "check_fixed_parameters"):
        assert _load(name).THIRD_PARTY == THIRD_PARTY, name
    sizes = _load("check_size_budgets")
    assert not [p for p in sizes.tracked_python(REPO) if p.startswith(THIRD_PARTY)]
    fixed = _load("check_fixed_parameters")
    assert not [p for p in fixed.tracked_source(REPO) if p.startswith(THIRD_PARTY)]
    hosts = _load("check_host_identity")
    assert hosts.findings([REPO / THIRD_PARTY / "utils" / "general.py"], REPO) == []
    paths = _load("check_local_paths")
    assert paths.findings([f"{THIRD_PARTY}utils/general.py"], REPO) == []


@pytest.mark.logic
def test_vendored_license_is_in_the_policy_and_the_wheel() -> None:
    """senselab-core ships the licence, the policy records it, and the env record names the copy's source."""
    core = tomllib.loads((CORE / "pyproject.toml").read_text())
    assert "src/senselab_core/vendor/pydra/LICENSE" in core["project"]["license-files"]
    lic = _load("check_licenses")
    policy = lic.load_policy()
    assert policy.vendored["pydra"].expression == "Apache-2.0"
    assert [f.problem for f in lic.check_vendored(policy)] == [""]
    host = lic.env_licenses(lic.ENV_LICENSES)["host"]["pydra"]
    assert (host["commit"], host["license_blob"]) == (RECORD["commit"], RECORD["license_blob"])


@pytest.mark.logic
def test_a_stale_env_record_of_the_vendored_code_is_found(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An env record naming another commit than SOURCE.json fails the licence check."""
    lic = _load("check_licenses")
    host = lic.env_licenses(lic.ENV_LICENSES)["host"]
    host["pydra"]["commit"] = "0" * 40
    lic.write_env_records(tmp_path, "host", host)
    monkeypatch.setattr(lic, "ENV_LICENSES", tmp_path)
    assert [f.problem for f in lic.check_vendored(lic.load_policy())] == [
        "host env record differs from its source in commit"
    ]


def _contract(name: str) -> dict[str, str]:
    parser = configparser.ConfigParser()
    parser.read_string((REPO / ".importlinter").read_text())
    return dict(parser[f"importlinter:contract:{name}"])


ROOT = "senselab_core.vendor.pydra"
ADAPTERS = {
    "senselab_core/runtime/execution/runner.py",
    "senselab_core/runtime/execution/outcomes.py",
    "senselab_core/runtime/execution/compiler.py",
    "senselab_core/runtime/execution/plan_walk.py",
    "senselab_core/runtime/execution/absent_origins.py",
    "senselab_core/runtime/execution/reads.py",
    "senselab_core/runtime/execution/warm.py",
    "senselab_core/runtime/execution/portable.py",
    "senselab_core/runtime/execution/absence.py",
    "senselab_core/runtime/execution/hashing.py",
    "senselab_core/runtime/execution/nodes.py",
    "senselab_core/runtime/execution/providers.py",
    "senselab_core/runtime/execution/pipelines/build.py",
    "senselab_core/runtime/execution/pipelines/definition.py",
    "senselab_core/runtime/execution/pipelines/values.py",
    "senselab_core/runtime/locks.py",
    "senselab_core/testing/pools.py",
}
"""The pool adapters, the lease adapter, and the writer of function pipelines: only these import the vendored pydra."""


def _vendored_imports(tree: ast.AST) -> list[str]:
    names = [n for n in _imports_of(tree) if n == ROOT or n.startswith(f"{ROOT}.")]
    names += [
        f"{n.module}.{a.name}"
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom) and n.module == "senselab_core.vendor"
        for a in n.names
        if a.name == "pydra"
    ]
    return names


@pytest.mark.logic
def test_only_the_pool_adapters_import_the_vendored_pydra() -> None:
    """Outside the copy, only `ADAPTERS` import `senselab_core.vendor.pydra`, at any depth; the harness never."""
    sources = [p for p in REPO.glob("packages/*/src/**/*.py") if not p.is_relative_to(VENDORED)]
    importers = {
        "/".join(p.relative_to(REPO).parts[3:]) for p in sources if _vendored_imports(ast.parse(p.read_text()))
    }
    assert importers == ADAPTERS
    harness = [p for p in (REPO / "benchmarks").rglob("*.py") if _vendored_imports(ast.parse(p.read_text()))]
    assert harness == []


@pytest.mark.logic
def test_vendored_pydra_imports_nothing_of_senselab() -> None:
    """The copy imports no senselab module but its own."""
    found = []
    for path in sorted(VENDORED.rglob("*.py")):
        own = set(_vendored_imports(ast.parse(path.read_text()))) | {"senselab_core.vendor"}
        found += [n for n in _imports_of(ast.parse(path.read_text())) if n.split(".")[0].startswith("senselab")]
        found = [n for n in found if n not in own and not n.startswith(f"{ROOT}.")]
    assert found == []


@pytest.mark.logic
def test_kernel_imports_nothing_under_vendor() -> None:
    """The kernel imports nothing under `senselab_core.vendor`: by import-linter and by an AST sweep of its modules."""
    kernel = _contract("kernel-imports-no-vendor")
    assert (kernel["source_modules"].split(), kernel["forbidden_modules"].split()) == (
        ["senselab_core.kernel"],
        ["senselab_core.vendor"],
    )
    found = [
        f"{p.name}: {n}"
        for p in sorted((CORE / "src" / "senselab_core" / "kernel").rglob("*.py"))
        for n in _imports_of(ast.parse(p.read_text()))
        if n.startswith("senselab_core.vendor")
    ]
    assert found == []


@pytest.mark.logic
@pytest.mark.parametrize(
    ("planted", "found"),
    [
        (f"from {ROOT}.engine import job\n", True),
        (f"import {ROOT}.engine.job\n", True),
        ("def f():\n    from senselab_core.vendor import pydra\n", True),
        ("from senselab_core.vendor import other\n", False),
    ],
)
def test_a_planted_vendored_import_is_found(planted: str, found: bool) -> None:
    """A module importing the copy in any form, at any depth, is an importer."""
    assert bool(_vendored_imports(ast.parse(planted))) is found
