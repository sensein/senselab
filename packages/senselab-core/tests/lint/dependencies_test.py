"""Every distribution under ``packages/`` is a root package and imports only what it declares."""

import ast
import configparser
import re
import sys
import tomllib
from importlib import metadata
from pathlib import Path

import grimp
import pytest

REPO = Path(__file__).resolve().parents[4]
PACKAGES = REPO / "packages"
IMPORTLINTER = REPO / ".importlinter"


def import_names(packages_dir: Path) -> set[str]:
    """The top-level import names under ``<packages_dir>/*/src/*``."""
    return {
        p.name for p in packages_dir.glob("*/src/*") if p.is_dir() and p.name != "__pycache__" and "." not in p.name
    }


def root_packages(text: str) -> set[str]:
    """The ``root_packages`` of an import-linter configuration."""
    parser = configparser.ConfigParser()
    parser.read_string(text)
    return {line.strip() for line in parser["importlinter"]["root_packages"].splitlines() if line.strip()}


def declared_dependencies(pyproject: dict[str, object]) -> set[str]:
    """Normalised distribution names in ``[project.dependencies]``, or in the custom metadata hook that fills them."""
    project = pyproject["project"]
    assert isinstance(project, dict)
    hook = pyproject.get("tool", {}).get("hatch", {}).get("metadata", {}).get("hooks", {}).get("custom", {})  # type: ignore[attr-defined]
    specs = [*project.get("dependencies", []), *hook.get("dependencies", []), *hook.get("vendored", [])]
    specs += hook.get("pins", [])
    return {_normalise(re.split(r"[\s<>=!~;\[]", spec, maxsplit=1)[0]) for spec in specs}


def optional_dependencies(pyproject: dict[str, object]) -> set[str]:
    """Normalised distribution names in every extra of ``[project.optional-dependencies]``."""
    project = pyproject["project"]
    assert isinstance(project, dict)
    extras = project.get("optional-dependencies", {})
    return {_normalise(re.split(r"[\s<>=!~;\[]", spec, maxsplit=1)[0]) for specs in extras.values() for spec in specs}


def _normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def import_names_of(distribution: str) -> set[str]:
    """The top-level import names an installed distribution provides.

    Raises:
        LookupError: if the distribution provides none, which means it is not installed.
    """
    found = {
        top
        for top, dists in metadata.packages_distributions().items()
        if distribution in {_normalise(d) for d in dists}
    }
    if not found:
        raise LookupError(f"distribution {distribution!r} is declared but provides no importable module here")
    return found


def undeclared_imports(graph: grimp.ImportGraph, roots: set[str], allowed: set[str]) -> set[str]:
    """The external top-level modules ``graph`` imports that are neither in ``roots`` nor in ``allowed``."""
    externals = {m.partition(".")[0] for m in graph.modules} - roots
    return externals - allowed - set(sys.stdlib_module_names)


REPOSITORY_ROOTS = {"benchmarks", "scripts"}
"""Root packages outside ``packages/``: the benchmark harness and the repository scripts."""


@pytest.mark.logic
def test_every_package_is_a_root_package() -> None:
    """The import-linter ``root_packages`` are the import names under ``packages/*/src/*`` and the repository roots."""
    assert root_packages(IMPORTLINTER.read_text()) == import_names(PACKAGES) | REPOSITORY_ROOTS


@pytest.mark.logic
def test_an_unlisted_package_is_not_a_root_package(tmp_path: Path) -> None:
    """A package directory absent from ``root_packages`` makes the two sets differ."""
    for name in ("alpha", "beta"):
        (tmp_path / f"dist-{name}" / "src" / name).mkdir(parents=True)
    text = "[importlinter]\nroot_packages =\n    alpha\ninclude_external_packages = True\n"
    assert import_names(tmp_path) == {"alpha", "beta"} != root_packages(text)


def external_imports(graph: grimp.ImportGraph, own: set[str]) -> dict[str, set[str]]:
    """``{module: top-level modules it imports directly}`` for every module of the root packages ``own``."""
    out: dict[str, set[str]] = {}
    for module in graph.modules:
        if module.partition(".")[0] in own:
            imported = {i.partition(".")[0] for i in graph.find_modules_directly_imported_by(module)} - own
            if imported:
                out[module] = imported
    return out


def undeclared_by_module(imports: dict[str, set[str]], allowed: set[str]) -> dict[str, set[str]]:
    """The imports of each module that are neither allowed nor stdlib."""
    stdlib = set(sys.stdlib_module_names)
    bad = {m: i - allowed - stdlib for m, i in imports.items()}
    return {m: i for m, i in bad.items() if i}


@pytest.mark.contract
def test_packages_import_only_declared_dependencies() -> None:
    """Each package's external imports are its declared dependencies and extras, the stdlib and its siblings.

    An extra that is not installed here is allowed under its own name.
    """
    roots = import_names(PACKAGES)
    graph = grimp.build_graph(*sorted(roots), include_external_packages=True)
    workspace = {_normalise(tomllib.loads(p.read_text())["project"]["name"]) for p in PACKAGES.glob("*/pyproject.toml")}
    for pyproject in sorted(PACKAGES.glob("*/pyproject.toml")):
        data = tomllib.loads(pyproject.read_text())
        own = {p.name for p in (pyproject.parent / "src").iterdir() if p.is_dir() and p.name != "__pycache__"}
        allowed = set(roots)
        for dist in declared_dependencies(data) - workspace:
            allowed |= import_names_of(dist)
        for dist in optional_dependencies(data) - workspace:
            try:
                allowed |= import_names_of(dist)
            except LookupError:
                allowed.add(dist.replace("-", "_"))
        assert undeclared_by_module(external_imports(graph, own), allowed) == {}


@pytest.mark.logic
def test_an_undeclared_third_party_import_is_found(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A package importing a module it does not declare is reported; declared and stdlib imports are not."""
    pkg = tmp_path / "plantedpkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "mod.py").write_text("import os\nimport json\nimport requests\nimport numpy\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    graph = grimp.build_graph("plantedpkg", include_external_packages=True)
    imported = {i.partition(".")[0] for m in graph.modules for i in graph.find_modules_directly_imported_by(m)} - {
        "plantedpkg"
    }
    assert imported == {"os", "json", "requests", "numpy"}
    assert undeclared_imports(graph, {"plantedpkg"}, {"numpy"}) == {"requests"}
    assert undeclared_by_module(external_imports(graph, {"plantedpkg"}), {"numpy"}) == {"plantedpkg.mod": {"requests"}}


TEST_GROUP = ("senselab-core", "test")
LOCAL_PREFIXES = ("_pytest",)


def group_dependencies(pyproject: dict[str, object]) -> set[str]:
    """Normalised distribution names in the core ``test`` dependency group."""
    groups = pyproject["dependency-groups"]
    assert isinstance(groups, dict)
    return {_normalise(re.split(r"[\s<>=!~;\[]", spec, maxsplit=1)[0]) for spec in groups[TEST_GROUP[1]]}


def imports_under(tests_root: Path) -> dict[str, set[str]]:
    """``{file: top-level modules it imports}`` for every Python file under ``tests_root``, by syntax alone."""
    out: dict[str, set[str]] = {}
    for path in sorted(tests_root.rglob("*.py")):
        names: set[str] = set()
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names |= {a.name.partition(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.add(node.module.partition(".")[0])
        out[str(path.relative_to(tests_root))] = names
    return out


def local_modules(tests_root: Path) -> set[str]:
    """Import names that resolve inside ``tests_root`` itself: every module and package directory."""
    return {p.stem for p in tests_root.rglob("*.py")} | {p.name for p in tests_root.rglob("*") if p.is_dir()}


@pytest.mark.contract
def test_every_third_party_import_in_the_tests_is_in_the_test_group() -> None:
    """Each distribution's tests import only the stdlib, the workspace, local modules and what its group declares."""
    workspace = {_normalise(tomllib.loads(p.read_text())["project"]["name"]) for p in PACKAGES.glob("*/pyproject.toml")}
    core = tomllib.loads((PACKAGES / TEST_GROUP[0] / "pyproject.toml").read_text())
    worker = tomllib.loads((PACKAGES / "senselab-worker" / "pyproject.toml").read_text())
    group = group_dependencies(core)
    assert "pytest" in group
    allowed = set(import_names(PACKAGES)) | set(LOCAL_PREFIXES)
    for dist in (declared_dependencies(core) | declared_dependencies(worker) | group) - workspace:
        allowed |= import_names_of(dist)
    found: dict[str, set[str]] = {}
    for tests_root in sorted(PACKAGES.glob("*/tests")):
        imports = imports_under(tests_root)
        found.update(
            {
                f"{tests_root.parent.name}/{f}": i
                for f, i in undeclared_by_module(imports, allowed | local_modules(tests_root)).items()
            }
        )
    assert found == {}


@pytest.mark.logic
def test_an_import_missing_from_the_test_group_is_found(tmp_path: Path) -> None:
    """A tests tree importing a distribution nobody declares is reported; stdlib and local modules are not."""
    (tmp_path / "helper.py").write_text("")
    (tmp_path / "a_test.py").write_text("import os\nimport helper\nimport httpx\nfrom grimp import build_graph\n")
    imports = imports_under(tmp_path)
    assert imports["a_test.py"] == {"os", "helper", "httpx", "grimp"}
    bad = undeclared_by_module(imports, {"grimp"} | local_modules(tmp_path))
    assert bad == {"a_test.py": {"httpx"}}


@pytest.mark.contract
def test_the_root_groups_install_what_the_tests_and_benchmarks_import() -> None:
    """`uv sync --group test` installs pyld, which the core prov tests import; `--group benchmarks` installs pyarrow."""
    groups = tomllib.loads((REPO / "pyproject.toml").read_text())["dependency-groups"]
    declared = {g: {_normalise(re.split(r"[\s<>=!~;\[]", spec, maxsplit=1)[0]) for spec in groups[g]} for g in groups}
    assert "pyld" in declared["test"] and "pyarrow" in declared["benchmarks"]
