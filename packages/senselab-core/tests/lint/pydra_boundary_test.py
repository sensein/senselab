"""senselab-core depends on the vendored pydra's dependencies; the kernel and senselab-worker import none of it."""

import configparser
import json
import os
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

pytestmark = pytest.mark.contract

REPO = Path(__file__).resolve().parents[4]
CORE = REPO / "packages" / "senselab-core"
RECORD = json.loads((CORE / "src/senselab_core/vendor/pydra/SOURCE.json").read_text())
HIDE = textwrap.dedent(
    """
    import importlib, pkgutil, sys

    hidden = set(sys.argv[1].split(","))

    class Hide:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in hidden:
                raise ModuleNotFoundError(f"hidden: {name}")

    sys.meta_path.insert(0, Hide())
    for package in ("senselab_core.kernel", "senselab_worker"):
        root = importlib.import_module(package)
        for info in pkgutil.walk_packages(root.__path__, f"{package}."):
            importlib.import_module(info.name)
    print(sorted(n for n in sys.modules if n.startswith("senselab_core.vendor.")))
    """
)
"""Imports every kernel and worker module with the named distributions unimportable; prints vendored modules loaded."""


def _hook() -> dict[str, list[str]]:
    hooks: dict[str, list[str]] = tomllib.loads((CORE / "pyproject.toml").read_text())["tool"]["hatch"]["metadata"][
        "hooks"
    ]["custom"]
    return hooks


def _import_names() -> list[str]:
    """The import names of the recorded pydra dependencies that core does not also require for itself."""
    own = {Requirement(s).name for s in _hook()["dependencies"]}
    recorded = {Requirement(s).name for s in RECORD["dependencies"]}
    return sorted(n.replace("-", "_") for n in recorded - own)


def test_no_pydra_extra_is_declared() -> None:
    """senselab-core declares no ``pydra`` extra, and the root distribution requires core without one."""
    core = tomllib.loads((CORE / "pyproject.toml").read_text())
    assert "pydra" not in core["project"].get("optional-dependencies", {})
    root = tomllib.loads((REPO / "pyproject.toml").read_text())
    assert [s for s in root["tool"]["hatch"]["metadata"]["hooks"]["custom"]["dependencies"] if "[" in s] == []


def test_core_dependencies_include_the_recorded_pydra_dependencies() -> None:
    """Every dependency the vendored copy's record names is one of senselab-core's, as written there."""
    assert _hook()["vendored"] == RECORD["dependencies"]


def test_kernel_and_worker_import_with_pydras_dependencies_hidden() -> None:
    """Every kernel and senselab-worker module imports with pydra's own dependencies unimportable, loading no copy."""
    hidden = ",".join(_import_names())
    assert hidden
    result = subprocess.run(
        [sys.executable, "-c", HIDE, hidden],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_worker_imports_nothing_vendored_by_contract() -> None:
    """import-linter forbids senselab_worker, beside the kernel, every module under `senselab_core.vendor`."""
    parser = configparser.ConfigParser()
    parser.read_string((REPO / ".importlinter").read_text())
    contract = parser["importlinter:contract:worker-imports-no-vendor"]
    assert (contract["type"], contract["source_modules"].split(), contract["forbidden_modules"].split()) == (
        "forbidden",
        ["senselab_worker"],
        ["senselab_core.vendor"],
    )
    assert "importlinter:contract:kernel-imports-no-vendor" in parser
