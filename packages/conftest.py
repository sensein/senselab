"""Tier hook: every test under ``packages/`` carries exactly one of the five tier markers.

The `model` sub-marker (loads weights or needs a backend env, ORCD only) goes with `limits`, `usecase` or `env`.
A `gpu` test is skipped on a host with no GPU. A `vllm_server(starts=n)` test gets the timeout
`n * (vllm.startup_s + envs.server_start_margin_s)` of the test profile. Any other test with no `timeout` mark gets its
tier's budget from `senselab/tests/data/tier_budgets.json`, or the `--timeout` of the command line when one is given.
A random case of a Hypothesis test has no time limit of its own.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

TIERS = frozenset({"logic", "contract", "limits", "usecase", "env"})
MODEL_TIERS = frozenset({"limits", "usecase", "env"})
PACKAGES = Path(__file__).resolve().parent
BUDGETS = PACKAGES / "senselab" / "tests" / "data" / "tier_budgets.json"
LOCK = PACKAGES.parent / "uv.lock"
_INSTALLED = "import pathlib, senselab_worker; print(pathlib.Path(senselab_worker.__file__).resolve().parent)"
LOCK_DIGEST = "senselab-lock.sha"
"""Beside the venv's interpreter prefix: the digest of the uv.lock it was synced from (scripts/sync_local_venv.sh)."""


def venv_status(prefix: Path, lock: Path) -> str:
    """`STALE VENV ...` when the venv at `prefix` was synced from another `lock`; else whether its digest matches."""
    recorded = prefix / LOCK_DIGEST
    if not recorded.is_file():
        return f"venv lock digest: unrecorded ({recorded} is missing)"
    want = hashlib.sha256(lock.read_bytes()).hexdigest()
    have = recorded.read_text().strip()
    if have != want:
        return f"STALE VENV: synced from uv.lock {have[:12]}, this tree's is {want[:12]}; results are not evidence"
    return f"venv lock digest: {want[:12]}"


def installed_worker(python: str) -> Path | None:
    """Return the package directory of the `senselab_worker` that `python -I` imports, None when it has none."""
    found = subprocess.run([python, "-I", "-c", _INSTALLED], capture_output=True, text=True, check=False)
    return Path(found.stdout.strip()) if found.returncode == 0 else None


OWN = ("senselab", "senselab_core", "senselab_worker")
"""The packages of a checkout."""
WHOLE_RUN = "ANOTHER TREE UNDER TEST"
WORKERS_ONLY = "WORKERS OF ANOTHER TREE"


def imported_packages() -> dict[str, Path]:
    """Return the directory of each of `OWN` that this process imports, by name, without importing it."""
    found = {name: importlib.util.find_spec(name) for name in OWN}
    return {name: Path(spec.origin).resolve().parent for name, spec in found.items() if spec and spec.origin}


def _of_another_checkout(package: Path, packages: Path) -> bool:
    """Whether `package` is neither under `packages` nor a copy in a `site-packages`, which is of no checkout."""
    return "site-packages" not in package.parts and not package.is_relative_to(packages)


def tree_status(own: Mapping[str, Path], packages: Path) -> str:
    """`ANOTHER TREE UNDER TEST ...` when a package of `own`, this process's, is another checkout's than `packages`."""
    names = [name for name, package in own.items() if _of_another_checkout(package, packages)]
    if not names:
        return ""
    return (
        f"{WHOLE_RUN}: this run tests another checkout's {', '.join(names)}; it is not evidence for this tree. Set "
        "PYTHONPATH to the `src` directory of each of this tree's packages"
    )


def workers_status(installed: Path | None, packages: Path) -> str:
    """`WORKERS OF ANOTHER TREE ...` when the `installed` worker package is another checkout's than `packages`."""
    if installed is None or not _of_another_checkout(installed, packages):
        return ""
    return (
        f"{WORKERS_ONLY}: this venv holds another checkout's packages; a test that starts a worker without "
        "`source_tree_python` runs that code, and its result is not evidence"
    )


def pytest_configure() -> None:
    """Load the Hypothesis profile `untimed`, the default one without a `deadline`, where Hypothesis is installed."""
    if importlib.util.find_spec("hypothesis") is None:
        return
    from hypothesis import settings  # noqa: PLC0415 - not in every environment

    settings.register_profile("untimed", parent=settings(), deadline=None)
    settings.load_profile("untimed")


def pytest_report_header() -> list[str]:
    """The venv's lock status and whose code the run, or its workers alone, are of: the first lines of every run."""
    tree = tree_status(imported_packages(), PACKAGES) or workers_status(installed_worker(sys.executable), PACKAGES)
    return [line for line in (venv_status(Path(sys.prefix), LOCK), tree) if line]


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """Repeat a stale venv, or code of another checkout, at the end of the run, beside the result."""
    for status in pytest_report_header():
        if status.startswith(("STALE VENV", WHOLE_RUN, WORKERS_ONLY)):
            terminalreporter.write_line(status, red=True)


def tier_budgets() -> dict[str, float]:
    """Return the time budget in seconds of one test of each tier, from `tier_budgets.json`."""
    document = json.loads(BUDGETS.read_text())
    return {tier: float(row["budget_s"]) for tier, row in document["tiers"].items()}


@pytest.fixture(scope="session")
def tier_names() -> frozenset[str]:
    """The five tier marker names."""
    return TIERS


@pytest.fixture(scope="session")
def budgets_file() -> Path:
    """The file holding each tier's time budget."""
    return BUDGETS


@pytest.fixture(scope="session")
def tier_budget_s() -> dict[str, float]:
    """The time budget in seconds of one test of each tier."""
    return tier_budgets()


@pytest.fixture(scope="session", autouse=True)
def real_cache_untouched() -> Iterator[None]:
    """Fail the session if a test kept a local model's identity under the user's real cache root."""
    try:
        from senselab_core.runtime.models import LOCAL_IDENTITIES_DIR  # noqa: PLC0415 - core may not be installed
        from senselab_core.runtime.revision import cache_root  # noqa: PLC0415
    except ImportError:
        yield
        return
    kept = cache_root() / LOCAL_IDENTITIES_DIR
    before = set(kept.iterdir()) if kept.is_dir() else set()
    yield
    written = (set(kept.iterdir()) if kept.is_dir() else set()) - before
    assert not written, f"tests wrote {len(written)} file(s) under the real cache root {kept}; give them tmp_path"


@pytest.fixture(autouse=True)
def cache_off_the_users_default(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point each unset cache root, `SENSELAB_CACHE` and pydra's `PYDRA_CACHE_ROOT`, at a temporary one.

    No test then reads or writes the user's default caches; a set root (a cluster job's shared cache) is kept.
    """
    for variable in CACHE_ROOTS:
        if not os.environ.get(variable):
            monkeypatch.setenv(variable, str(tmp_path_factory.mktemp(variable.lower())))


CACHE_ROOTS = ("SENSELAB_CACHE", "PYDRA_CACHE_ROOT")
"""The environment variables naming senselab's and pydra's user cache roots."""


PROFILE_VARIABLE = "SENSELAB_TEST_PROFILE"
CLUSTER_FIXTURE = PACKAGES / "senselab-core" / "tests" / "data" / "profiles" / "cluster.yaml"


@pytest.fixture(scope="session")
def _session_env_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("envs")


@pytest.fixture
def profile_loader(
    _session_env_root: Path,
) -> Callable[[Mapping[str, Any] | None], Any]:
    """Return `load(override=None)`, the test profile: `$SENSELAB_TEST_PROFILE` untouched, else the cluster fixture.

    When `SENSELAB_ENV_ROOT` is unset the fixture's env roots are pointed, by a mapping override, at a session temp
    directory. The process environment is never changed.
    """
    from senselab_core.runtime.profiles import ExecutionProfile  # noqa: PLC0415 - core may not be installed

    def load(override: Mapping[str, Any] | None = None) -> Any:  # noqa: ANN401
        site = os.environ.get(PROFILE_VARIABLE)
        if site:
            return ExecutionProfile.load(Path(site), override)
        roots = (
            {}
            if os.environ.get("SENSELAB_ENV_ROOT")
            else {"env_roots": {"isolated": str(_session_env_root), "server": str(_session_env_root / "servers")}}
        )
        return ExecutionProfile.load(CLUSTER_FIXTURE, {**roots, **(override or {})})

    return load


@pytest.fixture
def site_profile(
    profile_loader: Callable[[Mapping[str, Any] | None], Any],
) -> Callable[[Mapping[str, Any] | None], Any]:
    """`profile_loader` for a model or GPU test, skipped unless `$SENSELAB_TEST_PROFILE` names a site profile."""
    if not os.environ.get(PROFILE_VARIABLE):
        pytest.skip(f"set {PROFILE_VARIABLE} to a site profile")
    return profile_loader


def _slack_document(request: pytest.FixtureRequest) -> dict[str, Any]:
    import yaml  # noqa: PLC0415 - the root conftest imports the stdlib and pytest only

    tests = next(p for p in Path(str(request.path)).resolve().parents if p.name == "tests")
    path = tests / "data" / "test_slack.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: this package has no test slack file")
    document: dict[str, Any] = yaml.safe_load(path.read_text())
    return document


@pytest.fixture
def slack(request: pytest.FixtureRequest) -> dict[str, Any]:
    """The profile override of the requesting test's package slack file, `<package>/tests/data/test_slack.yaml`.

    Test slack is a profile override (P-34); its derivations are in config-derivations.md. The `tests` section is
    not part of the override: `slack_tests` returns it.
    """
    return {k: v for k, v in _slack_document(request).items() if k != "tests"}


@pytest.fixture
def slack_tests(request: pytest.FixtureRequest) -> dict[str, Any]:
    """The `tests` section of the package slack file: values only tests read (P-34)."""
    section: dict[str, Any] = _slack_document(request)["tests"]
    return section


@pytest.fixture
def tier_bound(request: pytest.FixtureRequest) -> float:
    """The seconds the requesting test's tier allows it, which bounds every wait on a sentinel in it."""
    marker = request.node.get_closest_marker("timeout")
    assert marker is not None
    return float(marker.args[0])


def server_start_bound_s(profile: Any) -> float:  # noqa: ANN401 - an ExecutionProfile; core may not be installed
    """The seconds one vLLM server start may take under `profile`: its start-up wait plus its start margin."""
    return float(profile.vllm.startup_s + profile.envs.server_start_margin_s)


def profile_path_for_tests() -> Path:
    """The file of the test profile: `$SENSELAB_TEST_PROFILE`, else the cluster fixture."""
    return Path(os.environ.get(PROFILE_VARIABLE) or CLUSTER_FIXTURE)


def _apply_server_bounds(items: list[pytest.Item]) -> None:
    servers = [(item, m) for item in items if (m := item.get_closest_marker("vllm_server")) is not None]
    if not servers:
        return
    from senselab_core.runtime.profiles import ExecutionProfile  # noqa: PLC0415 - core may not be installed

    bound = server_start_bound_s(ExecutionProfile.load(profile_path_for_tests()))
    for item, marker in servers:
        item.add_marker(pytest.mark.timeout(int(marker.kwargs.get("starts", 1)) * bound))


def _apply_budgets(items: list[pytest.Item], given: float | None) -> None:
    if not items:
        return
    budgets = tier_budgets()
    for item in items:
        tier = next((m.name for m in item.iter_markers() if m.name in TIERS), None)
        if tier is not None and not item.get_closest_marker("timeout"):
            item.add_marker(pytest.mark.timeout(budgets[tier] if given is None else given))


SITE_TIER_MARKERS = ("model", "large_model", "gpu")


def selects_site_tiers(markexpr: str) -> bool:
    """Whether a `-m` expression names a model or GPU marker positively (`model`, not `not model`)."""
    positive = re.sub(r"\bnot\s+\w+", " ", markexpr)
    return any(re.search(rf"\b{marker}\b", positive) for marker in SITE_TIER_MARKERS)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Fail the session, listing the node ids, when a test under ``packages/`` has zero or several tier marks."""
    if selects_site_tiers(config.option.markexpr or "") and not os.environ.get(PROFILE_VARIABLE):
        raise pytest.UsageError(
            f"-m {config.option.markexpr!r} selects model or GPU tests: set {PROFILE_VARIABLE} to a site profile file"
        )
    offenders = []
    owned = [item for item in items if PACKAGES in Path(str(item.path)).resolve().parents]
    for item in owned:
        tiers = sorted(m.name for m in item.iter_markers() if m.name in TIERS)
        if len(set(tiers)) != 1:
            offenders.append(f"{item.nodeid}: {sorted(set(tiers)) or 'no tier'}")
        elif item.get_closest_marker("model") and tiers[0] not in MODEL_TIERS:
            offenders.append(f"{item.nodeid}: `model` goes with one of {sorted(MODEL_TIERS)}, not {tiers[0]!r}")
    if offenders:
        raise pytest.UsageError(
            f"each test under packages/ needs exactly one tier marker of {sorted(TIERS)}, "
            f"and `model` only beside {sorted(MODEL_TIERS)}:\n" + "\n".join(offenders)
        )
    _apply_server_bounds(owned)
    _apply_budgets(owned, config.getoption("timeout", None))
    gpu = [item for item in items if item.get_closest_marker("gpu")]
    if gpu:
        from senselab_core.runtime.hardware import (
            probe_hardware,  # noqa: PLC0415 - probed only when a gpu test is collected
        )

        if not probe_hardware().gpus:
            for item in gpu:
                item.add_marker(pytest.mark.skip(reason="needs a GPU; this host has none"))
