"""The venv markers: a run in a venv synced from another uv.lock, or holding another checkout's packages, says so."""

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest
import senselab_core
import senselab_worker

pytestmark = pytest.mark.logic

_spec = importlib.util.spec_from_file_location("packages_conftest", Path(__file__).resolve().parents[3] / "conftest.py")
assert _spec and _spec.loader
hooks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hooks)


@pytest.fixture
def lock(tmp_path: Path) -> Path:
    """A uv.lock."""
    path = tmp_path / "uv.lock"
    path.write_text("version = 1\n")
    return path


def test_a_mismatched_digest_shows_the_marker(tmp_path: Path, lock: Path) -> None:
    """A venv whose recorded digest is another lock's prints STALE VENV."""
    (tmp_path / hooks.LOCK_DIGEST).write_text("0" * 64 + "\n")
    assert hooks.venv_status(tmp_path, lock).startswith("STALE VENV")


def test_a_matching_digest_does_not(tmp_path: Path, lock: Path) -> None:
    """A venv synced from this lock is not stale."""
    (tmp_path / hooks.LOCK_DIGEST).write_text(hashlib.sha256(lock.read_bytes()).hexdigest() + "\n")
    assert not hooks.venv_status(tmp_path, lock).startswith("STALE VENV")


def test_an_unrecorded_digest_is_reported_as_unknown(tmp_path: Path, lock: Path) -> None:
    """A venv with no recorded digest is reported as unrecorded, not as stale or current."""
    assert hooks.venv_status(tmp_path, lock).startswith("venv lock digest: unrecorded")


def test_a_worker_package_of_another_checkout_shows_the_marker(tmp_path: Path) -> None:
    """An editable install of another tree is named; this tree's own, a copy in the venv and no install are not."""
    packages, other = tmp_path / "this" / "packages", tmp_path / "other" / "packages"
    worker = Path("senselab-worker") / "src" / "senselab_worker"
    copied = tmp_path / "venv" / "lib" / "site-packages" / "senselab_worker"
    assert hooks.workers_status(other / worker, packages).startswith("WORKERS OF ANOTHER TREE")
    assert [hooks.workers_status(p, packages) for p in (packages / worker, copied, None)] == ["", "", ""]


def test_a_run_of_another_checkouts_packages_shows_that_marker(tmp_path: Path) -> None:
    """One of this process's packages is enough; this tree's own and copies in the venv are not named."""
    packages, other = tmp_path / "this" / "packages", tmp_path / "other" / "packages"
    copied = tmp_path / "venv" / "lib" / "site-packages"
    own = {name: packages / name for name in hooks.OWN}
    said = hooks.tree_status({**own, "senselab_core": other / "senselab-core" / "src" / "senselab_core"}, packages)
    assert said.startswith("ANOTHER TREE UNDER TEST") and "another checkout's senselab_core;" in said
    assert hooks.tree_status(own, packages) == hooks.tree_status({n: copied / n for n in hooks.OWN}, packages) == ""


def test_this_processs_packages_are_found() -> None:
    """They are the ones the tests import."""
    found = hooks.imported_packages()
    assert found["senselab_core"] == Path(senselab_core.__file__).resolve().parent
    assert found["senselab_worker"] == Path(senselab_worker.__file__).resolve().parent


def test_the_worse_marker_stands_alone(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Workers of another tree go without saying when the whole run is of one."""
    monkeypatch.setattr(hooks, "installed_worker", lambda _: tmp_path / "other" / "senselab_worker")
    for own, marker in (({}, "WORKERS OF ANOTHER TREE"), ({"senselab": tmp_path}, "ANOTHER TREE UNDER TEST")):
        monkeypatch.setattr(hooks, "imported_packages", lambda own=own: own)
        assert [line for line in hooks.pytest_report_header() if "ANOTHER TREE" in line][0].startswith(marker)
        assert len([line for line in hooks.pytest_report_header() if "ANOTHER TREE" in line]) == 1


def test_the_installed_worker_package_is_found() -> None:
    """It is the one an interpreter that ignores the import path of this process imports."""
    found = hooks.installed_worker(sys.executable)
    assert found is not None and (found / "__init__.py").is_file()
