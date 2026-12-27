"""A pixi env is built from a committed manifest and lock; `pixi` is faked by `fake_pixi_fixture.py`."""

import json
import sys
from pathlib import Path

import pytest
from senselab_core.kernel.declare import Env
from senselab_core.runtime.envs import EnvLockError, Pixi, ensure_env, lock_file_sha
from senselab_core.runtime.profiles import Envs, ExecutionProfile
from senselab_core.testing.leases import packaged_lease

pytestmark = pytest.mark.logic

FAKE_PIXI = Pixi((sys.executable, str(Path(__file__).with_name("fake_pixi_fixture.py"))))
TRY_S = ExecutionProfile.packaged().worker.hello_s
SETTINGS = Envs(server_start_margin_s=1.0)
LEASE = packaged_lease(30.0, 0.01, 0)
LOCK_BODY = "version: 6\npackages:\n- conda: https://conda.example/linux-64/ffmpeg-9.1.0-gpl_h1_902.conda\n"


def _lock(tmp_path: Path, body: str = LOCK_BODY, *, manifest: bool = True) -> Path:
    path = tmp_path / "locks" / "demo.pixi.lock"
    path.parent.mkdir(exist_ok=True)
    path.write_text(body)
    if manifest:
        path.with_name("demo.pixi.toml").write_text("[workspace]\nname = 'demo'\n")
    return path


@pytest.fixture
def pixi_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The file the fake pixi logs each call to."""
    log = tmp_path / "pixi.log"
    monkeypatch.setenv("FAKE_PIXI_LOG", str(log))
    return log


def _calls(log: Path) -> list[list[str]]:
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def _ensure(tmp_path: Path, lock: Path, workers: dict[str, Path] | None = None) -> object:
    return ensure_env(
        Env.isolated("demo"),
        lock,
        tmp_path / "envs",
        settings=SETTINGS,
        lease=LEASE,
        device="cpu",
        try_s=TRY_S,
        workers=workers,
        pixi=FAKE_PIXI,
    )


def test_a_pixi_lock_is_installed_locked_from_its_manifest(tmp_path: Path, pixi_log: Path) -> None:
    """The build copies the manifest and lock beside each other and runs `pixi install --locked` on them."""
    lock = _lock(tmp_path)
    handle = _ensure(tmp_path, lock)
    [call] = _calls(pixi_log)
    manifest = Path(call[call.index("--manifest-path") + 1])
    assert call[:2] == ["install", "--locked"] and manifest.name == "pixi.toml"
    assert (manifest.parent / "pixi.lock").read_text() == lock.read_text()
    assert manifest.read_text() == lock.with_name("demo.pixi.toml").read_text()
    assert handle.python == str(manifest.parent / ".pixi" / "envs" / "default" / "bin" / "python")  # type: ignore[attr-defined]


def test_the_env_is_named_by_its_lock_and_conda_packages(tmp_path: Path, pixi_log: Path) -> None:
    """The context records the lock file's digest and the digest of the conda packages the prefix holds."""
    lock = _lock(tmp_path)
    first_sha = lock_file_sha(lock)
    first = _ensure(tmp_path, lock)
    changed = _ensure(
        tmp_path, _lock(tmp_path, LOCK_BODY + "- conda: https://conda.example/noarch/zlib-1.3.1-h1_0.conda\n")
    )
    assert first.lock_sha == first_sha != changed.lock_sha  # type: ignore[attr-defined]
    assert changed.wheel_set != first.wheel_set  # type: ignore[attr-defined]
    assert changed.torch_index is None and changed.context_fields()["driver"] == {"env_group": "demo"}  # type: ignore[attr-defined]


def test_an_unchanged_lock_reuses_the_env_and_a_changed_one_rebuilds_it(tmp_path: Path, pixi_log: Path) -> None:
    """One install per lock content; the superseded build stays for workers running in it."""
    first = _ensure(tmp_path, _lock(tmp_path))
    assert _ensure(tmp_path, _lock(tmp_path)) == first
    assert len(_calls(pixi_log)) == 1
    other = _ensure(tmp_path, _lock(tmp_path, LOCK_BODY + "# a new pin\n"))
    assert other != first and Path(first.python).exists()  # type: ignore[attr-defined]
    assert len(_calls(pixi_log)) == 2


def test_the_worker_runtime_and_modules_are_overlaid_into_the_prefix(tmp_path: Path, pixi_log: Path) -> None:
    """The overlay lands in the prefix's site-packages, as it does in a venv."""
    source = tmp_path / "mod.py"
    source.write_text("VALUE = 1\n")
    handle = _ensure(tmp_path, _lock(tmp_path), {"demo_pkg.mod": source})
    site = next((Path(handle.python).parent.parent / "lib").glob("python*/site-packages"))  # type: ignore[attr-defined]
    assert (site / "senselab_worker" / "launch.py").is_file() and (site / "demo_pkg" / "mod.py").is_file()


def test_a_lock_without_its_manifest_is_refused(tmp_path: Path, pixi_log: Path) -> None:
    """A pixi lock is installed against its manifest; one that has none beside it is an env lock error."""
    with pytest.raises(EnvLockError, match="manifest"):
        _ensure(tmp_path, _lock(tmp_path, manifest=False))
    assert not _calls(pixi_log)


def test_a_failed_install_names_pixi_and_leaves_no_build(
    tmp_path: Path, pixi_log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The error carries pixi's message, and no half-built directory is left under the root."""
    monkeypatch.setenv("FAKE_PIXI_FAIL", "1")
    with pytest.raises(RuntimeError, match="pixi could not install.*not up to date"):
        _ensure(tmp_path, _lock(tmp_path))
    assert not [p for p in (tmp_path / "envs").iterdir() if p.is_dir() and not p.name.endswith(".lease")]
