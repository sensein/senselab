"""Tests for `senselab_core.runtime.envs`, with `uv` faked by `fake_uv_fixture.py` at its command line."""

import fcntl
import io
import itertools
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import senselab_worker
from lease_clock_fixture import ManualClock
from lease_time_fixture import install, on_create
from senselab_core.kernel.declare import Env
from senselab_core.kernel.identity import ExecutionContext
from senselab_core.runtime import envs as envs_module
from senselab_core.runtime import locks, uv
from senselab_core.runtime.clock import Clock, SystemClock
from senselab_core.runtime.env_builds import EnvDoesNotRun, EnvRootNotWritable
from senselab_core.runtime.envs import (
    CPU_INDEX,
    LOCK_DIGEST_TAG,
    OVERLAY_DIGEST_TAG,
    CudaCompatibilityError,
    EnvHandle,
    EnvLockError,
    HostLockLacksBackend,
    LockInputs,
    ManagedPythonMissing,
    TorchIndex,
    compile_lock,
    current_env,
    ensure_env,
    installed_gaps,
    lock_digest,
    lock_identity_digest,
    pick_torch_index,
    read_lock_inputs,
)
from senselab_core.runtime.execution_settings import JobLease
from senselab_core.runtime.network import Offline
from senselab_core.runtime.profiles import Envs, ExecutionProfile
from senselab_core.runtime.uv import Uv, UvLockTimeout
from senselab_core.testing.leases import packaged_lease
from senselab_worker.digest import identity_digest
from syscall_faults_fixture import displace_before_proof

pytestmark = pytest.mark.logic

FAKE_UV = Uv((sys.executable, str(Path(__file__).with_name("fake_uv_fixture.py"))))
PROFILE_INDEX = "https://mirror.example/whl/cu126"
MIRROR = "https://user:secret@mirror.internal/whl/cu128"
SETTINGS = Envs(server_start_margin_s=1.0)
TRY_S = ExecutionProfile.packaged().worker.hello_s
LEASE = packaged_lease(30.0, 0.01, 0)


def _lock(
    tmp_path: Path, *, python: str = "3.12", torch: str = "torch==2.8.0 torchaudio==2.8.0", body: str = ""
) -> Path:
    path = tmp_path / "locks" / "demo.txt"
    path.parent.mkdir(exist_ok=True)
    ceiling = "cu128" if torch != "none" else "none"
    path.write_text(
        f"# senselab subprocess-venv lock: demo\n# python: {python}\n# torch: {torch}\n# torch-index: {ceiling}\n"
        f"numpy==2.1.0 \\\n    --hash=sha256:{'0' * 64}\n{body}"
    )
    return path


def _calls(log: Path) -> list[list[str]]:
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


@pytest.fixture
def uv_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The file the fake uv logs each call to."""
    log = tmp_path / "uv.log"
    monkeypatch.setenv("FAKE_UV_LOG", str(log))
    return log


def _ensure(  # noqa: PLR0913 - the lock and the settings, lease, clock and device it is built under
    tmp_path: Path,
    lock: Path,
    settings: Envs = SETTINGS,
    lease: JobLease = LEASE,
    clock: Clock = SystemClock(),  # noqa: B008
    device: str = "cuda",
    **given: Any,  # noqa: ANN401 - any other argument of `ensure_env`
) -> EnvHandle:
    return ensure_env(
        Env.isolated("demo"),
        lock,
        tmp_path / "envs",
        settings=settings,
        lease=lease,
        device=device,
        clock=clock,
        **{"try_s": TRY_S, "uv": FAKE_UV, **given},
    )


def _built(tmp_path: Path, lock: Path, try_s: float | None) -> str | None:
    """Return the interpreter of the build that is used without building one."""
    handle = current_env(Env.isolated("demo"), lock, tmp_path / "envs", settings=SETTINGS, device="cuda", try_s=try_s)
    return None if handle is None else handle.python


@pytest.mark.parametrize(
    ("device", "ceiling", "tag"),
    [
        ("cuda", None, "cu128"),
        ("cuda", (13, 2), "cu132"),
        ("cuda", (13, 0), "cu130"),
        ("cuda", (12, 1), "cu121"),
        ("cuda", (12, 0), "cpu"),
        ("cuda", (0, 0), "cpu"),
        ("cpu", (13, 0), "cpu"),
        ("mps", None, "cpu"),
    ],
)
def test_the_device_picks_the_index(device: str, ceiling: tuple[int, int] | None, tag: str) -> None:
    """A cuda device gets the newest CUDA index at or below the lock's ceiling; any other device the CPU index."""
    index = pick_torch_index(device, max_cuda=ceiling)
    assert index.tag == tag
    assert index.url == (CPU_INDEX if tag == "cpu" else f"https://download.pytorch.org/whl/{tag}")
    assert index.source == "device"


def test_a_cuda_env_built_on_a_host_without_cuda_installs_cuda_torch(
    tmp_path: Path, uv_log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A coordinator on a CPU node builds a cuda class's env from the CUDA index, and a cpu class's apart from it.

    No `nvidia-smi` or `nvcc` is reachable, as on a CPU node: the index is the worker's device's, not the build
    host's, so a GPU worker on another node never reuses a CPU torch build.
    """
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    lock = _lock(tmp_path)
    cuda = _ensure(tmp_path, lock, device="cuda")
    cpu = _ensure(tmp_path, lock, device="cpu")
    indexes = [c[c.index("--index-url") + 1] for c in _calls(uv_log) if "--index-url" in c]
    assert indexes == ["https://download.pytorch.org/whl/cu128", CPU_INDEX]
    assert cuda.torch_index == "https://download.pytorch.org/whl/cu128" and cpu.torch_index == CPU_INDEX
    assert cuda.python != cpu.python
    assert sorted(p.name.split("-")[1] for p in (tmp_path / "envs").glob("demo-*.json")) == ["cpu", "cu128"]


def test_profile_torch_index_overrides_the_device_and_names_its_build(tmp_path: Path, uv_log: Path) -> None:
    """The profile's `envs.torch_index` replaces the device's index, and torch installs from it."""
    assert pick_torch_index("cuda", override=PROFILE_INDEX) == TorchIndex(PROFILE_INDEX, "cu126", "profile")
    handle = _ensure(tmp_path, _lock(tmp_path), Envs(server_start_margin_s=1.0, torch_index=PROFILE_INDEX))
    (stage_one,) = [c for c in _calls(uv_log) if "--index-url" in c]
    assert stage_one[stage_one.index("--index-url") + 1] == PROFILE_INDEX
    assert handle.torch_index == PROFILE_INDEX


def test_torch_index_recorded_in_context(tmp_path: Path, uv_log: Path) -> None:
    """The env's lock, wheel set and torch index reach the execution context; a torch-free env records no index."""
    handle = _ensure(tmp_path, _lock(tmp_path))
    context = ExecutionContext(
        **handle.context_fields(),
        platform="linux-x86_64",
        numerics={"device_kind": "cuda"},
        decoder=None,
        host="node",
        protocol="p",
        model_source=None,
        env_license=None,
    )
    assert context.driver == {"torch_build": "cu128", "env_group": "demo"}
    assert context.env_lock == handle.lock_sha
    assert context.wheel_set == handle.wheel_set
    torch_free = ensure_env(
        Env.isolated("plain"),
        _lock(tmp_path, torch="none"),
        tmp_path / "envs",
        settings=SETTINGS,
        lease=LEASE,
        device="cuda",
        try_s=None,
        uv=FAKE_UV,
    )
    assert torch_free.torch_index is None
    assert torch_free.context_fields()["driver"] == {"env_group": "plain"}


_DRIVER = """
import sys
from pathlib import Path
from senselab_core.kernel.declare import Env
from senselab_core.runtime.envs import ensure_env
from senselab_core.runtime.uv import Uv
from senselab_core.runtime.profiles import ExecutionProfile
root, lock, fake = sys.argv[1:]
handle = ensure_env(Env.isolated("demo"), Path(lock), Path(root), settings=ExecutionProfile.load().envs,
                    lease=ExecutionProfile.load().lease, device="cuda",
                    try_s=ExecutionProfile.load().worker.hello_s,
                    uv=Uv((sys.executable, fake)))
print(handle.python)
"""


def _processes(tmp_path: Path, lock: Path, count: int, **fake_uv: str) -> list[str]:
    """Return the interpreter each of `count` processes gets that ensure the env of `lock` at once."""
    env = {**os.environ, **fake_uv, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    argv = [sys.executable, "-c", _DRIVER, str(tmp_path / "envs"), str(lock), FAKE_UV.command[1]]
    procs = [
        subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(count)
    ]
    outs = [p.communicate(timeout=45) for p in procs]
    assert all(p.returncode == 0 for p in procs), [err for _, err in outs]
    return [out.strip() for out, _ in outs]


def test_concurrent_build_one_install(tmp_path: Path, uv_log: Path) -> None:
    """Two processes ensuring one env build it once and get the same interpreter."""
    assert len(set(_processes(tmp_path, _lock(tmp_path), 2, FAKE_UV_DELAY="1"))) == 1
    assert [c[0] for c in _calls(uv_log)].count("venv") == 1


def test_build_refuses_without_managed_interpreter(
    tmp_path: Path, uv_log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no uv-managed interpreter, the build refuses, names `uv python install <ver>` and leaves nothing."""
    monkeypatch.setenv("FAKE_UV_UNMANAGED", "1")
    with pytest.raises(ManagedPythonMissing, match=r"uv python install 3\.14t") as info:
        _ensure(tmp_path, _lock(tmp_path, python="3.14t"))
    assert info.value.version == "3.14t"
    (venv,) = _calls(uv_log)
    assert venv[venv.index("--python-preference") + 1] == "only-managed"
    assert not [p for p in (tmp_path / "envs").iterdir() if p.is_dir()]


def test_recorded_env_names_managed_version(tmp_path: Path, uv_log: Path) -> None:
    """A free-threaded lock builds on the named managed version and the handle records it with `t`."""
    handle = _ensure(tmp_path, _lock(tmp_path, python="3.14t"))
    assert handle.python_version == "3.14.4t"
    venv = _calls(uv_log)[0]
    assert venv[:5] == ["venv", "--python", "3.14t", "--python-preference", "only-managed"]


def _swap_interpreter(python: str, target: Path | None) -> Path:
    """Link the interpreter `python` of a build to `target`, or to nothing; return the link."""
    link = Path(python)
    link.unlink()
    link.symlink_to(target or link.parent / "gone")
    return link


def _venvs(log: Path) -> int:
    return [c[0] for c in _calls(log)].count("venv")


def _interpreter(path: Path, script: str) -> Path:
    """Write a stand-in interpreter that runs the shell `script`."""
    path.write_text(f"#!/bin/sh\n{script}\n")
    path.chmod(0o755)
    return path


@pytest.mark.parametrize(
    ("bad", "why"),
    [
        (None, "No such file or directory"),
        (("#!/bin/sh\nprintf 'no GLIBC\\nand more' >&2; exit 1", 0o755), "no GLIBC"),
        (("#!/bin/sh", 0o644), "Permission denied"),
        (("of another machine", 0o755), "Exec format error"),
    ],
    ids=["gone", "fails", "not executable", "wrong format"],
)
def test_an_env_whose_interpreter_does_not_run_here_is_built_again(
    bad: tuple[str, int] | None, why: str, tmp_path: Path, uv_log: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A restored env links to an interpreter this host may lack; one warning says which build and why, in a line."""
    link, lock = tmp_path / "bad", _lock(tmp_path)
    if bad is not None:
        link.write_text(bad[0])
        link.chmod(bad[1])
    first = _swap_interpreter(_ensure(tmp_path, lock, try_s=None).python, link)
    assert _built(tmp_path, lock, TRY_S) is None
    second = _ensure(tmp_path, lock).python
    assert second != str(first)
    [warning] = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert f"the build {first.parents[1]} does not run on this host: " in warning and "built again" in warning
    assert warning.endswith(why)
    assert _ensure(tmp_path, lock).python == second == _built(tmp_path, lock, TRY_S) and _venvs(uv_log) == 2


@pytest.mark.parametrize("broken", [None, Path("/usr/bin/false")], ids=["gone", "does not run"])
def test_a_build_for_workers_on_other_hosts_is_used_untried(broken: Path | None, tmp_path: Path, uv_log: Path) -> None:
    """The coordinator does not build an env again because its own host cannot run it."""
    lock = _lock(tmp_path)
    built = _swap_interpreter(_ensure(tmp_path, lock, try_s=None).python, broken)
    assert _ensure(tmp_path, lock, try_s=None).python == str(built) == _built(tmp_path, lock, None)
    assert _venvs(uv_log) == 1


@pytest.mark.parametrize("try_s", [TRY_S, None], ids=["workers here", "workers elsewhere"])
def test_a_deleted_build_is_built_again_in_the_process_that_used_it(
    try_s: float | None, tmp_path: Path, uv_log: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """That its interpreter ran before does not stand for the build; the warning says that the build is gone."""
    lock = _lock(tmp_path)
    first = Path(_ensure(tmp_path, lock, try_s=try_s).python).parents[1]
    shutil.rmtree(first)
    second = _ensure(tmp_path, lock, try_s=try_s)
    assert Path(second.python).exists()
    [warning] = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert warning.endswith(f"the build {first} is gone")


@pytest.mark.parametrize("newest", [0, 1])
def test_the_build_whose_record_was_written_last_is_used(newest: int, tmp_path: Path, uv_log: Path) -> None:
    """Of two builds that both run, whatever their names are."""
    lock = _lock(tmp_path)
    away = tmp_path / "away"
    builds = [Path(_ensure(tmp_path, lock).python).parents[1]]
    builds[0].rename(away)
    builds.append(Path(_ensure(tmp_path, lock).python).parents[1])
    away.rename(builds[0])
    builds.sort()
    for i, build in enumerate(builds):
        os.utime(build.with_suffix(".json"), (0, 1000 + (i == newest)))
    assert Path(_ensure(tmp_path, lock).python).parents[1] == builds[newest] and _venvs(uv_log) == 2


def test_a_record_that_names_another_directory_is_not_used(tmp_path: Path, uv_log: Path) -> None:
    """A newer record that points out of the root does not win over the build beside it."""
    lock = _lock(tmp_path)
    build = Path(_ensure(tmp_path, lock).python).parents[1]
    shutil.copytree(build, tmp_path / "outside", symlinks=True)
    record = json.loads(build.with_suffix(".json").read_text())
    other = build.with_name(f"{build.name[:-32]}{'0' * 32}.json")
    other.write_text(json.dumps({**record, "directory": "../outside"}))
    os.utime(build.with_suffix(".json"), (0, 1000))
    assert Path(_ensure(tmp_path, lock).python).parents[1] == build and _venvs(uv_log) == 1


def test_a_record_that_goes_away_meanwhile_is_passed_over(tmp_path: Path, uv_log: Path) -> None:
    """A listed name with no file behind it, as after a clean-up by another process."""
    lock = _lock(tmp_path)
    build = Path(_ensure(tmp_path, lock).python).parents[1]
    build.with_name(f"{build.name[:-32]}{'0' * 32}.json").symlink_to(tmp_path / "gone")
    assert Path(_ensure(tmp_path, lock).python).parents[1] == build and _venvs(uv_log) == 1


def test_an_interpreter_is_tried_until_it_ran_once(tmp_path: Path, uv_log: Path) -> None:
    """A failure is not held against a build, and a success is not tried again in the process."""
    tries, lock = tmp_path / "tries", _lock(tmp_path)
    built = _swap_interpreter(_ensure(tmp_path, lock, try_s=None).python, None)
    assert _built(tmp_path, lock, TRY_S) is None
    _swap_interpreter(str(built), _interpreter(tmp_path / "counts", f"echo >> '{tries}'"))
    assert [_built(tmp_path, lock, TRY_S) for _ in "abc"] == [str(built)] * 3
    assert len(tries.read_text().splitlines()) == 1


def test_an_interpreter_that_cannot_be_tried_is_used(
    tmp_path: Path, uv_log: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An error that does not say that it is missing or unfit, such as of the file system; it is tried again later."""
    tries, lock = tmp_path / "tries", _lock(tmp_path)
    built = Path(_ensure(tmp_path, lock, try_s=None).python)
    _swap_interpreter(str(built), built)
    assert _ensure(tmp_path, lock).python == str(built) and "could not be tried" in caplog.text
    _swap_interpreter(str(built), _interpreter(tmp_path / "counts", f"echo >> '{tries}'"))
    assert _ensure(tmp_path, lock).python == str(built) and tries.exists() and _venvs(uv_log) == 1


def test_an_interpreter_that_does_not_answer_is_used(
    tmp_path: Path, uv_log: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """No answer is not a failure: it causes no build, a new build is published, and it is waited for only once."""
    monkeypatch.setenv("FAKE_UV_INTERPRETER", str(_interpreter(tmp_path / "waits", "exec sleep 600")))
    lock = _lock(tmp_path)
    first = _ensure(tmp_path, lock, try_s=0.01)
    assert _ensure(tmp_path, lock, try_s=0.01) == first and _venvs(uv_log) == 1
    [warning] = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert "did not answer within 0.01 s" in warning


def test_a_new_build_that_does_not_run_here_is_refused_and_not_published(
    tmp_path: Path, uv_log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The error holds the interpreter's own message; for workers on another host the build is published."""
    bad = _interpreter(tmp_path / "bad", "echo 'no GLIBC_2.38 found' >&2; exit 1")
    monkeypatch.setenv("FAKE_UV_INTERPRETER", str(bad))
    with pytest.raises(EnvDoesNotRun, match="no GLIBC_2.38 found"):
        _ensure(tmp_path, _lock(tmp_path))
    assert not list((tmp_path / "envs").glob("demo-*"))
    assert Path(_ensure(tmp_path, _lock(tmp_path), try_s=None).python).exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root removes whatever the mode")
def test_a_new_build_that_cannot_be_removed_is_named(
    tmp_path: Path, uv_log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one that does not run here; it is still not published."""
    bad = _interpreter(tmp_path / "bad", 'chmod a-w "${0%/*}"; exit 1')
    monkeypatch.setenv("FAKE_UV_INTERPRETER", str(bad))
    with pytest.raises(EnvDoesNotRun, match="could not be removed") as info:
        _ensure(tmp_path, _lock(tmp_path))
    [left] = (tmp_path / "envs").glob("demo-*")
    (left / "bin").chmod(0o755)
    assert str(left) in str(info.value)


def test_a_choice_between_builds_that_is_not_tried_is_said_once(
    tmp_path: Path, uv_log: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The newest may have been built by another host for itself; planning and running say so together once."""
    lock = _lock(tmp_path)
    older = _swap_interpreter(_ensure(tmp_path, lock).python, None).parents[1]
    newer = Path(_ensure(tmp_path, lock).python).parents[1]
    os.utime(older.with_suffix(".json"), (0, 1000))
    _swap_interpreter(str(older / "bin" / "python"), Path(sys.executable))
    caplog.clear()
    assert _built(tmp_path, lock, TRY_S) == str(newer / "bin" / "python") and not caplog.records
    for _ in range(2):
        assert _built(tmp_path, lock, None) == _ensure(tmp_path, lock, try_s=None).python
    [warning] = [r.getMessage() for r in caplog.records]
    assert warning.index(newer.name) < warning.index(older.name) and "`env_roots`" in warning


def test_offline_says_that_a_build_is_there_and_why_it_does_not_serve(tmp_path: Path, uv_log: Path) -> None:
    """Not only that a build needs the network."""
    lock = _lock(tmp_path)
    gone = _swap_interpreter(_ensure(tmp_path, lock).python, None)
    with pytest.raises(Offline, match="does not run on this host") as info:
        _ensure(tmp_path, lock, network="offline")
    assert str(gone.parents[1]) in str(info.value) and "needs the network" in str(info.value)


def test_hosts_that_share_a_root_do_not_rebuild_for_each_other(tmp_path: Path, uv_log: Path) -> None:
    """Each host uses a build whose interpreter it has, whichever was built last."""
    lock = _lock(tmp_path)

    def on(host: str) -> str:
        """Return the interpreter a process of `host` gets; only that host's own interpreter is there meanwhile."""
        own = tmp_path / host
        own.symlink_to(sys.executable)
        [python] = _processes(tmp_path, lock, 1, FAKE_UV_INTERPRETER=str(own))
        own.unlink()
        return python

    first, second = on("a"), on("b")
    assert first != second
    assert [on("a"), on("b"), on("a")] == [first, second, first] and _venvs(uv_log) == 2


def test_two_processes_that_find_an_interpreter_gone_build_once(tmp_path: Path, uv_log: Path) -> None:
    """The second waits for the first's build and uses it."""
    gone = _swap_interpreter(_ensure(tmp_path, _lock(tmp_path)).python, None)
    outs = _processes(tmp_path, _lock(tmp_path), 2, FAKE_UV_DELAY="1")
    assert len(set(outs)) == 1 and outs[0] != str(gone) and _venvs(uv_log) == 2


@pytest.fixture
def read_only(tmp_path: Path) -> Iterator[Callable[[], None]]:
    """Make the root of the envs read-only when called, and writable again at the end."""
    root = tmp_path / "envs"
    if os.geteuid() == 0:
        pytest.skip("root writes whatever the mode")
    yield lambda: root.chmod(0o555)
    root.chmod(0o755)


def test_a_root_that_cannot_be_written_serves_its_builds(
    tmp_path: Path, uv_log: Path, read_only: Callable[[], None]
) -> None:
    """Using a build writes nothing."""
    built = _ensure(tmp_path, _lock(tmp_path))
    read_only()
    assert _ensure(tmp_path, _lock(tmp_path)) == built


def test_a_build_into_a_root_that_cannot_be_written_is_refused(
    tmp_path: Path, uv_log: Path, read_only: Callable[[], None]
) -> None:
    """The refusal names the root, why its build does not serve, and the setting to change."""
    gone = _swap_interpreter(_ensure(tmp_path, _lock(tmp_path)).python, None)
    read_only()
    with pytest.raises(EnvRootNotWritable, match="env_roots") as info:
        _ensure(tmp_path, _lock(tmp_path))
    assert str(tmp_path / "envs") in str(info.value) and str(gone.parents[1]) in str(info.value)


def test_a_root_that_cannot_be_read_holds_no_build(tmp_path: Path, uv_log: Path, read_only: Callable[[], None]) -> None:
    """Planning reads none, and the refusal to build says why none was found."""
    _ensure(tmp_path, _lock(tmp_path))
    (tmp_path / "envs").chmod(0)
    assert _built(tmp_path, _lock(tmp_path), TRY_S) is None
    with pytest.raises(EnvRootNotWritable, match="cannot be read"):
        _ensure(tmp_path, _lock(tmp_path))


def test_a_permission_the_build_lacks_elsewhere_is_not_blamed_on_the_root(tmp_path: Path) -> None:
    """Such as a `uv` that is not executable."""
    tool = tmp_path / "uv"
    tool.write_text("")
    with pytest.raises(PermissionError, match=re.escape(str(tool))):
        _ensure(tmp_path, _lock(tmp_path), uv=Uv((str(tool),)))


def test_reuse_and_rebuild_on_changed_lock(tmp_path: Path, uv_log: Path) -> None:
    """An unchanged lock reuses the env; a changed lock rebuilds it and leaves the old build for running workers."""
    first = _ensure(tmp_path, _lock(tmp_path))
    assert _ensure(tmp_path, _lock(tmp_path)) == first
    assert [c[0] for c in _calls(uv_log)].count("venv") == 1
    changed = _ensure(tmp_path, _lock(tmp_path, body="scipy==1.14.0\n"))
    assert changed.lock_sha != first.lock_sha
    assert changed.wheel_set != first.wheel_set
    assert Path(first.python).exists()
    assert [c[0] for c in _calls(uv_log)].count("venv") == 2


def test_a_wheel_set_leaves_out_senselab_itself(tmp_path: Path) -> None:
    """Two commits of senselab with the same libraries share the results of the tools that run in the host env."""

    def wheel_set(name: str, *installed: str) -> str:
        for dist in installed:
            (tmp_path / name / f"{dist}.dist-info").mkdir(parents=True)
        return envs_module._wheel_set(tmp_path / name)

    ours = ("senselab-{}", "senselab_core-{}", "senselab_worker-{}")
    first = wheel_set("a", "numpy-2.0.0", *(o.format("2.0.0.dev1") for o in ours))
    assert first == wheel_set("b", "numpy-2.0.0", *(o.format("2.0.0.dev1+1.gabcdef0") for o in ours))
    assert first != wheel_set("c", "numpy-2.0.1", *(o.format("2.0.0.dev1") for o in ours))
    assert first != wheel_set("d", "numpy-2.0.0", "senselab_plugin-1.0")


def test_missing_wheel_is_cuda_compatibility_error(
    tmp_path: Path, uv_log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A torch pin the routed index lacks is a typed error naming the profile override."""
    monkeypatch.setenv("FAKE_UV_NO_WHEEL", "1")
    with pytest.raises(CudaCompatibilityError, match=r"torch==2\.8\.0") as info:
        _ensure(tmp_path, _lock(tmp_path))
    assert "envs.torch_index" in str(info.value)
    assert "SENSELAB_TORCH_INDEX_URL" not in str(info.value)


HANG_S = 60.0
AT_ONCE = uv.UvPolicy(lock_wait_s=3600, say_after_s=0)
LOCKS = "/home/user/.cache/uv/wheels-v8/index/abc"
HELD = f"{LOCKS}/torch/2.8.0-cp312.lock"
OTHER = f"{LOCKS}/numpy/2.1.0-cp312.lock"
TIMED_OUT = (
    "error: Failed to download `torch==2.8.0`\n"
    "  cause: Failed to acquire lock on the distribution cache\n"
    f"  cause: Timeout (42s) when waiting for lock on `{HELD}` at `{HELD}`, is another uv process running? "
    "You can set `UV_LOCK_TIMEOUT` to increase the timeout.\n"
)


@pytest.fixture
def said() -> Iterator[threading.Event]:
    """Set once the log says that a build waits."""
    event = threading.Event()

    class Seen(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if "waiting" in record.getMessage():
                event.set()

    seen = Seen()
    logging.getLogger("senselab").addHandler(seen)
    yield event
    logging.getLogger("senselab").removeHandler(seen)


def _uv_that(script: str, waits: uv.UvPolicy = AT_ONCE) -> Uv:
    """Return a uv that runs `script`, which prints uv's own lock lines with `wait`, `take` and `free`."""
    lines = (
        "import os, sys, time\n"
        "say = lambda text: print(text, file=sys.stderr, flush=True)\n"
        "wait = lambda at: say(f'INFO Waiting to acquire exclusive lock for `{at}` at `{at}`')\n"
        "take = lambda at: say(f'TRACE Acquired exclusive lock for `{at}`')\n"
        "free = lambda at: say(f'TRACE Released lock at `{at}`')\n"
        f"held, other = {HELD!r}, {OTHER!r}\n"
    )
    return Uv((sys.executable, "-c", lines + script), waits)


def _after(said: threading.Event, act: Callable[..., None], *given: object) -> None:
    if said.wait(HANG_S):
        act(*given)


def _timers() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == uv.WAIT_TIMER]


def test_uv_waits_an_hour_for_a_lock_or_as_long_as_the_user_says(monkeypatch: pytest.MonkeyPatch) -> None:
    """A value uv cannot read, for which it would wait its own 300 s, counts as none."""
    fake, seen = Uv((sys.executable, "-c", "import os; print(os.environ['UV_LOCK_TIMEOUT'])")), []
    for given in (None, "42", "", "1h"):
        monkeypatch.delenv("UV_LOCK_TIMEOUT", raising=False)
        if given is not None:
            monkeypatch.setenv("UV_LOCK_TIMEOUT", given)
        seen.append(fake().stdout.strip())
    assert seen == ["3600", "42", "3600", "3600"]


def test_a_long_wait_for_locks_is_said_once_with_their_names(
    tmp_path: Path, said: threading.Event, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The line names no home directory, and uv's lock lines are not in what the caller reads."""
    go = tmp_path / "go"
    threading.Thread(target=_after, args=(said, go.touch), daemon=True).start()
    ran = _uv_that(
        "say('Resolved'); wait(held)\n"
        f"while not os.path.exists({str(go)!r}): time.sleep(0.01)\n"
        "wait(other); take(held); take(other); free(held); say('Prepared'); print('out')"
    )()
    assert caplog.messages == ["uv is waiting for another install to release its cache locks: torch/2.8.0-cp312.lock"]
    assert (ran.returncode, ran.stdout, ran.stderr) == (0, "out\n", "Resolved\nPrepared\n")
    assert _timers() == []


@pytest.mark.parametrize("end", ["take(held)", "sys.exit(2)", "take(held); wait(other); sys.exit(2)"])
def test_a_wait_that_ends_soon_is_not_said_and_leaves_no_thread(end: str, caplog: pytest.LogCaptureFixture) -> None:
    """Whether uv got the lock or failed."""
    ran = _uv_that(f"wait(held); {end}", uv.UvPolicy.load_default())()
    assert ran.returncode == (2 if "exit" in end else 0) and caplog.messages == [] and _timers() == []


def test_a_user_who_stops_a_waiting_build_stops_uv_too(tmp_path: Path, said: threading.Event) -> None:
    """An interrupt ends uv and the thread that would have said the wait."""
    main, pid = threading.main_thread().ident, tmp_path / "pid"
    assert main is not None
    threading.Thread(target=_after, args=(said, signal.pthread_kill, main, signal.SIGINT), daemon=True).start()
    with pytest.raises(KeyboardInterrupt):
        _uv_that(f"open({str(pid)!r}, 'w').write(str(os.getpid())); wait(held); time.sleep({HANG_S})")()
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid.read_text()), 0)
    assert _timers() == []


def test_a_lock_uv_did_not_get_is_named_with_its_package(
    tmp_path: Path, uv_log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The error has no home directory, its cause has uv's whole text, and the unfinished build is gone."""
    monkeypatch.setenv("FAKE_UV_STDERR", TIMED_OUT)
    with pytest.raises(UvLockTimeout, match="UV_LOCK_TIMEOUT") as info:
        _ensure(tmp_path, _lock(tmp_path))
    error = info.value
    assert (error.package, error.lock, error.waited_s) == ("torch==2.8.0", "torch/2.8.0-cp312.lock", 42)
    assert "another install is probably still running" in str(error) and "/home" not in str(error)
    assert TIMED_OUT.strip() in str(error.__cause__)
    assert [p.name for p in (tmp_path / "envs").iterdir() if p.is_dir()] == []


def test_a_lock_error_in_other_words_comes_through_whole(
    tmp_path: Path, uv_log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The words of uv are its own to change."""
    text = TIMED_OUT.replace("when waiting for lock on", "while another process held")
    monkeypatch.setenv("FAKE_UV_STDERR", text)
    with pytest.raises(RuntimeError) as info:
        _ensure(tmp_path, _lock(tmp_path))
    assert type(info.value) is RuntimeError and text.strip() in str(info.value)


def test_the_real_uv_names_a_held_lock_in_the_words_read_here(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, said: threading.Event, caplog: pytest.LogCaptureFixture
) -> None:
    """A held lock of an empty cache, and no download."""
    real, cache, python = Uv(Uv.find().command, AT_ONCE), tmp_path / "cache", tmp_path / "venv"
    monkeypatch.setenv("UV_CACHE_DIR", str(cache))
    monkeypatch.setenv("UV_LOCK_TIMEOUT", "1")
    assert real("venv", "--offline", "--python", sys.executable, str(python)).returncode == 0
    with (cache / ".lock").open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        ran = real("pip", "install", "--offline", "--python", str(python), "torch==2.8.0")
    with pytest.raises(UvLockTimeout) as info:
        uv.check(ran, "install torch")
    assert (info.value.lock, info.value.waited_s) == ("cache/.lock", 1)
    assert said.is_set() and [m for m in caplog.messages if m.endswith("cache/.lock")] == caplog.messages[:1]
    assert "TRACE" not in ran.stderr and "INFO" not in ran.stderr


def test_the_cuda_error_names_the_build_and_no_userinfo(
    tmp_path: Path, uv_log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The error reaches Slurm output: it names the build and the index without its `user:secret@`."""
    monkeypatch.setenv("FAKE_UV_NO_WHEEL", "1")
    with pytest.raises(CudaCompatibilityError) as info:
        _ensure(tmp_path, _lock(tmp_path), Envs(server_start_margin_s=1.0, torch_index=MIRROR))
    text = str(info.value)
    assert "cu128" in text and "mirror.internal/whl/cu128" in text
    assert "secret" not in text and "user:" not in text


def test_the_env_record_holds_no_userinfo_and_still_matches(tmp_path: Path, uv_log: Path) -> None:
    """An index with userinfo is recorded without it; a second call finds the build and does not redo it."""
    settings = Envs(server_start_margin_s=1.0, torch_index=MIRROR)
    first = _ensure(tmp_path, _lock(tmp_path), settings)
    again = _ensure(tmp_path, _lock(tmp_path), settings)
    records = [p.read_text() for p in (tmp_path / "envs").glob("*.json")]
    assert records and all("secret" not in r and "user:" not in r for r in records)
    assert first.torch_index == again.torch_index == "https://mirror.internal/whl/cu128"
    assert [c[0] for c in _calls(uv_log)].count("venv") == 1


def test_worker_runtime_is_an_overlay(tmp_path: Path, uv_log: Path) -> None:
    """The worker runtime is copied into the env without a distribution, so the wheel set ignores it."""
    handle = _ensure(tmp_path, _lock(tmp_path))
    site = next((Path(handle.python).parent.parent / "lib").glob("python*/site-packages"))
    assert (site / "senselab_worker" / "launch.py").is_file()
    assert not list(site.glob("senselab_worker*.dist-info"))


def test_worker_modules_are_placed_where_the_worker_imports_them(tmp_path: Path, uv_log: Path) -> None:
    """A declared worker module is importable by its dotted name; a changed source is a new env, the old one kept."""
    source = tmp_path / "src" / "mod.py"
    source.parent.mkdir()
    source.write_text("VALUE = 1\n")
    workers = {"demo_pkg.sub.mod": source}
    lock = _lock(tmp_path)

    def build() -> Path:
        handle = ensure_env(
            Env.isolated("demo"),
            lock,
            tmp_path / "envs",
            settings=SETTINGS,
            lease=LEASE,
            device="cuda",
            try_s=None,
            uv=FAKE_UV,
            workers=workers,
        )
        return next((Path(handle.python).parent.parent / "lib").glob("python*/site-packages"))

    def value(site: Path) -> str:
        run = subprocess.run(
            [sys.executable, "-c", "import demo_pkg.sub.mod as m; print(m.VALUE)"],
            env={**os.environ, "PYTHONPATH": str(site)},
            capture_output=True,
            text=True,
            check=True,
        )
        return run.stdout.strip()

    site = build()
    assert value(site) == "1" and not list(site.glob("demo_pkg*.dist-info"))
    source.write_text("VALUE = 22\n")
    changed = build()
    assert changed != site and value(changed) == "22" and value(site) == "1"


def test_host_env_requires_a_managed_interpreter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A host env is this interpreter, refused when it is not uv-managed."""
    lock = tmp_path / "uv.lock"
    lock.write_text('version = 1\n[[package]]\nname = "numpy"\nversion = "2.1.0"\n')
    monkeypatch.setenv("FAKE_UV_PYTHON_DIR", str(Path(sys.base_prefix).resolve().parent))
    handle = ensure_env(
        Env.host(),
        lock,
        tmp_path,
        settings=SETTINGS,
        lease=LEASE,
        device="cpu",
        try_s=None,
        uv=FAKE_UV,
        requirements=["numpy"],
    )
    assert handle.python == sys.executable
    assert handle.torch_index is None
    monkeypatch.setenv("FAKE_UV_PYTHON_DIR", str(tmp_path / "elsewhere"))
    with pytest.raises(ManagedPythonMissing, match="uv python install"):
        ensure_env(
            Env.host(),
            lock,
            tmp_path,
            settings=SETTINGS,
            lease=LEASE,
            device="cpu",
            try_s=None,
            uv=FAKE_UV,
            requirements=["numpy"],
        )


def test_other_venv_failure_is_not_managed_python_missing(
    tmp_path: Path, uv_log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `uv venv` failure that is not a missing interpreter surfaces as uv's own error, without the install hint."""
    monkeypatch.setenv("FAKE_UV_VENV_FAIL", "1")
    with pytest.raises(RuntimeError, match="Permission denied") as info:
        _ensure(tmp_path, _lock(tmp_path))
    assert not isinstance(info.value, ManagedPythonMissing)


def _plant_lease(tmp_path: Path, clock: ManualClock, age_s: float) -> Path:
    overlay = identity_digest(OVERLAY_DIGEST_TAG, [senselab_worker.runtime_identity(), []])
    lease = tmp_path / "envs" / f"demo-cu128-{overlay[:16]}.lease"
    (lease / ("0" * 32)).mkdir(parents=True)
    for path in (lease / ("0" * 32), lease):
        clock.plant(path, age_s)
    return lease


def test_profile_lease_bound_breaks_an_expired_build_lease(
    tmp_path: Path, uv_log: Path, lease_clock: Callable[..., ManualClock]
) -> None:
    """The profile's `lease.stale_after_s` reaches the build lease: older is broken at once, younger is waited out."""
    clock = lease_clock(storage_root=tmp_path)
    _plant_lease(tmp_path, clock, age_s=120.0)
    old = packaged_lease(60.0, 0.33, 0)
    _ensure(tmp_path, _lock(tmp_path), lease=old, clock=clock)
    assert clock.slept == [], "an expired lease is broken without a wait"
    lease = _plant_lease(tmp_path, clock, age_s=0.0)
    young = packaged_lease(1.0, 0.33, 0)
    _ensure(tmp_path, _lock(tmp_path, body="scipy==1.14.0\n"), lease=young, clock=clock)
    assert young.stale_after_s <= clock.now() < young.stale_after_s + locks.settings(young).poll_max, "held until stale"
    assert not lease.exists()


def test_the_build_lease_outlasts_its_stale_bound_while_it_beats(
    tmp_path: Path, uv_log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before the build's record is written the storage clock passes the lease's stale bound; it is never broken."""
    clock = install(monkeypatch)
    on_create(monkeypatch, ".demo-", lambda: clock.outlast(tmp_path / "envs", LEASE))
    handle = _ensure(tmp_path, _lock(tmp_path))
    assert clock.attempts == 4 and clock.breaks == 0
    assert handle.python and list((tmp_path / "envs").glob("demo-*.json"))


def test_a_waiter_behind_a_hung_builder_that_keeps_renewing_outwaits_the_locks_of_uv_and_says_so(  # noqa: PLR0913
    tmp_path: Path,
    uv_log: Path,
    lease_clock: Callable[..., ManualClock],
    monkeypatch: pytest.MonkeyPatch,
    said: threading.Event,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A builder that renews but never finishes holds the waiter `stale_after_s + wait_s` and uv's three lock waits.

    The holder's mark is stamped afresh at each of the waiter's polls, as its heartbeat would be across that time.
    """
    lock = _lock(tmp_path)
    overlay = identity_digest(OVERLAY_DIGEST_TAG, [senselab_worker.runtime_identity(), []])
    resource = tmp_path / "envs" / f"demo-cu128-{overlay[:16]}"
    resource.parent.mkdir(parents=True)
    renewals = itertools.count(1)

    monkeypatch.setenv("UV_LOCK_TIMEOUT", "50")

    def renew(_: float) -> None:
        assert said.wait(HANG_S)
        stamp = time.time() + next(renewals)
        [holder] = locks.lockfile(resource).iterdir()
        os.utime(holder, (stamp, stamp))

    clock = lease_clock(on_sleep=renew)
    with locks.lease(resource, settings=locks.settings(LEASE)):
        with pytest.raises(locks.LeaseTimeout, match="another process"):
            _ensure(tmp_path, lock, clock=clock, uv=Uv(FAKE_UV.command, AT_ONCE))
    assert clock.now() == pytest.approx(LEASE.stale_after_s + LEASE.wait_s + 3 * 50)
    assert [m for m in caplog.messages if "waiting" in m] == [
        f"waiting for another process that builds env {resource.name}"
    ]


def test_a_builder_displaced_just_before_publishing_does_not_publish(
    tmp_path: Path, uv_log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record is published only after a fresh `mkdir` proves the lease; a displaced builder uses, not publishes."""
    displaced = displace_before_proof(monkeypatch, ".lease")
    handle = _ensure(tmp_path, _lock(tmp_path))
    assert displaced and Path(handle.python).exists()
    assert list((tmp_path / "envs").glob("demo-*.json")) == []


def _uv_lock(tmp_path: Path, *packages: tuple[str, str], extras: dict[str, dict[str, list[str]]] | None = None) -> Path:
    path = tmp_path / "uv.lock"
    text = "version = 1\n"
    for name, version in packages:
        text += f'[[package]]\nname = "{name}"\nversion = "{version}"\n'
        if name in (extras or {}):
            text += "[package.optional-dependencies]\n"
            for extra, deps in extras[name].items():  # type: ignore[index]
                text += f"{extra} = [" + ", ".join(f'{{ name = "{d}" }}' for d in deps) + "]\n"
    path.write_text(text)
    return path


def _host(tmp_path: Path, lock: Path, requirements: list[str]) -> EnvHandle:
    return ensure_env(
        Env.host(),
        lock,
        tmp_path,
        settings=SETTINGS,
        lease=LEASE,
        device="cpu",
        try_s=None,
        uv=FAKE_UV,
        requirements=requirements,
    )


def test_host_without_a_lock_checks_the_installed_packages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With no lock, a host env is opened when the installed distributions satisfy the requirements."""
    monkeypatch.setenv("FAKE_UV_PYTHON_DIR", str(Path(sys.base_prefix).resolve().parent))
    handle = ensure_env(
        Env.host(),
        None,
        tmp_path,
        settings=SETTINGS,
        lease=LEASE,
        device="cpu",
        try_s=None,
        uv=FAKE_UV,
        requirements=["numpy", "pytest>=1"],
    )
    assert handle.python == sys.executable and handle.lock_sha
    assert installed_gaps(["numpy>=0", "no-such-dist-xyz", "numpy<0.1", "no-such-dist-xyz; python_version < '3'"]) == [
        "no-such-dist-xyz",
        "numpy<0.1",
    ]


def test_host_without_a_lock_refuses_a_real_gap(tmp_path: Path) -> None:
    """With no lock, a requirement the installed packages do not satisfy refuses the backend, naming it."""
    with pytest.raises(HostLockLacksBackend, match="no-such-dist-xyz"):
        ensure_env(
            Env.host(),
            None,
            tmp_path,
            settings=SETTINGS,
            lease=LEASE,
            device="cpu",
            try_s=None,
            uv=FAKE_UV,
            requirements=["numpy", "no-such-dist-xyz"],
        )


def test_host_refused_when_lock_lacks_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A host env is refused unless the root lock covers every requirement of its backend, version included."""
    monkeypatch.setenv("FAKE_UV_PYTHON_DIR", str(Path(sys.base_prefix).resolve().parent))
    lock = _uv_lock(tmp_path, ("numpy", "2.1.0"), ("Some_Pkg", "1.0"), ("torch", "2.4.0"))
    assert _host(tmp_path, lock, ["numpy>=2", "some-pkg==1.0", "numpy"]).python == sys.executable
    for missing in ("absent-pkg>=1", "some-pkg==2.0", "torch>=2.8,<2.9", "numpy>=3", "pkg @ https://x.example/p.whl"):
        with pytest.raises(HostLockLacksBackend, match="Env.isolated") as info:
            _host(tmp_path, lock, ["numpy", missing])
        assert missing in str(info.value)


def test_host_marker_and_extras(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A requirement whose marker is false here is skipped; an extra needs its locked dependencies."""
    monkeypatch.setenv("FAKE_UV_PYTHON_DIR", str(Path(sys.base_prefix).resolve().parent))
    lock = _uv_lock(tmp_path, ("a", "1.0"), ("b", "1.0"), extras={"a": {"x": ["b"], "y": ["c"]}})
    assert _host(tmp_path, lock, ["a", "absent; python_version < '3'", "a[x]"]).python == sys.executable
    with pytest.raises(HostLockLacksBackend):
        _host(tmp_path, lock, ["a[y]"])
    with pytest.raises(HostLockLacksBackend):
        _host(tmp_path, lock, ["a[nope]"])
    with pytest.raises(HostLockLacksBackend):
        _host(tmp_path, lock, ["absent; python_version >= '3'"])


def test_host_requires_requirements_and_valid_ones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A host env with no requirements, or an unparsable one, is refused outright."""
    monkeypatch.setenv("FAKE_UV_PYTHON_DIR", str(Path(sys.base_prefix).resolve().parent))
    lock = _uv_lock(tmp_path, ("a", "1.0"))
    for requirements in ([], ["not a requirement!"]):
        with pytest.raises(EnvLockError):
            _host(tmp_path, lock, requirements)


def _inputs(**changes: object) -> LockInputs:
    fields: dict[str, object] = {
        "name": "demo", "requirements": ("numpy>=2", "torch>=2"), "python": "3.12",
        "exclude_newer": "2026-10-02T00:00:00Z", "max_cuda": (13, 0), "quarantined": ("lightning!=2.6.2",),
        "base": ("numpy",),
    }  # fmt: skip
    return LockInputs(**{**fields, **changes})  # type: ignore[arg-type]


@pytest.mark.parametrize(("tag", "served"), [("cp312-cp312", True), ("py3-none", True), ("cp313-cp313", False)])
def test_a_wheel_serves_its_python_or_every_python(tag: str, served: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """An index serves a version for Python 3.12 by a wheel built for 3.12, or by one for every Python 3."""
    page = f"<a>torchvision-0.29.2+cu132-{tag}-manylinux_2_28_x86_64.whl</a>"
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_, **__: io.BytesIO(page.encode()))
    asked = ("torchvision", "0.29.2", "cu132", "3.12", ("linux", "x86_64"), 1.0)
    assert envs_module._wheel_on_index(*asked) is served


def test_lock_header_is_tagged_digest(tmp_path: Path, uv_log: Path) -> None:
    """A compiled lock carries `# identity-digest: <registered tag> <digest of its inputs>`, not a bare sha256."""
    from senselab_worker.digest import IDENTITY_TAGS

    inputs = _inputs()
    text = compile_lock(inputs, uv=FAKE_UV, check_torch_index=False)
    path = tmp_path / "demo.txt"
    path.write_text(text)
    tag, digest = lock_identity_digest(path)
    assert tag == LOCK_DIGEST_TAG and tag in IDENTITY_TAGS
    assert digest == lock_digest(inputs)
    assert "requirements-sha256" not in text and "# torch-index: cu130" in text
    assert "# exclude-newer: 2026-10-02T00:00:00Z" in text and "numpy==1.0.0" in text
    compiles = [c for c in _calls(uv_log) if c[:2] == ["pip", "compile"]]
    assert compiles and all(c[c.index("--python-preference") + 1] == "only-managed" for c in compiles)
    assert all(c[c.index("--exclude-newer") + 1] == inputs.exclude_newer for c in compiles)


def test_torchvision_is_pinned_from_the_torch_index_and_left_out_of_the_body() -> None:
    """Torchvision is built for one CUDA like torch, so its pin is in the header and its wheel is not in the body."""
    text = compile_lock(
        _inputs(requirements=("numpy>=2", "torch>=2", "torchvision")), uv=FAKE_UV, check_torch_index=False
    )
    assert "# torch: torch==1.0.0 torchvision==1.0.0\n" in text
    assert "numpy==1.0.0" in text and "torchvision==1.0.0 \\" not in text


@pytest.mark.parametrize(
    "change",
    [
        {"exclude_newer": "2026-10-03T00:00:00Z"},
        {"quarantined": ()},
        {"base": ()},
        {"requirements": ("numpy>=2",)},
        {"python": "3.13"},
        {"max_cuda": (12, 8)},
        {"excluded": ("pyaudio",)},
    ],
)
def test_every_resolution_input_changes_the_digest(change: dict[str, object]) -> None:
    """The digest covers each input of the resolution; the env's name is not one."""
    assert lock_digest(_inputs(**change)) != lock_digest(_inputs())
    assert lock_digest(_inputs(name="other")) == lock_digest(_inputs())


def test_lock_inputs_file_is_read(tmp_path: Path) -> None:
    """`read_lock_inputs` reads the packaged inputs and refuses another format."""
    root = Path(__file__).parents[4] / "packages/senselab/src/senselab/data/env_locks/inputs.yaml"
    inputs = read_lock_inputs(root)
    assert set(inputs) == {
        "av",
        "crisperwhisper",
        "vllm-server",
        "pii-spans",
        "pyannote",
        "speechbrain",
        "praat",
        "opensmile",
        "yamnet",
        "brouhaha",
        "gliner",
        "presidio",
        "spacy",
        "stanza",
        "nemo",
        "video-transformers",
        "vllm-video",
        "vllm-glimmer",
        "opencv",
        "opencv-face",
        "mediapipe-face",
        "body-pose",
        "pyfeat",
        "torch-face",
        "qwen-asr",
        "maai",
        "clairic",
        "clearvoice",
    }
    assert inputs["vllm-server"].max_cuda == (13, 0) and inputs["pii-spans"].quarantined
    assert inputs["nemo"].quarantined == ("lightning!=2.6.2,!=2.6.3", "pytorch-lightning!=2.6.2,!=2.6.3")
    bad = tmp_path / "inputs.yaml"
    bad.write_text("format: other@1.0\n")
    with pytest.raises(EnvLockError, match="format"):
        read_lock_inputs(bad)
