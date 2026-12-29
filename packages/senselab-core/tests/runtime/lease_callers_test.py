"""Every runtime lease is pydra's, built by `runtime.locks`: one bound, the measured delay, pydra's errors."""

import ast
import logging
import os
import shutil
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import senselab_core
from lease_clock_fixture import ManualClock
from senselab_core.kernel.declare import Env
from senselab_core.kernel.identity import Attestation
from senselab_core.runtime import locks
from senselab_core.runtime.bep028 import LabelMap
from senselab_core.runtime.envs import ensure_env
from senselab_core.runtime.execution.services import ServiceRegistry
from senselab_core.runtime.execution.workers import loaded
from senselab_core.runtime.measures import MeasureRoots, PeerProbing, Unleased
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.revision import record_resolution
from senselab_core.runtime.storage import StorePolicy
from senselab_core.runtime.uv import Uv
from senselab_core.testing.calibration_samples import UNIT
from senselab_core.testing.leases import packaged_lease

pytestmark = pytest.mark.logic

SOURCE = Path(senselab_core.__file__).parent
RUNTIME = sorted((SOURCE / "runtime").rglob("*.py"))
LOCKS = SOURCE / "runtime" / "locks.py"
LEASE = packaged_lease(4.0, 0.2, wait_s=10.0)
IDENTITY = Attestation(engine_version="0.31.0", served_model="org/m", model_identity="a" * 40, config_digest="c" * 64)
FAKE_UV = Path(__file__).with_name("fake_uv_fixture.py")
LOCK = "# senselab subprocess-venv lock: demo\n# python: 3.12\n# torch: none\n# torch-index: none\n"
FRESH_BUILD = textwrap.dedent(
    """
    import sys
    from pathlib import Path
    from senselab_core.kernel.declare import Env
    from senselab_core.runtime.envs import ensure_env
    from senselab_core.runtime.uv import Uv
    from senselab_core.runtime.execution_settings import LeaseBoundError
    from senselab_core.runtime.profiles import ExecutionProfile
    from senselab_core.vendor.pydra.workers.pool import probe as probes

    have = dict.fromkeys(probes.ProbeResult._PRIMITIVES, True)
    probes.probe = lambda root, **_: probes.ProbeResult(**have, mtime_delay=150.0)
    profile = ExecutionProfile.packaged()
    try:
        ensure_env(Env.isolated("demo"), Path(sys.argv[2]), Path(sys.argv[1]), settings=profile.envs,
                   lease=profile.lease, device="cpu", try_s=None, uv=Uv(("false",)))
    except LeaseBoundError:
        print("LeaseBoundError")
    """
)
"""A fresh process whose every probe measures 150 s, past the packaged lease's bound, building one env."""
GONE = ("Lease", "LeaseState", "BrokenLease", "LEASE_SUFFIX", "keep_alive")
"""senselab's own lease names, which no module defines or exports."""


def _lock(tmp_path: Path) -> Path:
    path = tmp_path / "demo.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(LOCK + "numpy==2.1.0 \\\n    --hash=sha256:" + "0" * 64 + "\n")
    return path


def _build_env(root: Path) -> None:
    """Build one env under `root` with the stand-in uv."""
    ensure_env(
        Env.isolated("demo"),
        _lock(root.parent),
        root,
        settings=ExecutionProfile.packaged().envs,
        lease=LEASE,
        device="cpu",
        try_s=None,
        uv=Uv((sys.executable, str(FAKE_UV))),
    )


def _trees() -> list[tuple[Path, ast.Module]]:
    return [(p, ast.parse(p.read_text())) for p in RUNTIME]


def _called(node: ast.Call) -> str:
    return ast.unparse(node.func)


def test_every_runtime_lease_is_built_from_lease_settings() -> None:
    """Only `runtime.locks` constructs pydra's `DirectoryLease` or `LeaseSettings`; others call `locks.lease`."""
    built = sorted(
        f"{path.relative_to(SOURCE)}:{node.lineno}"
        for path, tree in _trees()
        if path != LOCKS
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and _called(node).split(".")[-1] in {"DirectoryLease", "LeaseSettings", "at", "under"}
        and "Lease" in _called(node)
    )
    assert built == []


def test_no_senselab_lease_class_remains() -> None:
    """No senselab module defines a lease class or exports senselab's lease names; locks' errors are pydra's."""
    defined = sorted(
        f"{path.relative_to(SOURCE)}:{node.lineno} {node.name}"
        for path, tree in _trees()
        for node in ast.walk(tree)
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
        and node.name in {*GONE, "LeaseTimeout", "LeaseUnavailable", "LeaseLost", "LeaseRefused"}
    )
    assert defined == []
    assert [n for n in GONE if hasattr(locks, n)] == []
    pydra = pytest.importorskip("senselab_core.vendor.pydra.engine.lease")
    for name in ("DirectoryLease", "LeaseSettings", "LeaseTimeout", "LeaseUnavailable", "LeaseLost", "LeaseRefused"):
        assert getattr(locks, name) is getattr(pydra, name)


@pytest.fixture
def taken(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Record each `DirectoryLease` built, by pydra's own constructor."""
    pydra = pytest.importorskip("senselab_core.vendor.pydra.engine.lease")
    built: list[Any] = []
    real = pydra.DirectoryLease.__attrs_post_init__

    def record(self: Any) -> None:  # noqa: ANN401 - pydra's DirectoryLease
        real(self)
        built.append(self)

    monkeypatch.setattr(pydra.DirectoryLease, "__attrs_post_init__", record)
    return built


@pytest.fixture
def measured(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], list[Path]]:
    """Answer every probe of pydra's with a measured mtime delay; return the roots it was asked for."""
    probes = pytest.importorskip("senselab_core.vendor.pydra.workers.pool.probe")
    have = dict.fromkeys(probes.ProbeResult._PRIMITIVES, True)
    asked: list[Path] = []

    def answer(delay: float) -> list[Path]:
        def probe(root: Path, **_: object) -> Any:  # noqa: ANN401 - pydra's ProbeResult
            asked.append(Path(root))
            return probes.ProbeResult(**have, mtime_delay=delay)

        monkeypatch.setattr(probes, "probe", probe)
        return asked

    return answer


def test_measured_delay_reaches_every_runtime_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, taken: list[Any], measured: Callable[[float], list[Path]]
) -> None:
    """Every lease under an unprobed root carries the delay measured on its own root, probed at the take."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    delay = 0.5
    asked = measured(delay)
    record_resolution("org/m", "main", "b" * 40, "run-1", lease=LEASE)
    LabelMap(tmp_path / "runs" / "run", lease=LEASE).assign([("content:" + "2" * 64, "a.wav")])
    ServiceRegistry(tmp_path / "registry", lease=LEASE).reserve(IDENTITY).close()
    roots = MeasureRoots((tmp_path / "measures",), StorePolicy.load_default(), "own", os.geteuid(), lease=LEASE)
    probe_lease = roots.probe_lease(UNIT)
    assert not isinstance(probe_lease, (PeerProbing, Unleased))
    with probe_lease:
        pass
    _build_env(tmp_path / "envs")
    assert [lease.settings.attribute_delay for lease in taken] == [delay] * 5
    assert tmp_path / "registry" in asked and tmp_path / "envs" in asked


def test_runs_under_one_runs_root_probe_it_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, measured: Callable[[float], list[Path]]
) -> None:
    """Manifests and label maps of two runs under one runs root probe that root once in a process, not each run."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    asked = measured(0.5)
    for run in ("run-1", "run-2"):
        record_resolution("org/m", "main", "b" * 40, run, lease=LEASE)
        LabelMap(tmp_path / "runs" / run, lease=LEASE).assign([("content:" + "2" * 64, "a.wav")])
    assert sorted(asked) == sorted([tmp_path / "cache" / "2x" / "runs", tmp_path / "runs"])


def test_an_unprobed_env_root_measured_beyond_the_bound_is_refused_in_a_fresh_process(tmp_path: Path) -> None:
    """A fresh process building an env under a root it never probed measures it, and a 150 s delay is refused."""
    result = subprocess.run(
        [sys.executable, "-c", FRESH_BUILD, str(tmp_path / "envs"), str(_lock(tmp_path))],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.stdout.strip().splitlines()[-1:] == ["LeaseBoundError"], result.stderr


def test_service_stops_when_its_lease_is_taken_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, taken: list[Any]
) -> None:
    """A service whose holder directory was taken over reads `prove()` on its idle tick and reports itself gone."""
    pydra = pytest.importorskip("senselab_core.vendor.pydra.engine.lease")
    proved: list[bool] = []
    real = pydra.DirectoryLease.prove

    def recorded(self: Any) -> bool:  # noqa: ANN401 - pydra's DirectoryLease
        proved.append(real(self))
        return proved[-1]

    monkeypatch.setattr(pydra.DirectoryLease, "prove", recorded)
    service = ServiceRegistry(tmp_path / "registry", lease=LEASE).reserve(IDENTITY)
    try:
        assert service.idle_s() < float("inf") and proved == [True]
        (held,) = taken
        shutil.rmtree(held.token_dir)
        assert service.idle_s() == float("inf") and proved == [True, False]
    finally:
        service.close()


def test_unavailable_is_caught_before_timeout() -> None:
    """Pydra's `LeaseUnavailable` is a `LeaseTimeout`, so no handler names it after one catching a `LeaseTimeout`."""
    assert issubclass(locks.LeaseUnavailable, locks.LeaseTimeout)
    broader = {"LeaseTimeout", "TimeoutError", "OSError", "Exception", "BaseException"}
    shadowed = []
    for path, tree in _trees():
        for node in ast.walk(tree):
            if not isinstance(node, ast.Try):
                continue
            seen: set[str] = set()
            for handler in node.handlers:
                names = {ast.unparse(n).split(".")[-1] for n in ast.walk(handler.type)} if handler.type else broader
                if "LeaseUnavailable" in names and seen & broader:
                    shadowed.append(f"{path.relative_to(SOURCE)}:{handler.lineno}")
                seen |= names
    assert shadowed == []

    def unavailable() -> Any:  # noqa: ANN401 - never returns
        raise locks.LeaseUnavailable("refused", Path("x"), None, None, PermissionError(13, "refused"))

    with pytest.raises(locks.LeaseUnavailable):
        loaded(unavailable)


def test_break_is_logged_from_pydras_broke(
    tmp_path: Path, lease_clock: Callable[..., ManualClock], caplog: pytest.LogCaptureFixture
) -> None:
    """A take that broke a stale holder logs each entry of pydra's `broke` to senselab's log."""
    resource = tmp_path / "resource"
    clock = lease_clock(storage_root=tmp_path)
    with locks.lease(resource, settings=locks.settings(LEASE)):
        clock.advance(10 * LEASE.stale_after_s)
        with (
            caplog.at_level(logging.WARNING, logger="senselab"),
            locks.lease(resource, settings=locks.settings(LEASE), clock=clock) as second,
        ):
            assert len(second.broke) == 1
    assert [r.name for r in caplog.records if "took over" in r.getMessage()] == ["senselab"]
