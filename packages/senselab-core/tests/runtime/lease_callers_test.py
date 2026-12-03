"""Every runtime lease is pydra's, built by `runtime.locks`: one bound, the measured delay, pydra's errors."""

import ast
import logging
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import senselab_core
from lease_clock_fixture import ManualClock
from senselab_core.kernel.identity import Attestation
from senselab_core.runtime import locks
from senselab_core.runtime.bep028 import LabelMap
from senselab_core.runtime.execution.services import ServiceRegistry
from senselab_core.runtime.execution.workers import loaded
from senselab_core.runtime.revision import record_resolution
from senselab_core.testing.leases import packaged_lease

pytestmark = pytest.mark.logic

SOURCE = Path(senselab_core.__file__).parent
RUNTIME = sorted((SOURCE / "runtime").rglob("*.py"))
LOCKS = SOURCE / "runtime" / "locks.py"
LEASE = packaged_lease(4.0, 0.2, wait_s=10.0)
IDENTITY = Attestation(engine_version="0.31.0", served_model="org/m", model_identity="a" * 40, config_digest="c" * 64)
GONE = ("Lease", "LeaseState", "BrokenLease", "LEASE_SUFFIX", "keep_alive")
"""senselab's own lease names, which no module defines or exports."""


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
        and _called(node).split(".")[-1] in {"DirectoryLease", "LeaseSettings", "at"}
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


def test_every_lease_call_takes_its_settings_at_the_measured_delay() -> None:
    """Each `lease(...)` outside `runtime.locks` passes settings made by `settings` at `measured_delay` of a path."""
    unmeasured = sorted(
        f"{path.relative_to(SOURCE)}:{node.lineno}"
        for path, tree in _trees()
        if path != LOCKS
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _called(node).split(".")[-1] == "lease"
        if not any(
            k.arg == "settings" and "settings(" in ast.unparse(k.value) and "measured_delay(" in ast.unparse(k.value)
            for k in node.keywords
        )
    )
    assert unmeasured == []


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
def measured(monkeypatch: pytest.MonkeyPatch) -> Callable[[Path, float], None]:
    """Answer pydra's probe of a root with a measured mtime delay, and probe it, as a run's storage check does."""
    probes = pytest.importorskip("senselab_core.vendor.pydra.workers.pool.probe")
    have = dict.fromkeys(probes.ProbeResult._PRIMITIVES, True)

    def at(root: Path, delay: float) -> None:
        monkeypatch.setattr(probes, "probe", lambda *_, **__: probes.ProbeResult(**have, mtime_delay=delay))
        locks.probe(root, limit=LEASE.stale_after_s)

    return at


def test_measured_delay_reaches_every_runtime_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, taken: list[Any], measured: Callable[[Path, float], None]
) -> None:
    """A manifest, label map and service lease under a probed root carry the delay measured there."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    delay = 0.5
    measured(tmp_path, delay)
    record_resolution("org/m", "main", "b" * 40, "run-1", lease=LEASE)
    labels = LabelMap(tmp_path / "run", lease=LEASE)
    labels.assign([("content:" + "2" * 64, "a.wav")])
    ServiceRegistry(tmp_path / "registry", lease=LEASE).reserve(IDENTITY).close()
    assert [lease.settings.attribute_delay for lease in taken] == [delay] * 3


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
