"""The storage check: pydra's probe once per root, its refusal, and the measured delay in every lease a run takes."""

import ast
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import senselab_core
from senselab_core.runtime.execution.warm import PoolSession, check_storage, lease_settings
from senselab_core.runtime.execution_settings import LeaseBoundError
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.storage import StorageUnsupported

pytestmark = pytest.mark.logic

probes = pytest.importorskip("pydra.workers.pool.probe")
LeaseSettings = pytest.importorskip("pydra.engine.lease").LeaseSettings

LEASE = {"stale_after_s": 4.0, "renew_fraction": 0.2, "attribute_delay_s": 0, "wait_s": 10.0}
CPU = {"devices": ["cpu"], "resource_classes": {"cpu": {"device": "cpu", "mem_bytes": 2**30, "max_workers": 1}}}
PROFILE = ExecutionProfile.load("laptop", {**CPU, "lease": LEASE})
"""A profile whose lease bound leaves room above its own attribute delay."""

CLUSTER = (
    next(p for p in Path(__file__).resolve().parents if p.name == "packages")
    / "senselab-core/tests/data/profiles/cluster.yaml"
)


def _with_lease(**keys: float) -> ExecutionProfile:
    return ExecutionProfile.load("laptop", {**CPU, "lease": {**LEASE, **keys}})


def _between(profile: ExecutionProfile) -> float:
    """Return the delay halfway between the profile's attribute delay and the largest its lease bound allows."""
    lease = profile.lease
    largest = lease.stale_after_s * (1 - (1 + lease.missed_beats) * lease.renew_fraction)
    return (lease.attribute_delay_s + largest) / 2


def _probed(delay: float, **missing: bool) -> Any:  # noqa: ANN401 - pydra's ProbeResult, imported only when present
    """Return pydra's probe result of a root with every primitive but `missing`, a change seen `delay` late."""
    have = dict.fromkeys(probes.ProbeResult._PRIMITIVES, True) | missing
    return probes.ProbeResult(**have, mtime_delay=delay)


Probed = Callable[[Callable[[Path], Any]], list[Path]]
"""Installs an answer in place of pydra's probe and returns the roots it is asked for."""


@pytest.fixture
def probed(monkeypatch: pytest.MonkeyPatch) -> Iterator[Probed]:
    """Replace pydra's probe by `answer(root)`; return the roots it was asked for, in order."""

    def install(answer: Callable[[Path], Any]) -> list[Path]:
        calls: list[Path] = []

        def probe(root: Path, **_: object) -> Any:  # noqa: ANN401 - as `_probed`
            calls.append(Path(root))
            return answer(Path(root))

        monkeypatch.setattr(probes, "probe", probe)
        return calls

    yield install


def test_root_senselab_accepts_is_accepted_by_the_pool(tmp_path: Path, probed: Probed) -> None:
    """A root whose measured delay senselab's check accepts opens a pool under the run's leases."""
    delay = _between(PROFILE)
    probed(lambda _: _probed(delay))
    check_storage(PROFILE, tmp_path / "session")
    with PoolSession(PROFILE, tmp_path / "session", tmp_path / "store") as session:
        assert session.pool.settings.lease.attribute_delay == delay


def test_measured_delay_reaches_lease_settings(tmp_path: Path, probed: Probed) -> None:
    """The lease settings a run's pool and store take carry the attribute delay its storage measured."""
    delay = _between(PROFILE)
    store = tmp_path / "store"
    probed(lambda root: _probed(delay if root == store else 0.0))
    assert check_storage(PROFILE, store) == delay
    with PoolSession(PROFILE, tmp_path / "session", store) as session:
        assert session.store.lease_settings.attribute_delay == delay
        assert session.pool.settings.lease.attribute_delay == delay


def test_one_probe_per_root_per_process(tmp_path: Path, probed: Probed) -> None:
    """Each root is probed by pydra once in a process, however many checks name it."""
    calls = probed(lambda _: _probed(0.0))
    first, second = tmp_path / "a", tmp_path / "b"
    check_storage(PROFILE, first, second)
    check_storage(PROFILE, second, first)
    check_storage(PROFILE, first)
    assert calls == [first, second]


@pytest.mark.parametrize("kind", ["delay", "primitive"])
def test_root_above_the_bound_is_refused_once_with_pydras_reason(tmp_path: Path, probed: Probed, kind: str) -> None:
    """A delay pydra's lease bound refuses, or a primitive pydra's refusal names, refuses the root: probed once."""
    stale = PROFILE.lease.stale_after_s
    found = _probed(stale) if kind == "delay" else _probed(0.0, fsync_dir=False)
    calls = probed(lambda _: found)
    error: type[Exception]
    if kind == "delay":
        with pytest.raises(ValueError) as pydras:
            LeaseSettings(stale_after=stale, renew_fraction=PROFILE.lease.renew_fraction, attribute_delay=stale)
        error, reason = LeaseBoundError, str(pydras.value)
    else:
        error, reason = StorageUnsupported, probes.refusal(found, PROFILE.lease.attribute_delay_s)
    root = tmp_path / "root"
    for _ in range(2):
        with pytest.raises(error) as refused:
            check_storage(PROFILE, root)
        assert reason in str(refused.value)
    assert calls == [root]


def test_profile_delay_is_a_floor(tmp_path: Path, probed: Probed) -> None:
    """The delay a run's leases take is the larger of the profile's `lease.attribute_delay_s` and the measured one."""
    floored = _with_lease(attribute_delay_s=1.0)
    below, above = tmp_path / "below", tmp_path / "above"
    probed(lambda root: _probed(0.5 if root == below else 1.5))
    assert check_storage(floored, below) == 1.0
    assert check_storage(floored, above) == 1.5
    assert lease_settings(floored, 0.5).attribute_delay == 1.0


def test_missed_beats_reaches_pydras_bound() -> None:
    """`lease.missed_beats` is the bound's: `(1 + missed_beats) × renew_fraction × stale_after_s + delay`."""
    assert lease_settings(_with_lease(missed_beats=3), 0.0).missed_beats == 3
    assert lease_settings(PROFILE, 1.0).attribute_delay == 1.0
    with pytest.raises(LeaseBoundError, match=r"\(1 \+ 3\)"):
        lease_settings(_with_lease(missed_beats=3), 1.0)


def test_a_lease_whose_beat_cannot_outrun_the_attribute_delay_is_refused() -> None:
    """2 × 0.33 × 300 + 102 ≥ 300: a lease one beat late could look stale, so pydra's bound refuses it."""
    with pytest.raises(LeaseBoundError, match=r"102.*300"):
        lease_settings(ExecutionProfile.load(CLUSTER, {"lease": {"attribute_delay_s": 102}}), 0.0)
    assert lease_settings(ExecutionProfile.load(CLUSTER), 101.0).attribute_delay == 101


def test_no_senselab_probe_remains() -> None:
    """No senselab module defines a storage probe or a second lease bound; the check imports pydra's probe."""
    gone = {"StorageCapabilities", "probe_capabilities", "checked_lease", "check_bound", "_mtime_after_entry"}
    source = Path(senselab_core.__file__).parent
    defined = sorted(
        f"{path.relative_to(source)}:{node.lineno} {node.name}"
        for path in source.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in gone
    )
    assert defined == []
    warm = ast.parse((source / "runtime" / "execution" / "warm.py").read_text())
    probe_module = next(
        alias.asname or alias.name
        for node in warm.body
        if isinstance(node, ast.ImportFrom) and node.module == "pydra.workers.pool"
        for alias in node.names
        if alias.name == "probe"
    )
    check = next(n for n in ast.walk(warm) if isinstance(n, ast.FunctionDef) and n.name == "check_storage")
    called = {ast.unparse(node.func) for node in ast.walk(check) if isinstance(node, ast.Call)}
    assert {f"{probe_module}.probe", f"{probe_module}.refusal"} <= called
