"""The storage check: pydra's probe once per root, its refusal, and the measured delay in every lease a run takes."""

import ast
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import senselab_core
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.runtime import locks
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.events import runs_root
from senselab_core.runtime.execution.run import RESULTS_DIR
from senselab_core.runtime.execution.warm import PoolSession, check_storage, recorded_delay
from senselab_core.runtime.execution_settings import LeaseBoundError
from senselab_core.runtime.planner import InvalidGraph, plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.revision import cache_root
from senselab_core.runtime.storage import StorageUnsupported

pytestmark = pytest.mark.logic

probes = pytest.importorskip("senselab_core.vendor.pydra.workers.pool.probe")
LeaseSettings = pytest.importorskip("senselab_core.vendor.pydra.engine.lease").LeaseSettings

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
def probed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Probed]:
    """Replace pydra's probe by `answer(root)`; return the roots it was asked for, in order.

    The cache root is this test's own, so no root this process probed before answers from the probe's cache.
    """
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))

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
    calls = probed(lambda root: _probed(delay if root == store else 0.0))
    assert check_storage(PROFILE, store) == delay
    with PoolSession(PROFILE, tmp_path / "session", store) as session:
        assert session.store.lease_settings.attribute_delay == delay
        assert session.pool.settings.lease.attribute_delay == delay
    assert calls == [store, tmp_path / "session", runs_root(tmp_path / "session")]


def test_a_session_whose_run_root_pydra_refuses_fails_at_open(tmp_path: Path, probed: Probed) -> None:
    """A session's run root is probed with its root and store: one pydra refuses refuses the session."""
    refused = runs_root(tmp_path / "runs")
    probed(lambda root: _probed(0.0, fsync_dir=root != refused))
    with pytest.raises(StorageUnsupported, match="fsync_dir"):
        PoolSession(PROFILE, tmp_path / "session", tmp_path / "store", run_root=tmp_path / "runs")


def test_a_reopened_pool_keeps_its_recorded_delay_when_the_measurement_is_within_it(
    tmp_path: Path, probed: Probed
) -> None:
    """A reopen measuring another delay within the pool's recorded one opens under the recorded lease."""
    floored = _with_lease(attribute_delay_s=1.0)
    first, again = tmp_path / "first", tmp_path / "again"
    probed(lambda root: _probed({first: 1.3, again: 1.1}.get(root, 0.2)))
    with PoolSession(floored, tmp_path / "session", first) as session:
        assert session.pool.settings.lease.attribute_delay == 1.3
    with PoolSession(floored, tmp_path / "session", again) as session:
        assert session.pool.settings.lease.attribute_delay == 1.3
        assert session.store.lease_settings.attribute_delay == 1.3


def test_a_reopened_pool_is_refused_when_the_measurement_exceeds_its_recorded_delay(
    tmp_path: Path, probed: Probed
) -> None:
    """A delay measured above the one the pool was opened under refuses the reopen, naming both."""
    floored = _with_lease(attribute_delay_s=1.0)
    first, again = tmp_path / "first", tmp_path / "again"
    probed(lambda root: _probed(1.5 if root == again else 0.2))
    with PoolSession(floored, tmp_path / "session", first):
        pass
    with pytest.raises(StorageUnsupported, match=r"1\.5.*1\b"):
        PoolSession(floored, tmp_path / "session", again)


GRAPH = Graph(
    inputs={"text": "list[json]"},
    nodes=(TaskNode(id="a", task="no.such_task", task_version="1"),),  # refused after the storage check
    edges=(Edge(source="input.text", target="a.text", kind="map"),),
    outputs={"value": "a.value"},
)
ROWS = RecordSet([Record(id="r0", inputs={"text": ValueInput(value="x")})])


def test_plan_refuses_a_root_pydra_refuses(probed: Probed) -> None:
    """`plan` probes the result store's root and the run directory root before it resolves anything."""
    calls = probed(lambda _: _probed(0.0, fsync_dir=False))
    with pytest.raises(StorageUnsupported, match="fsync_dir"):
        plan(GRAPH, ROWS, config=RunConfig(), execution=PROFILE)
    assert calls == [cache_root() / RESULTS_DIR, runs_root()]


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes through any mode")
def test_plan_leaves_an_unwritable_cache_root_unjudged(
    tmp_path: Path, probed: Probed, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read-only cache root (a shared store read by many) is not probed, made or refused: the plan goes on."""
    calls = probed(lambda _: _probed(0.0))
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o555)
    monkeypatch.setenv("SENSELAB_CACHE", str(shared / "cache"))
    try:
        with pytest.raises(InvalidGraph):
            plan(GRAPH, ROWS, config=RunConfig(), execution=PROFILE)
    finally:
        shared.chmod(0o755)
    assert calls == [] and list(shared.iterdir()) == []


@pytest.mark.parametrize("kind", ["directory", "symlink"])
def test_a_pool_header_that_cannot_be_read_is_refused_typed(tmp_path: Path, kind: str) -> None:
    """A `pool.json` that is a directory or a symlink is `StorageUnsupported` naming the header."""
    pool = tmp_path / "pool"
    pool.mkdir()
    if kind == "directory":
        (pool / "pool.json").mkdir()
    else:
        (tmp_path / "elsewhere.json").write_text('{"lease": {"attribute_delay": 9}}')
        (pool / "pool.json").symlink_to(tmp_path / "elsewhere.json")
    with pytest.raises(StorageUnsupported, match="pool.json"):
        recorded_delay(pool, 0.5)


def test_a_pool_without_a_header_takes_the_delay_given(tmp_path: Path) -> None:
    """No header yet: the pool is new, and opens under the delay given."""
    assert recorded_delay(tmp_path / "pool", 0.5) == 0.5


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
    assert locks.settings(floored.lease, 0.5).attribute_delay == 1.0


def test_missed_beats_reaches_pydras_bound() -> None:
    """`lease.missed_beats` is the bound's: `(1 + missed_beats) × renew_fraction × stale_after_s + delay`."""
    assert locks.settings(_with_lease(missed_beats=3).lease, 0.0).missed_beats == 3
    assert locks.settings(PROFILE.lease, 1.0).attribute_delay == 1.0
    with pytest.raises(LeaseBoundError, match=r"\(1 \+ 3\)"):
        locks.settings(_with_lease(missed_beats=3).lease, 1.0)


def test_a_lease_whose_beat_cannot_outrun_the_attribute_delay_is_refused() -> None:
    """2 × 0.33 × 300 + 102 ≥ 300: a lease one beat late could look stale, so pydra's bound refuses it."""
    with pytest.raises(LeaseBoundError, match=r"102.*300"):
        locks.settings(ExecutionProfile.load(CLUSTER, {"lease": {"attribute_delay_s": 102}}).lease, 0.0)
    assert locks.settings(ExecutionProfile.load(CLUSTER).lease, 101.0).attribute_delay == 101


def test_no_senselab_probe_remains() -> None:
    """No senselab module defines a storage probe or a second lease bound; the check calls pydra's probe and refusal."""
    gone = {"StorageCapabilities", "probe_capabilities", "checked_lease", "check_bound", "_mtime_after_entry"}
    source = Path(senselab_core.__file__).parent
    defined = sorted(
        f"{path.relative_to(source)}:{node.lineno} {node.name}"
        for path in source.rglob("*.py")
        if not path.is_relative_to(source / "vendor")
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in gone
    )
    assert defined == []
    called = {}
    for module, function in (("execution/warm.py", "check_storage"), ("locks.py", "probe")):
        tree = ast.parse((source / "runtime" / module).read_text())
        probe_module = next(
            alias.asname or alias.name
            for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module == "senselab_core.vendor.pydra.workers.pool"
            for alias in node.names
            if alias.name == "probe"
        )
        body = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == function)
        called[function] = {
            ast.unparse(node.func).replace(probe_module, "probe")
            for node in ast.walk(body)
            if isinstance(node, ast.Call)
        }
    assert "probe.refusal" in called["check_storage"] and "locks.probe" in called["check_storage"]
    assert "probe.probe" in called["probe"]
