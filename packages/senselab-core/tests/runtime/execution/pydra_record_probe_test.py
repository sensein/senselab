"""What the pinned pydra's identity record and pool do with the shapes the pydra alignment block relies on.

A probe that pydra satisfies today passes; one that needs an upstream change is a strict xfail naming it.
"""

import hashlib
import importlib
import os
import sys
import threading
import typing
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from elements_fixture import HEAR, SPLIT, packaged_here
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.kernel.identity import EXACT_SLICE
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.executor import ElementRef
from senselab_core.runtime.execution.hashing import register_identity_digests
from senselab_core.runtime.execution.runner import compile_plan
from senselab_core.runtime.planner import Plan, plan
from senselab_core.testing.pools import POOL_PROFILE

pytestmark = pytest.mark.contract

python = pytest.importorskip("senselab_core.vendor.pydra.compose.python")
resident = pytest.importorskip("senselab_core.vendor.pydra.engine.resident")
digests = pytest.importorskip("senselab_core.vendor.pydra.utils.digest")
identity = pytest.importorskip("senselab_core.vendor.pydra.utils.identity")
job_module = pytest.importorskip("senselab_core.vendor.pydra.engine.job")
lease = pytest.importorskip("senselab_core.vendor.pydra.engine.lease")
portable_store = pytest.importorskip("senselab_core.vendor.pydra.engine.portable.store")
submitter_module = pytest.importorskip("senselab_core.vendor.pydra.engine.submitter")
classes = pytest.importorskip("senselab_core.vendor.pydra.workers.pool.classes")
pool_module = pytest.importorskip("senselab_core.vendor.pydra.workers.pool.pool")
pool_settings = pytest.importorskip("senselab_core.vendor.pydra.workers.pool.settings")
substrates = pytest.importorskip("senselab_core.vendor.pydra.workers.pool.substrate")
general = pytest.importorskip("senselab_core.vendor.pydra.utils.general")
hashing = pytest.importorskip("senselab_core.vendor.pydra.utils.hash")

PROVIDER = "probe_fake"
"""The name of the fake provider of the pool probes."""
TASKS = f'''
from senselab_core.vendor.pydra.compose import python
from senselab_core.vendor.pydra.engine.resident import Provided


class Fake:
    name = "{PROVIDER}"

    def load(self, spec, device):
        return spec

    def close(self, obj):
        pass

    def footprint(self, spec):
        return None

    def measure(self, obj):
        return None

    def version(self):
        return "1"


def node(worker: Provided[object, "{PROVIDER}"], x: int) -> int:
    return x + 1


Node = python.define(node, version="1", name="Node")
'''
"""A node-class task: a provided worker, a declared version, no supplied checksum."""
MODULE = "pydra_record_probe_tasks"


def _record(task: object) -> dict[str, Any]:
    return typing.cast(dict[str, Any], identity.task_record(task))


def _declared(fn: Any, **kw: Any) -> Any:  # noqa: ANN401 - a pydra task class
    """Return `fn` as a pydra task class with a declared version, as every senselab node class has."""
    return python.define(fn, version="1", **kw)


def _value(x: object) -> int:  # noqa: ARG001 - the record, not the call, is probed
    return 0


def _optional(x: int, y: int | None) -> int:  # noqa: ARG001 - the record, not the call, is probed
    return x


def _carried(x: int, carried: object) -> int:  # noqa: ARG001 - the record, not the call, is probed
    return x


def _provided(worker: object, x: int) -> int:  # noqa: ARG001 - the record, not the call, is probed
    return x


def test_record_of_senselab_typed_input_names_no_distribution(monkeypatch: pytest.MonkeyPatch) -> None:
    """A senselab-typed input names no distribution in the record when senselab-core is library code (a wheel)."""
    register_identity_digests()
    monkeypatch.setenv("PYDRA_USER_PACKAGES", "-senselab_core")
    element = ElementRef(
        key_digest="python-" + "0" * 64,
        port="p",
        index=0,
        element_identity="content:" + "0" * 64,
        element_hasher=EXACT_SLICE,
    )
    if hashing.owner_of(type(element).__module__) is None:
        pytest.skip("pydra resolves no distribution owning the imported senselab_core (sources outside its install)")
    record = _record(_declared(_value, name="Value")(x=element))
    assert record["task"]["values"] == []


def _split_plan(consumed: bool) -> Plan:
    nodes = [TaskNode(id="split", task=SPLIT.name, task_version="1")]
    edges = [Edge(source="input.spans", target="split.spans", kind="map")]
    if consumed:
        nodes.append(TaskNode(id="hear", task=HEAR.name, task_version="1"))
        edges.append(Edge(source="split.segments", target="hear.audio", kind="map"))
    graph = Graph(inputs={"spans": "list[json]"}, nodes=tuple(nodes), edges=tuple(edges))
    records = RecordSet([Record(id="r0", inputs={"spans": ValueInput(value="a,b")})])
    return plan(graph, records, config=RunConfig(), execution=POOL_PROFILE)


@pytest.fixture
def elements_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The planner reads the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


@pytest.mark.usefixtures("elements_registry")
def test_node_outputs_independent_of_consumers() -> None:
    """The compiled `split` node declares the same outputs whether or not a `map` consumer reads its list port."""

    def outputs(consumed: bool) -> list[str]:
        [node] = [n for n in compile_plan(_split_plan(consumed)).construct().nodes if n.name == "n_split"]
        return sorted(f.name for f in general.get_fields(type(node._task).Outputs))

    assert outputs(consumed=True) == outputs(consumed=False)


@pytest.mark.parametrize(
    ("variable", "value"),
    [("PYDRA_USER_PACKAGES", "probe_package")] + [("PYDRA_CODE_HASH", t) for t in hashing.CODE_HASH_TIERS],
)
def test_pydra_settings_do_not_rekey_a_task_that_reached_nothing(
    monkeypatch: pytest.MonkeyPatch, variable: str, value: str
) -> None:
    """A versioned task that reached nothing keeps its checksum under any `PYDRA_USER_PACKAGES` or `PYDRA_CODE_HASH`."""
    task_class = _declared(_optional, name="Rekeyed")
    monkeypatch.delenv("PYDRA_USER_PACKAGES", raising=False)
    monkeypatch.delenv("PYDRA_CODE_HASH", raising=False)
    unset = identity.record_checksum(_record(task_class(x=1)))
    monkeypatch.setenv(variable, value)
    assert identity.record_checksum(_record(task_class(x=1))) == unset


@dataclass(frozen=True)
class _Ref:
    """A value whose registered digest is its `identity` alone; `note` is carried, not digested."""

    identity: str
    note: str


@pytest.fixture
def registered() -> None:
    """`_Ref`'s digest registered: its `identity` alone."""
    digests.register_digest(
        _Ref, lambda ref: f"probe@1:{hashlib.sha256(ref.identity.encode()).hexdigest()}", replace=True
    )


@pytest.mark.usefixtures("registered")
def test_registered_digest_applies_inside_a_list() -> None:
    """A list digests by its items' registered digests in position order: what a gathered input relies on."""
    first = digests.digest([_Ref("a", "one"), _Ref("b", "two")])
    assert digests.digest([_Ref("a", "other"), _Ref("b", "notes")]) == first
    assert digests.digest([_Ref("b", "two"), _Ref("a", "one")]) != first


def test_unset_input_is_absent_from_the_record() -> None:
    """An optional input left unset is not in the record's inputs; set, it is, and the checksum moves."""
    task_class = _declared(_optional, name="Optional")
    unset, given = _record(task_class(x=1)), _record(task_class(x=1, y=2))
    assert "y" not in unset["inputs"] and "y" in given["inputs"]
    assert identity.record_checksum(unset) != identity.record_checksum(given)


def test_unkeyed_input_is_absent_from_the_record() -> None:
    """An input declared unkeyed is carried with the job and absent from the record's inputs."""
    task_class = _declared(_carried, name="Carried", inputs={"x": int, "carried": python.arg(type=object, keyed=False)})
    assert "carried" not in _record(task_class(x=1, carried="placement"))["inputs"]


def test_provider_name_is_absent_from_the_record() -> None:
    """An unkeyed provided field is recorded in the clear as ``""``: one checksum whatever its provider is called."""

    def record(provider: str) -> dict[str, Any]:
        marker = resident.ProvidedBy(provider, keyed=False)
        task_class = _declared(_provided, name="Unkeyed", inputs={"worker": typing.Annotated[object, marker], "x": int})
        return _record(task_class(worker="spec", x=1))

    assert record(PROVIDER)["task"]["provided"] == {"worker": ""}
    assert identity.record_checksum(record(PROVIDER)) == identity.record_checksum(record(f"{PROVIDER}-renamed"))


@pytest.fixture
def tasks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The node-class task module, importable here and in the pool's worker processes."""
    where = tmp_path / "tasks"
    where.mkdir()
    (where / f"{MODULE}.py").write_text(TASKS)
    monkeypatch.syspath_prepend(str(where))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(where), *filter(None, [os.environ.get("PYTHONPATH")])]))
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    return importlib.import_module(MODULE)


@dataclass(frozen=True)
class _Ran:
    """A node-class job run on a pool whose workers are processes: its checksum, the outcome and the reads here."""

    checksum: str
    outcome: object
    store: Any
    reads: list[str]


def _run_on_pool(tmp_path: Path, tasks: ModuleType, monkeypatch: pytest.MonkeyPatch, hang_s: float) -> _Ran:
    """Submit one node-class job to a `WarmPool` whose worker is a process; record every output this process builds.

    The settings are `POOL_PROFILE`'s lease and polls; the wait for the outcome is capped at `hang_s`.
    """
    reads: list[str] = []
    original = portable_store.PortableStore._outputs_of

    def recorded(outputs: Any, task: object, where: Path) -> object:  # noqa: ANN401 - stored outputs
        reads.append(str(where))
        return original(outputs, task, where)

    monkeypatch.setattr(portable_store.PortableStore, "_outputs_of", staticmethod(recorded))
    profile = POOL_PROFILE
    leased = lease.LeaseSettings(
        stale_after=profile.lease.stale_after_s,
        renew_fraction=profile.lease.renew_fraction,
        attribute_delay=profile.lease.attribute_delay_s,
        timeout=profile.lease.wait_s,
    )
    settings = pool_settings.PoolSettings(lease=leased, poll_s=profile.pool.poll_s, idle_polls=profile.pool.idle_polls)
    root = tmp_path / "store"
    root.mkdir(mode=0o700)
    store = portable_store.PortableStore(root, trust="private")
    provider = f"{MODULE}:Fake"
    substrate = substrates.LocalSubstrate()
    worker_class = classes.WorkerClass(
        name="cpu", device="cpu", quantum_jobs=profile.pool.quantum_items, quantum_s=profile.pool.quantum_s
    )
    pool = pool_module.WarmPool(
        tmp_path / "pool", [worker_class], substrate, store=store, settings=settings, providers=[provider]
    )
    task = tasks.Node(worker="spec", x=1)
    checksum = identity.record_checksum(_record(task))
    outcomes: list[object] = []
    arrived = threading.Event()

    def report(job: object, outcome: object) -> None:  # noqa: ARG001 - one job is submitted
        outcomes.append(outcome)
        arrived.set()

    try:
        with submitter_module.Submitter(
            worker=pool, store=store, providers=[tasks.Fake()], telemetry=False
        ) as submitter:
            pool.bind(report)
            pool.submit([job_module.Job(task=task, submitter=submitter, name="node")])
            assert arrived.wait(hang_s), "the pool reported no outcome"
            pool.unbind(report)
    finally:
        pool.close()
        for handle in substrate.handles:
            if handle.process is not None and handle.process.poll() is None:
                handle.process.kill()
                handle.process.wait(hang_s)
    return _Ran(checksum, outcomes[0], store, reads)


def test_node_class_job_runs_on_the_pool_with_equal_checksum(
    tmp_path: Path, tasks: ModuleType, monkeypatch: pytest.MonkeyPatch, hang_s: float
) -> None:
    """A node-class job run on the pool commits under the checksum pydra computes from its task here."""
    ran = _run_on_pool(tmp_path, tasks, monkeypatch, hang_s)
    assert getattr(ran.outcome, "errored", True) is False and ran.outcome.outputs.out == 2  # type: ignore[attr-defined]
    assert [ref.cdir for ref, _, _ in ran.store.stored(ran.checksum)] == [ran.checksum]


@pytest.mark.xfail(strict=True, reason="upstream: the pool reports a committed job by its entry, reading no output")
def test_pool_report_loads_no_output_member(
    tmp_path: Path, tasks: ModuleType, monkeypatch: pytest.MonkeyPatch, hang_s: float
) -> None:
    """The coordinator builds no stored outputs to report a job its worker process committed."""
    ran = _run_on_pool(tmp_path, tasks, monkeypatch, hang_s)
    assert getattr(ran.outcome, "errored", True) is False
    assert ran.reads == []
