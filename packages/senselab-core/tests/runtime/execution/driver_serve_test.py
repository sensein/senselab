"""How the driver serves a store hit: which candidate, read from which bytes, from which root, and a refused one."""

import dataclasses
import hashlib
import json
import types
import typing
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import attrs
import pytest
from pool_stack_fixture import packaged, planned, registry, scoring
from senselab_core.kernel import prov
from senselab_core.kernel.identity import ReusePolicy
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.execution import outcomes, runner
from senselab_core.runtime.execution.events import EventLog, read_events, run_dir_of
from senselab_core.runtime.execution.executor import EntryAddress, FaultRecord
from senselab_core.runtime.execution.portable import open_store, read_outputs
from senselab_core.runtime.execution.records import add_plan_entity
from senselab_core.runtime.execution.warm import InputGap, ItemFailed, classify
from senselab_core.runtime.planner import Plan
from senselab_core.runtime.provenance import ProvStore
from senselab_core.testing.pools import POOL_PROFILE, served, session_root

pytestmark = pytest.mark.contract

WarmPool = pytest.importorskip("senselab_core.vendor.pydra.workers.pool.pool").WarmPool
PortableStore = pytest.importorskip("senselab_core.vendor.pydra.engine.portable.store").PortableStore
Root = pytest.importorskip("senselab_core.vendor.pydra.engine.portable.trust").Root
Result = pytest.importorskip("senselab_core.vendor.pydra.engine.result").Result
PoolJobFailed = pytest.importorskip("senselab_core.vendor.pydra.workers.pool.pool").PoolJobFailed
portable_store = pytest.importorskip("senselab_core.vendor.pydra.engine.portable.store")
EntryRef = pytest.importorskip("senselab_core.vendor.pydra.engine.portable.entry").EntryRef

TASK = scoring("driver_serve_test.score")
TOLERANT = RunConfig(ReusePolicy.TOLERANT, 0.0)
"""Reuse from any context, no verify sampling: the one rule under which the driver serves a cross-context entry."""


@pytest.fixture(autouse=True)
def stack(tmp_path: Path) -> Iterator[None]:
    """This module's registry, every env this interpreter under an MIT lock; the cache under `tmp_path`."""
    with packaged(registry(TASK), tmp_path / "cache"):
        yield


@dataclasses.dataclass(frozen=True)
class Submitted:
    """A job the driver submitted to the pool: its name, whether it was marked to replace its address, the job."""

    name: str
    replace: bool
    job: Any = dataclasses.field(compare=False, default=None)


@pytest.fixture
def submitted(monkeypatch: pytest.MonkeyPatch) -> list[Submitted]:
    """Every job submitted to a pool, as it was when submitted."""
    found: list[Submitted] = []
    original = WarmPool.submit

    def recorded(pool: object, jobs: Sequence[Any]) -> object:  # noqa: ANN401 - pydra jobs
        found.extend(Submitted(job.name, bool(job.replace), job) for job in jobs)
        return original(pool, jobs)

    monkeypatch.setattr(WarmPool, "submit", recorded)
    return found


def _run(
    placed: Plan, values: dict[str, object], root: Path, store: Path, *, here: bool = True
) -> tuple[runner.RunOutcome, list[Any]]:
    """Run `placed` on a pool over the store at `store`; return its outcome and events.

    `here` false makes the session one whose workers its coordinator treats as on other hosts.
    """
    with served(root / "pool", store=store, here=here) as (session, _):
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=root / "pydra").run_plan(
            placed, session, values=values, events=EventLog(root / "run", "a1", 1)
        )
    return outcome, list(read_events(root / "run"))


def _entry(store: Path) -> Path:
    """Return the directory of the one entry under `store`."""
    [found] = [p.parent for p in store.rglob("entry.json")]
    return found


def _rewrite(entry: Path, context: dict[str, Any] | None = None, outputs: dict[str, Any] | None = None) -> None:
    """Write the `context.json` document `context` and `outputs` into `entry` in place; `entry.json` names its bytes."""
    record = json.loads((entry / "entry.json").read_text())
    files: dict[str, bytes] = {}
    if context is not None:
        body = json.dumps(context).encode()
        record["members"]["context.json"] = {"sha256": hashlib.sha256(body).hexdigest(), "size": len(body)}
        files["context.json"] = body
    if outputs is not None:
        record["outputs"] = outputs
    files["entry.json"] = json.dumps(record).encode()
    for name, data in files.items():
        (entry / name).chmod(0o644)
        (entry / name).write_bytes(data)


def _stored(entry: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the `entry.json` record and the `context.json` document of `entry`."""
    return json.loads((entry / "entry.json").read_text()), json.loads((entry / "context.json").read_text())


def _with(document: dict[str, Any], **fields: object) -> dict[str, Any]:
    """Return the `context.json` document with `fields` set in its context."""
    return {**document, "context": {**document["context"], **fields}}


def test_driver_takes_next_candidate_after_a_skip(tmp_path: Path, submitted: list[Submitted]) -> None:
    """The entry of this context is corrupt; the driver takes the next candidate, which the run's policy admits."""
    placed, values = planned(TASK, POOL_PROFILE, ["a"], TOLERANT)
    store = tmp_path / "store"
    _run(placed, values, tmp_path / "first", store)
    entry = _entry(store)
    record, document = _stored(entry)
    elsewhere = _with(document, wheel_set="5" * 64)["context"]
    open_store(store, tmp_path / "work").publish(
        record["checksum"], record["key"], elsewhere, record["outputs"], None, None
    )
    corrupt = {**record["outputs"], "outputs": {"value": "not what was committed"}}
    _rewrite(entry, outputs=corrupt)
    submitted.clear()
    outcome, _ = _run(placed, values, tmp_path / "again", store)
    [result] = outcome.results["a"]
    assert result.served == ReusePolicy.TOLERANT.value and submitted == []


def _reuses(placed: Plan, root: Path) -> list[dict[str, Any]]:
    """Return the `senselab:storedContext` of each `senselab:Reuse` the provenance of `_run(placed, _, root)` holds."""
    run_dir = run_dir_of(placed.hash, session_root(root / "pool"))
    provenance = ProvStore()
    add_plan_entity(provenance, placed.hash)
    provenance.write(run_dir)
    return [
        typing.cast(dict[str, Any], prov.literal_value(a.node()["senselab:storedContext"]))
        for a in ProvStore.read(run_dir).activities()
        if "senselab:Reuse" in a.types()
    ]


def test_reuse_record_names_the_context_whose_bytes_were_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The entry is replaced (another host's run, same address) once listed for ranking: the reuse names the new one."""
    placed, values = planned(TASK, POOL_PROFILE, ["a"])
    store = tmp_path / "store"
    _run(placed, values, tmp_path / "first", store)
    record, document = _stored(_entry(store))
    other_host = "0" * len(document["context"]["host"])
    original = PortableStore.stored
    replaced: list[str] = []

    def replacing(held: Any, checksum: str) -> object:  # noqa: ANN401 - a pydra store
        found = original(held, checksum)
        if not replaced:
            replaced.append(checksum)
            held.publish(
                record["checksum"],
                record["key"],
                _with(document, host=other_host)["context"],
                record["outputs"],
                None,
                None,
                replace=True,
                expected=record["digest"],
            )
        return found

    monkeypatch.setattr(PortableStore, "stored", replacing)
    _run(placed, values, tmp_path / "again", store)
    assert replaced and [c["host"] for c in _reuses(placed, tmp_path / "again")] == [other_host]


def test_hit_in_read_only_root_is_served_without_a_worker(tmp_path: Path, submitted: list[Submitted]) -> None:
    """The job's entry is in a read-only root of the session's store: the driver serves it and submits nothing."""
    placed, values = planned(TASK, POOL_PROFILE, ["a"])
    first = tmp_path / "first-store"
    _run(placed, values, tmp_path / "first", first)
    submitted.clear()
    with served(tmp_path / "pool", store=tmp_path / "store") as (session, _):
        session.store.readonly = (Root(first),)
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=tmp_path / "pydra").run_plan(
            placed, session, values=values, events=EventLog(tmp_path / "run", "a1", 1)
        )
    [result] = outcome.results["a"]
    assert result.served == ReusePolicy.EXACT.value and submitted == []


def test_refused_candidate_marks_the_job_replace(tmp_path: Path, submitted: list[Submitted]) -> None:
    """The entry at the job's address holds an environment absence: the job is submitted marked to replace it."""
    placed, values = planned(TASK, POOL_PROFILE, ["a"])
    store = tmp_path / "store"
    _run(placed, values, tmp_path / "first", store)
    entry = _entry(store)
    _, document = _stored(entry)
    senselab = {**document["context"]["senselab"], "absent": ["environment"]}
    _rewrite(entry, context=_with(document, senselab=senselab))
    submitted.clear()
    outcome, _ = _run(placed, values, tmp_path / "again", store)
    assert outcome.done and [s.replace for s in submitted] == [True]


def _elsewhere(store: Path, work: Path) -> tuple[Any, str]:
    """Publish the one entry of `store` again in another context; return the store and the new entry's fingerprint."""
    record, document = _stored(_entry(store))
    opened = open_store(store, work)
    committed = opened.publish(
        record["checksum"], record["key"], _with(document, wheel_set="5" * 64)["context"], record["outputs"], None, None
    )
    return opened, committed.entry.fingerprint


def test_a_result_event_names_its_entry(tmp_path: Path) -> None:
    """A `finished` and a `cache_hit` event name the entry the result is stored at, which the run's results read."""
    placed, values = planned(TASK, POOL_PROFILE, ["a"])
    store = tmp_path / "store"
    first, events = _run(placed, values, tmp_path / "first", store)
    again, hits = _run(placed, values, tmp_path / "again", store)
    [ref] = first.results["a"]
    named = [e.entry for e in [*events, *hits] if e.kind in {"finished", "cache_hit"}]
    assert named == [ref.entry, ref.entry] and [r.entry for r in again.results["a"]] == [ref.entry]


def test_upstream_read_is_one_store_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A result's entry is read by its address: one `store.read` of that entry, its checksum's entries never listed."""
    placed, values = planned(TASK, POOL_PROFILE, ["a"])
    store = tmp_path / "store"
    outcome, _ = _run(placed, values, tmp_path / "first", store)
    [ref] = outcome.results["a"]
    own = _entry(store).name
    opened, _ = _elsewhere(store, tmp_path / "work")
    reads: list[tuple[str, str]] = []
    listed: list[str] = []
    read, stored = PortableStore.read, PortableStore.stored

    def reading(held: Any, entry: Any, task: object) -> object:  # noqa: ANN401 - a pydra store and EntryRef
        reads.append((entry.cdir, entry.fingerprint))
        return read(held, entry, task)

    def listing(held: Any, checksum: str) -> object:  # noqa: ANN401 - a pydra store
        listed.append(checksum)
        return stored(held, checksum)

    monkeypatch.setattr(PortableStore, "read", reading)
    monkeypatch.setattr(PortableStore, "stored", listing)
    assert ref.entry == EntryAddress(checksum=ref.key_digest, fingerprint=own)
    assert ref.output_identity is not None and read_outputs(opened, ref.entry, ref.output_identity) is not None
    assert reads == [(ref.key_digest, own)] and listed == []


def test_output_identity_is_not_rehashed_in_the_coordinator(tmp_path: Path) -> None:
    """A served result's output identity is the one its entry records, not a digest the coordinator takes again."""
    placed, values = planned(TASK, POOL_PROFILE, ["a"])
    store = tmp_path / "store"
    _run(placed, values, tmp_path / "first", store)
    entry = _entry(store)
    _, document = _stored(entry)
    planted = "output:" + "9" * 64
    _rewrite(entry, context=_with(document, senselab={**document["context"]["senselab"], "output": planted}))
    outcome, events = _run(placed, values, tmp_path / "again", store)
    [result] = outcome.results["a"]
    assert result.served == ReusePolicy.EXACT.value and result.output_identity == planted
    assert [e.output for e in events if e.kind == "cache_hit"] == [planted]


def test_served_ref_reads_the_entry_the_hit_names(tmp_path: Path, submitted: list[Submitted]) -> None:
    """The entry of this context is corrupt and another context's is served: the result names that entry."""
    placed, values = planned(TASK, POOL_PROFILE, ["a"], TOLERANT)
    store = tmp_path / "store"
    _run(placed, values, tmp_path / "first", store)
    entry = _entry(store)
    record, _ = _stored(entry)
    _, fingerprint = _elsewhere(store, tmp_path / "work")
    _rewrite(entry, outputs={**record["outputs"], "outputs": {"value": "not what was committed"}})
    submitted.clear()
    outcome, _ = _run(placed, values, tmp_path / "again", store)
    [result] = outcome.results["a"]
    assert submitted == [] and result.entry == EntryAddress(checksum=result.key_digest, fingerprint=fingerprint)


FAILURES = [
    FaultRecord.of({"type": "DeviceOutOfMemory", "message": "the item did not fit", "fault": "resource"}),
    FaultRecord.of({"type": "ContentFault", "message": "bad item", "fault": "content", "gap": False}),
    FaultRecord.of({"type": "Unclassified", "message": "odd item", "fault": "content", "gap": True}),
    FaultRecord.gap_of("UpstreamMissing", "the entry is gone"),
]
"""Item failures of each class, charged and not, and an input gap."""


@pytest.mark.parametrize("failure", FAILURES, ids=lambda f: f.type)
def test_an_item_failure_reads_back_from_the_pools_fault(tmp_path: Path, failure: FaultRecord) -> None:
    """The fault the pool classified an item's failure as gives that failure, from the result or the pool's error."""
    raised = (InputGap if failure.gap and failure.fault == "infrastructure" else ItemFailed)(failure)
    fault = classify(raised, "call")
    if fault.kind == "content":
        job = types.SimpleNamespace(name="a", cache_dir=tmp_path)
        assert outcomes.result_failure(
            typing.cast(Any, job), Result(cache_dir=tmp_path, errored=True, fault=fault)
        ) == (failure)
    else:
        assert outcomes.pool_failure(PoolJobFailed(fault.message, attrs.asdict(fault))) == failure


@pytest.mark.parametrize(
    "recorded", ["Traceback (most recent call last):\nValueError: bad\n", ["ValueError: bad"]], ids=["string", "list"]
)
def test_an_errored_result_with_no_fault_is_a_content_fault(tmp_path: Path, recorded: object) -> None:
    """An errored result the pool classified nothing of, its record a string or a list of lines, is a content fault."""
    (tmp_path / "_error.json").write_text(json.dumps({"error message": recorded}), encoding="utf-8")
    job = types.SimpleNamespace(name="a", cache_dir=tmp_path)
    found = outcomes.result_failure(typing.cast(Any, job), Result(cache_dir=tmp_path, errored=True))
    assert (found.fault, found.type, found.charged) == ("content", "TaskError", True)


def test_an_entry_recording_no_output_identity_is_not_served(tmp_path: Path, submitted: list[Submitted]) -> None:
    """The entry records no output identity: the driver does not serve it and records no reuse of it."""
    placed, values = planned(TASK, POOL_PROFILE, ["a"])
    store = tmp_path / "store"
    _run(placed, values, tmp_path / "first", store)
    entry = _entry(store)
    _, document = _stored(entry)
    section = {k: v for k, v in document["context"]["senselab"].items() if k != "output"}
    _rewrite(entry, context=_with(document, senselab=section))
    submitted.clear()
    _run(placed, values, tmp_path / "again", store)
    assert len(submitted) == 1 and _reuses(placed, tmp_path / "again") == []


def test_an_entry_recording_no_port_identities_is_not_served(tmp_path: Path, submitted: list[Submitted]) -> None:
    """The only admitted entry's context records no port identities: it is not served, and no reuse is recorded."""
    placed, values = planned(TASK, POOL_PROFILE, ["a"], TOLERANT)
    store = tmp_path / "store"
    _run(placed, values, tmp_path / "first", store)
    entry = _entry(store)
    _, document = _stored(entry)
    section = {k: v for k, v in document["context"]["senselab"].items() if k != "ports"}
    _rewrite(entry, context={**document, "context": {**document["context"], "senselab": section}})
    submitted.clear()
    _run(placed, values, tmp_path / "again", store)
    assert len(submitted) == 1 and _reuses(placed, tmp_path / "again") == []


def test_a_lookup_that_fails_sends_the_job_to_the_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, submitted: list[Submitted]
) -> None:
    """The driver's lookup cannot read the store: the job is submitted, and the worker serves it."""
    placed, values = planned(TASK, POOL_PROFILE, ["a"])
    store = tmp_path / "store"
    _run(placed, values, tmp_path / "first", store)
    find, failed = PortableStore.find, list[str]()

    def failing_once(held: Any, job: Any, **kw: Any) -> object:  # noqa: ANN401 - a pydra store and job
        if not failed:
            failed.append(job.checksum)
            raise OSError("the store cannot be read")
        return find(held, job, **kw)

    monkeypatch.setattr(PortableStore, "find", failing_once)
    submitted.clear()
    outcome, _ = _run(placed, values, tmp_path / "again", store)
    [result] = outcome.results["a"]
    assert failed and len(submitted) == 1 and result.served == ReusePolicy.EXACT.value


def test_a_remote_tolerant_job_is_looked_up_in_its_declared_context(tmp_path: Path, submitted: list[Submitted]) -> None:
    """Workers on other hosts, a `tolerant` run with no verify sampling: the driver serves the entry from elsewhere."""
    placed, values = planned(TASK, POOL_PROFILE, ["a"], TOLERANT)
    store = tmp_path / "store"
    _run(placed, values, tmp_path / "first", store)
    submitted.clear()
    outcome, _ = _run(placed, values, tmp_path / "again", store, here=False)
    [result] = outcome.results["a"]
    assert submitted == [] and result.served is not None


def _committed(fingerprint: str, *, stored: bool) -> Any:  # noqa: ANN401 - a pydra Committed
    """Return a publish's `Committed` naming the entry of `fingerprint`; `stored` false keeps the outputs aside."""
    entry = EntryRef("root", "cdir", fingerprint)
    return portable_store.Committed(entry, False, "d" * 64, "e" * 64, stored, None if stored else "kept")


@pytest.mark.parametrize(
    ("section", "stored", "gap"),
    [({}, True, "EntryUnrecorded"), ({"output": "output:" + "9" * 64}, False, "OutputsNotStored")],
    ids=["no-output-identity", "occupied-address"],
)
def test_a_result_not_at_its_entry_is_a_typed_gap(
    tmp_path: Path, submitted: list[Submitted], section: dict[str, str], stored: bool, gap: str
) -> None:
    """A result that records no output identity, or whose outputs lost the address to another entry, is a gap."""
    placed, values = planned(TASK, POOL_PROFILE, ["a"])
    _run(placed, values, tmp_path / "first", tmp_path / "store")
    [sent] = submitted
    outcome = Result(
        cache_dir=tmp_path, errored=False, context={"senselab": section}, committed=_committed("f" * 64, stored=stored)
    )
    ref = outcomes.ref_of(sent.job, sent.job.task.carried, outcome, open_store(tmp_path / "store", tmp_path / "work"))
    assert ref.entry is None and ref.failure is not None and (ref.failure.type, ref.failure.gap) == (gap, True)
