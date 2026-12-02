"""How the driver serves a store hit: which candidate, read from which bytes, from which root, and a refused one."""

import dataclasses
import hashlib
import json
import typing
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from pool_stack_fixture import packaged, planned, registry, scoring
from senselab_core.kernel import prov
from senselab_core.kernel.identity import ReusePolicy
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.execution import runner
from senselab_core.runtime.execution.events import EventLog, read_events, run_dir_of
from senselab_core.runtime.execution.portable import open_store
from senselab_core.runtime.execution.records import add_plan_entity
from senselab_core.runtime.planner import Plan
from senselab_core.runtime.provenance import ProvStore
from senselab_core.testing.pools import POOL_PROFILE, served

pytestmark = pytest.mark.contract

WarmPool = pytest.importorskip("senselab_core.vendor.pydra.workers.pool.pool").WarmPool
PortableStore = pytest.importorskip("senselab_core.vendor.pydra.engine.portable.store").PortableStore
Root = pytest.importorskip("senselab_core.vendor.pydra.engine.portable.trust").Root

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
    """A job the driver submitted to the pool: its name and whether it was marked to replace its address."""

    name: str
    replace: bool


@pytest.fixture
def submitted(monkeypatch: pytest.MonkeyPatch) -> list[Submitted]:
    """Every job submitted to a pool, as it was when submitted."""
    found: list[Submitted] = []
    original = WarmPool.submit

    def recorded(pool: object, jobs: Sequence[Any]) -> object:  # noqa: ANN401 - pydra jobs
        found.extend(Submitted(job.name, bool(job.replace)) for job in jobs)
        return original(pool, jobs)

    monkeypatch.setattr(WarmPool, "submit", recorded)
    return found


def _run(placed: Plan, values: dict[str, object], root: Path, store: Path) -> tuple[runner.RunOutcome, list[Any]]:
    """Run `placed` on a pool served here over the store at `store`; return its outcome and events."""
    with served(root / "pool", store=store) as (session, _):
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


@pytest.mark.xfail(strict=True, reason="the driver considers only the first candidate")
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


def _reuses(placed: Plan) -> list[dict[str, Any]]:
    """Return the `senselab:storedContext` of each `senselab:Reuse` the run's provenance holds."""
    provenance = ProvStore()
    add_plan_entity(provenance, placed.hash)
    provenance.write(run_dir_of(placed.hash))
    return [
        typing.cast(dict[str, Any], prov.literal_value(a.node()["senselab:storedContext"]))
        for a in ProvStore.read(run_dir_of(placed.hash)).activities()
        if "senselab:Reuse" in a.types()
    ]


@pytest.mark.xfail(strict=True, reason="the entry is read unbound to the context that was ranked")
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
    assert replaced and [c["host"] for c in _reuses(placed)] == [other_host]


@pytest.mark.xfail(strict=True, reason="the driver reads only its store's own root")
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


@pytest.mark.xfail(strict=True, reason="a refused candidate is not marked replace")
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
