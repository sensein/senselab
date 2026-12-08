"""A pool worker reads its job's inputs: one store read per upstream port, each checked against its reference."""

import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from backends.elements_backend_fixture import segment
from elements_fixture import packaged_here, split_and_hear
from senselab_core.kernel.identity import EXACT_SLICE
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.call import RunConfig, bind_input
from senselab_core.runtime.execution import runner
from senselab_core.runtime.execution.events import EventLog
from senselab_core.runtime.execution.executor import Admission, EntryAddress, FaultRecord, JobRef, ResultRef
from senselab_core.runtime.execution.fragments import fragment_jobs, node_fragment
from senselab_core.runtime.execution.job import read_inputs
from senselab_core.runtime.execution.nodes import PORT
from senselab_core.runtime.execution.warm import ItemFailed, classify
from senselab_core.testing.pools import POOL_PROFILE, served

pytestmark = pytest.mark.contract

PortableStore = pytest.importorskip("senselab_core.vendor.pydra.engine.portable.store").PortableStore

WORKER = "pydra-pool-call"
"""The thread a pool worker here calls its jobs on."""
ENTRY = EntryAddress(checksum="python-" + "1" * 64, fingerprint="4" * 64)


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def test_worker_reads_each_upstream_port_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each element job's worker reads its upstream entry once, opening the list port's members alone.

    A worker's whole reads are of the entry its own job committed, which pydra reads back after its publish.
    """
    reads: list[frozenset[str] | None] = []
    original = PortableStore._read_entry

    def recorded(store: object, *args: Any, **kw: Any) -> object:  # noqa: ANN401 - pydra's read
        read = original(store, *args, **kw)
        outputs = kw.get("outputs")
        if (
            threading.current_thread().name == WORKER
            and outputs is not None
            and any(n.startswith(PORT) for n in outputs)
        ):
            reads.append(outputs)
        return read

    monkeypatch.setattr(PortableStore, "_read_entry", recorded)
    placed, values = split_and_hear(["a,b,c"], POOL_PROFILE)
    with served(tmp_path / "pool") as (session, _):
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=tmp_path / "pydra").run_plan(
            placed, session, values=values, events=EventLog(tmp_path / "run", "a1", 1)
        )
    assert outcome.done and reads == [frozenset({f"{PORT}segments"})] * len(outcome.results["hear"]) == [reads[0]] * 3


def test_replaced_entry_mismatch_is_infrastructure() -> None:
    """An entry replaced since its reference was taken holds another value: the read is refused as a gap, re-placed."""
    placed, _ = split_and_hear(["a,b"], POOL_PROFILE)
    identities = tuple(bind_input("x", "Audio", segment(letter, i))[0] for i, letter in enumerate("ab"))
    split = ResultRef(
        job=JobRef(plan_hash=placed.hash, node="split", element=(0,)),
        key_digest=ENTRY.checksum,
        entry=ENTRY,
        output_identity="output:" + "2" * 64,
        port_identities={"segments": "content:" + "3" * 64},
        port_hashers={"segments": EXACT_SLICE},
        element_identities={"segments": identities},
        element_hashers={"segments": (EXACT_SLICE,) * 2},
    )
    fragment = node_fragment(placed, Admission(id="a", plan_hash=placed.hash), "hear", upstream={"split": [split]})
    jobs, _ = fragment_jobs(fragment, placed, {})
    replaced = [wire_form(segment(letter, i)) for i, letter in enumerate("xy")]
    failure = read_inputs(jobs[0], {}, lambda entry, port: replaced, lambda path: None, RunConfig().identity_policy)
    assert isinstance(failure, FaultRecord)
    assert (failure.type, failure.fault, failure.gap, failure.charged) == (
        "IdentitiesMismatch",
        "infrastructure",
        True,
        False,
    )
    pool = classify(ItemFailed(failure), "call")
    assert (pool.kind, pool.gap) == ("infrastructure", True)
