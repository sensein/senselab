"""A pool worker reads its job's inputs: one store read per upstream port, each checked against its reference."""

import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import attrs
import pytest
from backends.elements_backend_fixture import segment
from elements_fixture import packaged_here, split_and_hear
from senselab_core.kernel.identity import EXACT_SLICE
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.call import RunConfig, bind_input
from senselab_core.runtime.execution import runner, warm
from senselab_core.runtime.execution.events import EventLog
from senselab_core.runtime.execution.executor import Admission, EntryAddress, FaultRecord, JobRef, ResultRef
from senselab_core.runtime.execution.fragments import fragment_jobs, node_fragment
from senselab_core.runtime.execution.job import read_inputs
from senselab_core.runtime.execution.nodes import PORT
from senselab_core.runtime.execution.outputs import HELD_VALUE
from senselab_core.runtime.execution.warm import InputGap, classify
from senselab_core.testing.pools import POOL_PROFILE, served
from senselab_core.vendor.pydra.workers.pool.pool import PoolJobFailed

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
    pool = classify(InputGap(failure), "call")
    assert pool.kind == "policy"
    assert runner.pool_failure(PoolJobFailed(pool.message, attrs.asdict(pool))) == failure


def _run_split_and_hear(tmp_path: Path) -> tuple[runner.RunOutcome, list[list[object]]]:
    """Run the split of one row and the hearing of its segments; return the outcome and each split key's entries."""
    placed, values = split_and_hear(["a,b"], POOL_PROFILE)
    with served(tmp_path / "pool") as (session, _):
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=tmp_path / "pydra").run_plan(
            placed, session, values=values, events=EventLog(tmp_path / "run", "a1", 1)
        )
        stored = [list(session.store.stored(r.key_digest)) for r in outcome.results["split"]]
    return outcome, stored


def _failures(outcome: runner.RunOutcome, node: str) -> list[tuple[str, str, bool, bool]]:
    return [(f.type, f.fault, f.gap, f.charged) for r in outcome.results.get(node, ()) if (f := r.failure) is not None]


@pytest.mark.parametrize(("fault", "expected"), [("replaced", "IdentitiesMismatch"), ("missing", "UpstreamMissing")])
def test_input_gap_fails_its_reader_once_and_the_run_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, expected: str
) -> None:
    """An upstream entry replaced (another policy slice) or removed before its reader runs fails that reader, typed.

    Each reader reads once: the gap is its terminal, uncharged result, never a pool retry, so the run ends without a
    held queue and the upstream's own result stands.
    """
    reads: list[str] = []

    def read(store: object, entry: EntryAddress, port: str) -> object:
        reads.append(port)
        if fault == "missing":
            raise FileNotFoundError(f"no entry {entry.checksum}")
        return [wire_form(segment(letter, i)) for i, letter in enumerate("xy")]

    monkeypatch.setattr(warm, "stored_port", read)
    outcome, _ = _run_split_and_hear(tmp_path)
    assert _failures(outcome, "split") == []
    assert _failures(outcome, "hear") == [(expected, "infrastructure", True, False)] * 2
    assert len(reads) == len(outcome.results["hear"]) == 2


@pytest.mark.parametrize(
    ("fault", "expected"),
    [("corrupt", "InputUnreadable"), ("missing", "InputUnreadable"), ("other", "IdentitiesMismatch")],
)
def test_held_input_gap_fails_its_job_typed_and_commits_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, expected: str
) -> None:
    """A held graph input that is corrupt, missing or of another value fails its job as a typed gap, read once.

    No entry is committed under the job's key, and the run ends without a held queue.
    """
    original, read = runner.HeldInputs.__call__, warm.read_held
    reads: list[Path] = []

    def broken(self: runner.HeldInputs, identity: str, value: object) -> Path:
        found = original(self, identity, value)
        if fault == "missing":
            found.unlink()
        else:
            found.write_text("{not json" if fault == "corrupt" else json.dumps({"json": "zzz-other"}))
        return found

    def counted(locator: Path) -> object:
        reads.append(locator)
        return read(locator)

    monkeypatch.setattr(runner.HeldInputs, "__call__", broken)
    monkeypatch.setattr(warm, "read_held", counted)
    outcome, stored = _run_split_and_hear(tmp_path)
    assert _failures(outcome, "split") == [(expected, "infrastructure", True, False)]
    assert stored == [[]]
    assert len(reads) == 1


@pytest.mark.parametrize("held", ["{not json", json.dumps({"json": "zzz-other"})])
def test_held_inputs_rewrites_an_existing_file_not_of_its_identity(tmp_path: Path, held: str) -> None:
    """An existing held file that cannot be read or holds another value is replaced by the value of its identity."""
    identity, value, _ = bind_input("spans", "json", "a,b")
    path = tmp_path / "inputs" / identity.replace(":", "-") / HELD_VALUE
    path.parent.mkdir(mode=0o700, parents=True)
    path.write_text(held)
    found = runner.HeldInputs(tmp_path / "inputs")(identity, value)
    assert found == path
    assert warm.read_held(found) == value
