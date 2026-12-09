"""One pydra job per senselab job, carried by reference: the coordinator reads no port member and decodes no value.

The coordinator is the driver (the test's thread) and the pool's follower; a pool worker here runs its jobs on threads
of this process, whose reads and decodes are the worker's.
"""

import contextlib
import json
import os
import stat
import sys
import threading
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from elements_fixture import packaged_here, split_and_hear
from pool_stack_fixture import packaged as packaged_stack
from pool_stack_fixture import planned as planned_task
from pool_stack_fixture import registry, scoring
from senselab_core.kernel import wire
from senselab_core.kernel.content import input_identity
from senselab_core.kernel.identity import ReusePolicy
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.execution import portable, runner
from senselab_core.runtime.execution.events import TERMINAL, EventLog, read_events
from senselab_core.runtime.execution.nodes import ELEMENTS, PORT
from senselab_core.runtime.execution.outputs import PORTS
from senselab_core.runtime.planner import Plan
from senselab_core.testing.datapath import metered
from senselab_core.testing.pools import POOL_PROFILE, served

pytestmark = pytest.mark.contract

pool_module = pytest.importorskip("senselab_core.vendor.pydra.workers.pool.pool")
store_module = pytest.importorskip("senselab_core.vendor.pydra.engine.portable.store")
PortableStore = store_module.PortableStore
EntryRef = pytest.importorskip("senselab_core.vendor.pydra.engine.portable.entry").EntryRef
Candidate = pytest.importorskip("senselab_core.vendor.pydra.engine.portable.reuse").Candidate
Verdict = pytest.importorskip("senselab_core.vendor.pydra.engine.portable.reuse").Verdict

COORDINATOR = frozenset({"MainThread", "pydra-pool-follower"})
"""The coordinator's threads: the driver, the test's own, and the pool's follower."""
TASK = scoring("one_job_test.score")


@pytest.fixture(autouse=True)
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, frozenset[str] | None]]:
    """Each entry read pydra's store makes, by the thread that made it and the outputs it opened (None: every one)."""
    found: list[tuple[str, frozenset[str] | None]] = []
    original = PortableStore._read_entry

    def recorded(store: object, *args: Any, **kw: Any) -> object:  # noqa: ANN401 - pydra's read
        read = original(store, *args, **kw)
        found.append((threading.current_thread().name, kw.get("outputs")))
        return read

    monkeypatch.setattr(PortableStore, "_read_entry", recorded)
    return found


@contextlib.contextmanager
def decodes() -> Iterator[list[str]]:
    """Record the thread of each kernel value decoded (`from_wire_form` called) while the block runs."""
    found: list[str] = []
    code = wire.from_wire_form.__code__

    def hook(frame: Any, event: str, arg: object) -> None:  # noqa: ANN401, ARG001 - a profile hook
        if event == "call" and frame.f_code is code:
            found.append(threading.current_thread().name)

    sys.setprofile(hook)
    threading.setprofile(hook)
    try:
        yield found
    finally:
        sys.setprofile(None)
        threading.setprofile(None)


def coordinator(found: Sequence[tuple[str, frozenset[str] | None]]) -> list[frozenset[str] | None]:
    """Return the outputs each coordinator read opened."""
    return [outputs for thread, outputs in found if thread in COORDINATOR]


def opens_a_port(outputs: frozenset[str] | None) -> bool:
    """Whether a read of `outputs` opens a `port_<p>` member: a whole read, or one naming a port."""
    return outputs is None or any(name.startswith(PORT) for name in outputs)


def _run(
    placed: Plan, values: Mapping[str, object], root: Path, store: Path, *, here: bool = True
) -> tuple[runner.RunOutcome, dict[tuple[str, tuple[int, ...]], tuple[str, str | None]]]:
    """Run `placed` on a pool served here over the store at `store`; return its outcome and terminal events."""
    with served(root / "pool", store=store, here=here) as (session, _):
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=root / "pydra").run_plan(
            placed, session, values=values, events=EventLog(root / "run", "a1", 1)
        )
    events = read_events(root / "run")
    return outcome, {(str(e.node), e.job.element): (e.kind, e.reuse) for e in events if e.job and e.kind in TERMINAL}


def _three_runs(
    tmp_path: Path, found: list[tuple[str, frozenset[str] | None]]
) -> list[tuple[list[frozenset[str] | None], list[str], set[tuple[str, str | None]]]]:
    """Run the split and its elements three times over one store: executed with a twin, then driver- and worker-served.

    Return each run's coordinator reads, decodes and terminal kinds.
    """
    store = tmp_path / "store"
    ran = []
    with packaged_here():
        placed, values = split_and_hear(["a,b", "a,b"], POOL_PROFILE)
        for name, here in (("executed", True), ("driver", True), ("worker", False)):
            found.clear()
            with decodes() as decoded:
                outcome, terminal = _run(placed, values, tmp_path / name, store, here=here)
            assert outcome.done, name
            ran.append((coordinator(found), decoded, set(terminal.values())))
    return ran


def test_coordinator_reads_no_port_member(tmp_path: Path, reads: list[tuple[str, frozenset[str] | None]]) -> None:
    """Whether a job executes, is a twin, or is served by the driver or by its worker, no coordinator read opens a port.

    The worker's reads open them, so the probe sees a port read where one is made.
    """
    executed, driver, worker = _three_runs(tmp_path, reads)
    assert executed[2] == {("finished", None), ("cache_hit", "exact")}
    assert driver[2] == worker[2] == {("cache_hit", "exact")}
    assert [o for o, _, _ in (executed, driver, worker) if any(opens_a_port(r) for r in o)] == []


def test_coordinator_decodes_no_kernel_value(tmp_path: Path, reads: list[tuple[str, frozenset[str] | None]]) -> None:
    """No kernel value is decoded on the coordinator's threads in any of the three runs; the workers decode theirs."""
    executed, driver, worker = _three_runs(tmp_path, reads)
    assert [t for _, decoded, _ in (executed, driver, worker) for t in decoded if t in COORDINATOR] == []
    assert any(t not in COORDINATOR for t in executed[1])


def test_ref_of_reads_context_and_scalars_only(tmp_path: Path, reads: list[tuple[str, frozenset[str] | None]]) -> None:
    """Every coordinator read opens the context and the node's summary outputs, or the context alone for a twin."""
    executed, driver, worker = _three_runs(tmp_path, reads)
    summary = {frozenset(), frozenset({f"{ELEMENTS}segments"})}
    assert {r for o, _, _ in (executed, driver, worker) for r in o} <= summary
    assert frozenset() in set(executed[0])


def test_scalars_and_elements_have_one_home(tmp_path: Path) -> None:
    """A split's element identities are its entry's `elements_<p>` output; its context section holds no copy."""
    with packaged_here():
        placed, values = split_and_hear(["a,b"], POOL_PROFILE)
        outcome, _ = _run(placed, values, tmp_path / "run", tmp_path / "store")
    [split] = outcome.results["split"]
    assert split.entry is not None
    store = portable.open_store(tmp_path / "store", tmp_path / "work")
    entry = store.read(portable.entry_ref(store, split.entry), None)
    section = entry.context[portable.JOB]
    assert not {"elements", "scalars"} & set(section) and set(section[PORTS]) == {"segments"}
    held = [k["identity"] for k in entry.outputs[f"{ELEMENTS}segments"]]
    assert held == list(split.element_identities["segments"]) and len(held) == 2


def test_worker_served_job_has_a_commit_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A job its worker serves from the store is reported as the `Committed` of its entry, as is an executed one."""
    reported: list[object] = []
    original = pool_module.WarmPool.bind

    def bound(pool: object, report: Any) -> None:  # noqa: ANN401 - the driver's report callable
        def recorded(job: object, outcome: object) -> None:
            reported.append(outcome)
            report(job, outcome)

        original(pool, recorded)

    monkeypatch.setattr(pool_module.WarmPool, "bind", bound)
    with packaged_stack(registry(TASK), tmp_path / "stack"):
        placed, values = planned_task(TASK, POOL_PROFILE, ["a", "b"])
        _run(placed, values, tmp_path / "first", tmp_path / "store")
        executed = list(reported)
        reported.clear()
        _, terminal = _run(placed, values, tmp_path / "again", tmp_path / "store", here=False)
    assert {type(o).__name__ for o in executed + reported} == {"Committed"}
    assert [getattr(o, "served", None) for o in executed + reported] == [False] * 2 + [True] * 2
    assert set(terminal.values()) == {("cache_hit", "exact")}


def test_payload_holds_no_value_and_its_size_is_independent_of_input_size(tmp_path: Path) -> None:
    """A job's payload carries references, never its input: a long input leaves the payload's size as it was."""
    short, long = "s", "l" * 100_000
    sizes = []
    with packaged_stack(registry(TASK), tmp_path / "stack"):
        for text in (short, long):
            placed, values = planned_task(TASK, POOL_PROFILE, [text])
            root = tmp_path / ("short" if text == short else "long_")
            with served(root / "pool", store=root / "store") as (session, _), metered(session) as meters:
                runner.PydraRunner(profile=POOL_PROFILE, work_dir=root / "pydra").run_plan(
                    placed, session, values=values, events=EventLog(root / "run", "a1", 1)
                )
            sizes.append(meters.payloads.bytes)
    assert sizes[0] == sizes[1] < len(long)


@pytest.mark.parametrize("setgid", [False, True], ids=["plain", "setgid_dir"])
def test_in_memory_graph_input_written_once_per_identity(tmp_path: Path, setgid: bool) -> None:
    """A graph input is held once per identity, in a directory only this user reads; another identity has its own."""
    one, two = ({"value": n} for n in (1, 2))
    held = runner.HeldInputs(tmp_path / "inputs")
    first = held(input_identity(one), one)
    stamp = os.stat(first)
    again = runner.HeldInputs(tmp_path / "inputs")(input_identity(one), one)
    other = held(input_identity(two), two)
    assert again == first and os.stat(first).st_mtime_ns == stamp.st_mtime_ns and other != first
    if setgid:
        first.parent.chmod(stat.S_IMODE(os.stat(first.parent).st_mode) | stat.S_ISGID)
    mode = stat.S_IMODE(os.stat(first.parent).st_mode)
    assert mode & 0o077 == 0 and mode & 0o700 == 0o700
    assert json.loads(first.read_text()) == {"json": {"value": 1}}


def _candidate(root: str, rank: int) -> Any:  # noqa: ANN401 - a pydra Candidate
    """A candidate in `root` at `rank` whose context records another slice of hashers than any run's."""
    context = {portable.JOB: {"identity_policy": {"slice": "another"}, portable.ABSENT_SECTION: []}}
    return Candidate(EntryRef(root, "cdir", "f" * 64), context, "d" * 64, rank, ReusePolicy.EXACT.value)


def test_other_slice_replace_only_at_rank_0_own_address(tmp_path: Path) -> None:
    """An entry of another policy slice is replaced at the job's own address (rank 0 in its own root), else skipped."""
    store = portable.open_store(tmp_path / "store", tmp_path / "work")
    hook = store.reuse
    run, here = RunConfig(), SimpleNamespace()
    verdicts = [
        hook.decide(_candidate(root, rank), run, "k", here)
        for root, rank in ((store.path, 0), (store.path, 1), (str(tmp_path / "elsewhere"), 0))
    ]
    assert verdicts == [Verdict.REPLACE, Verdict.SKIP, Verdict.SKIP]


def test_item_failure_keeps_its_fault_class(tmp_path: Path, reads: list[tuple[str, frozenset[str] | None]]) -> None:
    """An item the backend fails is the job's content fault, charged; the coordinator opens no port member for it."""
    with packaged_stack(registry(TASK), tmp_path / "stack"):
        placed, values = planned_task(TASK, POOL_PROFILE, ["fail", "ok"])
        outcome, _ = _run(placed, values, tmp_path / "run", tmp_path / "store")
    failures = [r.failure for r in outcome.results["a"] if r.failure is not None]
    assert [(f.fault, f.type, f.charged) for f in failures] == [("content", "ContentFault", True)]
    assert [r for r in coordinator(reads) if opens_a_port(r)] == []
