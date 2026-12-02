"""Element splits and result scalars: a `map` over a list output keys each element by its content, under pydra."""

import functools
import json
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from backends.elements_backend_fixture import segment
from elements_fixture import GATE, HEAR, SPLIT, packaged_here
from senselab_core.kernel import prov
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.declare import TaskSpec
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.kernel.identity import EXACT_SLICE
from senselab_core.runtime.call import RunConfig, bind_input
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution import runner
from senselab_core.runtime.execution.events import TERMINAL, EventLog, read_events, run_dir_of
from senselab_core.runtime.execution.executor import ElementRef, ResultRef
from senselab_core.runtime.execution.hashing import register_kernel_hashes
from senselab_core.runtime.execution.records import add_plan_entity
from senselab_core.runtime.planner import Plan, plan
from senselab_core.runtime.provenance import ProvStore
from senselab_core.testing.pools import POOL_PROFILE, served

pydra_absent = pytest.importorskip("pydra.engine.absent")
pydra_general = pytest.importorskip("pydra.utils.general")
canonical = functools.partial(json.dumps, sort_keys=True)


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The runner reads the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _plan(
    nodes: Sequence[tuple[str, TaskSpec]], edges: Sequence[tuple[str, str, str]], port: str, rows: Sequence[str]
) -> tuple[Plan, dict[str, object]]:
    graph = Graph(
        inputs={port: "list[json]"},
        nodes=tuple(TaskNode(id=n, task=t.name, task_version="1") for n, t in nodes),
        edges=tuple(Edge(source=s, target=t, kind=k) for s, t, k in edges),
    )
    records = RecordSet([Record(id=f"r{i}", inputs={port: ValueInput(value=v)}) for i, v in enumerate(rows)])
    placed = plan(graph, records, config=RunConfig(), execution=POOL_PROFILE)
    return placed, {bind_input("x", "json", v)[0]: v for v in rows}


def _segments(rows: Sequence[str]) -> tuple[Plan, dict[str, object]]:
    edges = [("input.spans", "split.spans", "map"), ("split.segments", "hear.audio", "map")]
    return _plan([("split", SPLIT), ("hear", HEAR)], edges, "spans", rows)


def _run(placed: Plan, values: Mapping[str, object], root: Path, **kw: Any) -> tuple[runner.RunOutcome, list[Any]]:  # noqa: ANN401
    with served(root / "pool") as (session, _):
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=root / "pydra").run_plan(
            placed, session, values=values, events=EventLog(root / "run", "a1", 1), **kw
        )
    return outcome, read_events(root / "run")


def _terminal(events: Sequence[Any], node: str) -> dict[tuple[int, ...], tuple[str, str | None]]:
    return {e.job.element: (e.kind, e.reuse) for e in events if e.node == node and e.job and e.kind in TERMINAL}


@pytest.mark.contract
def test_element_identity_equals_graph_input_identity(tmp_path: Path) -> None:
    """Each element is keyed by the identity the same value has as a graph input (packaged `bytes` policy).

    The `close` case lands with graph inputs keyed by the policy (Task 4b-3).
    """
    placed, values = _segments(["a,b"])
    outcome, _ = _run(placed, values, tmp_path)
    [split] = outcome.results["split"]
    expected = tuple(bind_input("x", "Audio", segment(letter, i))[0] for i, letter in enumerate("ab"))
    assert outcome.done and split.element_identities == {"segments": expected}
    assert len(split.element_hashers["segments"]) == len(expected)


@pytest.mark.contract
def test_equal_samples_at_two_spans_share_one_job(tmp_path: Path) -> None:
    """Two elements of equal samples at different spans have one key; pydra runs one and the other is its twin."""
    outcome, events = _run(*_segments(["a,b,a"]), tmp_path)
    keys = {r.job.element: r.key_digest for r in outcome.results["hear"]}
    assert outcome.done and keys[(0, 0)] == keys[(0, 2)] != keys[(0, 1)]
    ended = _terminal(events, "hear")
    assert sorted([ended[(0, 0)], ended[(0, 2)]], key=str) == [("cache_hit", "exact"), ("finished", None)]
    assert ended[(0, 1)] == ("finished", None)


@pytest.mark.contract
def test_element_jobs_record_the_element_they_read(tmp_path: Path) -> None:
    """Each execution and reuse of an element job records the `ElementRef` it read (`senselab:elementsRead`)."""
    placed, values = _segments(["a,b,a"])
    outcome, _ = _run(placed, values, tmp_path)
    provenance = ProvStore()
    add_plan_entity(provenance, placed.hash)
    provenance.write(run_dir_of(placed.hash))
    [split] = outcome.results["split"]
    read = [
        prov.literal_value(a.node()["senselab:elementsRead"])
        for a in ProvStore.read(run_dir_of(placed.hash)).activities()
        if "senselab:elementsRead" in a.node()
    ]
    expected = [["audio", split.element(port="segments", index=i).model_dump(mode="json")] for i in range(3)]
    assert sorted(map(canonical, read)) == sorted(canonical([e]) for e in expected)


@pytest.mark.contract
def test_element_job_named_by_row_and_item(tmp_path: Path) -> None:
    """An element job's `JobRef.element` is pydra's state key: its record's row, then its item."""
    outcome, events = _run(*_segments(["a,b", "c"]), tmp_path)
    assert outcome.done and [r.job.element for r in outcome.results["hear"]] == [(0, 0), (0, 1), (1, 0)]
    assert set(_terminal(events, "hear")) == {(0, 0), (0, 1), (1, 0)}


def _gates(answers: Sequence[str], root: Path) -> tuple[tuple[ResultRef, ...], list[Any]]:
    placed, values = _plan([("gate", GATE)], [("input.answer", "gate.answer", "map")], "answer", answers)
    store = runner.SenselabStore(root / "records")
    outcome, _ = _run(placed, values, root, store=store)
    assert outcome.done
    held = []
    for result in outcome.results["gate"]:
        [(_, context)] = list(store.stored_contexts(result.key_digest))
        found = store.lookup(result.key_digest, context, None)
        assert found is not None
        held.append(found.outputs)
    return outcome.results["gate"], held


@pytest.mark.contract
def test_gate_output_is_bool_in_coordinator(tmp_path: Path) -> None:
    """A `bool` port is a typed `bool` output of its pydra node, filled from the result's `scalars`."""
    results, held = _gates(["yes", "no"], tmp_path)
    assert [dict(r.scalars) for r in results] == [{"ok": True}, {"ok": False}]
    assert [o.scalar_ok for o in held] == [True, False]
    assert {f.name: f.type for f in pydra_general.get_fields(type(held[0]))}["scalar_ok"] is bool


@pytest.mark.contract
def test_absent_gate_reaches_pydra_as_absent(tmp_path: Path) -> None:
    """An absent `bool` result is a senselab `Absent` in `scalars` and pydra's `Absent` in the typed output."""
    results, held = _gates(["maybe"], tmp_path)
    [scalar] = results[0].scalars.values()
    assert isinstance(scalar, Absent) and scalar.cause == "unfitted"
    assert isinstance(held[0].scalar_ok, pydra_absent.Absent)


@pytest.mark.logic
def test_pydra_hashes_elements_and_kernel_values_by_content() -> None:
    """Once registered, pydra hashes an `ElementRef` by its identity and a kernel value by its content."""
    pydra_hash = pytest.importorskip("pydra.utils.hash")
    register_kernel_hashes()
    identity = bind_input("x", "Audio", segment("a", 0))[0]
    one, other = (
        ElementRef(key_digest=k * 64, port="p", index=i, element_identity=identity, element_hasher=EXACT_SLICE)
        for k, i in (("1", 0), ("2", 3))
    )
    assert pydra_hash.hash_object(one) == pydra_hash.hash_object(other)
    assert pydra_hash.hash_object(segment("a", 0)) == pydra_hash.hash_object(segment("a", 1))
    assert pydra_hash.hash_object(segment("a", 0)) != pydra_hash.hash_object(segment("b", 0))
