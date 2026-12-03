"""Element splits and result scalars: a `map` over a list output keys each element by its content, under pydra."""

import collections
import dataclasses
import functools
import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
import soundfile
from backends.elements_backend_fixture import RATE, samples, segment
from elements_fixture import CUT, FRAGILE, GATE, HEAR, HEAR_BUCKETED, OTHER_LICENSE, SPLIT, packaged_here
from senselab_core.kernel import prov
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import FileInput, Record, ValueInput
from senselab_core.kernel.declare import TaskSpec
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.kernel.identity import EXACT_SLICE
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime.call import RunConfig, bind_input
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution import runner
from senselab_core.runtime.execution.events import TERMINAL, EventLog, read_events, run_dir_of
from senselab_core.runtime.execution.executor import Admission, ElementRef, ResultRef
from senselab_core.runtime.execution.fragments import fragment_jobs, node_fragment
from senselab_core.runtime.execution.hashing import register_identity_digests
from senselab_core.runtime.execution.job import resolved
from senselab_core.runtime.execution.portable import read_outputs
from senselab_core.runtime.execution.records import CHECKSUM_ATTRIBUTE, add_plan_entity
from senselab_core.runtime.licenses import LicensePolicy
from senselab_core.runtime.planner import Plan, plan
from senselab_core.runtime.provenance import ProvStore
from senselab_core.testing.pools import POOL_PROFILE, served

pydra_absent = pytest.importorskip("senselab_core.vendor.pydra.engine.absent")
pydra_general = pytest.importorskip("senselab_core.vendor.pydra.utils.general")
PortableStore = pytest.importorskip("senselab_core.vendor.pydra.engine.portable.store").PortableStore
Root = pytest.importorskip("senselab_core.vendor.pydra.engine.portable.trust").Root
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


def _run(
    placed: Plan,
    values: Mapping[str, object],
    root: Path,
    results: Path | None = None,
    **kw: Any,  # noqa: ANN401
) -> tuple[runner.RunOutcome, list[Any]]:
    """Run `placed` on a pool served here, its results in the store at `results`; return its outcome and events."""
    with served(root / "pool", store=results) as (session, _):
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=root / "pydra").run_plan(
            placed, session, values=values, events=EventLog(root / "run", "a1", 1), **kw
        )
    return outcome, read_events(root / "run")


@pytest.mark.contract
@pytest.mark.xfail(strict=True, reason="pydra reads no entry outside the store's own root by its address")
def test_a_downstream_read_of_a_read_only_root_hit(tmp_path: Path) -> None:
    """The split is served from a read-only root of the session's store; its elements are read for the hear jobs."""
    placed, values = _segments(["a,b"])
    first, _ = _run(placed, values, tmp_path / "one")
    with served(tmp_path / "two" / "pool", store=tmp_path / "two" / "store") as (session, _):
        session.store.readonly = (Root(tmp_path / "one" / "pool" / "store"),)
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=tmp_path / "two" / "pydra").run_plan(
            placed, session, values=values, events=EventLog(tmp_path / "two" / "run", "a1", 1)
        )
    assert first.done and outcome.done


def _terminal(events: Sequence[Any], node: str) -> dict[tuple[int, ...], tuple[str, str | None]]:
    return {e.job.element: (e.kind, e.reuse) for e in events if e.node == node and e.job and e.kind in TERMINAL}


@pytest.mark.contract
def test_element_identity_equals_graph_input_identity(tmp_path: Path) -> None:
    """Each element is keyed by the identity the same value has as a graph input (packaged `bytes` policy).

    The `close` case lands when graph inputs are keyed by the policy.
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
    """Once registered, pydra digests an `ElementRef` by its identity and a kernel value by its content."""
    digest = pytest.importorskip("senselab_core.vendor.pydra.utils.digest").digest
    register_identity_digests()
    identity = bind_input("x", "Audio", segment("a", 0))[0]
    one, other = (
        ElementRef(
            key_digest=f"python-{k * 64}", port="p", index=i, element_identity=identity, element_hasher=EXACT_SLICE
        )
        for k, i in (("1", 0), ("2", 3))
    )
    assert digest(one) == digest(other) == digest(segment("a", 0))
    assert digest(segment("a", 0)) == digest(segment("a", 1)) != digest(segment("b", 0))


def _graph(nodes: Sequence[tuple[str, TaskSpec]], edges: Sequence[tuple[str, str, str]], **inputs: str) -> Graph:
    return Graph(
        inputs=inputs,
        nodes=tuple(TaskNode(id=n, task=t.name, task_version="1") for n, t in nodes),
        edges=tuple(Edge(source=s, target=t, kind=k) for s, t, k in edges),
    )


@pytest.mark.contract
def test_a_twin_records_items_are_not_on_the_first_records_clock(tmp_path: Path) -> None:
    """A list output's items are stored on the identity clock, so a twin record never reads another record's clock."""
    held = segment("a", 0)
    on_x = Audio(groups=held.groups, anchor=TimeAnchor(clock_id="reader-x", absolute_start_ns=0))
    paths = [tmp_path / f"r{i}.wav" for i in range(2)]
    for path in paths:
        soundfile.write(path, samples("a"), RATE, subtype="FLOAT")
    graph = _graph(
        [("cut", CUT), ("hear", HEAR)],
        [("input.recording", "cut.recording", "map"), ("cut.segments", "hear.audio", "map")],
        recording="list[Audio]",
    )
    records = RecordSet([Record(id=f"r{i}", inputs={"recording": FileInput(path=str(p))}) for i, p in enumerate(paths)])
    placed = plan(graph, records, config=RunConfig(), execution=POOL_PROFILE)
    [identity] = {row.inputs["recording"] for row in placed.manifest.rows}
    values = {identity: on_x}
    policy = RunConfig().identity_policy
    with served(tmp_path / "pool") as (session, _):
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=tmp_path / "pydra").run_plan(
            placed, session, values=values, events=EventLog(tmp_path / "run", "a1", 1)
        )
        clocks = set()
        for ref in outcome.results["cut"]:
            fragment = node_fragment(placed, Admission(id="a", plan_hash=placed.hash), "hear", upstream={"cut": [ref]})
            for job in fragment_jobs(fragment, placed, values)[0]:
                read, failure = resolved(job, lambda r: read_outputs(session.store, r.entry, r.outputs), policy)
                assert failure is None
                item = read.values["audio"]
                assert isinstance(item, Audio)
                clocks.add((ref.job.element, item.anchor.clock_id))
    assert outcome.done and clocks == {((0,), on_x.identity), ((1,), on_x.identity)}


@pytest.mark.contract
def test_element_split_into_a_length_bucketed_backend_runs(tmp_path: Path) -> None:
    """Each element's recording length is recorded, so a backend whose job's length picks its formation runs it."""
    edges = [("input.spans", "split.spans", "map"), ("split.segments", "hear.clip", "map")]
    placed, values = _plan([("split", SPLIT), ("hear", HEAR_BUCKETED)], edges, "spans", ["a,b"])
    outcome, events = _run(placed, values, tmp_path)
    [split] = outcome.results["split"]
    assert outcome.done and len(split.element_lengths_ns["segments"]) == len(split.element_identities["segments"])
    assert set(_terminal(events, "hear").values()) == {("finished", None)}


@pytest.mark.contract
def test_a_missing_bool_port_fails_only_its_job(tmp_path: Path) -> None:
    """A result without its declared `bool` port is that job's content fault; the other jobs run."""
    placed, values = _plan([("gate", GATE)], [("input.answer", "gate.answer", "map")], "answer", ["yes", "missing"])
    outcome, _ = _run(placed, values, tmp_path)
    ok, missing = outcome.results["gate"]
    assert ok.failure is None and dict(ok.scalars) == {"ok": True}
    assert missing.failure is not None and (missing.failure.type, missing.failure.fault) == (
        "OutputTypeMismatch",
        "content",
    )


@pytest.mark.contract
def test_a_served_split_still_maps_its_elements(tmp_path: Path) -> None:
    """A split served from the store gives its recorded elements: the rerun maps every one of them."""
    placed, values = _segments(["a,b,c"])
    first, _ = _run(placed, values, tmp_path / "one")
    again, events = _run(placed, values, tmp_path / "two", results=tmp_path / "one" / "pool" / "store")
    assert set(_terminal(events, "split").values()) == {("cache_hit", "exact")}
    assert again.done and [r.key_digest for r in again.results["hear"]] == [r.key_digest for r in first.results["hear"]]
    assert len(again.results["hear"]) == len("abc")


@pytest.mark.contract
def test_a_twin_record_carries_elements_and_scalars(tmp_path: Path) -> None:
    """A record served as its twin's reuse has the twin's elements and scalars."""
    outcome, _ = _run(*_segments(["a,b", "a,b"]), tmp_path / "split")
    rows = outcome.results["split"]
    assert outcome.done and rows[0].element_identities == rows[1].element_identities
    assert [r.job.element for r in outcome.results["hear"]] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    results, _ = _gates(["yes", "yes"], tmp_path / "gate")
    assert [dict(r.scalars) for r in results] == [{"ok": True}, {"ok": True}]


def _fragile(rows: Sequence[str]) -> tuple[Plan, dict[str, object]]:
    edges = [("input.spans", "split.spans", "map"), ("split.segments", "hear.fragile", "map")]
    return _plan([("split", SPLIT), ("hear", FRAGILE)], edges, "spans", rows)


@pytest.mark.contract
@pytest.mark.parametrize(
    ("rows", "failed"),
    [(["a,b,c"], {(0, 0)}), (["a"], {(0, 0)}), (["a", "b"], {(0, 0)}), (["a,a,b"], {(0, 0), (0, 1)})],
    ids=["one-of-three", "alone", "one-record-of-two", "with-its-twin"],
)
def test_a_failed_element_fails_only_that_element(
    rows: list[str], failed: set[tuple[int, int]], tmp_path: Path
) -> None:
    """A failed element job fails that element alone: the run returns and every other element and record is done."""
    outcome, _ = _run(*_fragile(rows), tmp_path)
    every = {(r, i) for r, row in enumerate(rows) for i in range(len(row.split(",")))}
    ended = {r.job.element: r.failure for r in outcome.results["hear"]}
    assert set(ended) == every and not outcome.blocked["hear"]
    assert {e for e, f in ended.items() if f is not None} == failed
    assert {f.type for f in ended.values() if f is not None} == {"Unhearable"}
    assert all(r.failure is None for r in outcome.results["split"])


@pytest.mark.contract
def test_a_refused_second_consumer_fails_only_its_elements(tmp_path: Path) -> None:
    """When one of two readers of a list output is refused its license, the other reads every element."""
    edges = [
        ("input.spans", "split.spans", "map"),
        ("split.segments", "hear.audio", "map"),
        ("split.segments", "bucketed.clip", "map"),
    ]
    placed, values = _plan(
        [("split", SPLIT), ("hear", HEAR), ("bucketed", HEAR_BUCKETED)], edges, "spans", ["a,b", "c"]
    )
    refusing = dataclasses.replace(placed, config=RunConfig(licenses=LicensePolicy(refuse=frozenset({OTHER_LICENSE}))))
    outcome, _ = _run(refusing, values, tmp_path)
    assert [r.failure for r in outcome.results["hear"]] == [None] * 3
    assert [r.failure.type for r in outcome.results["bucketed"] if r.failure] == ["LicenseRefused"] * 3


@pytest.mark.contract
def test_an_inconsistent_stored_record_is_recomputed(tmp_path: Path) -> None:
    """A stored record whose elements disagree with its outputs is not trusted: the pool's identities are used.

    The job's reuse is recorded once, by the pool's serving, and never for the refused record.
    """
    placed, values = _segments(["a,b"])
    [first] = _run(placed, values, tmp_path / "one")[0].results["split"]
    store = tmp_path / "one" / "pool" / "store"
    tampered = 0
    for path in store.rglob("context.json"):
        context = json.loads(path.read_text())
        items = context["context"].get("senselab", {}).get("elements", {}).get("segments")
        if items:
            items.pop()
            entry = json.loads((path.parent / "entry.json").read_text())
            body = json.dumps(context).encode()
            entry["members"]["context.json"] = {"sha256": hashlib.sha256(body).hexdigest(), "size": len(body)}
            for name, data in (("context.json", body), ("entry.json", json.dumps(entry).encode())):
                (path.parent / name).chmod(0o644)
                (path.parent / name).write_bytes(data)
            tampered += 1
    again, _ = _run(placed, values, tmp_path / "two", results=store)
    [split] = again.results["split"]
    assert tampered == 1 and again.done and len(again.results["hear"]) == len("ab")
    assert len(split.element_identities["segments"]) == len("ab")
    assert _reuses(placed, first.key_digest) == 1


def _reuses(placed: Plan, key: str) -> int:
    """Return how many `senselab:Reuse` activities of the job of key digest `key` the run's provenance holds."""
    provenance = ProvStore()
    add_plan_entity(provenance, placed.hash)
    provenance.write(run_dir_of(placed.hash))
    return sum(
        "senselab:Reuse" in a.types() and prov.literal_value(a.node()[CHECKSUM_ATTRIBUTE]) == key
        for a in ProvStore.read(run_dir_of(placed.hash)).activities()
    )


@pytest.mark.contract
def test_a_parsed_entry_lives_for_one_round(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each round's element jobs read their parent's entry afresh: the twin record's elements, a round later, read it.

    The split's entry is read once to serve the twin record's split, and once in each round that forms element jobs.
    The twin's elements are formed in a later round than the first record's, which a held entry would not read again.
    """
    reads: collections.Counter[str] = collections.Counter()
    original = PortableStore.read

    def counted(store: object, entry: Any, task: object) -> object:  # noqa: ANN401 - a pydra EntryRef
        reads[Path(entry.cdir).name] += 1
        return original(store, entry, task)

    monkeypatch.setattr(PortableStore, "read", counted)
    outcome, _ = _run(*_segments(["a,b", "a,b"]), tmp_path)
    [key] = {r.key_digest for r in outcome.results["split"]}
    assert outcome.done and len(outcome.results["hear"]) == 2 * len("ab")
    assert reads[key] >= 1 + 2
