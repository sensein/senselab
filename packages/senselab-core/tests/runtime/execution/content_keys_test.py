"""Content keys on every edge: a job reads each input by the content identity of its value under the identity policy."""

import dataclasses
import random
import threading
from pathlib import Path
from typing import Any, ClassVar

import numpy
import pytest
import soundfile
from content_keys_fixture import (
    CHAIN,
    CHAIN_EDGES,
    EMBED,
    EMBEDDED,
    EMBEDDED_EDGES,
    EVERY,
    EVERY_ADMITTED,
    FAKE_CLOSE,
    HEAR,
    JOIN,
    LIKE,
    READ,
    SPAN,
    SPLIT,
    STEM,
    TAGGED,
    TWIN,
    USE,
    packaged,  # noqa: F401 - the autouse fixture of every test here
)
from content_keys_fixture import config_of as _config
from content_keys_fixture import graph_of as _graph
from content_keys_fixture import keys_of as _keys
from content_keys_fixture import planned as _plan
from content_keys_fixture import ran as _run
from content_keys_fixture import run_dir as _run_dir
from content_keys_fixture import terminal as _terminal
from senselab_core.kernel import prov
from senselab_core.kernel.content import content_identity
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.declare import TaskSpec
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.kernel.identity import EXACT, EXACT_SLICE, Grid, IdentityPolicy, TypeHasher, content_digest
from senselab_core.kernel.results import Embedding, Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime.audio_io import open_audio
from senselab_core.runtime.call import RunConfig, bind_input
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution import fragments, runner
from senselab_core.runtime.execution.executor import EntryAddress, JobRef, ResultRef, UpstreamRef
from senselab_core.runtime.execution.fragments import fragment_jobs, node_fragment, upstream_ref
from senselab_core.runtime.execution.nodes import input_refs, plan_keys, plan_nodes
from senselab_core.runtime.execution.outputs import (
    as_stored,
    as_wire,
    decoded,
    port_identities,
    presented,
)
from senselab_core.runtime.execution.plan_walk import StoreCounts
from senselab_core.runtime.execution.portable import JOB, read_outputs
from senselab_core.runtime.execution.records import CHECKSUM_ATTRIBUTE, add_plan_entity, policy_record
from senselab_core.runtime.execution.run import bind_sources
from senselab_core.runtime.explain import store_lines
from senselab_core.runtime.identity_policies import (
    identity_policy,
    register_identity_policy,
    unregister_identity_policy,
)
from senselab_core.runtime.planner import Plan, plan
from senselab_core.runtime.provenance import ProvStore
from senselab_core.testing.pools import POOL_PROFILE


@pytest.mark.contract
def test_every_result_records_port_identities(tmp_path: Path) -> None:
    """Each result names each output port by its content identity, and its entry's `senselab` section records them."""
    graph = _graph([*CHAIN, *EMBEDDED], [*CHAIN_EDGES, *EMBEDDED_EDGES], text="list[json]", number="list[json]")
    placed, values = _plan(graph, [{"text": "x~1", "number": "0.25"}, {"text": "y~1", "number": "3"}])
    status, store, _ = _run(placed, values, tmp_path)
    policy = RunConfig().identity_policy
    assert status.done
    for node, spec in (("a", STEM), ("b", READ), ("e", EMBED), ("u", USE)):
        for ref in status.results[node]:
            outputs = read_outputs(store, ref.entry, ref.output_identity)
            assert outputs is not None
            expected = {p: content_identity(v, policy).identity for p, v in decoded(spec, outputs).items()}
            assert dict(ref.port_identities) == expected and set(expected) == set(spec.outputs)
            [(_, context, _)] = store.stored(ref.key_digest)
            assert {port: entry["identity"] for port, entry in context[JOB]["ports"].items()} == expected


@pytest.mark.contract
def test_recomputed_equal_output_cuts_off_downstream(tmp_path: Path) -> None:
    """A changed input whose recomputed output is equal leaves the downstream key as it was: the store serves it."""
    graph = _graph(CHAIN, CHAIN_EDGES, text="list[json]")
    placed, values = _plan(graph, [{"text": "same~1"}])
    first, _, _ = _run(placed, values, tmp_path / "one")
    changed, changed_values = _plan(graph, [{"text": "same~2"}])
    second, _, events = _run(changed, changed_values, tmp_path / "two", results=tmp_path / "one" / "pool" / "store")
    assert first.done and second.done and _keys(first, "a") != _keys(second, "a")
    assert _keys(first, "b") == _keys(second, "b")
    assert _terminal(events, "a") == [("finished", None)] and _terminal(events, "b") == [("cache_hit", "exact")]


@pytest.mark.contract
def test_twin_is_equal_checksum(tmp_path: Path) -> None:
    """Two jobs of one checksum are one execution and its exact twin; a job of another checksum runs on its own."""
    placed, values = _plan(_graph(CHAIN, CHAIN_EDGES, text="list[json]"), [{"text": t} for t in ("s~1", "s~2", "o~1")])
    records = runner.SenselabStore(tmp_path / "records")
    status, _, events = _run(placed, values, tmp_path, store=records)
    b = status.results["b"]
    assert status.done and len(set(_keys(status, "a"))) == 3
    assert b[0].key_digest == b[1].key_digest != b[2].key_digest and b[0].output_identity == b[1].output_identity
    twins = _terminal(events, "b")
    assert sorted(twins[:2], key=str) == [("cache_hit", "exact"), ("finished", None)] and twins[2] == ("finished", None)
    assert set(_keys(status, "b")) <= set(records.checksums())


@pytest.mark.contract
def test_bytes_policy_never_served_close_result(tmp_path: Path) -> None:
    """Under a close policy a near input is served; under `bytes` the same input reruns what reads the close output."""
    graph = _graph(EMBEDDED, EMBEDDED_EDGES, number="list[json]")
    close = _config(FAKE_CLOSE.name)
    placed, values = _plan(graph, [{"number": "0.25"}], close)
    first, _, _ = _run(placed, values, tmp_path / "close")
    store = tmp_path / "close" / "pool" / "store"
    near, near_values = _plan(graph, [{"number": "0.5"}], close)
    again, _, near_events = _run(near, near_values, tmp_path / "near", results=store)
    assert _keys(again, "u") == _keys(first, "u") and _terminal(near_events, "u") == [("cache_hit", "exact")]
    exact, _, events = _run(
        dataclasses.replace(placed, config=_config("bytes")), values, tmp_path / "bytes", results=store
    )
    assert exact.done and _keys(exact, "e") == _keys(first, "e")
    assert _keys(exact, "u") != _keys(first, "u") and _terminal(events, "u") == [("finished", None)]


@pytest.mark.contract
def test_policy_recorded_in_provenance(tmp_path: Path) -> None:
    """Every execution and every reuse names the identity policy in force, by name and digest."""
    close = _config(FAKE_CLOSE.name)
    placed, values = _plan(_graph(CHAIN, CHAIN_EDGES, text="list[json]"), [{"text": t} for t in ("s~1", "s~2")], close)
    status, _, _ = _run(placed, values, tmp_path)
    assert status.done
    provenance = ProvStore()
    add_plan_entity(provenance, placed.hash)
    provenance.write(_run_dir(placed, tmp_path))
    activities = ProvStore.read(_run_dir(placed, tmp_path)).activities()
    recorded = [prov.literal_value(a.node()["senselab:identityPolicy"]) for a in activities]
    assert len(activities) == 4 and sum("senselab:Reuse" in a.types() for a in activities) == 1
    expected = policy_record(FAKE_CLOSE, "stem", ["absent@1"])
    assert recorded == [expected] * 4 and expected["name"] == FAKE_CLOSE.name


def _wav(path: Path, frequency: float) -> str:
    soundfile.write(path, numpy.sin(numpy.arange(800) * frequency).astype(numpy.float32), 8000, subtype="PCM_24")
    return str(path)


@pytest.mark.logic
def test_source_only_job_has_one_key_under_every_policy(tmp_path: Path) -> None:
    """A job fed by files alone has one key under `bytes` and `close`; a job reading a quantised type does not."""
    close = identity_policy("close")
    assert close.hasher("audio@5") != EXACT
    rows = [{"audio": _wav(tmp_path / f"r{i}.wav", f), "number": "1"} for i, f in enumerate((0.1, 0.2))]
    graph = _graph(
        [("h", HEAR), *EMBEDDED],
        [("input.audio", "h.audio", "map"), *EMBEDDED_EDGES],
        audio="list[Audio]",
        number="list[json]",
    )
    exact, _ = _plan(graph, rows)
    quantised = dataclasses.replace(exact, config=_config("close"))
    keys = plan_keys(exact, input_refs(exact, bind_sources(exact)))
    assert {n for n, _ in keys} == {"h", "e"} and keys == plan_keys(
        quantised, input_refs(quantised, bind_sources(exact))
    )


ANCHOR_SEED = 4  # invariant: any seed; the anchors only have to differ from each other and the identity clock


def _anchors(count: int) -> list[TimeAnchor | None]:
    rng = random.Random(ANCHOR_SEED)
    return [None, *(TimeAnchor(clock_id=f"reader-{i}", absolute_start_ns=rng.randrange(10**15)) for i in range(count))]


def _passed(audio: Audio) -> dict[str, object]:
    return {"audio": audio}


def _spanned(audio: Audio) -> dict[str, object]:
    end = audio.frames * 10**9 // int(audio.sampling_rate)
    return {
        "spans": Intervals(start_ns=[0], end_ns=[end], label=["speech"], clock_id=audio.anchor.clock_id, time_step_ns=1)
    }


@pytest.mark.contract
@pytest.mark.parametrize(("spec", "task"), [(LIKE, _passed), (SPAN, _spanned)], ids=["like", "span"])
@pytest.mark.parametrize("policy", ["bytes", "close"])
def test_outputs_independent_of_input_anchor(spec: TaskSpec, task: Any, policy: str) -> None:  # noqa: ANN401
    """A task's port identities are one set whatever anchor its recording input carries, under every policy."""
    held = Audio.from_array(numpy.sin(numpy.arange(400) / 7).astype(numpy.float32), 8000)
    found = set()
    for anchor in _anchors(5):
        audio = held if anchor is None else Audio(groups=held.groups, anchor=anchor)
        _, stored, _ = as_stored(spec, as_wire(task(presented(audio, {}))), frozenset({held.identity}))
        found.add(tuple(sorted(port_identities(decoded(spec, stored), identity_policy(policy)).items())))
    assert len(found) == 1


def _used(placed: Plan, ref: Any, root: Path) -> set[str]:  # noqa: ANN401 - a ResultRef
    """Return the entities the execution of `ref`'s job used, from the provenance of its run under `root`."""
    provenance = ProvStore()
    add_plan_entity(provenance, placed.hash)
    provenance.write(_run_dir(placed, root))
    for activity in ProvStore.read(_run_dir(placed, root)).activities():
        node = activity.node()
        key = prov.literal_value(node[CHECKSUM_ATTRIBUTE])
        if "senselab:Reuse" not in activity.types() and key == ref.key_digest:
            used = node["prov:used"]
            return {u["@id"] for u in (used if isinstance(used, list) else [used])}  # type: ignore[index]
    raise AssertionError(f"no execution of {ref.key_digest}")


@pytest.mark.contract
def test_two_ports_of_one_job_with_equal_values_each_read_their_own_port(tmp_path: Path) -> None:
    """A job reading two ports of one upstream job that hold equal values reads each port, from that job's entry."""
    edges = [("input.text", "t.both", "map"), ("t.x", "p.left", "plain"), ("t.y", "p.right", "plain")]
    placed, values = _plan(_graph([("t", TWIN), ("p", JOIN)], edges, text="list[json]"), [{"text": "v"}])
    status, store, _ = _run(placed, values, tmp_path)
    assert status.done
    [t], [p] = status.results["t"], status.results["p"]
    assert t.port_identities["x"] == t.port_identities["y"]
    assert read_outputs(store, p.entry, p.output_identity) == {"value": "v|v"}
    assert _used(placed, p, tmp_path) == {t.output_identity}


@pytest.mark.contract
def test_two_elements_with_equal_output_identity_each_read_their_own_entry(tmp_path: Path) -> None:
    """Two elements whose outputs share a close identity are read each from its own entry, and recorded so."""
    edges = [("input.number", "e.number", "map"), ("e.vector", "g.vector", "plain"), ("input.tag", "g.tag", "map")]
    graph = _graph([("e", EMBED), ("g", TAGGED)], edges, number="list[json]", tag="list[json]")
    rows = [{"number": "0.25", "tag": "a"}, {"number": "0.5", "tag": "b"}]
    placed, values = _plan(graph, rows, _config(FAKE_CLOSE.name))
    status, store, _ = _run(placed, values, tmp_path)
    e, g = status.results["e"], status.results["g"]
    assert status.done and e[0].port_identities == e[1].port_identities
    assert e[0].output_identity != e[1].output_identity
    assert [read_outputs(store, r.entry, r.output_identity) for r in g] == [
        {"value": "0.25:a"},
        {"value": "0.5:b"},
    ]
    assert [_used(placed, r, tmp_path) & {x.output_identity for x in e} for r in g] == [
        {e[0].output_identity},
        {e[1].output_identity},
    ]


@pytest.mark.contract
@pytest.mark.parametrize(
    "order", [("bytes", FAKE_CLOSE.name), (FAKE_CLOSE.name, "bytes")], ids=["bytes-first", "close-first"]
)
def test_an_exact_input_entry_of_another_policy_slice_is_replaced(order: tuple[str, str], tmp_path: Path) -> None:
    """An exact-input job's entry recorded under the other policy is recomputed at its address, not served.

    The new entry replaces it and holds port identities, and gives a downstream key, of the run's policy.
    """
    first, second = order
    placed, values = _plan(_graph(EMBEDDED, EMBEDDED_EDGES, number="list[json]"), [{"number": "0.25"}], _config(first))
    store = tmp_path / "first" / "pool" / "store"
    executed, _, _ = _run(placed, values, tmp_path / "first")
    again = dataclasses.replace(placed, config=_config(second))
    replaced, _, events = _run(again, values, tmp_path / "second", results=store)
    fresh, _, _ = _run(again, values, tmp_path / "fresh")
    expected = content_identity(Embedding(vector=[0.25], space="fixture"), identity_policy(second)).identity
    [entry] = [r.entry for r in executed.results["e"]]
    assert _terminal(events, "e") == [("finished", None)] and replaced.results["e"][0].entry == entry
    assert dict(replaced.results["e"][0].port_identities) == {"vector": expected}
    assert _keys(replaced, "u") == _keys(fresh, "u")


@pytest.mark.logic
def test_source_through_upstream_port_has_exact_slice(tmp_path: Path) -> None:
    """A file-backed value passed through a port is hashed exact under `close`, so its digest embeds no hasher."""
    close = identity_policy("close")
    source = open_audio(_wav(tmp_path / "s.wav", 0.1))
    held = Audio.from_array(numpy.sin(numpy.arange(400) / 7).astype(numpy.float32), 8000)
    hashers = {}
    for name, value in (("source", source), ("held", held)):
        _, stored, _ = as_stored(LIKE, as_wire({"audio": value}), frozenset())
        hashers[name] = port_identities(decoded(LIKE, stored), close)["audio"].hasher
    assert hashers["source"] == EXACT_SLICE != hashers["held"]
    identity = "content:" + "0" * 64
    assert content_digest(identity, hashers["source"]) == content_digest(identity, EXACT_SLICE)
    assert content_digest(identity, hashers["held"]) != content_digest(identity, EXACT_SLICE)


@pytest.mark.logic
def test_keyless_nodes_are_found_by_structure_and_a_malformed_node_is_raised() -> None:
    """A node reading an upstream node awaits its results; an error forming a graph-input node is not swallowed."""
    placed, values = _plan(_graph(CHAIN, CHAIN_EDGES, text="list[json]"), [{"text": "x~1"}])
    assert set(plan_nodes(placed, input_refs(placed, values))) == {"a"} and fragments.awaiting(placed) == ["b"]
    graph = _graph([("a", STEM), ("c", READ)], [("input.text", "a.text", "map"), ("input.both", "c.value", "plain")])
    graph = graph.model_copy(update={"inputs": {"text": "list[json]", "both": "json"}})
    records = [Record(id=f"r{i}", inputs={"text": ValueInput(value=t)}) for i, t in enumerate(("x~1", "y~1"))]
    broadcast = plan(graph, RecordSet(records), config=RunConfig(), execution=POOL_PROFILE, inputs={"both": "z"})
    rows = list(broadcast.manifest.rows)
    other = bind_input("x", "json", "other")[0]
    rows[1] = rows[1].model_copy(update={"inputs": {**rows[1].inputs, "both": other}})
    malformed = dataclasses.replace(broadcast, manifest=broadcast.manifest.model_copy(update={"rows": tuple(rows)}))
    with pytest.raises(ValueError, match="an unmapped node reads one value of each input"):
        plan_nodes(malformed, input_refs(malformed, {**bind_sources(broadcast), other: "other"}))


@pytest.mark.logic
def test_deferred_nodes_are_never_shown_as_zero_hits() -> None:
    """A class whose nodes are all deferred says so, with no servable or computed count."""
    [line] = store_lines({"cpu": StoreCounts(deferred=("b",))})
    assert "deferred" in line and "servable" not in line and "computed" not in line
    [counted] = store_lines({"cpu": StoreCounts(jobs=(("a", (0,), "servable"),), deferred=("b",))})
    assert "1 servable" in counted and "deferred" in counted


@pytest.mark.logic
def test_a_fragment_reads_each_element_from_its_own_entry() -> None:
    """Elements whose upstream outputs share one content identity each read, and use, their own entry."""
    edges = [("input.number", "e.number", "map"), ("e.vector", "g.vector", "plain"), ("input.tag", "g.tag", "map")]
    graph = _graph([("e", EMBED), ("g", TAGGED)], edges, number="list[json]", tag="list[json]")
    placed, values = _plan(graph, [{"number": "0.25", "tag": "a"}, {"number": "0.5", "tag": "b"}])
    same = content_identity(Embedding(vector=[0.25], space="fixture"), identity_policy("bytes"))
    refs = [
        ResultRef(
            job=JobRef(plan_hash=placed.hash, node="e", element=(i,)),
            key_digest=f"python-{str(i) * 64}",
            entry=EntryAddress(checksum=f"python-{str(i) * 64}", fingerprint=str(i) * 64),
            output_identity="output:" + str(i) * 64,
            lineage="9" * 64,
            port_identities={"vector": same.identity},
            port_hashers={"vector": same.hasher},
        )
        for i in (0, 1)
    ]
    reads = {r.job.element: {"vector": [upstream_ref(r, "vector", None)]} for r in refs}
    fragment = node_fragment(placed, "g", reads=reads)
    jobs, _ = fragment_jobs(fragment, placed, values)
    read = [[r.entry.checksum for r in j.upstream["vector"].refs if isinstance(r, UpstreamRef)] for j in jobs]
    assert read == [[r.key_digest] for r in refs]


class _Counted(IdentityPolicy):
    """A user policy that notes each hasher lookup by the thread that made it; the driver runs on the test's thread."""

    driver: ClassVar[int] = 0
    coordinator: ClassVar[list[str]] = []
    elsewhere: ClassVar[list[str]] = []

    def hasher(self, type_tag: str) -> TypeHasher:
        """Return the hasher of `type_tag`, noting which thread asked."""
        on_driver = threading.get_ident() == self.driver
        (self.coordinator if on_driver else self.elsewhere).append(type_tag)
        return super().hasher(type_tag)


def _counted(name: str, step: float) -> _Counted:
    grid = {"vector": Grid(step=step, relative=0.0)}
    return _Counted(name=name, types={"embedding@1": TypeHasher(canonical="quantised", precision=grid)})


@pytest.mark.contract
def test_the_coordinator_hashes_no_port(tmp_path: Path) -> None:
    """The coordinator hashes no port, whether a job executed, was served, or its entry was of other hashers.

    An executed job's identities come from its pool job, a served entry's from its record of the same hashers, and an
    entry recorded under other hashers is recomputed by its pool job.
    """
    one, other = _counted("counted-one", 1.0), _counted("counted-other", 2.0)
    for policy in (one, other):
        register_identity_policy(policy)
    try:
        graph = _graph(EMBEDDED, EMBEDDED_EDGES, number="list[json]")
        placed, values = _plan(graph, [{"number": "0.25"}, {"number": "3"}], _config(one.name))
        store = tmp_path / "first" / "pool" / "store"
        _Counted.driver = threading.get_ident()
        _Counted.coordinator.clear()
        _Counted.elsewhere.clear()
        executed, _, _ = _run(placed, values, tmp_path / "first")
        assert executed.done and _Counted.coordinator == [] and _Counted.elsewhere
        served, _, events = _run(placed, values, tmp_path / "again", results=store)
        assert _terminal(events, "e") == [("cache_hit", "exact")] * 2 and _Counted.coordinator == []
        assert served.results["e"][0].port_identities == executed.results["e"][0].port_identities
        moved = dataclasses.replace(placed, config=_config(other.name))
        _, _, events = _run(moved, values, tmp_path / "other", results=store)
        assert _terminal(events, "e") == [("finished", None)] * 2 and _Counted.coordinator == []
    finally:
        for policy in (one, other):
            unregister_identity_policy(policy.name)


@pytest.mark.contract
@pytest.mark.parametrize("reader", [EVERY, EVERY_ADMITTED], ids=["propagates", "accepts"])
@pytest.mark.parametrize(("policy", "served"), [(FAKE_CLOSE.name, True), ("bytes", False)])
def test_a_group_reads_its_members_under_the_identity_policy(
    tmp_path: Path, reader: TaskSpec, policy: str, served: bool
) -> None:
    """Two runs whose members differ by less than a step share the group's key under `policy`, and not when exact."""
    nodes = [("s", SPLIT, None), ("e", EMBED, None), ("j", reader, "site")]
    graph = Graph(
        inputs={"list": "list[json]"},
        nodes=tuple(TaskNode(id=n, task=t.name, task_version="1", over=over) for n, t, over in nodes),
        edges=(
            Edge(source="input.list", target="s.list", kind="map"),
            Edge(source="s.numbers", target="e.number", kind="map"),
            Edge(source="e.vector", target="j.vectors", kind="gather"),
        ),
    )
    keys, ended = [], []
    for name, lists in (("first", ["2.1,3.1", "4.1"]), ("second", ["2.2,3.2", "4.2"])):
        records = [
            Record(id=f"r{i}", inputs={"list": ValueInput(value=v)}, entities={"site": "p"})
            for i, v in enumerate(lists)
        ]
        placed = plan(graph, RecordSet(records), config=_config(policy), execution=POOL_PROFILE)
        outcome, _, events = _run(placed, bind_sources(placed), tmp_path / name, tmp_path / "store")
        keys += _keys(outcome, "j")
        ended += [kind for kind, _ in _terminal(events, "j")]
    assert (keys[0] == keys[1]) == served
    assert ended == ["finished", "cache_hit" if served else "finished"]
