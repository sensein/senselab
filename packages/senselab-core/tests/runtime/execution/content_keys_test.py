"""Content keys on every edge: a job reads each input by the content identity of its value under the identity policy."""

import dataclasses
import hashlib
import platform
import random
import threading
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy
import pytest
import soundfile
from senselab_core.kernel import prov
from senselab_core.kernel.content import content_identity
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.declare import BackendSpec, Env, Registry, TaskParams, TaskSpec
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.kernel.identity import EXACT, EXACT_SLICE, Grid, IdentityPolicy, LogicalKey, TypeHasher
from senselab_core.kernel.results import Embedding, Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime.audio_io import open_audio
from senselab_core.runtime.call import Packaged, RunConfig, bind_input, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.compare import RunConfigFile
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution import fragments, runner
from senselab_core.runtime.execution.events import TERMINAL, EventLog, read_events, run_dir_of
from senselab_core.runtime.execution.executor import Admission, JobRef, ResultRef
from senselab_core.runtime.execution.fragments import fragment_jobs, node_fragment, plan_keys, plan_nodes
from senselab_core.runtime.execution.outputs import anchors_of, as_stored, as_wire, decoded, port_identities
from senselab_core.runtime.execution.plan_reads import ItemCounts
from senselab_core.runtime.execution.portable import JOB, read_outputs
from senselab_core.runtime.execution.records import add_plan_entity, policy_record
from senselab_core.runtime.explain import item_lines
from senselab_core.runtime.identity_policies import (
    identity_policy,
    register_identity_policy,
    unregister_identity_policy,
)
from senselab_core.runtime.keys import identity_slice
from senselab_core.runtime.licenses import license_record
from senselab_core.runtime.planner import Plan, plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.provenance import ProvStore
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.pools import POOL_PROFILE, served


def _spec(name: str, inputs: Mapping[str, str], outputs: Mapping[str, str], **extra: Any) -> TaskSpec:  # noqa: ANN401
    return TaskSpec(
        name=f"content_keys_test.{name}",
        version="1",
        kind="transform",
        inputs=inputs,
        outputs=outputs,
        params=TaskParams,
        **extra,
    )


STEM = _spec("stem", {"text": "json"}, {"value": "json"})
READ = _spec("read", {"value": "json"}, {"value": "json"})
EMBED = _spec("embed", {"number": "json"}, {"vector": "Embedding"})
USE = _spec("use", {"vector": "Embedding"}, {"value": "json"})
HEAR = _spec("hear", {"audio": "Audio"}, {"value": "json"})
LIKE = _spec("like", {"audio": "Audio"}, {"audio": "Audio"}, like={"audio": "audio"})
SPAN = _spec("span", {"audio": "Audio"}, {"spans": "Intervals"})
TWIN = _spec("twin", {"both": "json"}, {"x": "json", "y": "json"})
JOIN = _spec("join", {"left": "json", "right": "json"}, {"value": "json"})
TAGGED = _spec("tagged", {"vector": "Embedding", "tag": "json"}, {"value": "json"})

REGISTRY = Registry()
for _task in (STEM, READ, EMBED, USE, HEAR, TWIN, JOIN, TAGGED):
    REGISTRY.add_task(_task)
    REGISTRY.add_backend(
        BackendSpec(
            task=_task.name,
            name=_task.name.split(".")[1],
            version="1",
            stack="dsp",
            env=Env.host(),
            devices=("cpu",),
            batch_invariant=True,
            worker="backends.content_keys_backend_fixture",
            load_stub={},
        )
    )
CATALOGUE = Catalogue.load("format: catalogue@2.0\nentries: []\n")
FAKE_CLOSE = IdentityPolicy(
    name="content-keys-close",
    types={"embedding@1": TypeHasher(canonical="quantised", precision={"vector": Grid(step=1.0, relative=0.0)})},
)
CHAIN = [("a", STEM), ("b", READ)]
CHAIN_EDGES = [("input.text", "a.text", "map"), ("a.value", "b.value", "plain")]
EMBEDDED = [("e", EMBED), ("u", USE)]
EMBEDDED_EDGES = [("input.number", "e.number", "map"), ("e.vector", "u.vector", "plain")]


def _this_interpreter(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
    return EnvHandle(
        python=source_tree_python(),
        python_version=platform.python_version(),
        lock_sha="1" * 64,
        wheel_set="2" * 64,
        torch_index=None,
    )


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The runner reads this module's registry and opens every env as this interpreter, MIT-locked; cache here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    verified = {"date": "2026-11-02", "how": "pep639"}
    records = {"pkg": license_record("MIT", source="lock", verified=verified, gated=False)}
    previous = use_packaged(Packaged(CATALOGUE, _this_interpreter, REGISTRY, lambda _: records))
    register_identity_policy(FAKE_CLOSE)
    yield
    unregister_identity_policy(FAKE_CLOSE.name)
    use_packaged(previous)


def _config(policy: str) -> RunConfig:
    return RunConfig(config=RunConfigFile.load({"identity": {"policy": policy}}))


def _graph(nodes: Sequence[tuple[str, TaskSpec]], edges: Sequence[tuple[str, str, str]], **inputs: str) -> Graph:
    return Graph(
        inputs=inputs,
        nodes=tuple(TaskNode(id=n, task=t.name, task_version="1") for n, t in nodes),
        edges=tuple(Edge(source=s, target=t, kind=k) for s, t, k in edges),
    )


def _plan(
    graph: Graph, rows: Sequence[Mapping[str, str]], config: RunConfig | None = None
) -> tuple[Plan, dict[str, object]]:
    """Return `graph` planned over records of `rows`, and the value of each input identity."""
    records = [Record(id=f"r{i}", inputs={k: ValueInput(value=v) for k, v in r.items()}) for i, r in enumerate(rows)]
    placed = plan(graph, RecordSet(records), config=config or RunConfig(), execution=POOL_PROFILE)
    return placed, {bind_input("x", "json", v)[0]: v for r in rows for v in r.values()}


def _run(
    placed: Plan,
    values: Mapping[str, object],
    root: Path,
    results: Path | None = None,
    **kw: Any,  # noqa: ANN401
) -> tuple[Any, Any, list[Any]]:
    """Run `placed` on a pool served here, results in the store at `results`; return its outcome, store and events."""
    with served(root / "pool", store=results) as (session, _):
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=root / "pydra").run_plan(
            placed, session, values=values, events=EventLog(root / "run", "a1", 1), **kw
        )
        held = session.store
    return outcome, held, read_events(root / "run")


def _terminal(events: Sequence[Any], node: str) -> list[tuple[str, str | None]]:
    """Return the kind and reuse of the terminal events of `node`'s jobs in element order."""
    ended = sorted((e for e in events if e.node == node and e.job and e.kind in TERMINAL), key=lambda e: e.job.element)
    return [(e.kind, e.reuse) for e in ended]


def _keys(outcome: Any, node: str) -> list[str]:  # noqa: ANN401 - a RunOutcome
    return [r.key_digest for r in outcome.results[node]]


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
            outputs = read_outputs(store, ref.key_digest, ref.output_identity)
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
def test_pydra_hash_change_does_not_rekey(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every job, and pydra's checksum of it, keys as before when pydra's own object hash changes."""
    pydra_hash = pytest.importorskip("senselab_core.vendor.pydra.utils.hash")
    placed, values = _plan(_graph(CHAIN, CHAIN_EDGES, text="list[json]"), [{"text": t} for t in ("x~1", "y~1")])
    records = [runner.SenselabStore(tmp_path / name) for name in ("before-records", "after-records")]
    before, _, _ = _run(placed, values, tmp_path / "before", store=records[0])
    original = pydra_hash.hash_object
    monkeypatch.setattr(
        pydra_hash, "hash_object", lambda obj, **kw: hashlib.sha256(b"changed" + original(obj, **kw)).digest()
    )
    after, _, _ = _run(placed, values, tmp_path / "after", store=records[1])
    keys = {k for n in ("a", "b") for k in _keys(before, n)}
    assert before.done and after.done and len(keys) == 4
    assert {n: _keys(before, n) for n in ("a", "b")} == {n: _keys(after, n) for n in ("a", "b")}
    assert keys <= set(records[0].checksums()) and records[0].checksums() == records[1].checksums()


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
    exact, _, events = _run(dataclasses.replace(placed, config=RunConfig()), values, tmp_path / "bytes", results=store)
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
    provenance.write(run_dir_of(placed.hash))
    activities = ProvStore.read(run_dir_of(placed.hash)).activities()
    recorded = [prov.literal_value(a.node()["senselab:identityPolicy"]) for a in activities]
    assert len(activities) == 4 and sum("senselab:Reuse" in a.types() for a in activities) == 1
    assert recorded == [policy_record(FAKE_CLOSE)] * 4
    assert policy_record(FAKE_CLOSE)["name"] == FAKE_CLOSE.name


def _wav(path: Path, frequency: float) -> str:
    soundfile.write(path, numpy.sin(numpy.arange(800) * frequency).astype(numpy.float32), 8000, subtype="FLOAT")
    return str(path)


@pytest.mark.logic
def test_source_only_job_has_one_key_under_every_policy(tmp_path: Path) -> None:
    """A job fed by files alone has one key under `bytes` and `close`; a job reading a quantised type does not."""
    close = identity_policy("close")
    assert close.hasher("audio@3") != EXACT and close.hasher("embedding@1") != EXACT
    rows = [{"audio": _wav(tmp_path / f"r{i}.wav", f), "number": "1"} for i, f in enumerate((0.1, 0.2))]
    graph = _graph(
        [("h", HEAR), *EMBEDDED],
        [("input.audio", "h.audio", "map"), *EMBEDDED_EDGES],
        audio="list[Audio]",
        number="list[json]",
    )
    exact, _ = _plan(graph, rows)
    bound = [bind_input("audio", "Audio", r["audio"]) for r in rows]
    values = {identity: value for identity, value, _ in bound} | {bind_input("x", "json", "1")[0]: "1"}
    quantised = dataclasses.replace(exact, config=_config("close"))
    keys = plan_keys(exact, values)
    assert {n for n, _ in keys} == {"h", "e"} and keys == plan_keys(quantised, values)


ANCHOR_SEED = 4  # invariant: any seed; the anchors only have to differ from each other and the identity clock


def _anchors(count: int) -> list[TimeAnchor | None]:
    rng = random.Random(ANCHOR_SEED)
    return [None, *(TimeAnchor(clock_id=f"reader-{i}", absolute_start_ns=rng.randrange(10**15)) for i in range(count))]


def _passed(audio: Audio) -> dict[str, object]:
    return {"audio": audio}


def _spanned(audio: Audio) -> dict[str, object]:
    end = audio.frames * 10**9 // int(audio.sampling_rate)
    return {"spans": Intervals(start_ns=[0], end_ns=[end], label=["speech"], clock_id=audio.anchor.clock_id)}


@pytest.mark.contract
@pytest.mark.parametrize(("spec", "task"), [(LIKE, _passed), (SPAN, _spanned)], ids=["like", "span"])
@pytest.mark.parametrize("policy", ["bytes", "close"])
def test_outputs_independent_of_input_anchor(spec: TaskSpec, task: Any, policy: str) -> None:  # noqa: ANN401
    """A task's port identities are one set whatever anchor its recording input carries, under every policy."""
    held = Audio.from_array(numpy.sin(numpy.arange(400) / 7).astype(numpy.float32), 8000)
    found = set()
    for anchor in _anchors(5):
        audio = held if anchor is None else Audio(groups=held.groups, anchor=anchor)
        _, stored = as_stored(spec, as_wire(task(audio)), anchors_of([audio]))
        found.add(tuple(sorted(port_identities(decoded(spec, stored), identity_policy(policy)).items())))
    assert len(found) == 1


def _used(placed: Plan, ref: Any) -> set[str]:  # noqa: ANN401 - a ResultRef
    """Return the entities the execution of `ref`'s job used, from its run's provenance."""
    provenance = ProvStore()
    add_plan_entity(provenance, placed.hash)
    provenance.write(run_dir_of(placed.hash))
    for activity in ProvStore.read(run_dir_of(placed.hash)).activities():
        node = activity.node()
        key = LogicalKey.model_validate(prov.literal_value(node["senselab:logicalKey"]))
        if "senselab:Reuse" not in activity.types() and key.digest() == ref.key_digest:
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
    assert read_outputs(store, p.key_digest, p.output_identity) == {"value": "v|v"}
    assert _used(placed, p) == {t.output_identity}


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
    assert [read_outputs(store, r.key_digest, r.output_identity) for r in g] == [
        {"value": "0.25:a"},
        {"value": "0.5:b"},
    ]
    assert [_used(placed, r) & {x.output_identity for x in e} for r in g] == [
        {e[0].output_identity},
        {e[1].output_identity},
    ]


@pytest.mark.contract
@pytest.mark.parametrize(
    "order", [("bytes", FAKE_CLOSE.name), (FAKE_CLOSE.name, "bytes")], ids=["bytes-first", "close-first"]
)
def test_an_exact_input_entry_is_shared_across_policies(order: tuple[str, str], tmp_path: Path) -> None:
    """An exact-input job's entry serves the other policy, with port identities and a downstream key of that policy."""
    first, second = order
    placed, values = _plan(_graph(EMBEDDED, EMBEDDED_EDGES, number="list[json]"), [{"number": "0.25"}], _config(first))
    _run(placed, values, tmp_path / "first")
    again = dataclasses.replace(placed, config=_config(second))
    shared, _, events = _run(again, values, tmp_path / "second", results=tmp_path / "first" / "pool" / "store")
    fresh, _, _ = _run(again, values, tmp_path / "fresh")
    expected = content_identity(Embedding(vector=[0.25], space="fixture"), identity_policy(second)).identity
    assert _terminal(events, "e") == [("cache_hit", "exact")]
    assert dict(shared.results["e"][0].port_identities) == {"vector": expected}
    assert _keys(shared, "u") == _keys(fresh, "u")


@pytest.mark.logic
def test_source_through_upstream_port_has_exact_slice(tmp_path: Path) -> None:
    """A file-backed value passed through a port is hashed exact under `close`, so it adds nothing to the slice."""
    close = identity_policy("close")
    source = open_audio(_wav(tmp_path / "s.wav", 0.1))
    held = Audio.from_array(numpy.sin(numpy.arange(400) / 7).astype(numpy.float32), 8000)
    hashers = {}
    for name, value in (("source", source), ("held", held)):
        _, stored = as_stored(LIKE, as_wire({"audio": value}), anchors_of([value]))
        hashers[name] = port_identities(decoded(LIKE, stored), close)["audio"].hasher
    assert hashers["source"] == EXACT_SLICE != hashers["held"]
    assert (
        identity_slice({"audio": (hashers["source"],)}) == EXACT_SLICE != identity_slice({"audio": (hashers["held"],)})
    )


@pytest.mark.logic
def test_keyless_nodes_are_found_by_structure_and_a_malformed_node_is_raised() -> None:
    """A node reading an upstream node awaits its results; an error forming a graph-input node is not swallowed."""
    placed, values = _plan(_graph(CHAIN, CHAIN_EDGES, text="list[json]"), [{"text": "x~1"}])
    assert set(plan_nodes(placed, values)) == {"a"} and fragments.awaiting(placed) == ["b"]
    graph = _graph([("a", STEM), ("c", READ)], [("input.text", "a.text", "map"), ("input.both", "c.value", "plain")])
    graph = graph.model_copy(update={"inputs": {"text": "list[json]", "both": "json"}})
    records = [Record(id=f"r{i}", inputs={"text": ValueInput(value=t)}) for i, t in enumerate(("x~1", "y~1"))]
    broadcast = plan(graph, RecordSet(records), config=RunConfig(), execution=POOL_PROFILE, inputs={"both": "z"})
    rows = list(broadcast.manifest.rows)
    other = bind_input("x", "json", "other")[0]
    rows[1] = rows[1].model_copy(update={"inputs": {**rows[1].inputs, "both": other}})
    malformed = dataclasses.replace(broadcast, manifest=broadcast.manifest.model_copy(update={"rows": tuple(rows)}))
    with pytest.raises(ValueError, match="an unmapped node reads one value of each input"):
        plan_nodes(malformed, {})


@pytest.mark.logic
def test_awaiting_nodes_are_never_shown_as_zero_hits() -> None:
    """A class whose nodes all await upstream results says so, with no servable or computed count."""
    [line] = item_lines({"cpu": ItemCounts(awaiting=("b",))})
    assert "awaiting" in line and "servable" not in line and "computed" not in line
    [counted] = item_lines({"cpu": ItemCounts(servable=1, awaiting=("b",))})
    assert "1 servable" in counted and "awaiting" in counted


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
            key_digest=str(i) * 64,
            output_identity="output:" + str(i) * 64,
            port_identities={"vector": same.identity},
            port_hashers={"vector": same.hasher},
        )
        for i in (0, 1)
    ]
    fragment = node_fragment(placed, Admission(id="x", plan_hash=placed.hash), "g", upstream={"e": refs})
    jobs, _ = fragment_jobs(fragment, placed, values)
    assert [[r.key_digest for r in j.upstream["vector"].refs] for j in jobs] == [["0" * 64], ["1" * 64]]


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
def test_the_coordinator_hashes_ports_only_for_a_record_of_other_hashers(tmp_path: Path) -> None:
    """The coordinator hashes ports only for a served entry recorded under other hashers.

    An executed job's identities come from its pool job, and a served entry's from its record of the same hashers.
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
        assert _terminal(events, "e") == [("cache_hit", "exact")] * 2 and _Counted.coordinator
    finally:
        for policy in (one, other):
            unregister_identity_policy(policy.name)
