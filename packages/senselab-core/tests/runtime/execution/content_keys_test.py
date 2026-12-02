"""Content keys on every edge: a job reads each input by the content identity of its value under the identity policy."""

import dataclasses
import hashlib
import platform
import random
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
from senselab_core.kernel import prov
from senselab_core.kernel.content import content_identity
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.declare import BackendSpec, Env, Registry, TaskParams, TaskSpec
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.kernel.identity import EXACT, Grid, IdentityPolicy, TypeHasher
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime.call import Packaged, RunConfig, bind_input, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.compare import RunConfigFile
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution import runner
from senselab_core.runtime.execution.events import TERMINAL, EventLog, read_events, run_dir_of
from senselab_core.runtime.execution.fragments import node_call, plan_keys
from senselab_core.runtime.execution.outputs import anchors_of, as_stored, as_wire, decoded, port_identities
from senselab_core.runtime.execution.portable import JOB, read_outputs
from senselab_core.runtime.execution.records import add_plan_entity
from senselab_core.runtime.identity_policies import (
    identity_policy,
    register_identity_policy,
    unregister_identity_policy,
)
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

REGISTRY = Registry()
for _task in (STEM, READ, EMBED, USE, HEAR):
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
            expected = {p: content_identity(v, policy) for p, v in decoded(spec, outputs).items()}
            assert dict(ref.port_identities) == expected and set(expected) == set(spec.outputs)
            [(_, context, _)] = store.stored(ref.key_digest)
            assert context[JOB]["ports"] == expected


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
    pydra_hash = pytest.importorskip("pydra.utils.hash")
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
    assert recorded == [{"name": FAKE_CLOSE.name, "digest": FAKE_CLOSE.digest()}] * 4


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
    assert node_call(exact, "h", REGISTRY).identity_slice == node_call(quantised, "h", REGISTRY).identity_slice
    assert node_call(exact, "u", REGISTRY).identity_slice != node_call(quantised, "u", REGISTRY).identity_slice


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
