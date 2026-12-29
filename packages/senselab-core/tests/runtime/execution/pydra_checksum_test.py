"""pydra computes every job's checksum from its compiled node's record; senselab registers the digests it holds."""

import ast
import dataclasses
import json
import os
import subprocess
import sys
import typing
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import attrs
import numpy
import pytest
from content_keys_fixture import (
    CHAIN,
    CHAIN_EDGES,
    EMBEDDED,
    EMBEDDED_EDGES,
    FAKE_CLOSE,
    NAMED,
    OPENED,
    OPENED_LOCK,
    REGISTRY,
    STEM,
    UNLOCKED,
    config_of,
    graph_of,
    keys_of,
    packaged,  # noqa: F401 - the autouse fixture of every test here
    planned,
    ran,
    run_dir,
    terminal,
    use_lock,
)
from pool_stack_fixture import relabel_store
from senselab_core.kernel import prov
from senselab_core.kernel.content import content_identity
from senselab_core.kernel.formats import FormatRetired
from senselab_core.kernel.identity import (
    EXACT_SLICE,
    CallIdentity,
    EnvLock,
    ExecutionContext,
    IdentityPolicy,
    ModelIdentity,
    ReusePolicy,
    content_digest,
)
from senselab_core.kernel.placement import NodePlacement
from senselab_core.kernel.plan import LogicalPlan
from senselab_core.kernel.prov import CONTEXT_URL, Vocabulary, VocabularyError
from senselab_core.kernel.results import Embedding
from senselab_core.runtime.compare import RunConfigFile
from senselab_core.runtime.execution import portable
from senselab_core.runtime.execution.compiler import compile_plan
from senselab_core.runtime.execution.events import Event, read_events
from senselab_core.runtime.execution.executor import (
    Carried,
    ElementRef,
    EntryAddress,
    GraphScope,
    InputRef,
    PlanFragment,
    PortRef,
    WorkerSpec,
)
from senselab_core.runtime.execution.hashing import register_identity_digests
from senselab_core.runtime.execution.nodes import (
    NodeInputs,
    checksum_of,
    input_refs,
    node_class,
    node_inputs,
    plan_config,
    plan_keys,
    records_class,
)
from senselab_core.runtime.execution.portable import KeyedLockMismatch
from senselab_core.runtime.execution.providers import HOST
from senselab_core.runtime.execution.records import (
    CALL_ATTRIBUTE,
    INPUTS_ATTRIBUTE,
    POLICY_ATTRIBUTE,
    add_plan_entity,
    policy_record,
)
from senselab_core.runtime.execution.run import bind_sources
from senselab_core.runtime.identity_policies import (
    config_policy,
    identity_policy,
    register_identity_policy,
    unregister_identity_policy,
)
from senselab_core.runtime.keys import call_identity_of
from senselab_core.runtime.planner import Plan
from senselab_core.runtime.provenance import ProvStore
from senselab_core.testing.contracts import BASE_CONTEXT, BASE_MODEL, base_call
from senselab_core.vendor.pydra.engine.absent import absence_suffix
from senselab_core.vendor.pydra.utils.digest import digest
from senselab_core.vendor.pydra.utils.hash import CODE_HASH_TIERS
from senselab_core.vendor.pydra.utils.identity import record_checksum, task_record
from senselab_core.vendor.pydra.workers.pool.pool import WarmPool

SRC = Path(__file__).parents[3] / "src" / "senselab_core"
GOLDEN = Path(__file__).parents[2] / "data" / "golden_records.json"
LOCKS = ("lock one\n", "lock two\n")
"""Two env lock files' text."""
KEYED = IdentityPolicy(name="checksum-keyed", environment={"*": "keyed"})
STEM_KEYED = IdentityPolicy(name="checksum-stem-keyed", environment={"stem": "keyed"})
RENAMED = IdentityPolicy(name="checksum-renamed")
COMMIT = "c" * 40


@pytest.fixture(autouse=True)
def policies() -> Iterator[None]:
    """The keyed and renamed policies registered for the test."""
    for policy in (KEYED, STEM_KEYED, RENAMED):
        register_identity_policy(policy)
    yield
    for policy in (KEYED, STEM_KEYED, RENAMED):
        unregister_identity_policy(policy.name)


def _chain(text: str = "x~1", policy: str | None = None) -> Plan:
    placed, _ = planned(graph_of(CHAIN, CHAIN_EDGES, text="list[json]"), [{"text": text}], config_of(policy or "bytes"))
    return placed


def _keys(placed: Plan) -> dict[tuple[str, tuple[int, ...]], str]:
    """Return the plan-time checksums of `placed`, its graph inputs bound from their sources."""
    return plan_keys(placed, input_refs(placed, bind_sources(placed)))


def _given(placed: Plan, node: str, lock: str = LOCKS[0]) -> NodeInputs:
    use_lock(lock)
    return node_inputs(placed, node, plan_config(placed).identity_policy)


def _stem(placed: Plan, given: NodeInputs | None = None) -> Any:  # noqa: ANN401 - a pydra task
    """Return the task of node `a` of a chain plan, reading its one record's text."""
    given = given if given is not None else _given(placed, "a")
    text = input_refs(placed, bind_sources(placed))[placed.manifest.rows[0].inputs["text"]]
    return node_class(placed, "a", given)(**given.given(), in_text=text)


def _strings(value: object) -> Iterator[tuple[tuple[str, ...], str]]:
    if isinstance(value, Mapping):
        for k, v in value.items():
            yield from (((str(k), *p), s) for p, s in _strings(v))
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)
    elif isinstance(value, str):
        yield (), value


@pytest.mark.contract
def test_node_checksum_is_pydra_record_checksum(tmp_path: Path) -> None:
    """A job's checksum, in its result, events and store, is pydra's `record_checksum` of its node's record."""
    placed = _chain()
    values = {placed.manifest.rows[0].inputs["text"]: "x~1"}
    outcome, store, events = ran(placed, values, tmp_path)
    expected = record_checksum(task_record(_stem(placed)))
    assert outcome.done and keys_of(outcome, "a") == [expected] and store.stored(expected)
    assert {e.key for e in events if e.node == "a" and e.key is not None} == {expected}


@pytest.mark.logic
def test_no_checksum_is_supplied_anywhere() -> None:
    """No call under `senselab_core` passes `checksum=`: every job's checksum is pydra's of its record.

    An entry's address (`EntryAddress`, `StoredInput`) names its checksum and supplies none.
    """
    found = []
    for path in sorted(SRC.rglob("*.py")):
        if "vendor" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and any(k.arg == "checksum" for k in node.keywords):
                name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
                if name not in ("EntryAddress", "StoredInput"):
                    found.append((path.relative_to(SRC).as_posix(), name, node.lineno))
    assert found == []


@pytest.mark.logic
def test_record_holds_no_py_digest_no_provider_and_no_dist_value() -> None:
    """A node's record holds no `py@1:` digest; its provided-field marker is in the clear and names no provider."""
    record = task_record(_stem(_chain()))
    assert [s for _, s in _strings(record) if s.startswith("py@1:")] == [] and record["task"]["values"] == []
    assert record["task"]["provided"] == {"worker": ""}
    assert not any(s.startswith("dist:") for _, s in _strings(record))
    assert set(record["inputs"]) == {"worker", "call", "in_text"}


@pytest.mark.logic
def test_call_holds_the_model_commit() -> None:
    """The call identity of a call with a hub model holds the model's repo and resolved 40-hex commit."""
    [backend] = REGISTRY.backends(STEM.name)
    call, placement = base_call(STEM, backend)
    held = call_identity_of(call, placement).model
    assert held is not None and (held.id, held.identity) == (BASE_MODEL.ref.id, BASE_MODEL.identity)


@pytest.mark.logic
def test_model_commit_change_rekeys() -> None:
    """Another model commit, in the call and in the worker spec, gives another checksum."""
    placed = _chain()
    given = _given(placed, "a")

    def held(commit: str) -> NodeInputs:
        model = ModelIdentity(id="org/m", identity=commit)
        return dataclasses.replace(
            given,
            call=given.call.model_copy(update={"model": model}),
            worker=given.worker.model_copy(update={"model": model}),
        )

    assert len({checksum_of(_stem(placed, g)) for g in (given, held(COMMIT), held("d" * 40))}) == 3


@pytest.mark.logic
def test_carried_is_not_in_the_record() -> None:
    """The carried placement fields are not in the record: another device or resource class keeps the checksum."""
    placed = _chain()
    given = _given(placed, "a")
    moved = dataclasses.replace(
        given, carried=given.carried.model_copy(update={"device": "cuda:1", "resource_class": "gpu", "batch_size": 9})
    )
    assert "carried" not in task_record(_stem(placed))["inputs"]
    assert checksum_of(_stem(placed, moved)) == checksum_of(_stem(placed, given))


@pytest.mark.logic
def test_carried_fields_are_the_never_keyed_set() -> None:
    """`Carried` holds exactly the placement fields ADR-002 never keys, and none of them is a call identity field."""
    never = {"device", "env", "why", "resource_class", "batch_size", "partition"}
    assert set(Carried.model_fields) == never and not never & set(CallIdentity.model_fields)
    assert set(Carried.model_fields) <= set(NodePlacement.model_fields)


@pytest.mark.logic
def test_worker_spec_digest_ignores_env_root_and_device() -> None:
    """A worker spec's digest is its backend, version and model: another env or device keeps it, a model changes it."""
    register_identity_digests()
    spec = WorkerSpec(backend="b", backend_version="1", model=None, env="isolated:x", device="cpu")
    assert digest(spec.model_copy(update={"env": "isolated:y", "device": "cuda:0"})) == digest(spec)
    model = ModelIdentity(id="org/m", identity=COMMIT)
    assert digest(spec.model_copy(update={"model": model})) != digest(spec)


@pytest.mark.logic
def test_provider_protocol_bump_does_not_rekey() -> None:
    """A provider renamed for a new protocol (`@3` to `@4`) keeps every checksum: its name is not keyed."""
    placed = _chain()
    given = _given(placed, "a")
    bumped = dataclasses.replace(given, provider=given.provider.replace("@3", "@4"))
    assert bumped.provider != given.provider
    assert checksum_of(_stem(placed, bumped)) == checksum_of(_stem(placed, given))


@pytest.mark.logic
def test_env_lock_change_keeps_the_checksum_and_changes_the_slot() -> None:
    """Under `context`, another env lock keeps the checksum and changes the context's fingerprint, the entry's slot."""
    placed = _chain()
    one, two = (checksum_of(_stem(placed, _given(placed, "a", lock))) for lock in LOCKS)
    shas = [use_lock(lock) for lock in LOCKS]
    slots = {ExecutionContext.model_validate({**BASE_CONTEXT, "env_lock": sha}).fingerprint() for sha in shas}
    assert one == two and len(slots) == len(LOCKS)


@pytest.mark.logic
def test_keyed_environment_policy_gives_each_lock_its_own_checksum() -> None:
    """Under `keyed`, the env lock is an input of the record: each lock has its own checksum."""
    placed = _chain(policy=KEYED.name)
    records = [task_record(_stem(placed, _given(placed, "a", lock))) for lock in LOCKS]
    shas = [use_lock(lock) for lock in LOCKS]
    assert [r["inputs"]["environment"] for r in records] == [f"senselab_env@1:{sha}" for sha in shas]
    assert record_checksum(records[0]) != record_checksum(records[1])


@pytest.mark.contract
def test_context_and_keyed_policies_never_serve_each_other(tmp_path: Path) -> None:
    """An all-exact job's entry under `context` is not served under `keyed`, nor the other way round."""
    store, seen = tmp_path / "store", []
    for name, policy in (("context", "bytes"), ("keyed", KEYED.name), ("keyed-again", KEYED.name)):
        placed = _chain(policy=policy)
        outcome, _, events = ran(placed, {placed.manifest.rows[0].inputs["text"]: "x~1"}, tmp_path / name, store)
        assert outcome.done
        seen.append(terminal(events, "a"))
    assert seen == [[("finished", None)], [("finished", None)], [("cache_hit", "exact")]]


@pytest.mark.logic
def test_policies_of_one_environment_mode_share_all_exact_entries() -> None:
    """Two policies of one environment mode give an all-exact job one checksum; `close` quantises no `json`."""
    assert _keys(_chain(policy="bytes")) == _keys(_chain(policy=RENAMED.name))
    assert _keys(_chain(policy="bytes")) == _keys(_chain(policy="close"))


@pytest.mark.logic
def test_policy_name_is_not_in_the_record() -> None:
    """No string of a node's record names the identity policy in force."""
    record = task_record(_stem(_chain(policy=RENAMED.name)))
    assert not any(RENAMED.name in text for _, text in _strings(record))


@pytest.mark.logic
def test_environment_mode_is_per_backend() -> None:
    """A policy keying one backend's env adds the lock to that backend's nodes only."""
    placed = _chain(policy=STEM_KEYED.name)
    stem = task_record(_stem(placed))
    given = _given(placed, "b")
    upstream = PortRef(entry=_entry("0"), port="value", port_identity="content:" + "0" * 64, port_hasher=EXACT_SLICE)
    read = task_record(node_class(placed, "b", given)(**given.given(), in_value=upstream))
    assert "environment" in stem["inputs"] and "environment" not in read["inputs"]


@pytest.mark.logic
def test_library_registered_policy_keys_its_backend() -> None:
    """A policy a library registers with `register_identity_policy` keys the env of the backends it names."""
    assert identity_policy(STEM_KEYED.name).environment_mode("stem") == "keyed"
    assert "environment" in task_record(_stem(_chain(policy=STEM_KEYED.name)))["inputs"]


@pytest.mark.logic
def test_config_environment_mapping_overrides_the_policy_and_is_in_config_hash() -> None:
    """The config's `identity.environment` is merged over the policy's and changes the config hash."""
    plain = RunConfigFile.load({"identity": {"policy": STEM_KEYED.name}})
    merged = RunConfigFile.load({"identity": {"policy": STEM_KEYED.name, "environment": {"stem": "context"}}})
    assert config_policy(plain).environment_mode("stem") == "keyed"
    assert config_policy(merged).environment_mode("stem") == "context" and plain.config_hash != merged.config_hash
    with pytest.raises(ValueError, match="context"):
        config_policy(RunConfigFile.load({"identity": {"policy": "bytes", "environment": {"*": "sometimes"}}}))


@pytest.mark.contract
def test_tolerant_reuse_finds_no_other_lock_under_keyed(tmp_path: Path) -> None:
    """Under `keyed`, a tolerant run in another env lock finds no entry of the first lock and computes."""
    store = tmp_path / "store"
    placed = _chain(policy=KEYED.name)
    values = {placed.manifest.rows[0].inputs["text"]: "x~1"}
    first, _, _ = ran(placed, values, tmp_path / "first", store)
    use_lock(LOCKS[1])
    config = dataclasses.replace(config_of(KEYED.name), reuse=ReusePolicy.TOLERANT)
    second, _, events = ran(dataclasses.replace(placed, config=config), values, tmp_path / "second", store)
    assert first.done and second.done and keys_of(first, "a") != keys_of(second, "a")
    assert terminal(events, "a") == [("finished", None)]


@pytest.mark.contract
def test_environment_mode_recorded_in_provenance(tmp_path: Path) -> None:
    """Every execution records the policy's environment mode for its backend."""
    placed = _chain(policy=STEM_KEYED.name)
    outcome, _, _ = ran(placed, {placed.manifest.rows[0].inputs["text"]: "x~1"}, tmp_path)
    provenance = ProvStore()
    add_plan_entity(provenance, placed.hash)
    provenance.write(run_dir(placed, tmp_path))
    activities = ProvStore.read(run_dir(placed, tmp_path)).activities()
    modes = sorted(
        typing.cast(dict[str, str], prov.literal_value(a.node()[POLICY_ATTRIBUTE]))["environment"] for a in activities
    )
    assert outcome.done and modes == ["context", "keyed"]
    assert policy_record(STEM_KEYED, "stem", [])["environment"] == "keyed"


@pytest.mark.logic
def test_exact_input_digest_equal_under_every_policy() -> None:
    """A value hashed exact has one digest under every policy, whatever reference holds it."""
    register_identity_digests()
    value = Embedding(vector=numpy.array([0.37]), space="s")
    found = {content_identity(value, identity_policy(name)) for name in ("bytes", RENAMED.name)}
    [keyed] = found
    ref = PortRef(entry=_entry("0"), port="p", port_identity=keyed.identity, port_hasher=keyed.hasher)
    element = ElementRef(
        entry=_entry("1"), port="q", index=3, element_identity=keyed.identity, element_hasher=keyed.hasher
    )
    assert keyed.hasher == EXACT_SLICE
    assert digest(ref) == digest(element) == digest(InputRef(input_identity=keyed.identity, input_hasher=EXACT_SLICE))


@pytest.mark.logic
def test_quantised_input_digest_embeds_its_hasher() -> None:
    """A quantised value's digest is not its identity's alone: the hasher it was taken under is in it."""
    keyed = content_identity(Embedding(vector=numpy.array([0.37]), space="s"), FAKE_CLOSE)
    assert keyed.hasher != EXACT_SLICE
    assert content_digest(keyed.identity, keyed.hasher) != content_digest(keyed.identity, EXACT_SLICE)
    assert content_digest(keyed.identity, keyed.hasher) != content_digest(keyed.identity, "f" * 64)


@pytest.mark.logic
def test_policy_change_for_unread_type_does_not_rekey() -> None:
    """A policy quantising a type no job reads gives the plan's jobs their checksums under `bytes`."""
    audio = IdentityPolicy(name="checksum-audio", types={"audio@5": FAKE_CLOSE.types["embedding@1"]})
    register_identity_policy(audio)
    try:
        assert _keys(_chain(policy=audio.name)) == _keys(_chain())
    finally:
        unregister_identity_policy(audio.name)


def _entry(c: str) -> EntryAddress:
    """Return the entry of checksum `python-<c x 64>` in the context of fingerprint `<c x 64>`."""
    return EntryAddress(checksum=f"python-{c * 64}", fingerprint=c * 64)


@pytest.mark.logic
def test_gather_digest_follows_position_order() -> None:
    """A gathered input digests its references in position order, by content alone."""
    register_identity_digests()
    a, b = (
        PortRef(entry=_entry(c), port="p", port_identity=f"content:{c * 64}", port_hasher=EXACT_SLICE) for c in "ab"
    )
    relabelled = a.model_copy(update={"entry": _entry("f").model_dump(), "port": "other"})
    assert digest([a, b]) == digest([relabelled, b]) and digest([a, b]) != digest([b, a])


ABSENT_DIGESTS = """
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.identity import EXACT_SLICE
from senselab_core.runtime.execution.absence import to_pydra
from senselab_core.runtime.execution.executor import InputRef
from senselab_core.runtime.execution.hashing import register_identity_digests
from senselab_core.vendor.pydra.utils.digest import digest
register_identity_digests()
ref = InputRef(input_identity="content:" + "a" * 64, input_hasher=EXACT_SLICE, span_recorded=True)
def absent(cause, source=None):
    return to_pydra(Absent(cause_class="content", cause=cause, source=source))
speech, long = absent("no-speech"), absent("too-long")
print(*map(digest, ([ref, speech], [ref, absent("no-speech", "n(0)")], [speech, ref], [ref, long], speech, [ref])))
"""


@pytest.mark.logic
def test_an_absent_member_digests_by_its_cause_alone_in_every_process() -> None:
    """The cause and the position of an `Absent` in a list are keyed, its source is not, whatever the hash seed."""
    printed = [
        subprocess.run(  # noqa: S603 - this interpreter on the text above
            [sys.executable, "-c", ABSENT_DIGESTS],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        ).stdout.split()
        for seed in ("1", "2")
    ]
    assert printed[0] == printed[1]
    same, sourced, *others = printed[0]
    assert same == sourced and len({same, *others}) == 1 + len(others)


@pytest.fixture
def submitted(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Every pydra job submitted to a pool, in order."""
    found: list[Any] = []
    original = WarmPool.submit

    def recorded(pool: object, jobs: Sequence[Any]) -> object:  # noqa: ANN401 - pydra jobs
        found.extend(jobs)
        return original(pool, jobs)

    monkeypatch.setattr(WarmPool, "submit", recorded)
    return found


@pytest.mark.contract
def test_pool_job_is_the_node_task_with_equal_checksum(tmp_path: Path, submitted: list[Any]) -> None:
    """Each pool job is its compiled node's job: its record, and the checksum of its result; its worker a loader."""
    placed = _chain()
    outcome, _, _ = ran(placed, {placed.manifest.rows[0].inputs["text"]: "x~1"}, tmp_path)
    assert outcome.done and [j.checksum for j in submitted] == [r.key_digest for n in "ab" for r in outcome.results[n]]
    assert all(record_checksum(j.record) == j.checksum and isinstance(j.task.worker, dict) for j in submitted)
    assert submitted[0].record == task_record(_stem(placed))
    assert {type(j.task).__name__ for j in submitted} == {"node"}
    assert all(isinstance(j.task.carried, portable.JobCarry) for j in submitted)


@pytest.mark.contract
def test_store_key_record_digests_to_the_checksum(tmp_path: Path, submitted: list[Any]) -> None:
    """The store key of a pool job is its node job's record; it checks against the checksum, and nothing else."""
    placed = _chain()
    ran(placed, {placed.manifest.rows[0].inputs["text"]: "x~1"}, tmp_path)
    identity = portable.SenselabIdentity()
    for job in submitted:
        key = identity.key(job)
        assert identity.check_key(job.checksum, key)
        assert not identity.check_key(job.checksum, {**key, "inputs": {}})
        assert not identity.check_key(job.checksum, {"scheme": "pydra-identity@2", "supplied": job.checksum})


@pytest.mark.logic
def test_absence_suffix_is_pydras() -> None:
    """A record with absence triples checks against its checksum plus pydra's own suffix of them."""
    record = task_record(_stem(_chain()))
    triples = [("text", 0, "silent")]
    key = portable.SenselabIdentity().key(SimpleNamespace(record=record, absent=tuple(triples)))
    assert portable.SenselabIdentity().check_key(record_checksum(record) + absence_suffix(triples), key)
    assert not portable.SenselabIdentity().check_key(record_checksum(record), key)


@pytest.mark.logic
def test_store_of_identity_9_is_refused(tmp_path: Path) -> None:
    """A results root written as `senselab-identity@9` is refused, naming both identities."""
    portable.open_store(tmp_path / "store", tmp_path / "work")
    relabel_store(tmp_path / "store", "senselab-identity@9")
    with pytest.raises(portable.StoreIdentityMismatch, match="senselab-identity@9.*senselab-identity@10"):
        portable.open_store(tmp_path / "store", tmp_path / "work")


def _ref(identity: str, hasher: str = EXACT_SLICE, port: str = "value") -> PortRef:
    return PortRef(entry=_entry("0"), port=port, port_identity=identity, port_hasher=hasher)


def _golden_jobs() -> dict[str, Any]:
    """Return the fixture jobs of the golden records, by name."""
    placed = _chain()
    keyed = _chain(policy=KEYED.name)
    embedded, _ = planned(graph_of(EMBEDDED, EMBEDDED_EDGES, number="list[json]"), [{"number": "0.37"}])
    quantised = content_identity(Embedding(vector=numpy.array([0.37]), space="fixture"), FAKE_CLOSE)
    use = _given(embedded, "u")
    read = _given(placed, "b")
    stem = _given(placed, "a")
    model = ModelIdentity(id="org/m", identity=COMMIT)
    modelled = dataclasses.replace(
        stem, call=stem.call.model_copy(update={"model": model}), worker=stem.worker.model_copy(update={"model": model})
    )
    element = ElementRef(
        entry=_entry("1"),
        port="segments",
        index=2,
        element_identity="content:" + "2" * 64,
        element_hasher=EXACT_SLICE,
    )
    records = records_class(placed)
    return {
        "graph-input": _stem(placed),
        "keyed-environment": _stem(keyed, _given(keyed, "a")),
        "model-call": _stem(placed, modelled),
        "host-provided": _stem(placed, dataclasses.replace(stem, provider=HOST)),
        "quantised-port": node_class(embedded, "u", use)(
            **use.given(), in_vector=_ref(quantised.identity, quantised.hasher, "vector")
        ),
        "exact-port": node_class(placed, "b", read)(**read.given(), in_value=_ref("content:" + "3" * 64)),
        "element": node_class(placed, "b", read)(**read.given(), in_value=element),
        "gather": node_class(placed, "b", read)(
            **read.given(), in_value=[_ref("content:" + "4" * 64), _ref(quantised.identity, quantised.hasher)]
        ),
        "records-row": records(scope=GraphScope(plan_hash="0" * 64), row=0),
        "records-branch": records(scope=GraphScope(plan_hash="0" * 64, path="loop/0"), row=1),
    }


def _golden_digests() -> dict[str, str]:
    """Return the registered digests of fixed values, so a golden failure names the hasher that moved."""
    register_identity_digests()
    call = CallIdentity(
        task="t",
        task_version="1",
        backend="b",
        backend_version="1",
        model=ModelIdentity(id="org/m", identity=COMMIT),
        params={"x": 1},
        backend_params={},
    )
    return {
        "call": digest(call),
        "content-exact": content_digest("content:" + "5" * 64, EXACT_SLICE),
        "content-quantised": content_digest("content:" + "5" * 64, "6" * 64),
        "scope": digest(GraphScope(plan_hash="0" * 64, path="loop/0")),
    }


@pytest.mark.logic
def test_a_host_provided_node_is_its_worker_provided_twin() -> None:
    """The provider's name, host or worker, is not in the record."""
    jobs = _golden_jobs()
    assert task_record(jobs["host-provided"]) == task_record(jobs["graph-input"])


@pytest.mark.logic
def test_golden_records() -> None:
    """Each fixture job's whole record and checksum are as committed (`SENSELAB_GOLDEN_WRITE=1` rewrites them)."""
    found: dict[str, Any] = {"records": {}, "digests": _golden_digests()}
    for name, task in _golden_jobs().items():
        record = task_record(task)
        found["records"][name] = {"record": record, "checksum": record_checksum(record)}
    triples = (("in_text", 0, "silent"),)
    suffixed = found["records"]["graph-input"]
    found["absent"] = {
        "key": portable.SenselabIdentity().key(SimpleNamespace(record=suffixed["record"], absent=triples)),
        "checksum": suffixed["checksum"] + absence_suffix(triples),
    }
    if os.environ.get("SENSELAB_GOLDEN_WRITE") == "1":
        GOLDEN.write_text(json.dumps(found, indent=4) + "\n", encoding="utf-8")
        pytest.fail(f"wrote {GOLDEN}; run again without SENSELAB_GOLDEN_WRITE")
    assert found == json.loads(GOLDEN.read_text(encoding="utf-8"))


@pytest.mark.logic
@pytest.mark.parametrize(
    ("variable", "value"),
    [("PYDRA_CODE_HASH", tier) for tier in CODE_HASH_TIERS] + [("PYDRA_USER_PACKAGES", "senselab_core")],
)
def test_pydra_settings_do_not_rekey(monkeypatch: pytest.MonkeyPatch, variable: str, value: str) -> None:
    """A node's and a records row's checksum are the same whatever `PYDRA_CODE_HASH` or `PYDRA_USER_PACKAGES` says."""
    placed = _chain()

    def checksums() -> tuple[str, str]:
        return checksum_of(_stem(placed)), checksum_of(
            records_class(placed)(scope=GraphScope(plan_hash=placed.hash), row=0)
        )

    monkeypatch.delenv("PYDRA_CODE_HASH", raising=False)
    monkeypatch.delenv("PYDRA_USER_PACKAGES", raising=False)
    unset = checksums()
    monkeypatch.setenv(variable, value)
    assert checksums() == unset


def _named(edges: list[tuple[str, str, str]], **inputs: str) -> Plan:
    nodes = [("n", NAMED)] + ([("a", STEM)] if any(e[0].startswith("a.") for e in edges) else [])
    rows = [{k: f"{k}~1" for k in inputs}]
    placed, _ = planned(graph_of(nodes, edges, **inputs), rows)
    return placed


@pytest.mark.logic
def test_a_port_named_like_a_node_input_keeps_the_node_input() -> None:
    """Ports named `call` and `environment` are inputs of their own; the node's call is still keyed, on both paths."""
    fed = _named([("input.c", "n.call", "map"), ("input.e", "n.environment", "map")], c="list[json]", e="list[json]")
    [checksum] = _keys(fed).values()
    given = _given(fed, "n")
    held = input_refs(fed, bind_sources(fed))
    refs = {f"in_{p}": held[fed.manifest.rows[0].inputs[k]] for p, k in (("call", "c"), ("environment", "e"))}
    record = task_record(node_class(fed, "n", given)(**given.given(), **refs))
    assert record_checksum(record) == checksum and record["inputs"]["call"].startswith("senselab_call@1:")
    assert record["inputs"]["in_call"].startswith("senselab_content@1:") and "environment" not in record["inputs"]


@pytest.mark.contract
def test_a_port_named_call_runs_with_the_nodes_call_keyed(tmp_path: Path) -> None:
    """A node whose upstream feeds its port `call` runs, and its record keeps its own call identity."""
    placed = _named(
        [("input.t", "a.text", "map"), ("a.value", "n.call", "plain"), ("input.e", "n.environment", "map")],
        t="list[json]",
        e="list[json]",
    )
    values = {placed.manifest.rows[0].inputs[k]: f"{k}~1" for k in ("t", "e")}
    outcome, store, _ = ran(placed, values, tmp_path)
    [ref] = outcome.results["n"]
    [(_, context, _)] = store.stored(ref.key_digest)
    section = context[portable.JOB]
    assert outcome.done and section[portable.CALL]["task"] == NAMED.name
    assert set(section[portable.INPUTS]) == {"call", "environment"}


@pytest.mark.contract
def test_the_recorded_call_and_inputs_digest_back_to_the_record(tmp_path: Path) -> None:
    """The entry's `senselab` section and the execution's PROV give the call and inputs the record digests."""
    register_identity_digests()
    placed = _chain()
    outcome, store, _ = ran(placed, {placed.manifest.rows[0].inputs["text"]: "x~1"}, tmp_path)
    record = task_record(_stem(placed))
    [ref] = outcome.results["a"]
    [(_, context, _)] = store.stored(ref.key_digest)
    section = context[portable.JOB]
    assert digest(CallIdentity.model_validate(section[portable.CALL])) == record["inputs"]["call"]
    text = section[portable.INPUTS]["text"]
    assert content_digest(text["identity"], text["hasher"]) == record["inputs"]["in_text"]
    provenance = ProvStore()
    add_plan_entity(provenance, placed.hash)
    provenance.write(run_dir(placed, tmp_path))
    [execution] = [a for a in ProvStore.read(run_dir(placed, tmp_path)).activities(ref.key_digest)]
    assert prov.literal_value(execution.node()[CALL_ATTRIBUTE]) == section[portable.CALL]
    assert prov.literal_value(execution.node()[INPUTS_ATTRIBUTE]) == section[portable.INPUTS]


@pytest.mark.contract
def test_a_reuse_records_the_call_and_inputs_its_record_digests(tmp_path: Path) -> None:
    """A reuse activity carries the call and the inputs, and they digest back to the record's inputs."""
    register_identity_digests()
    placed = _chain()
    values = {placed.manifest.rows[0].inputs["text"]: "x~1"}
    ran(placed, values, tmp_path / "first", tmp_path / "store")
    again, _, events = ran(placed, values, tmp_path / "again", tmp_path / "store")
    assert terminal(events, "a") == [("cache_hit", "exact")]
    record = task_record(_stem(placed))
    [ref] = again.results["a"]
    provenance = ProvStore()
    add_plan_entity(provenance, placed.hash)
    provenance.write(run_dir(placed, tmp_path / "again"))
    activities = ProvStore.read(run_dir(placed, tmp_path / "again")).activities(ref.key_digest)
    [reuse] = [a for a in activities if "senselab:Reuse" in a.types()]
    call = prov.literal_value(reuse.node()[CALL_ATTRIBUTE])
    text = typing.cast(dict[str, dict[str, str]], prov.literal_value(reuse.node()[INPUTS_ATTRIBUTE]))["text"]
    assert digest(CallIdentity.model_validate(call)) == record["inputs"]["call"]
    assert content_digest(text["identity"], text["hasher"]) == record["inputs"]["in_text"]


@pytest.mark.contract
def test_a_keyed_lock_mismatch_fails_only_its_node(tmp_path: Path) -> None:
    """An env opened at another lock than the compiled one fails its keyed node's jobs typed; other nodes run."""
    graph = graph_of([*CHAIN, *EMBEDDED], [*CHAIN_EDGES, *EMBEDDED_EDGES], text="list[json]", number="list[json]")
    placed, values = planned(graph, [{"text": "x~1", "number": "0.25"}], config_of(STEM_KEYED.name))
    OPENED_LOCK.append("f" * 64)
    outcome, _, _ = ran(placed, values, tmp_path)
    [a] = outcome.results["a"]
    assert a.failure is not None and a.failure.type == "KeyedLockMismatch" and "f" * 64 in a.failure.message
    assert outcome.blocked["b"] == ((0,),) and all(r.failure is None for r in outcome.results["u"])


@pytest.mark.logic
def test_compiling_a_keyed_plan_opens_no_env() -> None:
    """Under `keyed`, compiling a plan and keying its jobs read the lock file and open, so build, no env."""
    placed = _chain(policy=KEYED.name)
    compile_plan(placed, input_refs(placed, bind_sources(placed)))
    _keys(placed)
    assert OPENED == []


@pytest.mark.contract
def test_an_unreadable_keyed_lock_fails_only_its_node(tmp_path: Path) -> None:
    """A keyed backend whose lock cannot be read fails its node's jobs typed; a node of another backend runs."""
    graph = graph_of([*CHAIN, *EMBEDDED], [*CHAIN_EDGES, *EMBEDDED_EDGES], text="list[json]", number="list[json]")
    placed, values = planned(graph, [{"text": "x~1", "number": "0.25"}], config_of(STEM_KEYED.name))
    UNLOCKED.add("stem")
    outcome, _, _ = ran(placed, values, tmp_path)
    [a] = outcome.results["a"]
    assert a.failure is not None and a.failure.type == "KeyedLockUnreadable"
    assert outcome.blocked["b"] == ((0,),) and all(r.failure is None for r in outcome.results["u"])


@pytest.mark.contract
def test_a_job_keyed_by_one_lock_refuses_an_env_of_another(tmp_path: Path, submitted: list[Any]) -> None:
    """Under `keyed`, building the execute context in an env of another lock than the keyed one raises."""
    placed = _chain(policy=KEYED.name)
    outcome, _, _ = ran(placed, {placed.manifest.rows[0].inputs["text"]: "x~1"}, tmp_path)
    doc = portable.doc_of(submitted[0].task)
    assert outcome.done and doc.environment == use_lock(LOCKS[0])
    assert doc.execute_context().env_lock == doc.environment
    keyed_elsewhere = attrs.evolve(doc.task, environment=EnvLock(digest="f" * 64))
    with pytest.raises(KeyedLockMismatch, match="f" * 64):
        dataclasses.replace(doc, task=keyed_elsewhere).execute_context()


@pytest.mark.logic
@pytest.mark.parametrize(
    ("model", "record"),
    [
        (Event, {"format": "run-event@2.3", "kind": "queued", "attempt": "a", "ordinal": 1, "writer": "w", "seq": 0}),
        (Event, {"format": "run-event@3.0", "kind": "queued", "attempt": "a", "ordinal": 1, "writer": "w", "seq": 0}),
        (PlanFragment, {"format": "plan-fragment@5.0"}),
        (PlanFragment, {"format": "plan-fragment@6.0", "reads": [{"x": [{"key_digest": "python-" + "0" * 64}]}]}),
        (Event, {"format": "run-event@5.1", "kind": "queued", "attempt": "a", "ordinal": 1, "writer": "w", "seq": 0}),
        (PlanFragment, {"format": "plan-fragment@8.1"}),
        (Event, {"format": "run-event@6.0", "kind": "queued", "attempt": "a", "ordinal": 1, "writer": "w", "seq": 0}),
        (LogicalPlan, {"format": "logical-plan@1.1"}),
        (PlanFragment, {"format": "plan-fragment@9.0"}),
    ],
    ids=[
        "run-event-2",
        "run-event-3",
        "plan-fragment-5",
        "plan-fragment-6",
        "run-event-5",
        "plan-fragment-8",
        "run-event-6",
        "plan-1",
        "plan-fragment-9",
    ],
)
def test_a_retired_format_is_refused_typed(model: Any, record: dict[str, object]) -> None:  # noqa: ANN401 - a model
    """A record of a retired major is refused with `FormatRetired`, naming its replacement."""
    with pytest.raises(FormatRetired, match=model.model_fields["format"].default):
        model.model_validate(record)


@pytest.mark.logic
@pytest.mark.parametrize("retired", ["run-event@2.3", "run-event@8.0", "run-event@9.0", "run-event@10.0"])
def test_a_run_directory_of_retired_events_is_refused(tmp_path: Path, retired: str) -> None:
    """An event file of a retired `run-event` (`@2`, `@8`, `@9`, `@10`) is refused, not quarantined as corrupt."""
    (tmp_path / "events").mkdir()
    line = {"format": retired, "kind": "queued", "attempt": "a", "ordinal": 1, "writer": "w", "seq": 0}
    (tmp_path / "events" / "w.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")
    with pytest.raises(FormatRetired, match="run-event@11"):
        read_events(tmp_path)


@pytest.mark.logic
def test_a_retired_vocabulary_is_refused() -> None:
    """A `senselab-vocab@1` document is refused as retired."""
    document = {
        "@context": CONTEXT_URL,
        "@graph": [{"@id": "senselab:", "@type": "owl:Ontology", "owl:versionInfo": "senselab-vocab@1.4"}],
    }
    with pytest.raises(VocabularyError, match="retired"):
        Vocabulary.from_document(document)
