"""`resume`: a run started again by its plan hash under a fresh placement, and the plan its activities name."""

import ast
import dataclasses
import inspect
import json
import os
import platform
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, cast

import numpy
import pytest
import soundfile
from backends.sizes_backend_fixture import Gain
from runs_fixture import forget
from senselab_core.kernel.declare import BackendSpec, Env, Registry, TaskParams, TaskSpec
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.kernel.plan import plan_hash
from senselab_core.kernel.signals import StaleSource
from senselab_core.runtime import planner
from senselab_core.runtime.audio_io import open_audio
from senselab_core.runtime.call import Packaged, RunConfig, TaskCall, use_packaged
from senselab_core.runtime.call import packaged as packaged_now
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.datasets import from_records
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.calls import call as run_call
from senselab_core.runtime.execution.events import Event, read_events
from senselab_core.runtime.execution.provenance_check import check_provenance
from senselab_core.runtime.execution.results import Output
from senselab_core.runtime.execution.run import ConflictingSources, InputChanged, Run, load_plan, stored_policy
from senselab_core.runtime.licenses import (
    LaxerLicensePolicy,
    LicensePolicy,
    LicenseRefused,
    license_record,
    policy_digest,
)
from senselab_core.runtime.placement import BackendParamsMismatch
from senselab_core.runtime.planner import NoRun, Plan, plan, resume
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.provenance import ProvStore
from senselab_core.runtime.revision import Resolver
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.pools import POOL_PROFILE

pytest.importorskip("senselab_core.vendor.pydra.engine.submitter")
pytestmark = pytest.mark.contract

SCORE = TaskSpec(
    name="resume_test.score",
    version="1",
    kind="transform",
    inputs={"text": "json"},
    outputs={"value": "sha256"},
    params=TaskParams,
)
HEAR = SCORE.model_copy(update={"name": "resume_test.hear", "inputs": {"audio": "Audio"}})
PIN, MOVED = "a" * 40, "c" * 40


def _backend(task: TaskSpec, stack: str) -> BackendSpec:
    return BackendSpec(
        task=task.name,
        name=stack,
        version="1",
        stack=stack,
        env=Env.host(),
        devices=("cpu",),
        precision={"cpu": "float32"},
        batch_invariant=True,
        worker="backends.sizes_backend_fixture",
        load_stub={},
    )


REGISTRY = Registry()
for _task in (SCORE, HEAR):
    REGISTRY.add_task(_task)
    REGISTRY.add_backend(_backend(_task, "dsp").model_copy(update={"params": Gain}))
REGISTRY.add_backend(_backend(SCORE, "alt"))
CATALOGUE = Catalogue.load("format: catalogue@2.0\nentries: []\n")
BASE = {
    "devices": ["cpu"],
    "model_sources": ["toyorg"],
    "pool": POOL_PROFILE.pool.model_dump(mode="json"),
    "lease": POOL_PROFILE.lease.model_dump(mode="json"),
}
PROFILE = ExecutionProfile.load("laptop", BASE)
SAME_BACKEND = ExecutionProfile.load("laptop", {**BASE, "retry": {"attempts": 5, "first_backoff_s": 1.0}})
OFFLINE = ExecutionProfile.load("laptop", {**BASE, "network": "offline"})
OTHER_BACKEND = ExecutionProfile.load("laptop", {**BASE, "stack_preferences": {SCORE.name: ["alt"]}})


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
    """This module's registry, every env this interpreter and MIT-locked; runs under `tmp_path`."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    path = [os.environ.get("PYTHONPATH"), str(Path(__file__).parents[1])]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, path)))
    mit = license_record("MIT", source="lock", verified={"date": "2026-11-02", "how": "pep639"}, gated=False)
    previous = use_packaged(
        Packaged(CATALOGUE, _this_interpreter, REGISTRY, lambda _: {"pkg": mit}, env_read=_this_interpreter)
    )
    yield
    use_packaged(previous)


def _graph(task: TaskSpec = SCORE, port: str = "text", model: str | None = None) -> Graph:
    return Graph(
        inputs={port: f"list[{task.inputs[port]}]"},
        nodes=(TaskNode(id="a", task=task.name, task_version="1", model=model),),
        edges=(Edge(source=f"input.{port}", target=f"a.{port}", kind="map"),),
        outputs={"value": "a.value"},
    )


def _plan(n: int, **kw: Any) -> Plan:  # noqa: ANN401 - `plan` keywords
    rows = from_records({"id": f"r{i}", "inputs": {"text": f"t{i}"}} for i in range(n))
    placed = plan(kw.pop("graph", _graph()), rows, config=kw.pop("config", RunConfig()), execution=PROFILE, **kw)
    nodes = {k: v.model_copy(update={"batch_size": 1}) for k, v in placed.placement.nodes.items()}
    return dataclasses.replace(placed, placement=placed.placement.model_copy(update={"nodes": nodes}))


def _ran(placed: Plan, store: Path) -> Run:
    run = placed.run(store=store)
    assert run.wait(60).done
    return run


def _latest(run: Run) -> list[Event]:
    events = read_events(run.run_dir)
    last = max(e.ordinal for e in events)
    return [e for e in events if e.ordinal == last]


def _kinds(events: Sequence[Event]) -> list[str]:
    return sorted(e.kind for e in events if e.kind in {"finished", "cache_hit", "failed", "blocked", "cancelled"})


def _placement(run: Run) -> dict[str, Any]:
    attempt = _latest(run)[0].attempt
    found: dict[str, Any] = json.loads((run.run_dir / "private" / "placements" / f"{attempt}.json").read_text())
    return found


def test_resume_executes_only_missing(tmp_path: Path) -> None:
    """Two of four results stand in the store: the resume reuses those 2 and executes the other 2, under one hash."""
    store = tmp_path / "store"
    placed = _plan(4)
    first = _ran(placed, store)
    keys = sorted({e.key for e in read_events(first.run_dir) if e.kind == "finished" and e.key is not None})
    forget(store, keys[:2])
    resumed = resume(placed.hash, execution=PROFILE, store=store)
    assert resumed.wait(60).done and resumed.run_dir == first.run_dir
    assert _kinds(_latest(resumed)) == ["cache_hit", "cache_hit", "finished", "finished"]
    assert all(isinstance(o, Output) for _, o in resumed.results())
    assert sorted(p.name for p in (resumed.run_dir / "attempts").iterdir()) == ["1", "2"]
    check_provenance(resumed.run_dir, reuses=2).require()
    read = ProvStore.read(resumed.run_dir)
    assert len([a for a in read.activities() if "senselab:Reuse" in a.types()]) == 2
    with pytest.raises(NoRun, match="0" * 64):
        resume("0" * 64)


def _hub(answers: dict[str, str], seen: list[str]) -> Callable[[str, str, str | None], str]:
    def hub(repo: str, ref: str, token: str | None) -> str:  # noqa: ARG001 - a hub lookup
        seen.append(f"{repo}@{ref}")
        return answers[ref]

    return hub


def test_resume_does_not_judge_the_entry_of_a_backend_that_does_not_run(tmp_path: Path) -> None:
    """A stored plan holding a bad entry for `alt` resumes on `dsp`; the same entry in a new plan is refused."""
    graph, store = _graph(), tmp_path / "store"
    node = graph.nodes[0]
    assert isinstance(node, TaskNode)
    bad = graph.model_copy(
        update={"nodes": (TaskNode.model_validate({**dict(node), "backend_params": {"alt": {"beam": 2}}}),)}
    )
    with pytest.raises(BackendParamsMismatch, match="'alt'.*beam"):
        _plan(2, graph=bad)
    placed = _plan(2)
    logical = placed.logical.model_copy(update={"graph": bad})
    placed = dataclasses.replace(placed, logical=logical, hash=plan_hash(logical))
    _ran(placed, store)
    resumed = resume(placed.hash, execution=PROFILE, store=store)
    assert resumed.wait(60).done
    assert _kinds(_latest(resumed)) == ["cache_hit"] * 2


def test_a_stored_value_no_longer_taken_is_planned_again_and_its_results_are_reused(tmp_path: Path) -> None:
    """Resuming a plan that holds text for a number says how to go on; the plan with the number computes nothing."""
    store = tmp_path / "store"

    def graph(gain: object) -> Graph:
        node = TaskNode(id="a", task=SCORE.name, task_version="1", backend_params={"dsp": {"gain": gain}})
        return _graph().model_copy(update={"nodes": (node,)})

    placed = _plan(2, graph=graph(2))
    logical = placed.logical.model_copy(update={"graph": graph("2")})
    stored = dataclasses.replace(placed, logical=logical, hash=plan_hash(logical))
    _ran(stored, store)
    with pytest.raises(BackendParamsMismatch, match="gain takes a number, got '2'.*plan again.*results are reused"):
        resume(stored.hash, execution=PROFILE, store=store)
    again = _ran(_plan(2, graph=graph(2)), store)
    assert again.run_dir.name != stored.hash and _kinds(_latest(again)) == ["cache_hit"] * 2


def test_a_run_of_a_task_that_changed_since_is_planned_again_and_the_other_results_are_reused(tmp_path: Path) -> None:
    """Resuming it says how to go on; planned again over the same store, only the changed task computes."""
    store = tmp_path / "store"
    steady = SCORE.model_copy(update={"name": "resume_test.steady"})

    def declared(version: str) -> Graph:
        registry = Registry()
        for task in (SCORE.model_copy(update={"version": version}), steady):
            registry.add_task(task)
            registry.add_backend(_backend(task, "dsp"))
        use_packaged(dataclasses.replace(packaged_now(), registry=registry))
        nodes = {"a": (SCORE.name, version), "b": (steady.name, "1")}
        return Graph(
            inputs={"text": "list[json]"},
            nodes=tuple(TaskNode(id=n, task=task, task_version=v) for n, (task, v) in nodes.items()),
            edges=tuple(Edge(source="input.text", target=f"{n}.text", kind="map") for n in nodes),
            outputs={n: f"{n}.value" for n in nodes},
        )

    old = _ran(_plan(2, graph=declared("1")), store)
    changed = declared("2")
    with pytest.raises(ValueError, match="version '2', not '1'.*plan the run again over the same store.*are reused"):
        resume(old.run_dir.name, execution=PROFILE, store=store).wait(60)
    again = _ran(_plan(2, graph=changed), store)
    assert _kinds(_latest(again)) == ["cache_hit"] * 2 + ["finished"] * 2


def test_resume_never_reresolves_ref(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Planned through a ref, the run resumes offline with an empty hub cache: any resolution would raise."""
    store, seen = tmp_path / "store", list[str]()
    resolver = Resolver(cache_dir=tmp_path / "hf-hub", hub=_hub({"main": PIN}, seen), cache_root=tmp_path / "pins")
    allowed = RunConfig(licenses=LicensePolicy(accept=frozenset({"toyorg/m"})))
    placed = _plan(2, graph=_graph(model="toyorg/m@main"), resolver=resolver, config=allowed)
    assert seen == ["toyorg/m@main"]
    _ran(placed, store)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty-hub"))
    resumed = resume(placed.hash, execution=OFFLINE, store=store)
    assert resumed.wait(60).done and all(isinstance(o, Output) for _, o in resumed.results())
    model = resumed.plan.logical.models["a"]
    assert model is not None and model.identity == PIN and model.ref.ref == PIN and resumed.plan.hash == placed.hash
    assert _placement(resumed)["profile_digest"] == OFFLINE.identity_digest()


def test_a_stored_result_of_a_refused_model_is_served_only_when_it_is_allowed(tmp_path: Path) -> None:
    """The result holds what was accepted for it; without that setting the same plan writes and serves nothing."""
    store, graph = tmp_path / "store", _graph(model=f"toyorg/m@{PIN}")
    placed = _plan(1, graph=graph, config=RunConfig(licenses=LicensePolicy(accept=frozenset({"toyorg/m"}))))
    run = _ran(placed, store)
    contexts = [json.loads(p.read_text())["context"] for p in store.rglob("context.json")]
    assert contexts and all(c["accepted_licenses"] == {"toyorg/m": "toyorg/m"} for c in contexts)
    before, refused = _tree(run.run_dir), _plan(1, graph=graph)
    assert refused.hash == placed.hash
    with pytest.raises(LicenseRefused, match="toyorg/m"):
        refused.run(store=store)
    assert _tree(run.run_dir) == before
    wider = _plan(1, graph=graph, config=RunConfig(licenses=LicensePolicy(accept=frozenset({"unknown"}))))
    assert _kinds(_latest(_ran(wider, store))) == ["cache_hit"]


def test_resume_and_place_name_no_resolver() -> None:
    """Neither `resume` nor `place` names a resolver, `pin_model` or `resolve`, so neither can resolve a ref."""
    tree = ast.parse(inspect.getsource(planner))
    bodies = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {"resume", "place"}]
    nodes = [n for body in bodies for n in ast.walk(body)]
    named = {n.id for n in nodes if isinstance(n, ast.Name)} | {n.attr for n in nodes if isinstance(n, ast.Attribute)}
    named |= {
        name
        for n in nodes
        if isinstance(n, ast.Import | ast.ImportFrom)
        for alias in n.names
        for name in (alias.name.rpartition(".")[2], alias.asname)
        if name is not None
    }
    assert len(bodies) == 2 and "place" in named
    assert not named & {"pin_model", "resolve", "resolve_bound", "PROCESS_RESOLVER", "Resolver", "_pinned"}


def test_resume_with_other_profile_same_backend_reuses(tmp_path: Path) -> None:
    """Placed afresh under another profile that picks the same backend, every job is served from the store."""
    store = tmp_path / "store"
    placed = _plan(3)
    _ran(placed, store)
    resumed = resume(placed.hash, execution=SAME_BACKEND, store=store)
    assert resumed.wait(60).done and resumed.run_dir.name == placed.hash
    assert _kinds(_latest(resumed)) == ["cache_hit"] * 3
    fresh = _placement(resumed)
    assert fresh["profile_digest"] == SAME_BACKEND.identity_digest() != PROFILE.identity_digest()
    assert fresh["nodes"]["a"]["backend"] == "dsp"


def test_resume_with_other_backend_recomputes(tmp_path: Path) -> None:
    """A fresh placement on another backend keeps the plan hash; the backend is keyed, so the node is recomputed."""
    store = tmp_path / "store"
    placed = _plan(3)
    run = _ran(placed, store)
    written = (run.run_dir / "plan.json").read_bytes()
    assert "placement" not in json.loads(written)
    resumed = resume(placed.hash, execution=OTHER_BACKEND, store=store)
    assert resumed.wait(60).done and resumed.run_dir.name == placed.hash
    assert _kinds(_latest(resumed)) == ["finished"] * 3
    assert _placement(resumed)["nodes"]["a"]["backend"] == "alt" == load_plan(run.run_dir).placement.nodes["a"].backend
    assert placed.placement.nodes["a"].backend == "dsp"
    assert (run.run_dir / "plan.json").read_bytes() == written


def _wav(path: Path, value: float) -> Path:
    soundfile.write(path, numpy.full((800, 1), value, dtype=numpy.float32), 8000, subtype="FLOAT")
    return path


def _tree(run_dir: Path) -> list[tuple[str, bytes]]:
    return sorted((str(p.relative_to(run_dir)), p.read_bytes()) for p in run_dir.rglob("*") if p.is_file())


def test_resume_refuses_stale_manifest(tmp_path: Path) -> None:
    """An input file changed or gone since planning refuses the whole resume, naming its records; nothing is written."""
    store = tmp_path / "store"
    paths = [_wav(tmp_path / f"r{i}.wav", 0.1 * (i + 1)) for i in range(3)]
    rows = from_records({"id": f"r{i}", "inputs": {"audio": p}} for i, p in enumerate(paths))
    placed = plan(_graph(HEAR, "audio"), rows, config=RunConfig(), execution=PROFILE)
    run = _ran(placed, store)
    _wav(paths[0], 0.9)
    paths[2].unlink()
    before = _tree(run.run_dir)
    with pytest.raises(StaleSource) as raised:
        resume(placed.hash, execution=PROFILE, store=store)
    assert isinstance(raised.value, InputChanged) and set(raised.value.changed) == {("r0", "audio"), ("r2", "audio")}
    assert "r0" in str(raised.value) and "r2" in str(raised.value)
    assert _tree(run.run_dir) == before


def test_activity_had_plan(tmp_path: Path) -> None:
    """Execution and reuse activities are associated through `prov:hadPlan` with the run's one `senselab:Plan`."""
    store = tmp_path / "store"
    placed = _plan(2)
    run = _ran(placed, store)
    resume(placed.hash, execution=PROFILE, store=store).wait(60)
    read = ProvStore.read(run.run_dir)
    [entity] = read.plans()
    assert entity.id == f"plan:{placed.hash}" and "senselab:Plan" in entity.types()
    activities = read.activities()
    assert {("senselab:Reuse" in a.types()) for a in activities} == {True, False}
    for activity in activities:
        [association] = cast("list[dict[str, Any]]", activity.node()["prov:qualifiedAssociation"])
        assert association["prov:hadPlan"] == {"@id": entity.id}
        assert association["prov:hadRole"]["senselab:nodeId"] == "a"


def _linked_to_one_plan(provenance: ProvStore, plan_hash: str) -> None:
    [entity] = provenance.plans()
    assert entity.id == f"plan:{plan_hash}" and provenance.activities()
    for activity in provenance.activities():
        [association] = cast("list[dict[str, Any]]", activity.node()["prov:qualifiedAssociation"])
        assert association["prov:hadPlan"] == {"@id": entity.id}


def test_a_single_call_writes_its_plan_entity(tmp_path: Path) -> None:
    """`calls.call` plans its call itself, and its run writes that plan's entity for its activity to name."""
    call = TaskCall.model_validate({"task": SCORE.name, "inputs": {"text": "x"}}, context={"registry": REGISTRY})
    result = run_call(call, profile=PROFILE)
    assert result.output_identity is not None
    [run_dir] = list((tmp_path / "cache" / "2x" / "runs").iterdir())
    _linked_to_one_plan(ProvStore.read(run_dir), run_dir.name)


FRESH = """
import sys
from senselab_core.runtime.execution.run import bind_inputs
print(len(bind_inputs(sys.argv[1])))
"""


def _heard(source: object) -> Plan:
    call = TaskCall.model_validate({"task": HEAR.name, "inputs": {"audio": source}}, context={"registry": REGISTRY})
    return plan(call, config=RunConfig(), execution=PROFILE)


def _sources(run: Run) -> object:
    return json.loads((run.run_dir / "private" / "inputs.json").read_text())["rows"][0]["audio"]


def test_a_rerun_in_memory_keeps_the_path_and_another_process_binds_from_it(tmp_path: Path) -> None:
    """Run from a path, then from the same audio held in memory: `inputs.json` keeps the path, read elsewhere."""
    store, path = tmp_path / "store", _wav(tmp_path / "a.wav", 0.25)
    first = _ran(_heard(path), store)
    second = _ran(_heard(open_audio(path)), store)
    assert second.run_dir == first.run_dir and _sources(second) == str(path)
    found = subprocess.run(
        [sys.executable, "-c", FRESH, str(first.run_dir)], capture_output=True, text=True, check=True
    )
    assert found.stdout.strip() == "1"


def test_a_path_run_upgrades_a_memory_source(tmp_path: Path) -> None:
    """Run first from audio held in memory, then from its path: the recorded source becomes the path."""
    store, path = tmp_path / "store", _wav(tmp_path / "a.wav", 0.25)
    first = _ran(_heard(open_audio(path)), store)
    assert set(cast("dict[str, Any]", _sources(first))) == {"memory"}
    assert _sources(_ran(_heard(path), store)) == str(path)


def test_conflicting_durable_sources_are_refused_before_any_write(tmp_path: Path) -> None:
    """A recorded path that now reads other audio than a new path of the plan's audio is refused; nothing is written."""
    store, recorded = tmp_path / "store", _wav(tmp_path / "a.wav", 0.25)
    run = _ran(_heard(recorded), store)
    moved = tmp_path / "b.wav"
    moved.write_bytes(recorded.read_bytes())
    _wav(recorded, 0.5)
    placed = _heard(moved)
    assert placed.hash == run.run_dir.name
    before = _tree(run.run_dir)
    with pytest.raises(ConflictingSources) as raised:
        placed.run(store=store)
    assert raised.value.conflicts == (("call", "audio"),)
    assert _tree(run.run_dir) == before


STORED = LicensePolicy(frozenset({"mit", "bsd-3-clause"}), frozenset({"bsd-3-clause"}))


def _licensed(tmp_path: Path, policy: LicensePolicy | None = STORED, n: int = 2) -> tuple[Plan, Path, Run]:
    store = tmp_path / "store"
    placed = _plan(n, config=RunConfig(licenses=policy))
    return placed, store, _ran(placed, store)


@pytest.mark.contract
def test_a_resume_without_a_config_runs_under_the_policy_the_run_was_planned_under(tmp_path: Path) -> None:
    """The run was planned allowing MIT; its backend's env is now GPL-licensed: resuming with no config refuses it."""
    placed, store, _ = _licensed(tmp_path, LicensePolicy(allow=frozenset({"mit"})))
    gpl = license_record("GPL-3.0-only", source="lock", verified={"date": "2026-11-11", "how": "pep639"}, gated=False)
    current = packaged_now()
    previous = use_packaged(dataclasses.replace(current, lock_records=lambda _: {"pkg": gpl}))
    try:
        with pytest.raises(LicenseRefused):
            resume(placed.hash, execution=PROFILE, store=store)
    finally:
        use_packaged(previous)


@pytest.mark.contract
@pytest.mark.parametrize(
    ("given", "field", "ids"),
    [
        (None, "allow", ()),
        (LicensePolicy(frozenset({"mit", "bsd-3-clause"})), "refuse", ("bsd-3-clause",)),
        (
            LicensePolicy(frozenset({"mit", "bsd-3-clause", "apache-2.0"}), frozenset({"bsd-3-clause"})),
            "allow",
            ("apache-2.0",),
        ),
        (LicensePolicy(None, frozenset({"bsd-3-clause"})), "allow", ()),
        (LicensePolicy(STORED.allow, STORED.refuse, True), "allow_unlicensed_hits", ()),
    ],
    ids=["absent", "refuse-removed", "allow-added", "allow-unbounded", "unlicensed-hits"],
)
def test_a_resume_given_a_laxer_policy_is_refused_before_anything_is_written(
    tmp_path: Path, given: LicensePolicy | None, field: str, ids: tuple[str, ...]
) -> None:
    """Each way of loosening the policy the run was planned under raises `LaxerLicensePolicy` and starts no attempt."""
    placed, store, run = _licensed(tmp_path)
    before = _tree(run.run_dir)
    with pytest.raises(LaxerLicensePolicy) as raised:
        resume(placed.hash, execution=PROFILE, store=store, config=RunConfig(licenses=given))
    assert (raised.value.field, raised.value.ids) == (field, ids) and _tree(run.run_dir) == before


@pytest.mark.contract
def test_a_stricter_policy_is_used_for_the_attempt_and_the_stored_one_stays(tmp_path: Path) -> None:
    """A resume allowing fewer ids runs; `licenses.json` is unchanged; each attempt records the stored digest."""
    placed, store, run = _licensed(tmp_path, LicensePolicy(frozenset({"mit", "apache-2.0"})))
    written = (run.run_dir / "licenses.json").read_bytes()
    stricter = RunConfig(licenses=LicensePolicy(frozenset({"mit"})))
    resumed = resume(placed.hash, execution=PROFILE, store=store, config=stricter)
    assert resumed.wait(60).done and (run.run_dir / "licenses.json").read_bytes() == written
    stored = stored_policy(run.run_dir)
    assert stored == LicensePolicy(frozenset({"mit", "apache-2.0"}))
    digests = {p.read_text() for p in (run.run_dir / "private" / "placements").glob("*.licenses")}
    assert (
        digests == {policy_digest(stored)}
        and len(list((run.run_dir / "private" / "placements").glob("*.licenses"))) == 2
    )


@pytest.mark.contract
def test_running_a_plan_again_under_a_laxer_policy_is_refused_at_the_start(tmp_path: Path) -> None:
    """The policy is no part of the plan hash, so a second `run()` of it is the same run, and cannot loosen it."""
    placed, store, run = _licensed(tmp_path)
    laxer = _plan(2, config=RunConfig(licenses=None))
    assert laxer.hash == placed.hash
    before = _tree(run.run_dir)
    with pytest.raises(LaxerLicensePolicy):
        laxer.run(store=store)
    assert _tree(run.run_dir) == before
