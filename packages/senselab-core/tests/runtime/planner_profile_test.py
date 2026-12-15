"""Dataset profiles in a plan: slices key only their readers, an unfitted slice is absent at plan time (fake stack)."""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import senselab_core.runtime.fake_backend as fake
from pydantic import ValidationError
from senselab_core.cli import run_explain, run_plan
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset_profile import DatasetProfile
from senselab_core.kernel.declare import BackendSpec, Env, Registry, TaskParams, TaskSpec
from senselab_core.kernel.graph import Graph
from senselab_core.kernel.identity import CallIdentity
from senselab_core.kernel.plan import LogicalPlan, plan_hash
from senselab_core.runtime.call import Packaged, RunConfig, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.config import ConfigError
from senselab_core.runtime.datasets import from_records, load_dataset_profile
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.fragments import node_call
from senselab_core.runtime.execution.nodes import input_refs, node_inputs, plan_nodes
from senselab_core.runtime.execution.run import RunFileUnreadable, bind_sources, load_plan, prepare
from senselab_core.runtime.execution.warm import request_params
from senselab_core.runtime.hardware import HardwareInfo
from senselab_core.runtime.keys import InvalidProfileSlice, MissingProfileSlice, UndeclaredSlice, declared_slices
from senselab_core.runtime.planner import Plan, plan, plan_absent
from senselab_core.runtime.profiles import ExecutionProfile

pytestmark = pytest.mark.contract


class PeakParams(TaskParams):
    """The fitted peak profile a node reads."""

    profile: str = "speech"


def _spec(name: str, *slices: str, params: type[TaskParams] = TaskParams) -> TaskSpec:
    return TaskSpec(
        name=f"profile_test.{name}",
        version="1",
        kind="transform",
        inputs={"text": "json"},
        outputs={name: "json"},
        params=params,
        profile_slices=slices,
    )


ONSET = _spec("onset", "dataset.fitted.onset")
PEAK = _spec("peak", "dataset.fitted.peak")
AGE = _spec("age", "dataset.sidecar.age")
PLAIN = _spec("plain")
NODES = {"o": ONSET, "p": PEAK, "a": AGE, "n": PLAIN}
PEAKS = _spec("peaks", "dataset.fitted.peaks.{profile}", params=PeakParams)
STORED = _spec("stored", "dataset.artifacts.peaks")
CHECKED = TaskSpec(
    name="profile_test.checked",
    version="1",
    kind="transform",
    inputs={"text": "json"},
    outputs={"checked": "json"},
    params=PeakParams,
    profile_slices=("dataset.fitted.checked.{profile}",),
    slice_checks={"dataset.fitted.checked.{profile}": "slice_check_fixture:check"},
)

REGISTRY = Registry()
for _task in (*NODES.values(), PEAKS, STORED, CHECKED):
    REGISTRY.add_task(_task)
    REGISTRY.add_backend(
        BackendSpec(
            task=_task.name,
            name="fake",
            version="1",
            stack="fake",
            env=Env.host(),
            devices=("cpu",),
            batch_invariant=True,
            worker=fake.WORKER_MODULE,
            load_stub={},
        )
    )

HOST = HardwareInfo(cpu_count=2, memory_bytes=2**33, gpus=(), apple_silicon=False, platform="linux-x86_64")
FITTED = DatasetProfile(name="toy", fitted={"onset": 0.25, "peak": 0.5}, sidecar={"age": "participant.age"})


def _no_env(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
    raise AssertionError("planning opens no env")


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Plans read the toy registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    previous = use_packaged(Packaged(Catalogue.load("format: catalogue@2.0\nentries: []\n"), _no_env, REGISTRY))
    yield
    use_packaged(previous)


def _planned(profile: DatasetProfile, nodes: dict[str, dict[str, Any]] | None = None) -> Plan:
    """Plan `nodes` (by id, each its task node's fields; one node per `NODES` entry by default) over two records."""
    nodes = nodes or {n: {"task": t.name} for n, t in NODES.items()}
    graph = Graph.model_validate(
        {
            "inputs": {"text": "list[json]"},
            "nodes": [{"id": n, "task_version": "1", **fields} for n, fields in nodes.items()],
            "edges": [{"source": "input.text", "target": f"{n}.text", "kind": "map"} for n in nodes],
        }
    )
    records = from_records({"id": f"r{i}", "inputs": {"text": t}} for i, t in enumerate(("x", "y")))
    return plan(graph, records, config=RunConfig(), dataset_profile=profile, hardware=HOST)


def _keys(placed: Plan) -> dict[str, CallIdentity]:
    """Return each node's call identity, its key apart from its inputs."""
    return {n.id: node_inputs(placed, n.id, RunConfig().identity_policy).call for n in placed.graph.nodes}


def _changed(base: Plan, other: Plan) -> set[str]:
    old, new = _keys(base), _keys(other)
    return {n for n in old if old[n] != new[n]}


def _with(**sections: dict[str, Any]) -> DatasetProfile:
    return FITTED.model_copy(update={k: {**getattr(FITTED, k), **v} for k, v in sections.items()})


def test_threshold_change_rekeys_only_its_readers() -> None:
    """A fitted value changed rekeys the nodes declaring it and no other; one no node declares changes nothing."""
    base = _planned(FITTED)
    moved = _planned(DatasetProfile.model_validate(_with(fitted={"onset": 0.3}).model_dump()))
    assert _changed(base, moved) == {"o"} and moved.hash != base.hash
    added = _planned(DatasetProfile.model_validate(_with(fitted={"other": 1.0}).model_dump()))
    assert _changed(base, added) == set() and added.hash == base.hash


def test_sidecar_mapping_change_rekeys_only_readers() -> None:
    """A canonical field mapped to another sidecar key path rekeys the nodes declaring that field and no other."""
    base = _planned(FITTED)
    remapped = _planned(DatasetProfile.model_validate(_with(sidecar={"age": "participant.age_years"}).model_dump()))
    assert _changed(base, remapped) == {"a"} and remapped.hash != base.hash
    renamed = _planned(FITTED.model_copy(update={"name": "other"}))
    assert _changed(base, renamed) == set() and renamed.hash == base.hash


def test_unfitted_slice_plans_absent_without_job() -> None:
    """A declared fitted slice holding None makes its node `Absent(content, unfitted)` at plan time.

    No job is keyed for it, `explain` lists it, and the plan read back from its document gives the same absence.
    """
    placed = _planned(DatasetProfile.model_validate(_with(fitted={"peak": None}).model_dump()))
    unfitted = Absent(cause_class="content", cause="unfitted")
    assert dict(placed.absent) == {"p": unfitted}
    assert set(plan_nodes(placed, input_refs(placed, bind_sources(placed)))) == {"o", "a", "n"}
    lines = placed.explain().splitlines()
    noted = [lines[i + 1] for i, line in enumerate(lines) if line.startswith("node ") and "absent" in lines[i + 1]]
    assert noted == ["  absent at plan time: content:unfitted"]
    assert lines[lines.index(noted[0]) - 1].startswith("node p ")
    reread = LogicalPlan.model_validate(placed.logical.model_dump(mode="json"))
    assert plan_hash(reread) == placed.hash and plan_absent(reread) == {"p": unfitted}


def test_a_run_directory_keeps_the_plan_time_absence(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A plan read back from its run directory, as `load_plan`, `run_plan` and CLI `explain` read it, is absent."""
    placed = _planned(DatasetProfile.model_validate(_with(fitted={"peak": None}).model_dump()))
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    prepare(placed, run_dir, tmp_path / "store", tmp_path / "pool")
    unfitted = {"p": Absent(cause_class="content", cause="unfitted")}
    loaded = load_plan(run_dir)
    assert dict(loaded.absent) == unfitted
    assert "  absent at plan time: content:unfitted" in loaded.explain().splitlines()
    rerun = run_plan(run_dir, placed.execution or ExecutionProfile.load())
    assert dict(rerun.absent) == unfitted
    assert set(plan_nodes(rerun, input_refs(rerun, bind_sources(rerun)))) == {"o", "a", "n"}
    assert run_explain(argparse.Namespace(run_ref=str(run_dir), target="p")) == 0
    assert "  absent at plan time: content:unfitted" in capsys.readouterr().out.splitlines()


PEAK_NODES = {
    "s": {"task": PEAKS.name, "params": {"profile": "speech"}},
    "c": {"task": PEAKS.name, "params": {"profile": "cough"}},
}


def _peaks(speech: Any, cough: Any) -> DatasetProfile:  # noqa: ANN401 - a fitted value or mapping
    return DatasetProfile(name="toy", fitted={"peaks": {"speech": speech, "cough": cough}})


def test_param_slice_keys_and_absents_only_its_profile() -> None:
    """A slice templated by a param is cut at the path the node's param fills.

    None there is absent; a refit of one peak profile rekeys only the nodes reading it.
    """
    base = _planned(_peaks({"band_hz": 300.0}, None), PEAK_NODES)
    assert dict(base.absent) == {"c": Absent(cause_class="content", cause="unfitted")}
    assert set(base.logical.profile_slices["s"]) == {"dataset.fitted.peaks.speech"}
    refit = _planned(_peaks({"band_hz": 250.0}, None), PEAK_NODES)
    assert _changed(base, refit) == {"s"} and dict(refit.absent) == dict(base.absent)
    fitted = _planned(_peaks({"band_hz": 300.0}, {"band_hz": 2000.0}), PEAK_NODES)
    assert _changed(base, fitted) == {"c"} and dict(fitted.absent) == {}


def test_a_none_under_the_resolved_path_is_unfitted() -> None:
    """A fitted mapping holding None at any depth is unfitted: its node is absent, and refitting the rest keeps that."""
    partial = _planned(_peaks({"band_hz": None, "prominence": 0.3}, {"band_hz": 2000.0}), PEAK_NODES)
    assert dict(partial.absent) == {"s": Absent(cause_class="content", cause="unfitted")}
    deeper = _planned(_peaks({"band": {"low_hz": None}, "prominence": 0.4}, {"band_hz": 2000.0}), PEAK_NODES)
    assert dict(deeper.absent) == dict(partial.absent) and _changed(partial, deeper) == set()


def test_artifact_slice_keys_on_its_digest() -> None:
    """An artifact slice is keyed by the artifact's sha256: moving it keeps the key, other bytes change it."""

    def keyed(uri: str, sha256: str) -> CallIdentity:
        profile = DatasetProfile(name="toy", artifacts={"peaks": {"uri": uri, "sha256": sha256}})
        return _keys(_planned(profile, {"t": {"task": STORED.name}}))["t"]

    assert keyed("/site-a/p.json", "ab" * 32) == keyed("/site-b/p.json", "ab" * 32)
    assert keyed("/site-a/p.json", "ab" * 32) != keyed("/site-a/p.json", "cd" * 32)


def test_undeclared_slice_read_raises() -> None:
    """A task reads the slices it declares; reading any other raises, through `get` and `in` as well."""
    slices = declared_slices(ONSET, {}, FITTED)
    assert dict(slices) == {"dataset.fitted.onset": 0.25}
    for read in (
        lambda: slices["dataset.fitted.peak"],
        lambda: slices.get("dataset.sidecar.age"),
        lambda: "dataset.fitted.peak" in slices,
    ):
        with pytest.raises(UndeclaredSlice, match=r"profile_test\.onset.*profile_slices"):
            read()


def test_a_profile_file_loads_through_its_layers(tmp_path: Path) -> None:
    """A dataset profile file extends another and is overridden; a file that extends states its own name."""
    base = tmp_path / "base.yaml"
    base.write_text("name: base\nfitted: {onset: 0.25, peak: null}\nsidecar: {age: participant.age}\n")
    child = tmp_path / "child.yaml"
    child.write_text("extends: base.yaml\nname: child\nfitted: {peak: 0.5}\n")
    loaded = load_dataset_profile(child, overrides={"fitted": {"onset": 0.3}})
    assert loaded == DatasetProfile(
        name="child", fitted={"onset": 0.3, "peak": 0.5}, sidecar={"age": "participant.age"}
    )
    nameless = tmp_path / "nameless.yaml"
    nameless.write_text("extends: base.yaml\nfitted: {peak: 0.5}\n")
    with pytest.raises(ConfigError, match="name"):
        load_dataset_profile(nameless)
    with pytest.raises(ValidationError):
        load_dataset_profile(child, overrides={"lexicons": {"words": ["a"]}})


def test_a_plan_holds_the_value_of_each_declared_slice_by_its_resolved_name() -> None:
    """The values a node declares travel with the plan beside their identities, a templated name filled from params."""
    placed = _planned(_peaks({"band_hz": 300.0}, {"band_hz": 2000.0}), PEAK_NODES)
    assert dict(placed.slice_values["s"]) == {"dataset.fitted.peaks.speech": {"band_hz": 300.0}}
    assert dict(placed.slice_values["c"]) == {"dataset.fitted.peaks.cough": {"band_hz": 2000.0}}
    plain = _planned(FITTED)
    assert dict(plain.slice_values["o"]) == {"dataset.fitted.onset": 0.25} and dict(plain.slice_values["n"]) == {}


def test_slice_values_are_not_part_of_the_plan_identity() -> None:
    """The values enter no hash of their own: a plan's hash is its identities'."""
    base = _planned(_peaks({"band_hz": 300.0}, {"band_hz": 2000.0}), PEAK_NODES)
    assert plan_hash(base.logical) == base.hash


def test_slice_values_survive_the_run_directory(tmp_path: Path) -> None:
    """`load_plan` returns the values `prepare` wrote, each matching its identity."""
    placed = _planned(_peaks({"band_hz": 300.0}, {"band_hz": 2000.0}), PEAK_NODES)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    prepare(placed, run_dir, tmp_path / "store", tmp_path / "pool")
    loaded = load_plan(run_dir)
    assert {n: dict(v) for n, v in loaded.slice_values.items()} == {n: dict(v) for n, v in placed.slice_values.items()}


def test_a_stored_slice_value_that_is_not_the_planned_one_is_refused(tmp_path: Path) -> None:
    """A run directory whose stored value is no longer its plan's identity is unreadable, never run with another."""
    placed = _planned(_peaks({"band_hz": 300.0}, {"band_hz": 2000.0}), PEAK_NODES)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    prepare(placed, run_dir, tmp_path / "store", tmp_path / "pool")
    path = run_dir / "plan.json"
    document = json.loads(path.read_text())
    document["slices"]["s"]["dataset.fitted.peaks.speech"] = {"band_hz": 301.0}
    path.write_text(json.dumps(document))
    with pytest.raises(RunFileUnreadable, match="dataset.fitted.peaks.speech"):
        load_plan(run_dir)


def test_a_node_call_and_its_request_carry_the_slice_values() -> None:
    """The call of a node holds its slices' values, and a request sends them as `slices` only when there are some."""
    placed = _planned(_peaks({"band_hz": 300.0}, {"band_hz": 2000.0}), PEAK_NODES)
    call = node_call(placed, "s", REGISTRY)
    assert dict(call.slice_values) == {"dataset.fitted.peaks.speech": {"band_hz": 300.0}}
    assert request_params(call, {})["slices"] == {"dataset.fitted.peaks.speech": {"band_hz": 300.0}}
    assert "slices" not in request_params(node_call(_planned(FITTED), "n", REGISTRY), {})


def _checked(entry: Any) -> Any:  # noqa: ANN401 - a fitted value or mapping
    profile = DatasetProfile(name="toy", fitted={"checked": {"speech": entry}})
    return _planned(profile, {"c": {"task": CHECKED.name, "params": {"profile": "speech"}}})


def test_a_slice_its_checker_accepts_plans_and_a_none_in_it_is_unfitted() -> None:
    """A slice the declared checker accepts is planned; a `None` in it is absent as for any fitted slice."""
    assert dict(_checked({"level": 0.3, "note": 1.0}).absent) == {}
    assert dict(_checked({"level": None}).absent) == {"c": Absent(cause_class="content", cause="unfitted")}


def test_a_missing_value_is_refused_at_plan_time_once() -> None:
    """A slice that leaves out what its checker requires is a `MissingProfileSlice`, naming the task and the slice."""
    with pytest.raises(MissingProfileSlice, match=r"profile_test\.checked.*dataset\.fitted\.checked\.speech.*level"):
        _checked({})
    with pytest.raises(MissingProfileSlice):
        _checked({"note": 1.0})


def test_an_unknown_entry_is_refused_at_plan_time_once() -> None:
    """A slice that gives what the profile does not have is an `InvalidProfileSlice`, not a job that fails per item."""
    with pytest.raises(InvalidProfileSlice, match="bogus"):
        _checked({"level": 0.3, "bogus": 1.0})


def test_a_slice_check_names_a_declared_slice() -> None:
    """A check of a slice the task does not declare is refused when the task is declared."""
    with pytest.raises(ValidationError, match="slice_checks"):
        TaskSpec(**{**CHECKED.model_dump(), "slice_checks": {"dataset.fitted.other": "slice_check_fixture:check"}})
