"""Batched pool calls: the class a job is submitted through, its outputs, its run facts and pydra's bisection."""

import contextlib
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from pool_stack_fixture import host_env, packaged, planned, registry, scoring
from senselab_core.kernel.declare import BackendParams, Registry
from senselab_core.runtime import call as runtime
from senselab_core.runtime.call import TaskCall
from senselab_core.runtime.catalogue import Catalogue, backend_params_digest
from senselab_core.runtime.datasets import from_mapping
from senselab_core.runtime.execution import warm
from senselab_core.runtime.execution.events import read_events
from senselab_core.runtime.execution.nodes import node_class, node_inputs, plan_config
from senselab_core.runtime.execution.portable import JOB
from senselab_core.runtime.execution.providers import Loader, SenselabHost
from senselab_core.runtime.execution.run import start
from senselab_core.runtime.planner import one_node_graph, plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.pools import NEVER_IDLE, POOL_PROFILE, entry_contexts, served
from senselab_core.vendor.pydra.utils.identity import task_record
from senselab_core.vendor.pydra.workers.pool.faults import attached
from senselab_core.vendor.pydra.workers.pool.fit import MeasuredFit
from senselab_core.vendor.pydra.workers.pool.pool import WarmPool

TASK = scoring("warm_batch_test.score")
BACKEND = "backends.batch_backend_fixture"
BATCH = POOL_PROFILE.pool.quantum_items
"""The batch every batched call here is declared, the most one ticket of `POOL_PROFILE` holds."""
HOST_LOCK = "3" * 64
"""The lock digest of the fixture stack's host env (`pool_stack_fixture.host_env`)."""
RUN = {
    "backend": "dsp",
    "backend_version": "1",
    "model": None,
    "env_lock": HOST_LOCK,
    "device": "cpu",
    "backend_params": backend_params_digest(BackendParams()),
    "sha": "e" * 40,
    "job": "1",
    "verdict": "pass",
}
"""A passing batch-invariance run of the fixture backend `dsp`, in its host env on `cpu`, with no model."""
CHANGED = {
    "backend": "other",
    "backend_version": "2",
    "model": "f" * 40,
    "env_lock": "4" * 64,
    "device": "cuda",
    "backend_params": "5" * 64,
}
"""Another value of each field the gate matches."""


def _catalogue(*runs: Mapping[str, object]) -> Catalogue:
    return Catalogue.model_validate({"entries": [], "batch_invariance": list(runs)})


EVIDENCE = _catalogue(RUN)
"""A catalogue holding the batch-invariance run of the backend `dsp` as it runs here."""
TWO_CLASSES = ExecutionProfile.load(
    "laptop",
    {
        "devices": ["cpu"],
        "resource_classes": {
            "cpu": {"device": "cpu", "mem_bytes": 2**30, "max_workers": 1},
            "cpu:big": {"device": "cpu", "mem_bytes": 2**31, "max_workers": 1},
        },
        "pool": {
            "poll_s": 0.05,
            "first_poll_s": 0.05,
            "quantum_items": BATCH,
            "quantum_s": 60,
            "idle_polls": NEVER_IDLE,
        },
        "lease": {"stale_after_s": 4.0, "renew_fraction": 0.2, "attribute_delay_s": 0, "wait_s": 10.0},
        "faults": {"infrastructure_replacements": 2},
    },
)
"""A small and a big CPU class, the small one first in the ladder."""


def _keyed(found: Registry) -> Registry:
    """Return `found` with its backend keyed by its formation, `single` (I-3)."""
    keyed = Registry()
    for task in found.tasks():
        keyed.add_task(task)
        for backend in found.backends(task.name):
            keyed.add_backend(
                backend.model_copy(update={"batch_invariant": False, "output_affecting": ("batch_formation",)})
            )
    return keyed


@pytest.fixture
def planted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the fixture backend's loads, request sizes and planted load faults at files under `tmp_path`.

    Every batched call is declared `BATCH` jobs (pydra's `MeasuredFit` with a site batch), so no measurement decides.
    """
    for name, file in (("LOADS", "loads"), ("SIZES", "sizes"), ("OOM_LOADS", "oom"), ("INFRA", "infra")):
        monkeypatch.setenv(f"SENSELAB_TEST_{name}", str(tmp_path / file))
    init = MeasuredFit.__init__

    def declared(fit: MeasuredFit, calibration: Any, headroom: float, batch: int | None = None) -> None:  # noqa: ANN401
        init(fit, calibration, headroom, BATCH)

    monkeypatch.setattr(MeasuredFit, "__init__", declared)
    return tmp_path


@pytest.fixture
def submitted(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Every pool job submitted to a pool, in order."""
    jobs: list[Any] = []
    original = WarmPool.submit

    def recorded(pool: WarmPool, given: Sequence[Any]) -> object:
        jobs.extend(given)
        return original(pool, given)

    monkeypatch.setattr(WarmPool, "submit", recorded)
    return jobs


def _lines(path: Path) -> list[str]:
    return path.read_text().split() if path.exists() else []


@contextlib.contextmanager
def _run(
    tmp_path: Path,
    texts: Sequence[str],
    *,
    catalogue: Catalogue | None = EVIDENCE,
    found: Registry | None = None,
    profile: ExecutionProfile = POOL_PROFILE,
) -> Iterator[Any]:
    """Run `texts` through the fixture backend on a served session; yield the run, its session still open."""
    found = found or registry(TASK, worker=BACKEND)
    with packaged(found, tmp_path / "cache", catalogue), served(tmp_path, profile) as (session, pool):
        if profile is TWO_CLASSES:
            pool.serve("cpu:big")
        placed, values = planned(TASK, profile, list(texts))
        run = start(placed, session, values=values)
        assert run.wait(timeout=180).done
        yield run


def _batched(jobs: list[object]) -> set[bool]:
    return {type(j.task)._batched is not None for j in jobs}  # type: ignore[attr-defined]


def _values(run: Any) -> dict[str, str]:  # noqa: ANN401 - a Run
    """Return each record's `value`, by record."""
    return {str(record): str(given.outputs["value"]) for record, given in run.results()}


def _kinds(run: Any) -> list[str]:  # noqa: ANN401 - a Run
    return sorted(e.kind for e in read_events(run.run_dir) if e.kind in {"finished", "cache_hit", "failed"})


@pytest.mark.contract
def test_invariant_backend_submits_batched_class(tmp_path: Path, planted: Path, submitted: list[Any]) -> None:
    """A batch-invariant backend with a batch-invariance run is submitted through the batched class and batched."""
    with _run(tmp_path, [f"t{i}" for i in range(BATCH)]) as run:
        assert _batched(submitted) == {True}
        assert sorted(_values(run).values()) == sorted(f"t{i}" for i in range(BATCH))
    assert max(map(int, _lines(planted / "sizes"))) > 1


@pytest.mark.contract
def test_keyed_backend_one_job_per_request(tmp_path: Path, planted: Path, submitted: list[Any]) -> None:
    """A backend that is not batch-invariant takes one job per request, despite its evidence."""
    found = _keyed(registry(TASK, worker=BACKEND))
    with _run(tmp_path, [f"t{i}" for i in range(BATCH)], found=found) as run:
        assert _batched(submitted) == {False}
        assert sorted(_values(run).values()) == sorted(f"t{i}" for i in range(BATCH))
    assert set(_lines(planted / "sizes")) == {"1"}


@pytest.mark.contract
def test_backend_without_invariance_evidence_unbatched(tmp_path: Path, planted: Path, submitted: list[Any]) -> None:
    """A batch-invariant backend with no batch-invariance run goes through the unbatched class, one job per request."""
    with _run(tmp_path, [f"t{i}" for i in range(BATCH)], catalogue=None):
        assert _batched(submitted) == {False}
    assert set(_lines(planted / "sizes")) == {"1"}


@pytest.mark.contract
def test_batched_outputs_equal_single_outputs(tmp_path: Path, planted: Path) -> None:
    """64 jobs give the same outputs, in record order, batched as one at a time."""
    texts = [f"t{i}" for i in range(64)]
    with _run(tmp_path / "single", texts, catalogue=None) as run:
        single = _values(run)
    with _run(tmp_path / "batched", texts) as run:
        batched = _values(run)
    assert batched == single
    assert sorted(batched.values()) == sorted(texts)
    assert max(map(int, _lines(planted / "sizes"))) > 1


@pytest.mark.contract
def test_records_with_and_without_an_optional_input_share_a_batched_call(tmp_path: Path, planted: Path) -> None:
    """Jobs that give an optional input and jobs that leave it out go to the worker in one request."""
    task = TASK.model_copy(update={"inputs": {"text": "json", "note": "json"}, "optional": ("note",)})
    rows = {f"r{i}": {"text": f"t{i}"} | ({"note": "x"} if i % 2 else {}) for i in range(BATCH)}
    with packaged(registry(task, worker=BACKEND), tmp_path / "cache", EVIDENCE), served(tmp_path) as (session, _):
        call = TaskCall.model_validate({"task": task.name, "inputs": {}})
        graph = one_node_graph(call, runtime.packaged().registry, every_port=True)
        run = start(plan(graph, from_mapping(rows), execution=POOL_PROFILE), session)
        assert run.wait(timeout=180).done
        assert sorted(_values(run).values()) == sorted(f"{r['text']}{r.get('note', '')}" for r in rows.values())
        batches = [c["pool"]["batch"] for c in entry_contexts(run)]
    assert all(b["batched"] for b in batches) and {b["size"] for b in batches} == {BATCH}


@pytest.mark.contract
def test_resource_fault_at_load_not_bisected(tmp_path: Path, planted: Path) -> None:
    """A batched call whose load runs out of memory is not split: one load fails, the big class loads once."""
    (planted / "oom").write_text("1")
    with _run(tmp_path, [f"t{i}" for i in range(BATCH)], profile=TWO_CLASSES) as run:
        assert sorted(_values(run).values()) == sorted(f"t{i}" for i in range(BATCH))
    assert len(_lines(planted / "loads")) == 2


@pytest.mark.contract
def test_mixed_content_and_oom_request_resends_resource_items(tmp_path: Path, planted: Path) -> None:
    """A request where one item is a content fault and the rest ran out of memory resends the rest without it."""
    with _run(tmp_path, ["fail", "a", "b", "c"]) as run:
        assert _kinds(run) == ["failed", "finished", "finished", "finished"]
        assert sorted(v for _, g in run.results() if (v := getattr(g, "outputs", {}).get("value"))) == ["a", "b", "c"]
    assert max(map(int, _lines(planted / "sizes"))) > 1


@pytest.mark.contract
def test_batched_call_notes_run_facts_per_job(tmp_path: Path, planted: Path) -> None:
    """Each job of a batched call has its own entry, its context holding its own run facts and its place in the call."""
    with _run(tmp_path, [f"t{i}" for i in range(BATCH)]) as run:
        contexts = entry_contexts(run)
    outputs = {c[JOB]["output"] for c in contexts}
    assert len(contexts) == BATCH and len(outputs) == BATCH and None not in outputs
    batches = [c["pool"]["batch"] for c in contexts]
    assert all(b["batched"] for b in batches) and max(b["size"] for b in batches) > 1


@pytest.mark.contract
@pytest.mark.parametrize(("fault", "kind"), [("gap", "policy"), ("infrastructure", "infrastructure")])
def test_batched_item_fault_is_classified_as_unbatched(
    tmp_path: Path, planted: Path, submitted: list[Any], fault: str, kind: str
) -> None:
    """A failed item of a batched call carries the record `classify` gives the same job run alone.

    An input gap is a `policy` gap, an infrastructure answer an infrastructure fault.
    """
    with _run(tmp_path, ["a", "b"]):
        pass
    carried = [j.task.carried for j in submitted]
    if fault == "gap":
        carried[0] = replace(carried[0], inputs=dict.fromkeys(carried[0].inputs, tmp_path / "missing"))
    else:
        (planted / "infra").write_text("")
    host = SenselabHost()
    model = host.load(submitted[0].task.worker, None)
    try:
        elements = warm.call_nodes(model, carried)
        with pytest.raises(warm.ItemFailed) as alone:
            warm.call_node(model, carried[0])
    finally:
        host.close(model)
    record = attached(elements[0])
    assert record is not None and record.kind == kind
    assert record == warm.classify(alone.value, "call")


@pytest.mark.logic
@pytest.mark.parametrize("field", [None, *CHANGED])
def test_evidence_batches_only_the_configuration_it_measured(tmp_path: Path, field: str | None) -> None:
    """The backend is batched only when its label, version, model, env lock and device all match a passing run."""
    found = registry(TASK, worker=BACKEND)
    [backend] = found.backends(TASK.name)
    run = RUN if field is None else {**RUN, field: CHANGED[field]}
    with packaged(found, tmp_path / "cache", _catalogue(run)):
        loader = Loader(backend, host_env(backend, POOL_PROFILE, "cpu"), None, "cpu", POOL_PROFILE)
        assert warm.batched(loader, BackendParams()) is (field is None)


class _Beam(BackendParams):
    beam: int = 1


@pytest.mark.logic
def test_a_changed_backend_param_runs_unbatched(tmp_path: Path) -> None:
    """Evidence measured at one value of a backend param batches the jobs sent at it, and no job sent at another."""
    found = registry(TASK, worker=BACKEND)
    [backend] = found.backends(TASK.name)
    with packaged(found, tmp_path / "cache", _catalogue({**RUN, "backend_params": backend_params_digest(_Beam())})):
        loader = Loader(backend, host_env(backend, POOL_PROFILE, "cpu"), None, "cpu", POOL_PROFILE)
        assert warm.batched(loader, _Beam()) and not warm.batched(loader, _Beam(beam=2))


@pytest.mark.logic
def test_workers_per_device_reaches_worker_class() -> None:
    """A resource class's `workers_per_device` is its pydra worker class's."""
    profile = ExecutionProfile.load("laptop", {"resource_classes": {"cpu": {"workers_per_device": 3}}})
    [cpu] = [c for c in warm.worker_classes(profile) if c.name == "cpu"]
    assert cpu.workers_per_device == 3


@pytest.mark.logic
def test_batched_node_record_holds_no_py_digest(tmp_path: Path) -> None:
    """The compiled node's class declares its batched call; its record names it by code digest, never `py@1`."""
    with packaged(registry(TASK, worker=BACKEND), tmp_path / "cache", EVIDENCE):
        placed, _ = planned(TASK, POOL_PROFILE, ["a"])
        given = node_inputs(placed, "a", plan_config(placed).identity_policy)
        cls = node_class(placed, "a", given)
    assert cls._batched is not None and cls.senselab_unbatched._batched is None
    record = task_record(cls(**given.given(), in_text=None))
    assert record["task"]["batched"].startswith("code@1:")
    assert "py@1:" not in json.dumps(record)
