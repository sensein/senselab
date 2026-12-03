"""The vendored pydra runs under its own name: a user's top-level ``pydra`` is never imported; its strings resolve."""

import inspect
import json
import os
import platform
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from packaging.requirements import Requirement
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.declare import BackendSpec, Env, Registry, TaskParams, TaskSpec
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.kernel.license import License
from senselab_core.runtime.call import Packaged, RunConfig, bind_input, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution import runner
from senselab_core.runtime.execution.events import EventLog
from senselab_core.runtime.licenses import license_record
from senselab_core.runtime.planner import plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.pools import POOL_PROFILE, served

pytestmark = pytest.mark.contract

ROOT = "senselab_core.vendor.pydra"
python = pytest.importorskip(f"{ROOT}.compose.python")
absent = pytest.importorskip(f"{ROOT}.engine.absent")
lease = pytest.importorskip(f"{ROOT}.engine.lease")
hashing = pytest.importorskip(f"{ROOT}.utils.hash")
general = pytest.importorskip(f"{ROOT}.utils.general")
messenger = pytest.importorskip(f"{ROOT}.utils.messenger")
substrate = pytest.importorskip(f"{ROOT}.workers.pool.substrate")
workers = pytest.importorskip(f"{ROOT}.workers.base")
environments = pytest.importorskip(f"{ROOT}.environments.base")
slurm = pytest.importorskip(f"{ROOT}.workers.slurm")
sge = pytest.importorskip(f"{ROOT}.workers.sge")

SCORE = TaskSpec(
    name="vendored_pydra_runs_test.score",
    version="1",
    kind="transform",
    inputs={"text": "json"},
    outputs={"value": "sha256"},
    params=TaskParams,
)
REGISTRY = Registry()
REGISTRY.add_task(SCORE)
REGISTRY.add_backend(
    BackendSpec(
        task=SCORE.name,
        name="score",
        version="1",
        stack="dsp",
        env=Env.host(),
        devices=("cpu",),
        batch_invariant=True,
        worker="backends.sizes_backend_fixture",
        load_stub={},
    )
)


def _license() -> License:
    return license_record("MIT", source="lock", verified={"date": "2026-11-02", "how": "pep639"}, gated=False)


def _this_interpreter(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
    return EnvHandle(
        python=source_tree_python(),
        python_version=platform.python_version(),
        lock_sha="1" * 64,
        wheel_set="2" * 64,
        torch_index=None,
    )


@pytest.fixture
def decoy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A top-level ``pydra`` that raises on import, first on this process's path and on its children's."""
    root = tmp_path / "decoy"
    (root / "pydra").mkdir(parents=True)
    (root / "pydra" / "__init__.py").write_text("raise ImportError('the decoy pydra was imported')\n")
    monkeypatch.syspath_prepend(str(root))
    existing = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", str(root) if not existing else f"{root}{os.pathsep}{existing}")
    monkeypatch.delitem(sys.modules, "pydra", raising=False)
    yield root
    assert "pydra" not in sys.modules


@pytest.fixture
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The runner reads this module's registry and opens every env as this interpreter; cache here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    previous = use_packaged(
        Packaged(
            Catalogue.load("format: catalogue@2.0\nentries: []\n"),
            _this_interpreter,
            REGISTRY,
            lambda _: {"pkg": _license()},
        )
    )
    yield
    use_packaged(previous)


def test_run_with_a_decoy_top_level_pydra_on_the_path(tmp_path: Path, decoy: Path, packaged: None) -> None:  # noqa: ARG001 - fixtures
    """A pool run completes with a top-level ``pydra`` that raises on import first on every path."""
    graph = Graph(
        inputs={"text": "list[json]"},
        nodes=(TaskNode(id="a", task=SCORE.name, task_version="1"),),
        edges=(Edge(source="input.text", target="a.text", kind="map"),),
    )
    rows = ["one", "two"]
    records = [Record(id=f"r{i}", inputs={"text": ValueInput(value=v)}) for i, v in enumerate(rows)]
    placed = plan(graph, RecordSet(records), config=RunConfig(), execution=POOL_PROFILE)
    values = {bind_input("x", "json", v)[0]: v for v in rows}
    with served(tmp_path / "pool") as (session, _):
        status = runner.PydraRunner(profile=POOL_PROFILE, work_dir=tmp_path / "work").run_plan(
            placed, session, values=values, events=EventLog(tmp_path / "run", "a1", 1)
        )
    assert status.done and len(status.results["a"]) == len(rows)
    assert all(r.failure is None for r in status.results["a"])


def test_vendored_engine_is_unversioned() -> None:
    """The engine's modules carry no identity under their vendored name; senselab's own and pydra's tasks do."""
    assert hashing.is_unversioned(ROOT)
    assert hashing.is_unversioned(f"{ROOT}.engine.job")
    assert not hashing.is_unversioned(f"{ROOT}.tasks.common")
    assert not hashing.is_unversioned("senselab_core.runtime.call")
    assert hashing.LIBRARY_PACKAGES == (ROOT,)


def _plus_one(x: int) -> int:
    return x + 1


def test_record_names_no_senselab_distribution() -> None:
    """A task's identity record reaches no senselab distribution through the vendored engine."""
    record = json.dumps(
        pytest.importorskip(f"{ROOT}.utils.identity").task_record(
            python.define(_plus_one, version="1", name="PlusOne")(x=1)
        )
    )
    assert "senselab" not in record


def test_the_engine_declares_its_identity_from_the_record() -> None:
    """The engine-identity hook reads the copy's version, commit and requirements as SOURCE.json records them."""
    context = pytest.importorskip(f"{ROOT}.engine.context")
    record = json.loads((Path(general.__file__).parents[1] / "SOURCE.json").read_text())
    context.clear_caches()
    assert context.engine_identity() == {
        "version": record["version"],
        "commit": record["commit"],
        "requires": record["dependencies"],
    }


def test_context_names_the_engine_as_pydra_at_its_recorded_commit() -> None:
    """The context records the engine as pydra at its commit, its recorded dependencies' closure, no senselab entry."""
    context = pytest.importorskip(f"{ROOT}.engine.context")
    record = json.loads((Path(general.__file__).parents[1] / "SOURCE.json").read_text())
    task = python.define(_plus_one, version="1", name="PlusOne")(x=1)
    modules = context.reached_modules(task)
    assert modules and all(m.startswith(f"{ROOT}.") for m in modules)
    versions = context.package_versions(modules)
    installed = {
        n
        for n in (context._normalise(Requirement(r).name) for r in record["dependencies"])
        if n in context._distributions()
    }
    closure = installed | {d for n in installed for d in context._requirements(n)}
    assert versions == {
        "pydra": f"{record['version']}@{record['commit']}",
        **{n: context._distributions()[n].identity for n in closure},
    }
    assert {"attrs", "cloudpickle", "platformdirs"} <= set(versions)
    assert not [n for n in versions if n.startswith("senselab")]


def test_a_dependency_upgrade_gives_a_new_context(monkeypatch: pytest.MonkeyPatch) -> None:
    """Another installed version of a recorded dependency changes the engine's recorded identities."""
    context = pytest.importorskip(f"{ROOT}.engine.context")
    modules = context.reached_modules(python.define(_plus_one, version="1", name="PlusOne")(x=1))
    before = context.package_versions(modules)
    found = dict(context._distributions())
    old = found["cloudpickle"]
    found["cloudpickle"] = type(old)(
        name=old.name, version="99.0", requires=old.requires, direct=old.direct, dist=old.dist
    )
    monkeypatch.setattr(context, "_distributions", lambda: found)
    after = context.package_versions(modules)
    assert after["cloudpickle"] != before["cloudpickle"] and after["pydra"] == before["pydra"]


@pytest.mark.parametrize("installed", [None, "1.0.0", "1.1.0"])
def test_another_pydra_beside_the_engine_makes_the_context_unknown(
    monkeypatch: pytest.MonkeyPatch, installed: str | None
) -> None:
    """Another pydra beside the engine (installed 1.0.0 or 1.1.0, or unowned) is unknown: no stale reuse."""
    context = pytest.importorskip(f"{ROOT}.engine.context")
    modules = context.reached_modules(python.define(_plus_one, version="1", name="PlusOne")(x=1))
    found = dict(context._distributions())
    if installed is not None:
        model = found["cloudpickle"]
        found["pydra"] = type(model)(name="pydra", version=installed, requires=[], direct=None, dist=model.dist)
    monkeypatch.setattr(context, "_distributions", lambda: found)
    owned = context._owners
    monkeypatch.setattr(context, "_owners", lambda m: (["pydra"] if installed else None) if m == "pydra" else owned(m))
    versions = context.package_versions({*modules, "pydra"})
    assert versions["pydra"] is None
    assert versions["cloudpickle"] == found["cloudpickle"].identity


def test_task_type_and_plugin_names_resolve_under_the_vendored_root() -> None:
    """A task's type, a worker's and an environment's plugin names are read from their vendored module paths."""
    task = python.define(_plus_one, version="1", name="PlusOne")
    assert task._task_type() == "python"
    assert workers.Worker.plugin("debug").plugin_name() == "debug"
    assert environments.Environment.plugin("native").plugin_name() == "native"
    assert general.get_plugin_classes.__module__ == f"{ROOT}.utils.general"


def test_worker_plugins_are_discovered() -> None:
    """Worker discovery finds the vendored workers and skips the pool package."""
    found = workers.Worker.available_plugins()
    assert {"cf", "debug", "slurm", "sge"} <= set(found)
    assert all(cls.__module__.startswith(f"{ROOT}.workers.") for cls in found.values())
    assert "pool" not in found


def test_pool_worker_starts_by_the_vendored_module_path(tmp_path: Path) -> None:
    """A substrate starts a pool worker as ``python -m senselab_core.vendor.pydra.workers.pool.worker``."""
    at = substrate.Attachment(root=tmp_path, settings=tmp_path / "settings.json")
    argv = substrate.worker_argv("python", at, SimpleNamespace(name="cpu"), "t")
    assert argv[1:3] == ["-m", f"{ROOT}.workers.pool.worker"]


def test_slurm_and_sge_scripts_import_from_the_vendored_root(tmp_path: Path) -> None:
    """The Slurm batch script runs a job by the vendored module path; the array scripts' code text does too."""
    job = SimpleNamespace(cache_root=tmp_path, uid="u1")
    script_dir = tmp_path / "slurm_scripts" / "u1"
    script_dir.mkdir(parents=True)
    (script_dir / "_job.pklz").write_bytes(b"job")
    _, batchscript = slurm.SlurmWorker._prepare_runscripts(SimpleNamespace(plugin_name=lambda: "slurm"), job)
    text = batchscript.read_text()
    assert f"from {ROOT}.engine.job import load_and_run" in text and "from pydra." not in text
    for method in (slurm.SlurmWorker._submit_array, sge.SgeWorker._run_array):
        source = inspect.getsource(method)
        assert f"from {ROOT}.engine.job import load_and_run" in source and "from pydra." not in source


def test_lease_beater_starts_under_the_vendored_root(decoy: Path) -> None:  # noqa: ARG001 - the decoy is on the path
    """The lease beater is a child started by the vendored module path; it starts with the decoy first on its path."""
    client = lease.BeaterClient(startup_timeout=60.0)
    try:
        assert f"from {ROOT}.engine.lease import _beater_main" in client.process.args[3]
        assert client.dead is None
    finally:
        client.close()


def test_package_data_is_found() -> None:
    """The vendored schema is read as package data of the vendored root."""
    assert messenger.pydra_context()


def test_records_name_the_vendored_module_path() -> None:
    """A type digest names a pydra class by its vendored module path, so it differs from a plain pydra's."""
    located = b"".join(hashing.bytes_repr_type(absent.Absent, hashing.Cache()))
    assert f"{ROOT}.engine.absent.Absent".encode() in located
    assert b"pydra.engine.absent.Absent" in located.replace(f"{ROOT}.".encode(), b"pydra.")
