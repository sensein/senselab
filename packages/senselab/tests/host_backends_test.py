"""Every packaged backend of senselab's own environment, called as a user calls it: the real worker on its stub model.

The backends are read from the packaged registry, so a new one is covered by being declared.
"""

import contextlib
import importlib
import operator
import platform
import sys
from collections.abc import Iterator
from types import ModuleType
from typing import Any

import pytest
from senselab._api.call import callable_names
from senselab._api.packaged import register
from senselab_core.kernel._base import thawed
from senselab_core.kernel.dataset_profile import DatasetProfile
from senselab_core.kernel.declare import BackendSpec, Registry, TaskParams, TaskSpec, backend_label
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.results import Output
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.contracts import SLICE_PROBES, contract_items, probe_params
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.pools import served
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

DECLARED = Registry()
register(DECLARED)
HOSTED = [(t, b) for t in DECLARED.tasks() for b in DECLARED.backends(t.name) if b.env.kind == "host"]
"""Each backend that runs in senselab's own environment, with its task."""


def _this_interpreter(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
    return EnvHandle(
        python=source_tree_python(),
        python_version=platform.python_version(),
        lock_sha="1" * 64,
        wheel_set="2" * 64,
        torch_index=None,
    )


def _on_stub(backend: BackendSpec, given: list[dict[str, Any]]) -> ModuleType:
    """Return a module of `backend`'s own `handle` whose `load` gives its stub; `given` takes each item's inputs."""
    module = ModuleType(f"on_stub_{backend.task}_{backend.name}".replace(".", "_").replace("-", "_"))
    worker = importlib.import_module(backend.worker)

    def handle(state: object, items: list[dict[str, Any]], params: dict[str, Any]) -> object:
        given.extend(dict(item["inputs"]) for item in items)
        return worker.handle(state, items, params)

    vars(module).update(load=lambda init: worker.load(thawed(backend.load_stub)), handle=handle)
    return module


@pytest.fixture(scope="module", autouse=True)
def pool(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Calls and runs of this module go to one pool, served in this process."""
    root = tmp_path_factory.mktemp("hosted")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SENSELAB_CACHE", str(root / "cache"))
        with served(root / "pool") as (session, _), sl.use(pool=session, execution=session.profile):
            yield


@contextlib.contextmanager
def _hosting(task: TaskSpec, backend: BackendSpec) -> Iterator[list[dict[str, Any]]]:
    """Make `backend`, on its stub, the one backend the runtime reads; yield the inputs its worker is given, by item."""
    given: list[dict[str, Any]] = []
    module = _on_stub(backend, given)
    declared = {name: getattr(backend, name) for name in BackendSpec.model_fields}
    unmodeled = {"models": (), "companions": (), "precision": {}, "recorded_precision": False, "devices": ("cpu",)}
    registry = Registry()
    registry.add_task(task)
    registry.add_backend(BackendSpec(**{**declared, **unmodeled, "worker": module.__name__}))
    catalogue = Catalogue.load("format: catalogue@2.0\nentries: []\n")
    previous = use_packaged(Packaged(catalogue, _this_interpreter, registry, mit_lock_records))
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setitem(sys.modules, module.__name__, module)
            yield given
    finally:
        use_packaged(previous)


def _held(value: Any) -> Any:  # noqa: ANN401 - a wire form or a list of them
    return [_held(v) for v in value] if isinstance(value, list) else from_wire_form(value)


def _profile(task: TaskSpec, params: TaskParams) -> DatasetProfile | None:
    """Return a dataset profile of a sample of each slice `task` reads under `params`; None when it reads none."""
    values: dict[str, Any] = {}
    for declared, name in zip(task.profile_slices, task.resolved_slices(params.model_dump()), strict=True):
        *path, last = name.removeprefix("dataset.").split(".")
        held = values
        for part in path:
            held = held.setdefault(part, {})
        held[last] = SLICE_PROBES[declared]
    return DatasetProfile(name="probed", **values) if values else None


@pytest.mark.contract
@pytest.mark.parametrize(("task", "backend"), HOSTED, ids=[backend_label(DECLARED, b) for _, b in HOSTED])
def test_a_host_backend_answers_a_direct_call_and_a_run(task: TaskSpec, backend: BackendSpec) -> None:
    """The backend's own worker reads what a user passes, directly and over a dataset, and gives every output.

    A task that reads a dataset profile is run over a dataset alone, as a direct call takes no profile.
    """
    params = probe_params(task)
    configured = operator.attrgetter(callable_names(task)[0])(sl).from_mapping(params=params.model_dump())
    direct, mapped = (
        {port: _held(value) for port, value in item["inputs"].items()}
        for item in contract_items(task, ("a", "b"), backend)
    )
    first, *others = task.inputs
    profile = _profile(task, params)
    with _hosting(task, backend) as given:
        if profile is None:
            assert set(configured(**direct).outputs) == set(task.outputs)
        rows = sl.Dataset.from_mapping({"p01": {first: mapped[first]}})
        [(_, output)] = sl.run(configured, rows, inputs={p: mapped[p] for p in others}, dataset_profile=profile)
    assert isinstance(output, Output), output
    assert set(output.outputs) == set(task.outputs)
    passed = [mapped] if profile else [direct, mapped]
    assert [{p: type(v) for p, v in read.items()} for read in given] == [
        {p: type(v) for p, v in inputs.items()} for inputs in passed
    ]
