"""A packaged backend's own worker on its stub model, as the one backend the runtime reads, run in this process."""

import contextlib
import importlib
import platform
import sys
from collections.abc import Iterator
from types import ModuleType
from typing import Any

import pytest
from senselab_core.kernel._base import thawed
from senselab_core.kernel.declare import BackendSpec, Env, Registry, TaskSpec
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.workers import mit_lock_records

UNMODELED = {
    "models": (),
    "companions": (),
    "precision": {},
    "recorded_precision": False,
    "embedding_purpose": "not-known",
    "devices": ("cpu",),
    "env": Env.host(),
    "worker_sources": {},
}
"""What a backend declares once its stub takes the place of its models and it runs in this process."""


def _this_interpreter(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
    return EnvHandle(
        python=source_tree_python(),
        python_version=platform.python_version(),
        lock_sha="1" * 64,
        wheel_set="2" * 64,
        torch_index=None,
    )


def held(value: Any) -> Any:  # noqa: ANN401 - a wire form or a list of them
    """Return the value of a wire form, or of each in a list."""
    return [held(v) for v in value] if isinstance(value, list) else from_wire_form(value)


def _wired(value: Any) -> Any:  # noqa: ANN401 - a kernel value or a list of them
    return [_wired(v) for v in value] if isinstance(value, list) else wire_form(value)


def _on_stub(backend: BackendSpec, given: list[dict[str, Any]]) -> ModuleType:
    """Return a module of `backend`'s own `handle` whose `load` gives its stub; `given` takes each item's inputs.

    A worker of an env of its own is given wire forms, as it is there.
    """
    module = ModuleType(f"on_stub_{backend.task}_{backend.name}".replace(".", "_").replace("-", "_"))
    worker = importlib.import_module(backend.worker)

    def handle(state: object, items: list[dict[str, Any]], params: dict[str, Any]) -> object:
        given.extend(dict(item["inputs"]) for item in items)
        if backend.env.kind != "host":
            items = [{**item, "inputs": {p: _wired(v) for p, v in item["inputs"].items()}} for item in items]
        return worker.handle(state, items, params)

    vars(module).update(load=lambda init: worker.load(thawed(backend.load_stub)), handle=handle)
    return module


@contextlib.contextmanager
def hosting(task: TaskSpec, backend: BackendSpec) -> Iterator[list[dict[str, Any]]]:
    """Make `backend`, on its stub, the one backend the runtime reads; yield the inputs its worker is given, by item."""
    given: list[dict[str, Any]] = []
    module = _on_stub(backend, given)
    declared = {name: getattr(backend, name) for name in BackendSpec.model_fields}
    registry = Registry()
    registry.add_task(task)
    registry.add_backend(BackendSpec(**{**declared, **UNMODELED, "worker": module.__name__}))
    catalogue = Catalogue.load("format: catalogue@2.0\nentries: []\n")
    previous = use_packaged(Packaged(catalogue, _this_interpreter, registry, mit_lock_records))
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setitem(sys.modules, module.__name__, module)
            yield given
    finally:
        use_packaged(previous)
