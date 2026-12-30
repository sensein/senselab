"""Runs with stub workers in this process, on a store and a cache of their own."""

import contextlib
from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest
from api_test import _this_interpreter
from senselab._api.packaged import CATALOGUE
from senselab_core.kernel.declare import REGISTRY, Env, Registry
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.workers import mit_lock_records

import senselab as sl


@contextlib.contextmanager
def stubbed(stubs: Mapping[tuple[str, str], str], folder: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run each task and backend of `stubs` on the worker it names, with the store and the cache in `folder`."""
    monkeypatch.setenv("SENSELAB_CACHE", str(folder / "cache"))
    registry = Registry()
    for task in REGISTRY.tasks():
        registry.add_task(task)
        for backend in REGISTRY.backends(task.name):
            worker = stubs.get((task.name, backend.name))
            hosted: dict[str, object] = {"env": Env.host(), "worker": worker, "worker_sources": {}}
            registry.add_backend(type(backend)(**{**dict(backend), **hosted}) if worker else backend)
    previous = use_packaged(Packaged(CATALOGUE, _this_interpreter, registry, mit_lock_records))
    profile = ExecutionProfile.load(
        "laptop", {"devices": ["cpu"], "stack_preferences": {task: [name] for task, name in stubs}}
    )
    try:
        with sl.use(execution=profile, store=folder / "store"):
            yield
    finally:
        use_packaged(previous)
