"""What the tests of function pipelines share: stand-ins for tools that need a model, recordings, and what a run did."""

import contextlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import clocked_stand_in_fixture
import numpy
import pytest
import soundfile
from api_test import _this_interpreter
from long_enough_fixture import BACKEND, LONG_ENOUGH
from pydantic import create_model
from senselab._api.packaged import CATALOGUE
from senselab_core.kernel.declare import REGISTRY, Env, Registry
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.execution import warm
from senselab_core.runtime.execution.results import ResultSet
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.pools import served
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

HOST = {"env": Env.host(), "worker_sources": {}, "devices": ("cpu",), "precision": {"cpu": "float32"}, "varies": ()}


@pytest.fixture
def stand_in(tmp_path: Path) -> Iterator[None]:
    """Run `audio.diarize` on the stub of its default model, and `test.long_enough`, with a store of their own."""
    diarize = {**HOST, "worker": "canned_diarize_fixture"}
    registry = with_backends(lambda task: diarize if task == "audio.diarize" else None)
    with packaged_as(registry), on_this_computer(tmp_path / "store"):
        yield


@pytest.fixture
def names_heard(tmp_path: Path) -> Iterator[None]:
    """Run speech recognition and the search for names on `names_heard_fixture`, and every other tool as it is."""
    stood = {**HOST, "worker": "names_heard_fixture", "server": None, "supports": {}, "load_stub": {}}
    changed = ("audio.speech_to_text", "text.pii_spans")
    with packaged_as(with_backends(lambda task: stood if task in changed else None)):
        with on_this_computer(tmp_path / "store"):
            yield


@pytest.fixture
def every_step(tmp_path: Path) -> Iterator[None]:
    """Run every tool on a stand-in that gives a sample of each output, in a pool of this process."""

    def stood(task: str) -> dict[str, Any]:
        more: dict[str, Any] = {"exclusive": (bool, True)} if task == "audio.diarize" else {}
        params = create_model("Params", __base__=clocked_stand_in_fixture.StandIn, task=(str, task), **more)
        given = {"worker": clocked_stand_in_fixture.__name__, "params": params, "server": None, "supports": {}}
        return {**HOST, **given, "offers": None, "load_stub": {}}

    with packaged_as(with_backends(stood)), served(tmp_path / "pool") as (session, _):
        with sl.use(execution=session.profile, pool=session):
            yield


def with_backends(changed: Callable[[str], dict[str, Any] | None]) -> Registry:
    """Return the packaged tools and `test.long_enough`; what `changed` gives for a tool is changed in its backends."""
    registry = Registry()
    for task in REGISTRY.tasks():
        registry.add_task(task)
        for backend in REGISTRY.backends(task.name):
            registry.add_backend(type(backend)(**{**dict(backend), **(changed(task.name) or {})}))
    registry.add_task(LONG_ENOUGH)
    registry.add_backend(BACKEND)
    return registry


@contextlib.contextmanager
def packaged_as(registry: Registry) -> Iterator[None]:
    """Read the tools of `registry`, in this interpreter."""
    previous = use_packaged(Packaged(CATALOGUE, _this_interpreter, registry, mit_lock_records))
    try:
        yield
    finally:
        warm.close_default_sessions()
        use_packaged(previous)


@contextlib.contextmanager
def on_this_computer(store: Path) -> Iterator[None]:
    """Run on the CPU, with a store of its own."""
    with sl.use(execution=ExecutionProfile.load("laptop", {"devices": ["cpu"]}), store=store):
        yield


def recording(path: Path, channels: int = 1, rate: int = 16_000, seconds: int = 2) -> Path:
    """Write a recording of tones to `path`, one tone for each channel, and return the path."""
    times = numpy.arange(rate * seconds) / rate
    data = numpy.stack([0.3 * numpy.sin(2 * numpy.pi * (200 + 70 * c) * times) for c in range(channels)], axis=1)
    path.parent.mkdir(exist_ok=True)
    soundfile.write(path, data.astype(numpy.float32), rate, subtype="FLOAT")
    return path


def keys(results: ResultSet) -> dict[tuple[str, tuple[int, ...]], str]:
    """Return the checksum of each job of the run, by step and element."""
    assert results.run is not None
    return {(e.job.node, e.job.element): str(e.key) for e in results.run.events() if e.job and e.key}


def ended(results: ResultSet) -> dict[str, str]:
    """Return how each step ended in this run: `finished`, or `cache_hit` when an earlier result was used."""
    assert results.run is not None and not results.failures
    return {e.job.node: e.kind for e in results.run.events(own=True) if e.job and e.kind in ("finished", "cache_hit")}
